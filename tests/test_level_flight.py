"""Virtual hits and continuation on non-convex spline geometry."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_dsmc import ensemble_device as dev
from jax_dsmc.boundary import WallParams
from jax_dsmc.mesh import flight
from jax_dsmc.mesh import levelset as ls


def cavity(dim):
    lo = -jnp.ones(dim)
    hi = -lo
    origin, shape = ls.grid_for_box(lo, hi, 0.1)
    coords = np.indices(shape)[1] * 0.1 + origin[1]
    # Two opposing sheets, with gas between them.
    body = ls.from_values(0.1**2 - coords**2, origin, 0.1, n_sample=16)
    cot = jnp.zeros((5, 3, 2)).at[:, 1, 0].set(jnp.array([1.0, 3.0, 5.0, 7.0, 0.0]))
    cot = cot.at[:, :, 1].set(cot[:, :, 0] * -2)
    return flight.Surface(body, ls.free_path(body), lo, hi, 0.15, cot, 1.0, 0.0, 0.7)


@pytest.mark.parametrize("dim", [2, 3])
def test_level_reference_nonconvex(dim, monkeypatch):
    s = cavity(dim)
    x = jnp.zeros((1, dim))
    v = jnp.array([[0.0, 1.0, 0.0]])
    n = jnp.zeros_like(v)
    h, t, normal = dev.mapped_crossing(x, v, n, None, s.dt, s)
    assert h[0]
    np.testing.assert_allclose(t, 0.1, atol=1e-10)
    np.testing.assert_allclose(normal, -v, atol=1e-10)
    # First hit at .1, second at .3. Change dt to avoid a step tie.
    s = s._replace(dt=0.16)
    wall = WallParams.uniform(dim, 273.0, acc=0.0, n_models=1)
    hit = dev.HitMap(None, s.cot[0], s.dt, wall, 1.0, 0.0, s)
    # Zero polynomial residual. A ghost continuation would have the wrong phase.
    base = dev._ResidualField(None, flight.Flight(s, 0, False))
    monkeypatch.setattr(dev, "_n_cells", lambda f: 1)
    monkeypatch.setattr(dev, "_query", lambda *args: jnp.zeros((1, 2)))
    y = dev.mapped_query(
        base, jnp.array([0]), x, v, n, None, 0, None, None, None, None, hit, jax.random.key(1)
    )
    np.testing.assert_allclose(y, [[2 - 6, -4 + 12]], atol=1e-9)
    np.testing.assert_allclose(flight.Flight(s, 4, False)(x, v), 0.0)
    np.testing.assert_allclose(flight.Flight(s, 0, True)(x, v), [2.0])
    np.testing.assert_allclose(flight.Flight(s._replace(diffuse_mean=0.5), 0, True)(x, v), [1.5])


def test_level_crossing_matches_forward_past_chunk():
    s = cavity(3)
    x = jnp.zeros((4127, 3)).at[:, 1].set(jnp.linspace(-0.09, 0.09, 4127))
    v = jnp.tile(jnp.array([[0.0, 1.0, 0.0]]), (len(x), 1)).at[4].set(0.0)
    expected = ls.hit_body(x, v, s.body, jnp.full((len(v),), s.dt))
    h, t, n = jax.jit(lambda p, u: s.crossing(p, u, jnp.zeros_like(u)))(x, v)
    np.testing.assert_array_equal(h, expected < s.dt)
    np.testing.assert_allclose(t[h], expected[h], atol=1e-10)
    np.testing.assert_allclose(n[h, 1], -1.0, atol=1e-9)
    assert h[-1]


@pytest.mark.parametrize("scalar", [True, False])
def test_reference_field_restores_next_move_after_miss(scalar, monkeypatch):
    """Same reference at a retained node and a virtual miss, including reward phase."""
    s = cavity(3)
    x = jnp.zeros((1, 3))
    v = jnp.array([[0.0, 0.45, 0.0]])
    n = jnp.zeros_like(v)
    valid = jnp.array([[True]])
    # Crossing time 2/9 lies after the first .15 move. The second weight is 3.
    y = jnp.array([2.7]) if scalar else jnp.array([[2.7, -5.4]])
    tables = (x[None], v[None], valid, y[None])
    field = dev._field(tables, None, "linear", None, reference=flight.Index(0).bind(s))
    np.testing.assert_allclose(field.field[-1], 0.0, atol=1.0e-9)
    wall = WallParams.uniform(3, 273.0, acc=0.0, n_models=1)
    cot = s.cot[0, :, 0] if scalar else s.cot[0]
    hit = dev.HitMap(None, cot, s.dt, wall, 1.0, None if scalar else 0.0, s)
    monkeypatch.setattr(dev, "_query", lambda *args: jnp.zeros_like(y))
    result = dev.mapped_query(
        field, jnp.array([0]), x, v, n, None, 0, None, None, None, None, hit, jax.random.key(1)
    )
    np.testing.assert_allclose(result, y, atol=1.0e-9)


def test_restart_split_majorants(monkeypatch):
    from pathlib import Path  # noqa: PLC0415
    from types import SimpleNamespace  # noqa: PLC0415

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scratch/fitgate"))
    from level_gate import remap_majorants  # noqa: PLC0415

    from jax_dsmc.state import CollideState  # noqa: PLC0415

    def layout(parent):
        return SimpleNamespace(
            n=(2, 1, 1),
            n_sub=2,
            split_of=np.array([parent]),
            sub_parent=jnp.array([parent, 0]),
            volume=jnp.array([1.0, 1.0, 0.5, 0.0]),
            split_table=np.array([[parent, 2]]),
        )

    # A former child becomes merged. A new one belongs to a different parent.
    # Padded slots cannot leak their majorants into cell zero.
    old = layout(1)
    new = layout(0)
    state = CollideState(jnp.array([3.0, 5.0, 8.0, 99.0])[:, None, None])
    assert remap_majorants(old, old, state) is state
    result = remap_majorants(old, new, state)
    np.testing.assert_array_equal(result.vremax[:, 0, 0], [3.0, 8.0, 3.0, 3.0])
    plain = SimpleNamespace(n=old.n, n_sub=0, split_of=np.empty(0))
    merged = remap_majorants(old, plain, state)
    np.testing.assert_array_equal(merged.vremax[:, 0, 0], [3.0, 8.0])
    np.testing.assert_array_equal(remap_majorants(plain, new, merged).vremax, result.vremax)
