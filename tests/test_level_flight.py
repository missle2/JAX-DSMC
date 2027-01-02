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


def ellipsoid_flight(dim):
    lo, hi = -jnp.ones(dim) * 1.5, jnp.ones(dim) * 1.5
    origin, size = ls.grid_for_box(lo, hi, 0.1)
    p = np.moveaxis(np.indices(size), 0, -1) * 0.1 + np.asarray(origin)
    body = ls.from_values(np.linalg.norm(p, axis=-1) - 0.6, origin, 0.1, n_sample=16)
    cot = jnp.zeros((400, 3, 2)).at[:, 0, 0].set(1.0)
    return flight.Flight(
        flight.Surface(body, ls.free_path(body), lo, hi, 0.05, cot, 1.0, 1.0, 0.7), 0, True
    )


@pytest.mark.parametrize("dim", [2, 3])
def test_flight_gradients_match_differences_and_vanish_leaving_a_convex_body(dim):
    ref = ellipsoid_flight(dim)
    rng = np.random.default_rng(3)
    n = rng.normal(size=(40, dim))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    x = jnp.asarray(0.75 * n)
    v = rng.normal(size=(40, 3)) * 0.2
    v[:, :dim] -= n * 1.0  # towards the body
    v = jnp.asarray(v)
    gx, gv = ref.gradients(x, v)
    assert float(jnp.abs(gx).max()) > 0.1
    e = 1e-6
    for a in range(dim):
        step = e * jnp.eye(dim)[a]
        fd = (ref(x + step, v) - ref(x - step, v)) / (2 * e)
        np.testing.assert_allclose(gx[:, a], fd, atol=1e-5, rtol=1e-5)
    for a in range(3):
        step = e * jnp.eye(3)[a]
        fd = (ref(x, v + step) - ref(x, v - step)) / (2 * e)
        np.testing.assert_allclose(gv[:, a], fd, atol=1e-5, rtol=1e-5)
    away = v.at[:, :dim].add(2.0 * jnp.asarray(n))
    leaving = jnp.sum(away[:, :dim] * n, axis=1) > 0
    assert int(leaving.sum()) > 30
    for g in (ref(x, away), *ref.gradients(x, away)):
        assert float(jnp.abs(g[leaving]).max()) == 0.0


def test_extended_reach_sees_the_far_hit():
    ref = ellipsoid_flight(3)
    x, v = jnp.array([[-1.4, 0.0, 0.0]]), jnp.array([[1.0, 0.0, 0.0]])  # 0.8 m ahead
    assert float(ref(x, v)[0]) == 0.0
    far = flight.extended(ref.surface, 2.0)
    assert far.body.n_sample == 40
    # the impulse 2 |v| of a head-on hit, full over the first half of the reach
    np.testing.assert_allclose(flight.Flight(far, 0, True)(x, v), [2.0], rtol=1e-6)


@pytest.mark.parametrize("dim", [2, 3])
def test_near_wall_reference_is_the_closed_form_on_a_sphere(dim):
    """The impulse of the next hit times the weight of the DISTANCE at the collision, along
    however long a ray: what the analytic circle's reference computes."""
    radius, fade, dt = 0.6, 0.4, 0.05
    surface = ellipsoid_flight(dim).surface
    ref = flight.Flight(flight.near_wall(surface, fade), 0, True)
    rng = np.random.default_rng(5)
    n = rng.normal(size=(4000, dim))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    r = radius + rng.uniform(0.001, 1.1 * fade, 4000)
    x, v = r[:, None] * n, rng.normal(size=(4000, 3))
    u = v[:, :dim]
    a, b = (u * u).sum(1), (x * u).sum(1)
    disc = b * b - a * (r * r - radius**2)
    hits = (b < 0) & (disc > 0)
    t = (r * r - radius**2) / np.where(hits, np.sqrt(np.maximum(disc, 0)) - b, 1.0)
    hits &= t >= dt  # the first move's hits are the hit map's
    normal = (x + t[:, None] * u) / radius
    weight = np.clip(2 * (1 - (r - radius) / fade), 0, 1)
    want = np.where(hits, 2 * (u * normal).sum(1) * normal[:, 0] * weight, 0.0)
    got = np.asarray(ref.value(jnp.asarray(x + dt * u), jnp.asarray(v), dt, True, jnp.asarray(x)))
    # a chord shorter than the rays' spacing, one knot, can pass between two samples
    seen = np.sqrt(np.maximum(disc, 0) / a) > 0.05
    keep = (hits & seen) | (b >= 0) | (disc <= 0)
    assert (np.sqrt(a) * t)[hits & (weight > 0)].max() > 1.5 * fade  # beyond a ray of two cells
    np.testing.assert_allclose(got[keep], want[keep], atol=2e-3)


def test_trace_of_a_path_of_whole_cells_skips_only_clear_windows(monkeypatch):
    """A reach of exactly ``4 h`` (the reference's ``radius = 2 dx``): rays whose 4-cell window
    is clear are not traced, and every hit is the one tracing all of them finds."""
    s = cavity(3)
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.uniform(-0.99, 0.99, (20000, 3)))
    v = rng.normal(size=(20000, 3))
    v = jnp.asarray(v / np.linalg.norm(v, axis=1, keepdims=True))
    got = s.trace(x, v, 0.4)
    monkeypatch.setattr(flight, "WITHIN", 2.0)  # every ray passes the length test
    every = s._replace(free=jnp.full_like(s.free, -1.0)).trace(x, v, 0.4)
    np.testing.assert_array_equal(got[0], every[0])
    hit = np.isfinite(got[0])
    assert hit.sum() > 100
    np.testing.assert_array_equal(got[1][hit], every[1][hit])
