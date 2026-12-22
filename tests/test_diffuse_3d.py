"""The diffuse order and along-flight corrections in 2-D and 3-D against known answers."""

from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_dsmc import ensemble_device as dev
from jax_dsmc import shape
from jax_dsmc.boundary import BC, Faces, WallParams
from jax_dsmc.grid import cell_of
from jax_dsmc.mesh import cut, levelset
from jax_dsmc.sampling import thermal_speed
from jax_dsmc.state import GridSpec

MASS, T_WALL = 6.63e-26, 273.15


@pytest.mark.parametrize("dim", [2, 3])
def test_bounded_value_is_the_limited_quadratic(dim):
    """Identity node values read the weights off: norm at most one, constants exact, the plain
    fit where its own norm is below one, the offline ``direct1`` rule elsewhere."""
    rng = np.random.default_rng(4)
    q, p, k = 40, 48, 32
    x, v = rng.normal(size=(q, p, dim)), rng.normal(size=(q, p, 3))
    # half the queries at the edge of their nodes (a wall point), half in the middle
    x[: q // 2, :, 0] = np.abs(x[: q // 2, :, 0]) + 0.5
    v[: q // 2, :, 0] = np.abs(v[: q // 2, :, 0])
    valid = np.arange(p) < rng.integers(5, p, size=(q, 1))
    args = [jnp.asarray(a) for a in (x, v, valid)]
    eye = jnp.tile(jnp.eye(p), (q, 1, 1))
    tail = (jnp.zeros((q, dim)), jnp.zeros((q, 3)), jnp.ones(dim + 3), k)
    a, gx, gv = dev.field_query(*args, eye, *tail)
    b, hx, hv = dev.field_query(*args, eye, *tail, "quadratic_full:bounded")
    np.testing.assert_array_equal(gx, hx)
    np.testing.assert_array_equal(gv, hv)
    a, b = np.asarray(a), np.asarray(b)
    norm = np.linalg.norm(a, axis=1)
    assert (norm > 1).any()
    assert (norm < 1).any()
    np.testing.assert_allclose(b.sum(1), 1.0, atol=1e-6)
    assert np.linalg.norm(b, axis=1).max() < 1 + 1e-9
    np.testing.assert_allclose(b[norm <= 1], a[norm <= 1], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(b[norm > 1], axis=1), 1.0, atol=1e-6)
    # the reference rule, from the weighted mean of the k nearest nodes
    r2 = np.where(valid, (x**2).sum(-1) + (v**2).sum(-1), np.inf)
    near = np.argsort(r2, axis=1)[:, :k]
    w = np.zeros((q, p))
    for i in range(q):
        ids = near[i][np.isfinite(r2[i][near[i]])]
        w[i, ids] = 1 / (1 + r2[i, ids] / r2[i, ids].max())
    mean = w / w.sum(1, keepdims=True)
    for i in np.flatnonzero(norm > 1):
        t = (b[i] - mean[i]) @ (a[i] - mean[i]) / ((a[i] - mean[i]) ** 2).sum()
        assert 0 <= t < 1
        np.testing.assert_allclose(b[i], mean[i] + t * (a[i] - mean[i]), atol=1e-6)


def gate_setup(dim, volume, dt, acc=1.0, dx=0.2):
    n = (4,) * dim
    grid = GridSpec(
        lo=jnp.zeros(dim), hi=jnp.full(dim, 4 * dx), n=n, volume=jnp.asarray(volume),
        transverse=0.5 if dim == 2 else 1.0,
    )  # fmt: skip
    wall = WallParams.uniform(dim, T_WALL, acc=acc, n_models=1)
    return {"map": {"grid": grid, "wall": wall, "mass": MASS, "dt": dt}}


def hit_events(dim, normal, x_hit, v_out, twice=None):
    m = len(x_hit)
    head = SimpleNamespace(
        face=jnp.full((1, m), 2 * dim), normal=normal[None], x_hit=x_hit[None], v_out=v_out[None]
    )
    tail = jnp.full((1, m), -1) if twice is None else jnp.where(twice, 2 * dim, -1)[None]
    return shape.SplitEvents(head, SimpleNamespace(face=tail), jnp.arange(m))


@pytest.mark.parametrize(("dim", "axis"), [(2, 0), (2, 1), (3, 0), (3, 1), (3, 2)])
def test_thin_layer_slope(dim, axis):
    """A flat diffuse wall facing any axis at height ``dx - d`` of a cut cell; collisions act at
    a constant rate until the particle leaves the cell.  The derivative of the collision
    reward in the wall's position is then exactly the wall source's (nose_strip.strip).  The
    stored increment (rate dt, or 0 once the particle has left) misses it in a thin layer; the
    gated source of the production code must recover it and leave a thick layer alone."""
    dx, m = 0.2, 20_000
    rng = np.random.default_rng(1)
    sigma = float(thermal_speed(T_WALL, MASS))
    vel = sigma * rng.normal(size=(m, 3))
    vel[:, axis] = sigma * np.sqrt(-2 * np.log(rng.uniform(size=m)))  # flux-weighted
    b = vel[:, axis]
    normal = np.zeros((m, 3))
    normal[:, axis] = 1
    gaps = {}
    for depth in (0.04, 0.16):
        dt = 0.05 / sigma  # thermal travel: 1.25 and 0.31 depths
        volume = np.full((4,) * dim, dx**dim * (0.5 if dim == 2 else 1.0))
        index = tuple(np.arange(4) if a != axis else 0 for a in range(dim))
        volume[index if dim == 2 else np.ix_(*[np.atleast_1d(i) for i in index])] *= depth / dx
        setup = gate_setup(dim, volume.ravel(), dt)
        x_w = rng.uniform(0.3 * dx, 3.7 * dx, size=(m, dim))
        x_w[:, axis] = dx - depth
        left = dt * rng.uniform(size=m)  # the hit's remaining time
        x = x_w + left[:, None] * vel[:, :dim]
        inside = np.all((x > 0) & (x < 4 * dx), axis=1)
        rec = SimpleNamespace(
            x=jnp.asarray(np.where(inside[:, None], x, 0.5 * dx)), v=jnp.asarray(vel),
            alive=jnp.asarray(inside),
        )  # fmt: skip
        events = hit_events(dim, jnp.asarray(normal), jnp.asarray(x_w), jnp.asarray(vel))
        gate = np.asarray(shape.arrival_gate(events, rec.alive, rec, setup))
        # increments in units of rate dt: the wall point's is 1
        stored = (left * b < depth).astype(float)
        gated = stored + gate * (1 - stored)
        weight = np.minimum(1 / b, 100 / sigma) * inside  # the 1 / v_n of the along-flight slope
        gaps[depth] = [(weight * (1 - s)).sum() / weight.sum() for s in (stored, gated)]
        expected = np.clip(2 * dt * sigma / depth - 1, 0, 1)
        np.testing.assert_allclose(gate[inside], expected, atol=1e-9)
        assert not gate[~inside].any()
    assert gaps[0.04][0] > 0.1
    assert gaps[0.04][1] < 1e-9
    assert gaps[0.16][0] == gaps[0.16][1] < 0.02


@pytest.mark.parametrize("dim", [2, 3])
def test_gate_exclusions(dim):
    volume = np.full(4**dim, 0.2**dim * 0.1 * (0.5 if dim == 2 else 1.0))
    volume[-1] /= 0.1  # an uncut cell
    x = jnp.full((6, dim), 0.1).at[4:].set(0.7)
    n = jnp.zeros((6, 3)).at[:, 0].set(1.0)
    rec = SimpleNamespace(x=x, v=n, alive=jnp.ones(6, bool))
    twice = jnp.arange(6) == 1
    events = hit_events(dim, n, x, n, twice)
    alive = jnp.arange(6) != 2
    gate = shape.arrival_gate(events, alive, rec, gate_setup(dim, volume, 1.0))
    np.testing.assert_array_equal(gate, [1, 0, 0, 1, 0, 0])
    partial = gate_setup(dim, volume, 1.0, acc=0.9)
    assert not np.any(shape.arrival_gate(events, alive, rec, partial))
    lone = rec.x.at[1:4].set(0.7)  # the impact cell keeps one particle
    rec1 = SimpleNamespace(x=lone, v=n, alive=rec.alive)
    assert float(shape.arrival_gate(events, alive, rec1, gate_setup(dim, volume, 1.0))[0]) == 0.0


@pytest.mark.parametrize("dim", [2, 3])
def test_order_jump_pulls_back_to_every_coefficient(dim):
    """The order cotangent of arbitrary per-hit jumps through the wall map of a level-set body
    against its closed form ``sum_i J_i dn(x_i) / (|v_i . n_i| dt)``: what the disk projection
    computed offline for five controls, here for any displacement field and on a sphere."""
    h, r = 0.125, 1.0
    grid = GridSpec(lo=jnp.full(dim, -2.0), hi=jnp.full(dim, 2.0), n=(8,) * dim)
    lo, m = levelset.grid_for_box(grid.lo, grid.hi, h)
    body = levelset.from_analytic(jnp.zeros(dim), r, lo, h, m, n_sample=16)
    mesh = cut.build_mesh(body, grid, radius=2, sub=4)
    rng = np.random.default_rng(3)
    count, dt = 400, 1e-3
    d = rng.normal(size=(count, dim))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    aim = -d + 0.4 * rng.normal(size=(count, dim))
    v = np.zeros((count, 3))
    v[:, :dim] = 500 * aim / np.linalg.norm(aim, axis=1, keepdims=True)
    x, v = jnp.asarray(1.2 * d), jnp.asarray(v)
    args = (
        x, v, jnp.ones(count, bool), jax.random.key(2), grid, Faces.uniform(BC.SPECULAR, dim),
        WallParams.uniform(dim, T_WALL, acc=1.0, n_models=1), MASS, dt, mesh,
    )  # fmt: skip

    def times(geom):
        ev = shape.wall_map(geom, *args)[-1]
        return jnp.where(ev.face[0] >= 2 * dim, ev.time[0], 0.0), ev

    t, vjp, ev = jax.vjp(times, shape.geometry(mesh), has_aux=True)
    hit = np.asarray(ev.face[0] >= 2 * dim)
    assert hit.sum() > 200
    jump = jnp.asarray(rng.normal(size=count))
    # exactly _gradient_step's order cotangent
    first = SimpleNamespace(face=ev.face[:1], time=ev.time[:1])
    (grad,) = vjp(shape.timing_cotangent(first, -jump[None], dt, 1.0)[0])
    knots = np.asarray(levelset.knots(body)).reshape((*body.coef.shape, dim))
    p, n = np.asarray(ev.x_hit[0])[hit], np.asarray(ev.normal[0])[hit]
    speed = -(np.asarray(ev.v_in[0])[hit] * n).sum(1)
    fields = {
        "expand": lambda y: np.ones(y.shape[:-1]),
        "stretch": lambda y: (y[..., 0] ** 2 - y[..., 1] ** 2) / (1 + (y**2).sum(-1)),
        "last": lambda y: np.tanh(y[..., -1]),
    }
    for name, f in fields.items():
        # an outward displacement f of a unit-slope level set is -f on its coefficients
        value = -float(jnp.sum(grad * f(knots)))
        slope = np.linalg.norm(np.asarray(levelset.normal(body, jnp.asarray(p))), axis=1)
        np.testing.assert_allclose(slope, 1.0, atol=1e-9)
        exact = -(np.asarray(jump)[hit] * f(p) / (speed * dt)).sum()
        scale = np.abs(np.asarray(jump)[hit] * f(p) / (speed * dt)).sum()
        assert abs(value - exact) < 0.01 * scale, (name, value, exact, scale)


def test_named_variant_and_gate_requirements():
    a, b = shape.WALL_VARIANTS["wf_weight_along"], shape.WALL_VARIANTS["wf_arrival"]
    assert b[2] == "trace_arrival"
    assert (*b[:2], a[2], *b[3:]) == a
    assert Path(shape.__file__).exists()
    assert int(cell_of(jnp.zeros((1, 3)), gate_setup(3, np.ones(64), 1.0)["map"]["grid"])[0]) == 0
