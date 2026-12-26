"""Wall-frame consistency on a 3-D sphere (2026-12-04): the pieces of the near-wall slope and
the collision field's wall map agree with each other and with closed forms.

* ``min_rotate``: maps ``a`` to ``b``, is orthogonal, and its inverse swaps the arguments.
* ``frame_gradients``: on a value that is a polynomial in the WALL-FRAME velocity (``u_n``,
  ``|u|``) the framed fit plus its exact rotation term returns the analytic lab gradient;
  the lab fit (one x-slope for every velocity) cannot, and its error is the rotation term.
* ``wall_split``: ``v . grad_x = -T`` exactly and the tangential part is the fitted one.
* ``virtual_hit`` / ``hit_region`` / ``mapped_query``: specular re-emission is the mirror
  velocity, diffuse leaves the wall, and on a specular plane the mapped value of an
  approaching state is the leaving-side value at the mirror point ``x - 2 d n`` plus
  ``m (u - R u) . cot`` (at ``d -> 0`` the order term's wall value).

CPU, seconds.
"""

from __future__ import annotations

import collections
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_dsmc import ensemble_device, shape
from jax_dsmc.boundary import WallParams
from jax_dsmc.mesh.types import AnalyticBody
from jax_dsmc.state import GridSpec

BASIS = "cell:cubicv:adapt1.5:guard32:pool1"
V_SCALE = 300.0
MASS = 6.63e-26
R = 1.0


def _sphere():
    grid = GridSpec(lo=jnp.array([-2.0] * 3), hi=jnp.array([2.0] * 3), n=(10, 10, 10))
    mesh = types.SimpleNamespace(
        kind="analytic", body=AnalyticBody(centre=jnp.zeros(3), radius=jnp.float64(R))
    )
    return grid, mesh


def _shell(key, n, width=0.6):
    """``n`` particles uniform in the shell ``R < r < R + width``, Maxwellian velocities."""
    kd, kr, kv = jax.random.split(key, 3)
    d = jax.random.normal(kd, (n, 3), dtype=jnp.float64)
    d = d / jnp.linalg.norm(d, axis=1, keepdims=True)
    u = jax.random.uniform(kr, (n,), dtype=jnp.float64)
    r = (R**3 + u * ((R + width) ** 3 - R**3)) ** (1.0 / 3.0)
    v = V_SCALE * jax.random.normal(kv, (n, 3), dtype=jnp.float64)
    return d * r[:, None], v


BETA, GAMMA, ALPHA = 1e-3, 2e-6, 0.3


def _value(x, v):
    """A value that is a polynomial in the wall-frame velocity: ``u_n = v . n(x)``, ``|v|``."""
    r = jnp.linalg.norm(x, axis=-1)
    un = jnp.sum(v * x, axis=-1) / r
    return ALPHA * (r - R) + BETA * un + GAMMA * un**2 + 1e-7 * jnp.sum(v * v, axis=-1)


def test_min_rotate_maps_and_inverts():
    key = jax.random.PRNGKey(0)
    a, b, v = (jax.random.normal(k, (64, 3), dtype=jnp.float64) for k in jax.random.split(key, 3))
    a = a / jnp.linalg.norm(a, axis=1, keepdims=True)
    b = b / jnp.linalg.norm(b, axis=1, keepdims=True)
    b = jnp.where(jnp.sum(a * b, axis=1, keepdims=True) < -0.9, -b, b)  # away from antipodes
    np.testing.assert_allclose(shape.min_rotate(a, b, a), b, atol=1e-12)
    w = shape.min_rotate(a, b, v)
    np.testing.assert_allclose(jnp.linalg.norm(w, axis=1), jnp.linalg.norm(v, axis=1), rtol=1e-12)
    np.testing.assert_allclose(shape.min_rotate(b, a, w), v, atol=1e-9)
    np.testing.assert_allclose(jnp.sum(w * b, axis=1), jnp.sum(v * a, axis=1), atol=1e-9)
    np.testing.assert_allclose(shape.min_rotate(jnp.zeros_like(a), b, v), v)


def _fit_case(n=40000, n_query=48):
    grid, mesh = _sphere()
    x, v = _shell(jax.random.PRNGKey(1), n)
    alive = jnp.ones(n, bool)
    lam = _value(x, v)
    nrm = x / jnp.linalg.norm(x, axis=1, keepdims=True)
    r = jnp.linalg.norm(x, axis=1)
    leaving = (jnp.sum(v * nrm, axis=1) > 0.0) & (r < R + 0.2)
    queries = jnp.where(leaving, size=n_query, fill_value=-1)[0].astype(jnp.int32)
    npc_max = int(ensemble_device.cell_nodes(x, alive, grid, 4096)[4].max()) + 8
    dx = 4.0 / 10
    scale = jnp.concatenate((jnp.full(3, dx), jnp.full(3, V_SCALE)))
    common = {
        "npc_max": npc_max,
        "scale": scale,
        "k": 0,
        "basis": BASIS,
        "chunk": 4096,
        "direction": nrm,
        "pool": 1,
        "klass": None,
        "queries": queries,
        "halfspace": 0.25,
    }
    return grid, mesh, x, v, alive, lam, queries, common


def test_frame_gradients_recover_the_wall_frame_value_on_a_sphere():
    grid, mesh, x, v, alive, lam, queries, common = _fit_case()
    gx_f, gv_f, lost = shape.frame_gradients(x, v, alive, lam, grid, mesh, **common)
    gx_l, gv_l = ensemble_device.node_gradients(x, v, alive, lam, grid, **common)
    q = np.asarray(queries)
    gx_true, gv_true = jax.vmap(jax.grad(_value, argnums=(0, 1)))(x[q], v[q])
    assert float(lost) == 0.0
    scale_x = float(jnp.sqrt(jnp.mean(jnp.sum(gx_true**2, axis=1))))
    scale_v = float(jnp.sqrt(jnp.mean(jnp.sum(gv_true**2, axis=1))))
    err_f = float(jnp.sqrt(jnp.mean(jnp.sum((gx_f[q] - gx_true) ** 2, axis=1)))) / scale_x
    err_l = float(jnp.sqrt(jnp.mean(jnp.sum((gx_l[q] - gx_true) ** 2, axis=1)))) / scale_x
    err_v = float(jnp.sqrt(jnp.mean(jnp.sum((gv_f[q] - gv_true) ** 2, axis=1)))) / scale_v
    # framed: exact up to the body-scale curvature of r - R over a pooled block; the lab fit
    # averages the rotation term (beta + 2 gamma u_n) v_t / r over the block's velocities
    print(f"frame err {err_f:.4f}  lab err {err_l:.4f}  grad_v err {err_v:.4f}")
    assert err_f < 0.08, (err_f, err_l)
    assert err_l > 8 * err_f, (err_f, err_l)
    assert err_v < 0.02, err_v
    # the rotation term is the lab fit's whole error: the tangential parts differ by it
    nrm = x[q] / jnp.linalg.norm(x[q], axis=1, keepdims=True)
    un = jnp.sum(v[q] * nrm, axis=1)
    rot = (BETA + 2 * GAMMA * un)[:, None] * (v[q] - un[:, None] * nrm) / R
    t_lab = gx_l[q] - jnp.sum(gx_l[q] * nrm, axis=1, keepdims=True) * nrm
    corr = float(jnp.sum((gx_true - t_lab) * rot) / jnp.sum(rot * rot))
    print(f"lab tangential error along the rotation term: {corr:.3f}")
    assert 0.7 < corr < 1.3, corr


def test_wall_split_is_exact_along_the_flight():
    key = jax.random.PRNGKey(2)
    kg, kv, kn, kt = jax.random.split(key, 4)
    gx = jax.random.normal(kg, (256, 3), dtype=jnp.float64)
    v = V_SCALE * jax.random.normal(kv, (256, 3), dtype=jnp.float64)
    n = jax.random.normal(kn, (256, 3), dtype=jnp.float64)
    n = n / jnp.linalg.norm(n, axis=1, keepdims=True)
    v = jnp.where(
        jnp.sum(v * n, axis=1, keepdims=True) < 0,
        v - 2 * jnp.sum(v * n, axis=1, keepdims=True) * n,
        v,
    )  # fmt: skip  -- leaving
    t = jax.random.normal(kt, (256,), dtype=jnp.float64)
    g = shape.wall_split(gx, v, n, t)
    np.testing.assert_allclose(jnp.sum(v * g, axis=1), -t, rtol=1e-9, atol=1e-12)
    tan = g - jnp.sum(g * n, axis=1, keepdims=True) * n
    tan_fit = gx - jnp.sum(gx * n, axis=1, keepdims=True) * n
    np.testing.assert_allclose(tan, tan_fit, atol=1e-12)
    # no normal: the along-flight identity
    np.testing.assert_allclose(
        shape.wall_split(gx, v, jnp.zeros_like(n), t), shape.along_flight(gx, v, t)
    )


def _wall(acc):
    return WallParams.uniform(3, 300.0, acc=acc, n_models=1)


@pytest.mark.parametrize("acc", [0.0, 1.0])
def test_virtual_hit_reemits_off_the_wall(acc):
    n = 512
    key = jax.random.PRNGKey(3)
    v = V_SCALE * jax.random.normal(key, (n, 3), dtype=jnp.float64)
    nrm = jnp.tile(jnp.array([[0.0, 0.0, 1.0]]), (n, 1))
    v = v.at[:, 2].set(-jnp.abs(v[:, 2]))
    v_re = ensemble_device.virtual_hit(jnp.zeros((n, 3)), nrm, v, key, _wall(acc), MASS, 3)
    if acc == 0.0:
        np.testing.assert_allclose(v_re, v.at[:, 2].multiply(-1.0))
    assert bool(jnp.all(v_re[:, 2] > 0.0))


def test_hit_region_is_one_flight_towards_the_wall():
    nrm = jnp.tile(jnp.array([[0.0, 0.0, 1.0]]), (4, 1))
    v = jnp.array([[0.0, 0.0, -100.0], [0.0, 0.0, -100.0], [0.0, 0.0, 100.0], [0, 0, -100.0]])
    dist = jnp.array([0.5e-3, 2e-3, 0.5e-3, 0.5e-3])
    nrm = nrm.at[3].set(0.0)
    got = ensemble_device.hit_region(v, nrm, dist, 1e-5)
    assert got.tolist() == [True, False, False, False]


def test_mapped_query_on_a_specular_plane_is_the_mirror_state():
    """A plane wall ``z = 0`` in a one-cell box: nodes are a leaving-side value linear in
    ``(x, v)``; an approaching query within a flight maps to the value at the mirror point
    with the mirrored velocity plus the momentum reward, everything else is the field."""
    grid = GridSpec(lo=jnp.zeros(3), hi=jnp.ones(3), n=(1, 1, 1))
    n = 4096
    kx, kv, kq = jax.random.split(jax.random.PRNGKey(4), 3)
    x = jax.random.uniform(kx, (n, 3), dtype=jnp.float64)
    v = V_SCALE * jax.random.normal(kv, (n, 3), dtype=jnp.float64)
    a = jnp.array([0.3, -0.2, 0.7])
    b = jnp.array([1e-3, 2e-3, -1.5e-3])

    def lin(xx, vv):
        return 1.0 + xx @ a + vv @ b

    lam = lin(x, v)
    nrm = jnp.tile(jnp.array([[0.0, 0.0, 1.0]]), (n, 1))
    dist = x[:, 2]
    alive = jnp.ones(n, bool)
    ids, valid, cell, rank, count = ensemble_device.cell_nodes(x, alive, grid, n + 8)
    basis = "cell:cubicv"
    scale = jnp.concatenate((jnp.ones(3), jnp.full(3, V_SCALE)))
    split = ensemble_device._split_context(nrm, ids, valid, basis)
    field = ensemble_device._field((x[ids], v[ids], valid, lam[ids]), scale, basis, grid, split, 0)
    dt = 2e-3  # flights of ~0.6: a good share of the box hits
    cot = jnp.array([0.0, 0.0, 1e20])
    hit = ensemble_device.HitMap(None, cot, dt, _wall(0.0), MASS)
    got = ensemble_device.mapped_query(field, cell, x, v, nrm, scale, 0, basis, 4096,
                                       (ids, rank), dist, hit, kq)  # fmt: skip
    region = ensemble_device.hit_region(v, nrm, dist, dt)
    v_re = v.at[:, 2].multiply(-1.0)
    x_s = x.at[:, 2].multiply(-1.0)
    want = jnp.where(region, lin(x_s, v_re) + MASS * (v - v_re) @ cot, lin(x, v))
    assert 0.05 < float(jnp.mean(region)) < 0.5
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-6)  # the fit's ridge


def _relaxation():
    from examples.ensemble_relaxation import CONTROLS, relaxation_run, species  # noqa: PLC0415

    t = dict(CONTROLS)
    n = 300
    state0, out, _diag, rec, grid = relaxation_run(
        t, jax.random.key(4), n, 3, 1024, 0.4, "certified", capture=True
    )
    return t, n, state0, out, rec, grid, species(t)


def test_backward_hit_map_is_inert_without_hits_and_active_with_them():
    """The virtual pull-back under a :class:`ensemble_device.HitMap`: with no slot within a
    flight of a surface (``dist = inf``) the outputs are the map-free run's bit for bit (the
    same draws); with a plane wall at the box's low ``z`` face the values change and stay
    finite."""
    from jax_dsmc import ensemble_backward as host  # noqa: PLC0415

    t, n, state0, out, rec, grid, sp = _relaxation()
    m = rec.x.shape[0]
    normals = jnp.zeros((m, n, 3), jnp.float32).at[..., 2].set(1.0)
    reward = jnp.stack((jnp.sum(out.v**2, axis=1) / n, out.v[:, 0] / n), axis=1)
    run = (state0.alive, out, reward, grid, jnp.ones(4), sp, jax.random.key(0), 512, 32)
    kw = {"nodes": "staged", "normals": normals}
    ref = ensemble_device.backward_virtual(rec, *run, host.CELL_BASIS, 256, 2, 4, **kw)
    box = float(grid.hi[2] - grid.lo[2])
    dt = 0.3 * box / float(jnp.std(rec.v))
    cot = jnp.zeros((m, 3, 2)).at[:, 0, 1].set(1.0 / MASS / n)
    inert = ensemble_device.HitMap(jnp.full((m, n), jnp.inf, jnp.float32), cot, dt, _wall(1.0),
                                   MASS)  # fmt: skip
    got = ensemble_device.backward_virtual(rec, *run, host.CELL_BASIS, 256, 2, 4, hit_map=inert,
                                           **kw)  # fmt: skip
    for name in ("lambda0", "lam", "kernel"):
        np.testing.assert_array_equal(
            np.asarray(getattr(got, name)), np.asarray(getattr(ref, name))
        )
    wall = inert._replace(dist=(rec.x[..., 2] - grid.lo[2]).astype(jnp.float32))
    region = ensemble_device.hit_region(rec.v[0], normals[0].astype(jnp.float64),
                                        wall.dist[0].astype(jnp.float64), dt)  # fmt: skip
    assert int(jnp.sum(region)) > 10
    mapped = ensemble_device.backward_virtual(rec, *run, host.CELL_BASIS, 256, 2, 4,
                                              hit_map=wall, **kw)  # fmt: skip
    assert bool(jnp.all(jnp.isfinite(mapped.lam)))
    assert float(jnp.max(jnp.abs(mapped.lam - ref.lam))) > 0.0


def test_framed_halfspace_does_not_depend_on_query_order():
    """Two same-cell queries have different endpoint normals on a curved wall."""
    rng = np.random.default_rng(4)
    grid = GridSpec(lo=jnp.array([-5.0, -5.0]), hi=jnp.array([5.0, 5.0]), n=(10, 10))
    mesh = types.SimpleNamespace(
        kind="analytic", body=AnalyticBody(centre=jnp.zeros(2), radius=jnp.float64(3.0))
    )
    x = np.vstack([[[3.32, 0.05], [3.22, 0.84]], rng.uniform([3.0, -0.95], [3.95, 1.95], (800, 2))])
    v = rng.normal(size=(len(x), 3))
    v[:, 0] = abs(v[:, 0]) + 0.1
    n = x / np.linalg.norm(x, axis=1, keepdims=True)
    norm = jnp.asarray(np.column_stack([n, np.zeros(len(x))]))
    # A smooth value outside the fit's span exposes changes in node selection.
    val = jnp.asarray(np.cos(5 * x[:, 0]) * np.sin(2 * x[:, 1]) * v[:, 0])

    def slopes(ids):
        gx, gv, lost = shape.frame_gradients(
            jnp.asarray(x),
            jnp.asarray(v),
            jnp.ones(len(x), bool),
            val,
            grid,
            mesh,
            npc_max=384,
            scale=jnp.ones(5),
            k=32,
            basis=BASIS,
            chunk=2,
            direction=norm,
            pool=1,
            klass=None,
            queries=jnp.asarray(ids),
            halfspace=0.25,
        )
        assert float(lost) == 0
        return np.column_stack([gx[:2], gv[:2]])

    np.testing.assert_allclose(slopes([0, 1]), slopes([1, 0]), atol=1e-10)


@pytest.mark.parametrize("active", [False, True])
def test_halfspace_uses_position_coordinates(active):
    # Only node 0 satisfies both the lab x cutoff and the framed y velocity sign.
    x = jnp.array([[[1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]]])
    v = jnp.array([[[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]])
    table = x, v, jnp.ones((1, 3), bool), jnp.array([[4.0, 20.0, 100.0]])
    value = ensemble_device.cell_query(
        table,
        jnp.array([0]),
        jnp.zeros((1, 2)),
        jnp.zeros((1, 3)),
        jnp.ones(5),
        0,
        "cell:mean",
        1,
        direction=jnp.array([[0.0, 1.0, 0.0]]),
        plane_direction=jnp.array([[1.0, 0.0, 0.0]]),
        halfspace=0.0,
        active=jnp.array([True]) if active else None,
    )
    np.testing.assert_allclose(value, [4.0])


def test_weighted_along_sparse_3d():
    """Non-axisymmetric field, mixed position/velocity term and empty hit lanes."""
    grid, mesh, x, v, live, _, q, common = _fit_case(n=6000, n_query=12)
    n = x / jnp.linalg.norm(x, axis=1, keepdims=True)
    un = (n * v).sum(1) / V_SCALE
    lam = x[:, 1] * un + 0.1 * x[:, 2] ** 2
    common.update(
        basis=shape.WEIGHTED_ALONG[-1],
        chunk=8,
        queries=jnp.full(32, -1, jnp.int32).at[::3].set(q[:11]),
    )
    a = shape.frame_gradients(x, v, live, lam, grid, mesh, **common)
    b = shape.frame_gradients(x, v, live, lam, grid, mesh, compact=True, **common)
    assert float(a[2]) == float(b[2]) == 0
    for u, w in zip(a[:2], b[:2], strict=True):
        np.testing.assert_allclose(u, w, atol=1e-10, rtol=1e-8)
    expected = jax.vmap(
        jax.grad(
            lambda p, u: p[1] * jnp.dot(p, u) / (V_SCALE * jnp.linalg.norm(p)) + 0.1 * p[2] ** 2,
            argnums=(0, 1),
        )
    )(x[q[:11]], v[q[:11]])
    for grad, truth in zip(b[:2], expected, strict=True):
        err = np.linalg.norm(grad[q[:11]] - truth) / np.linalg.norm(truth)
        print("weighted relative error", err)
        assert err < 0.01


def test_packed_pooled_tables_change_nothing():
    """The frame fit and the silhouette's value on tables cut to the densest block's nodes."""
    grid, mesh, x, v, live, lam, q, common = _fit_case(n=6000, n_query=12)
    records = collections.namedtuple("Records", "x alive")(x[None], live[None])
    cell, block = (int(a) for a in shape.occupancy(records, grid, 1))
    assert cell <= common["npc_max"] and block < 27 * common["npc_max"]
    queries = jnp.full(32, -1, jnp.int32).at[::3].set(q[:11])
    common.update(chunk=8, queries=queries, compact=True)
    full = shape.frame_gradients(x, v, live, lam, grid, mesh, **common)
    cut = shape.frame_gradients(x, v, live, lam, grid, mesh, width=block, **common)
    for a, b in zip(full, cut, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-9)
    assert float(shape.frame_gradients(x, v, live, lam, grid, mesh, width=8, **common)[2]) == 1

    fit = {name: common[name] for name in ("npc_max", "scale", "k", "basis", "chunk", "pool")}
    active = jnp.zeros(x.shape[0], bool).at[q[:11]].set(True)
    direction = x / jnp.linalg.norm(x, axis=1, keepdims=True)
    want = ensemble_device.value_query(
        x, v, live, lam, grid, x, v, direction=direction, active=active, halfspace=0.25, **fit
    )
    fit["halfspace"] = 0.25
    got, lost = shape._band_value(x, v, live, lam, grid, x, v, direction, active, fit, block)
    assert not bool(lost)
    np.testing.assert_allclose(got, want, atol=1e-10, rtol=1e-9)
