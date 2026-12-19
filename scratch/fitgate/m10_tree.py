"""Two VSS brackets on complete cells of the M10 long dump, paired with a direct tree."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import jax
import jax.numpy as j
import numpy as np
from jax_dsmc import cell_fit, ensemble_backward
from jax_dsmc.collide import vss
from jax_dsmc.species_data import ARGON
from diffuse_order_replay import ROOT
from m10_bins import key, eligible

BASIS = ensemble_backward.CELL_BASIS
DT = 2.5e-5
U = 3000.0
W = 96
# Normalize q by q(U). The output is a dimensionless collision coefficient.
SP = SimpleNamespace(
    mass=j.array([ARGON.mass]),
    alpha=j.array([[ARGON.alpha]]),
    omega=j.array([[ARGON.omega]]),
    mr=j.array([[ARGON.mass / 2]]),
    tref=j.array([[273.15]]),
    prefactor=j.array([[U ** (2 * ARGON.omega - 2)]]),
)


def dot(a, b):
    return (a * b).sum(-1)


def flight(x, v):
    # x drag impulse / U, next ballistic circle crossing, no time window.
    p = x - 5
    u = v[..., :2]
    b = dot(p, u)
    c = dot(p, p) - 9
    disc = b * b - dot(u, u) * c
    root = j.sqrt(j.maximum(disc, 0.0))
    ok = (b < 0) & (disc > 0)
    t = c / j.where(ok, root - b, 1.0)
    return j.where(ok, -2 * root * (p[..., 0] + t * u[..., 0]) / (9 * U), 0.0)


def frame(x):
    r = j.linalg.norm(x - 5, axis=-1)
    return j.concatenate([(x - 5) / r[..., None], j.zeros_like(x[..., :1])], -1), r - 3


def mapped(x, v):
    n, d = frame(x)
    vn = dot(v, n)
    hit = d < -DT * vn
    return (
        x - 2 * j.where(hit, d, 0.0)[..., None] * n[..., :2],
        v - 2 * j.where(hit, vn, 0.0)[..., None] * n,
        hit,
    )


def bracket(x, v, px, pv, angles):
    # Shape [cells, queries, partners, 4, dimension]. Partners keep their own x.
    a, b = j.broadcast_arrays(v[:, :, None], pv[:, None])
    xa, xb = j.broadcast_arrays(x[:, :, None], px[:, None])
    left, right = vss.scatter(a, b, 0, 0, SP, angles[:, None, :, 0], angles[:, None, :, 1])
    return (
        j.stack([xa, xb, xa, xb], 3),
        j.stack([left, right, a, b], 3),
        vss.collision_rate(a, b, 0, 0, SP),
    )


def reduce(values, q):
    return (
        q[..., None]
        * (values[..., 0, :] + values[..., 1, :] - values[..., 2, :] - values[..., 3, :])
    ).mean(2)


def advance(x, v, delay):
    # The first step has already been reflected by the map if required.
    x = x + DT * v[..., :2]
    p = x - 5
    u = v[..., :2]
    b = dot(p, u)
    c = dot(p, p) - 9
    disc = b * b - dot(u, u) * c
    root = j.sqrt(j.maximum(disc, 0.0))
    ok = (b < 0) & (disc > 0) & (c >= 0)
    t = c / j.where(ok, root - b, 1.0)
    duration = (delay - 1) * DT
    n = (p + t[..., None] * u) / 3
    change = j.where((ok & (t < duration))[..., None], 2 * root[..., None] * n / 3, 0.0)
    end = x + duration * u + (duration - t)[..., None] * change
    return end, v.at[..., :2].add(change)


def outer_queries(x, hv, dv, outer):
    # Rotate at fixed speed. The derivative is the recorded specular tangent.
    w = (hv[:, 0] * dv[:, 1] - hv[:, 1] * dv[:, 0]) / dot(hv[:, :2], hv[:, :2])
    theta = w[:, None] * j.array([0.0, 0.0125, -0.0125, 0.00625, -0.00625])
    a = hv[:, None, :2]
    b = j.stack([-a[..., 1], a[..., 0]], -1)
    rotated = a * j.cos(theta[..., None]) + b * j.sin(theta[..., None])
    vel = j.concatenate([rotated, j.broadcast_to(hv[:, None, 2:], theta.shape + (1,))], -1)
    # Hit node is first in each cloud.
    return bracket(j.broadcast_to(x[:, :1], rotated.shape), vel, *outer)


def tree(x, v, valid, scale, hv, dv, outer, inner, delay, basis=BASIS, wall=False):
    # Each node gets one collision-induced correction after one free move.
    # Ballistic drag itself is treated analytically as in mapped_flight.
    def residual(x0, v0):
        # delay=0 is the original one-step, separate-position cell bracket.
        # At positive delays a homogeneous partner bath travels with the query.
        x1, v1 = advance(x0, v0, j.maximum(delay, 1))
        xx, vv, q = bracket(x1, v1, *inner)
        xx = j.where(delay > 0, x1[:, :, None, None, :], xx)
        impulse = flight(xx, vv)
        return j.stack([reduce(impulse[..., None], q)[..., 0], -(q * impulse[..., 2]).mean(2)], -1)

    n, _ = frame(x)
    normal, complex_ = cell_fit.cell_normals(n, valid, 0.9)
    keep = valid & ~mapped(x, v)[2]
    y = residual(x, v)
    field = cell_fit.fit_split(x, v, keep, y, n, normal, complex_, scale, basis)
    if wall:
        xx, vv, q = bracket(x, v, *outer)
    else:
        xx, vv, q = outer_queries(x, hv, dv, outer)
    mx, mv, hit = mapped(xx, vv)
    nx = frame(xx)[0]
    C = len(x)
    qx = mx.reshape(C, -1, 2)
    qv = mv.reshape(C, -1, 3)
    idx = j.repeat(j.arange(C), qx.shape[1])
    fit = cell_fit.evaluate(
        field, idx, qx.reshape(-1, 2), qv.reshape(-1, 3), scale, basis, q_normal=nx.reshape(-1, 3)
    ).reshape((*hit.shape, 2))
    exact = residual(qx, qv).reshape((*hit.shape, 2))
    loss_error = fit[..., 1] - exact[..., 1]
    fit, exact = fit[..., 0], exact[..., 0]
    # Track gain/loss separately. The incident flight term is never fitted.
    err = fit - exact
    values = reduce(
        j.stack(
            [
                flight(xx, vv),
                exact,
                fit,
                j.where(hit, err, 0.0),
                j.where(j.arange(4) < 2, err, 0.0),
                fit - loss_error,
            ],
            -1,
        ),
        q,
    )
    if wall:
        # Common last wall fit on the cell's own outgoing nodes. Compare only
        # the effect of changing the preceding collision interpolation.
        def rotate(u):
            return j.stack(
                [dot(n, u), n[..., 0] * u[..., 1] - n[..., 1] * u[..., 0], u[..., 2]], -1
            )

        framed = rotate(v)
        basis_wall = "cell:cubic:adapt1.5:guard32:pool1:slope32:weight_ridge"
        out = valid & (framed[..., 0] > 0)
        field = cell_fit.fit(x, framed, out, values, scale, basis_wall, own_x=x, own_valid=valid)
        _, _, gv = cell_fit.evaluate(
            field, j.arange(C), x[:, 0], framed[:, 0], scale, basis_wall, gradients=True
        )
        slope = (gv * rotate(j.broadcast_to(dv[:, None], v.shape))[:, 0, :, None]).sum(1)
        return slope, out.sum(1)
    return values, keep.sum(1)


compiled = jax.jit(tree, static_argnames=("basis",))


def sample(seed, count, rng):
    stem = ROOT / f"c10_spec_h1000_s{seed}"
    meta = json.loads(stem.with_suffix(".json").read_text())
    assert meta["dt"] == DT and meta["controls"][1] == "mode2"

    with np.load(stem.with_suffix(".npz")) as z:
        x, v, t, slot = [z["node_" + k] for k in ("x", "v", "step", "slot")]
        hx, hv, hs, ht = [z["hit_" + k] for k in ("x", "v", "slot", "step")]
        dv = z["hit_dv"][1]
        gy = dot(z["hit_gv"][0], dv)
    assert np.linalg.norm(x - 5, axis=1).max() > 3.2999
    early = ht < 700
    keys = key(x, t)
    ix = np.argsort(keys, kind="stable")
    kk = keys[ix]
    h = key(hx, ht)
    l, r = [np.searchsorted(kk, h, k) for k in ("left", "right")]
    ok = eligible(hx, ht, r - l)
    print(
        seed,
        "complete early hits / all; archived v contributions",
        ok.sum(),
        early.sum(),
        gy[ok].sum(),
        gy[early].sum(),
        flush=True,
    )
    take = rng.choice(np.flatnonzero(ok), count, replace=False)
    size = (r - l)[take]
    assert size.max() <= W
    ids = ix[l[take, None] + np.arange(W) % size[:, None]]
    first = (slot[ids] == hs[take, None]).argmax(1)
    rows = np.arange(count)
    ids[:, 0], ids[rows, first] = ids[rows, first].copy(), ids[:, 0].copy()
    np.testing.assert_allclose(v[ids[:, 0]], hv[take])
    np.testing.assert_allclose(x[ids[:, 0]], hx[take])
    return x[ids], v[ids], size, np.array(meta["scale"]), hv[take], dv[take]


def run(seed, count, batch, ko, ki, basis, delay, operator=compiled, middle=0):
    rng = np.random.default_rng(seed + 311)
    x, v, size, scale, hv, dv = sample(seed, count, rng)

    def draws(k, start):
        ids = rng.integers(start, size[:, None], size=(count, k))
        return (
            x[np.arange(count)[:, None], ids],
            v[np.arange(count)[:, None], ids],
            rng.random((count, k, 2)),
        )

    outer = draws(ko, 1)
    inner = draws(ki, 0)
    extra = draws(middle, 0) if middle else None
    result = []
    for i in range(0, count, batch):
        sl = slice(i, i + batch)
        args = x[sl], v[sl], np.arange(W) < size[sl, None], scale, hv[sl], dv[sl]
        val, _ = operator(
            *args,
            tuple(a[sl] for a in outer),
            tuple(a[sl] for a in inner),
            tuple(a[sl] for a in extra) if middle else delay,
            basis=basis,
        )
        result.append(np.asarray(val))
    data = np.concatenate(result)
    assert np.isfinite(data).all()
    return data


def report(data):
    for name, val in [
        ("level", data[:, :, 0]),
        ("large", (data[:, :, 1] - data[:, :, 2]) / 0.025),
        ("small", (data[:, :, 3] - data[:, :, 4]) / 0.0125),
    ]:
        ref = val[:, :, 1]
        err = val[:, :, 2] - ref
        y = np.column_stack(
            [val.mean(1), err.mean(1), np.sqrt((err**2).mean(1)), np.sqrt((ref**2).mean(1))]
        )
        print(
            name,
            "flight exact fitted mapped-error post-error analytic-loss total-error rms-error rms-truth",
        )
        print("mean", y.mean(0), "se", y.std(0, ddof=1) / len(y) ** 0.5, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--count", type=int, default=2048)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--outer", type=int, default=16)
    p.add_argument("--inner", type=int, default=32)
    p.add_argument("--basis", default=BASIS)
    p.add_argument("--out", type=Path, default=Path("/tmp/m10tree.npy"))
    p.add_argument("--delay", type=int, default=0)
    args = p.parse_args()
    results = []
    for seed in range(args.seeds):
        results.append(
            run(seed, args.count, args.batch, args.outer, args.inner, args.basis, args.delay)
        )
        np.save(args.out, np.array(results))
        if seed:
            report(np.array(results))
