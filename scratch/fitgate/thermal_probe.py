"""Frozen conditional diffuse experiments. Run from the root with PYTHONPATH=."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from examples import ensemble_mesh as em
from jax_dsmc import cell_fit, ensemble_backward, shape
from jax_dsmc.constants import K_BOLTZ
from reference_dumps import SP, gas, vss

ROOT = Path("scratch/fitlab/cache_slim")
CASES = ("c03_diff_m2", "c10_diff_m2", "c10_hot_m2", "c25_diff_m2", "c10_diff_kn10_m2")
N, W, D, P = 128, 512, 256, shape.ORDER_PARTNERS


def cloud(path, rng):
    # Sample hits in the tally window. Use only retained outgoing data in their cell.
    m = json.loads(path.with_suffix(".json").read_text())
    cfg = m["config"]
    assert cfg["acc"] == 1 and cfg["objective"] == "drag"
    a = gas.mass * 0.001 * cfg["fnum_scale"] * em.knudsen_density(cfg) / (m["dt"] * cfg["window"])
    sigma = np.sqrt(K_BOLTZ * cfg["t_wall"] / gas.mass)
    with np.load(path) as z:
        step, x, v, y, slot = (z["node_" + k] for k in ("step", "x", "v", "lam", "slot"))
        h, hx, hi, ho, hs = (z["hit_" + k] for k in ("step", "x", "v_pre", "v", "slot"))
        normal = z["hit_normal"]
    assert np.all(np.diff(step) >= 0)
    scale = np.array(m["scale"])
    cells = np.floor(x / scale[:2]).astype(int)
    rows, picks, sizes = [], [], []
    for i in rng.permutation(np.flatnonzero(h >= cfg["steps"] - cfg["window"])):
        lo, end = np.searchsorted(step, [h[i], h[i] + 1])
        idx = lo + np.flatnonzero((cells[lo:end] == np.floor(hx[i] / scale[:2])).all(1))
        idx = idx[slot[idx] != hs[i]]
        if len(idx) < 32:
            continue
        sizes.append(min(W, len(idx)))
        rows.append(np.pad(rng.choice(idx, sizes[-1], replace=False), (0, W - sizes[-1])))
        picks.append(i)
        if len(rows) == N:
            break
    assert len(rows) == N
    rows = np.array(rows)
    n = normal[picks]
    return (x[rows], v[rows], y[rows], np.array(sizes), hi[picks], ho[picks], n, scale, a, sigma)


@jax.jit
def response(x, v, y, sizes, scale, n, draws, tau):
    basis = ensemble_backward.CELL_BASIS
    field = cell_fit.fit(x, v, jnp.arange(W) < sizes[:, None], y, scale, basis)
    t = jnp.stack([-n[:, 1], n[:, 0], jnp.zeros(N)], -1)
    b = draws[..., :1] * n[:, None] + draws[..., 1:2] * t[:, None]
    b = b.at[..., 2].set(draws[..., 2])
    ids = jnp.repeat(jnp.arange(N), draws.shape[1])
    val = cell_fit.evaluate(
        field,
        ids,
        5 + 3 * n[ids, :2] - tau[ids, None] * b.reshape(-1, 3)[:, :2],
        b.reshape(-1, 3),
        scale,
        basis,
    )
    return val.reshape(b.shape[:2]), b[..., 0]


@jax.jit
def coefficients(vi, vo, n, partner, angles):
    def side(u):
        w = jnp.repeat(u, P, axis=0)
        j = partner.reshape(-1, 3)
        q = vss.collision_rate(w, j, 0, 0, SP).reshape(N, P) / P
        post, _ = vss.scatter(w, j, 0, 0, SP, *angles)
        inward = (post.reshape(N, P, 3) * n[:, None]).sum(-1) < 0
        return q, inward

    qi, mi = side(vi)
    qo, mo = side(vo)
    # One pre draw reused across partners, two post panels. c_in - c_out.
    return jnp.concatenate([-qi.sum(1, keepdims=True), qi * mi, -qo * mo], axis=1)


def mapped_panel(x, v, y, sizes, scale, vi, n, a, dt, partner, angles, draws):
    """Tagged side of an 8-partner bracket, conditional on an incoming crossing."""
    k = 8
    vin = np.repeat(vi, k, axis=0)
    other = partner[:, :k].reshape(-1, 3)
    post, _ = vss.scatter(vin, other, 0, 0, SP, *angles[:, : N * k])
    q = np.asarray(vss.collision_rate(vin, other, 0, 0, SP)).reshape(N, k) / k
    speeds = np.concatenate([vi[:, None], np.asarray(post).reshape(N, k, 3)], axis=1)
    start = 3 * n[:, :2] - dt * 0.5 * vi[:, :2]
    d = speeds[:, :, :2]
    b = (d * start[:, None]).sum(2)
    c = (start**2).sum(1, keepdims=True) - 9
    det = b * b - c * (d * d).sum(2)
    tau = c / np.maximum(-b + np.sqrt(np.maximum(0, det)), 1e-30)
    valid = (det >= 0) & (tau < dt)
    assert valid[:, 0].all()
    tau = np.where(valid, tau, 0.0)
    wall = (start[:, None] + tau[:, :, None] * d) / 3
    normals = np.where(valid[:, :, None], np.pad(wall, ((0, 0), (0, 0), (0, 1))), n[:, None])
    weights = np.column_stack([-q.sum(1), q]) * valid
    results = []
    for i in range(k + 1):
        val, bx = response(x, v, y, sizes, scale, normals[:, i], draws, tau[:, i])
        results.append(np.asarray(val - a * bx))
    weighted = weights[:, :, None] * np.stack(results, axis=1)
    old = weighted.var(2, ddof=1).sum(1)
    shared = weighted.sum(1).var(1, ddof=1)
    # Cyclic offsets give each column a distinct iid draw in every replicate.
    # Replicates then overlap. Use the sum of marginal variances above for old.
    shifted = sum(np.roll(weighted[:, i], i, axis=1) for i in range(k + 1))
    np.testing.assert_allclose(shifted.mean(1), weighted.sum(1).mean(1), rtol=1e-10, atol=1e-32)
    return np.round(
        [valid[:, 1:].mean(), shared.sum() / old.sum(), np.mean(shared > 1.001 * old)], 4
    )


def experiment(case, seed):
    rng = np.random.default_rng(903 + seed)
    path = ROOT / f"{case}_s{seed}.npz"
    x, v, y, sizes, vi, vo, n, scale, a, sigma = cloud(path, rng)
    assert np.all((vi * n).sum(1) < 0) and np.all((vo * n).sum(1) > 0)
    u = rng.random((N, D))
    z = rng.normal(size=(N, D, 2))

    def draws(u, z):
        return sigma * np.dstack((np.sqrt(-2 * np.log(u)), z))

    mean = sigma * np.sqrt(np.pi / 2) * n[:, None]
    values, bx = map(
        np.asarray,
        response(
            x,
            v,
            y,
            sizes,
            scale,
            n,
            np.concatenate(
                [
                    draws(u, z),
                    draws(1 - u, -z),
                    np.tile([[[sigma * np.sqrt(np.pi / 2), 0.0, 0.0]]], (N, 1, 1)),
                ],
                1,
            ),
            np.zeros(N),
        ),
    )
    f = values - a * (bx - mean[..., 0])
    f0, f1 = f[:, :D], f[:, D : 2 * D]
    var = lambda r: r.var(1, ddof=1)
    baseline = var(f0)
    bias = f[:, -1] - f0.mean(1)
    print(
        case,
        seed,
        "mean-b rms / single sd, impulse CV var, antithetic var",
        np.round(
            [
                np.sqrt(np.mean(bias**2) / baseline.mean()),
                var(values[:, :D]).mean() / baseline.mean(),
                var((f0 + f1) / 2).mean() / baseline.mean(),
            ],
            4,
        ),
    )
    for label, partner in (
        ("out", v[np.arange(N)[:, None], rng.integers(sizes[:, None], size=(N, P))]),
        ("beam", np.broadcast_to(vi.mean(0), (N, P, 3))),
    ):
        angles = rng.random((2, N * P))
        w = np.asarray(coefficients(vi, vo, n, partner, angles))
        print(
            label,
            "mapped hit fraction, common var ratio, worse fraction",
            mapped_panel(
                x,
                v,
                y,
                sizes,
                scale,
                vi,
                n,
                a,
                json.loads(path.with_suffix(".json").read_text())["dt"],
                partner,
                angles,
                draws(u, z),
            ),
        )
        count = (w != 0).sum(1)
        old = (w * w).sum(1)
        pooled = w.sum(1) ** 2 / count
        assert np.all(pooled <= old * (1 + 1e-12))
        print(
            label,
            "median draws, pooled jump variance ratio, worst row",
            np.round(
                [np.median(count), pooled @ baseline / (old @ baseline), max(pooled / old)], 4
            ),
            flush=True,
        )


if __name__ == "__main__":
    for case in CASES:
        for seed in (0, 1):
            experiment(case, seed)
