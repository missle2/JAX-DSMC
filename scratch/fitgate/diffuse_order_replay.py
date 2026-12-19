"""Offline replay of the sided order fit on the compact M25 diffuse captures."""

import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path("scratch/fitlab/cache_slim")
CAPS = (8.0, 4.0, 2.0, 1.0)


def dot(x, y):
    return (x * y).sum(-1)


def intercept(design, w):
    # Dual of ensemble_device.field_query. The intercept is unpenalized.
    p = design.shape[-1]
    mat = design.swapaxes(1, 2) @ (w[:, :, None] * design)
    ridge = 1e-8 * np.trace(mat, axis1=1, axis2=2) / p
    j = np.arange(1, p)
    mat[:, j, j] += ridge[:, None]
    mat[w.sum(1) == 0] = np.eye(p)
    rhs = np.zeros_like(mat[:, :, :1])
    rhs[:, 0] = 1
    return (design @ np.linalg.solve(mat, rhs))[:, :, 0] * w


def limit(a, b, cap):
    # Largest convex fraction of a on the segment from safe b with norm <= cap.
    d = a - b
    h = dot(b, d)
    dd = dot(d, d)
    t = (np.sqrt(np.maximum(0, h * h + dd * (cap**2 - dot(b, b)))) - h) / np.maximum(dd, 1e-30)
    return np.where((dot(a, a) > cap**2)[:, None], b + np.clip(t, 0, 1)[:, None] * d, a)


def kinetic_weights(d, live, a):
    avg = a[:, 2]
    r = dot(d, d)
    w = live / (1 + r / np.maximum(1e-24, (r * live).max(1, keepdims=True)))
    # Add the isotropic kinetic term before considering the full quadratic.
    # Scale the extra column to avoid increasing the trace ridge on all slopes.
    speed2 = dot(d[:, :, 2:], d[:, :, 2:])
    speed2 /= np.maximum(1.0, (speed2 * live).max(1, keepdims=True))
    energy = intercept(np.concatenate([np.ones_like(w[..., None]), d, speed2[..., None]], 2), w)

    def kinetic(c):
        safe = limit(a[:, 1], avg, c)
        return limit(a[:, 0], limit(energy, safe, c), c)

    return kinetic(1), kinetic(2)


def fit(d, valid):
    r = dot(d, d)
    w = valid / (1 + r / np.maximum(1e-24, (r * valid).max(1, keepdims=True)))
    a, b = np.triu_indices(3)
    X = np.concatenate(
        (np.ones_like(w[..., None]), d, d[:, :, 2 + a] * d[:, :, 2 + b], d[:, :, :2] ** 2), 2
    )
    quad = intercept(X, w)
    linear = intercept(X[:, :, :6], w)
    avg = w / np.maximum(w.sum(1, keepdims=True), 1e-30)
    return np.stack([quad, linear, avg] + [limit(quad, limit(linear, avg, c), c) for c in CAPS], 1)


def replay(seed, out, holdout=False):
    path = ROOT / f"c25_diff_m2_s{seed}"
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz")) as z:
        step, x, v, y, slot = [z["node_" + k] for k in ("step", "x", "v", "coll", "slot")]
        hs, n, vi, vo, hslot, hy = [
            z["hit_" + k] for k in ("step", "normal", "v_pre", "v", "slot", "coll")
        ]
    scale = np.array(meta["scale"])
    assert np.all(scale[:2] == 0.5)
    qx = 5 + 3 * n[:, :2]
    u = np.maximum(-dot(vi, n), meta["config"]["grazing"] * np.linalg.norm(vi[:, :2], axis=1))

    def key(x, s):
        i, j = np.floor(x * 2).astype(np.int32).T
        return s.astype(np.int32) * 400 + i * 20 + j

    k = key(x, step)
    order = k.argsort(kind="stable")
    ks = k[order]
    kh = key(qx, hs)
    picked = np.argsort(kh)
    lo, hi = [np.searchsorted(ks, kh, t) for t in ["left", "right"]]
    # Cover a full cell iff even the farthest corner lies within the dump band.
    low = np.floor(qx * 2) / 2 - 5
    complete = np.linalg.norm(np.maximum(abs(low), abs(low + 0.5)), axis=1) <= 3.2
    if holdout:
        # Select wall-adjacent incoming targets in fully retained hit cells.
        pool = np.flatnonzero(complete)
        picked = np.sort(
            np.random.default_rng(seed + 710).choice(pool, min(8192, len(pool)), replace=False)
        )
        picked = picked[np.argsort(kh[picked])]
        folds = []
    result = np.zeros((len(n), 2, 7))
    gain = np.zeros((len(n), 2))
    support = np.zeros_like(gain)
    loo = np.full((len(n), 7), np.nan)
    dmin = np.zeros_like(gain)
    for start in range(0, len(picked), 256):
        ix = picked[start : start + 256]
        off = np.arange(max(32, max(hi[ix] - lo[ix])))
        at = lo[ix, None] + off
        ok = at < hi[ix, None]
        idx = order[np.where(ok, at, 0)]
        sign = np.einsum("ijk,ik->ij", v[idx], n[ix])
        for side, vel in enumerate((vi,) if holdout else (vi, vo)):
            valid = ok & ((sign > 0) if side else (sign < 0))
            support[ix, side] = valid.sum(1)
            r2 = np.zeros_like(sign)
            for nodes, q in ((x, qx), (v, vel)):
                for j in range(q.shape[1]):
                    r2 += (
                        (nodes[:, j][idx] - q[ix, j, None]) / scale[j if q.shape[1] == 2 else j + 2]
                    ) ** 2
            r2[~valid] = np.inf
            near = np.argpartition(r2, 31, axis=1)[:, :32]
            ids = np.take_along_axis(idx, near, axis=1)
            live = np.take_along_axis(valid, near, axis=1)
            d = np.concatenate((x[ids] - qx[ix, None], v[ids] - vel[ix, None]), axis=2) / scale
            dmin[ix, side] = np.sqrt(r2.min(1))
            if holdout:
                if side == 0:
                    # The incoming node nearest to the wall query becomes the target.
                    # Remove it from the local stencil. No target values enter selection.
                    nearest = np.argmin(np.where(live, dot(d, d), np.inf), axis=1)
                    target = ids[np.arange(len(ix)), nearest]
                    cv_live = live & (ids != target[:, None])
                    delta = d - d[np.arange(len(ix)), nearest, None, :]
                    cv = fit(delta, cv_live)
                    direct = limit(cv[:, 0], cv[:, 2], 1.0)
                    cv = np.concatenate(
                        [cv, np.stack([direct, *kinetic_weights(delta, cv_live, cv)], 1)], 1
                    )
                    err = np.einsum("ijk,ik->ij", cv, y[ids]) - y[target, None]
                    folds.append(
                        np.column_stack(
                            (cv_live.sum(1), np.linalg.norm(cv[:, 0], axis=1), y[target], err)
                        )
                    )
                continue
            a = fit(d, live)
            result[ix, side] = np.einsum("ijk,ik->ij", a, y[ids])
            gain[ix, side] = np.linalg.norm(a[:, 0], axis=1)
            if side:
                # Held-out prediction at the actual outgoing endpoint using its own cell
                # only for hits whose slot is present among the wall neighbours.
                self_mask = (slot[ids] == hslot[ix, None]) & live
                has = self_mask.any(1) & (live.sum(1) > 1)
                where = ids[np.arange(len(ix)), self_mask.argmax(1)]
                delta = d.copy()
                delta[:, :, :2] += (qx[ix] - x[where])[:, None, :] / scale[:2]
                cv = fit(delta, live & ~self_mask)
                err = np.einsum("ijk,ik->ij", cv, y[ids]) - hy[ix, None]
                loo[ix[has]] = err[has]
    if holdout:
        np.save(out / f"cv{seed}.npy", np.concatenate(folds))
        return
    truth = [
        meta["production"][c]["terms"]["cell_along_pool_plane"]["order"]
        for c in meta["controls"][:3]
    ]
    part = result / (u * meta["dt"])[:, None, None]
    np.savez(
        out / f"s{seed}.npz",
        part=part,
        gain=gain,
        support=support,
        complete=complete,
        n=n,
        truth=truth,
        loo=loo,
        dmin=dmin,
    )
    print(seed, len(n), complete.mean(), truth, (part[:, 1] - part[:, 0]).sum(0), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("/tmp/diffuse_order"))
    p.add_argument("--seeds", type=int, nargs="+", default=range(8))
    p.add_argument("--holdout", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        replay(seed, args.out, args.holdout)
