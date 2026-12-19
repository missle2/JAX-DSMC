"""Replay only the fully archived nose cell pair and accumulate shared-node influences."""

import json
import numpy as np
from diffuse_order_replay import ROOT, fit, limit, intercept, dot, kinetic_weights


def guard(d, live):
    a = fit(d, live)
    r = dot(d, d)
    w = live / (1 + r / np.maximum(1e-24, (r * live).max(1, keepdims=True)))
    i, j = np.triu_indices(3)
    # Retain velocity curvature while dropping the sub-cell x extrapolation
    X = np.concatenate(
        (np.ones_like(w[..., None]), d[:, :, 2:], d[:, :, 2 + i] * d[:, :, 2 + j], d[:, :, 1:2]), 2
    )
    v = intercept(X[:, :, :10], w)
    vt = intercept(X, w)
    avg = a[:, 2]
    return np.stack(
        [
            a[:, 0],
            a[:, -1],
            avg,
            limit(a[:, 0], avg, 1),
            limit(v, avg, 1),
            limit(vt, avg, 1),
            limit(vt, avg, 2),
            *kinetic_weights(d, live, a),
        ],
        1,
    )


def nose(seed):
    p = ROOT / f"c25_diff_m2_s{seed}"
    meta = json.loads(p.with_suffix(".json").read_text())
    scale = np.array(meta["scale"])
    with np.load(p.with_suffix(".npz")) as z:

        def cut(x):
            return (x[:, 0] >= 2) & (x[:, 0] < 2.5) & (abs(x[:, 1] - 5) < 0.5)

        x = z["node_x"]
        mask = cut(x)
        x = x[mask]
        s, v, y = [z["node_" + k][mask] for k in ("step", "v", "coll")]
        n = z["hit_normal"]
        hx = 5 + 3 * n[:, :2]
        hm = cut(hx)
        n, hx = n[hm], hx[hm]
        hs, vi, vo = [z["hit_" + k][hm] for k in ("step", "v_pre", "v")]
    u = np.maximum(-dot(vi, n), 0.01 * np.linalg.norm(vi[:, :2], axis=1))
    key = s * 2 + (x[:, 1] >= 5)
    ix = np.argsort(key)
    key = key[ix]
    hkey = hs * 2 + (hx[:, 1] >= 5)
    result = []
    for side, vq in enumerate((vi, vo)):
        errors = []
        A = np.zeros((len(x), 9))
        sq = np.zeros(9)
        for k in np.unique(hkey):
            q = np.flatnonzero(hkey == k)
            lo, hi = np.searchsorted(key, [k, k + 1])
            ids = ix[lo:hi]
            if len(ids) == 0:
                continue
            ok = (n[q] @ v[ids].T) * (2 * side - 1) > 0
            d = np.concatenate([x[ids] - hx[q, None], v[ids] - vq[q, None]], 2) / scale
            width = min(32, len(ids))
            near = np.argpartition(np.where(ok, dot(d, d), np.inf), width - 1, axis=1)[:, :width]
            offsets = np.take_along_axis(d, near[:, :, None], 1)
            live = np.take_along_axis(ok, near, 1)
            a = guard(offsets, live)
            # Test exact affine and isotropic velocity quadratic traces at the query.
            # Columns are position error norm, velocity error norm and speed squared residual.
            if side == 0:
                delta = a @ offsets
                errors.append(
                    np.stack(
                        [
                            np.linalg.norm(delta[:, :, :2], axis=2),
                            np.linalg.norm(delta[:, :, 2:], axis=2),
                            abs(
                                (a @ dot(offsets[:, :, 2:], offsets[:, :, 2:])[:, :, None])[:, :, 0]
                            ),
                        ],
                        2,
                    )[live.any(1)]
                )

            a = a.transpose(0, 2, 1) / (u[q, None, None] * meta["dt"])
            np.add.at(A, ids[near], a)
            sq += (a * a).sum((0, 1))
        if errors:
            print(
                seed,
                "manufactured p50, p90 for raw, via linear, direct, kinetic1 and kinetic2",
                np.quantile(np.concatenate(errors)[:, [0, 1, 3, 7, 8]], [0.5, 0.9], axis=0),
                flush=True,
            )
        result.append([y @ A, np.sqrt((A * A).sum(0) / sq), np.max(abs(y[:, None] * A), axis=0)])
    print(seed, np.round(result[0][0], 4), flush=True)
    return np.array(result)


if __name__ == "__main__":
    data = np.array([nose(i) for i in range(8)])
    np.save("/tmp/nose_kinetic.npy", data)
    print("mean / SD incoming and outgoing, actual over independent gain, peak node contribution")
    print(data.mean(0), data[:, :, 0].std(0, ddof=1))
    print("jump SD", (data[:, 1, 0] - data[:, 0, 0]).std(0, ddof=1))
