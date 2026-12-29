"""Check the Bellman identity on uninterrupted flights and score held-out hit predictions."""

import json
from pathlib import Path
import numpy as np
from return_markov import model


def check(seed):
    beta = np.load(f"/tmp/return_beta_c10_hot_m2_{seed % 2}.npy")
    p = Path(f"/mnt/c/fitlab_incoming/c10_hot_m2_s{seed}.npz")
    m = json.loads(p.with_suffix(".json").read_text())
    dt = m["dt"]
    predict = model(beta, dt, np.sqrt(1.380649e-23 * m["config"]["t_wall"] / 6.63e-26))
    with np.load(p) as z:
        t, x, v, lam, hk = (z["hit_" + k] for k in ["step", "x", "v", "lam", "slot"])
        st, sk, nx, nv, y, c = (z["node_" + k] for k in ["step", "slot", "x", "v", "lam", "coll"])
    indices = np.full(sk.max() + 1, -1)
    error = []
    last = np.zeros(len(hk), int)
    accum = np.zeros(len(hk))
    estimated = np.zeros((len(hk), 3))
    for s in range(300):
        h = np.flatnonzero(t == s)
        estimated[h] = predict(x[h], v[h], 299 - s)
        a, b = np.searchsorted(st, [s, s + 1])
        indices.fill(-1)
        indices[sk[a:b]] = np.arange(a, b)
        j = np.flatnonzero((t <= s) & (t + last == s) & (last <= 12))
        i = indices[hk[j]]
        valid = (
            (i >= 0)
            & (abs(nv[i] - v[j]).max(1) < 1e-9)
            & (abs(nx[i] - x[j] - last[j, None] * dt * v[j, :2]).max(1) < 1e-8)
        )
        i, j = i[valid], j[valid]
        error.extend((y[i] + accum[j] - lam[j]).tolist())
        accum[j] += c[i]
        last[j] += 1
    denom = np.sqrt(np.mean(lam**2))
    return np.r_[
        np.mean(last > 12),
        np.sqrt(np.mean(np.square(error))) / denom,
        np.sqrt(np.mean((estimated - lam[:, None]) ** 2, 0)) / denom,
        estimated.mean(0) / lam.mean(),
    ]


if __name__ == "__main__":
    vals = []
    for i in range(8):
        vals.append(check(i))
        print(i, vals[-1], flush=True)
    print("mean", np.mean(vals, 0), flush=True)
