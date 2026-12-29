"""Score every saved physical hit and check measured transport until interruption."""

import json
from pathlib import Path
import numpy as np
from return_transport import Transport


def validate(gate, seed, path):
    m = json.loads(path.with_suffix(".json").read_text())
    dt = m["dt"]
    beta = np.load(f"/tmp/return_beta_{gate}_{seed % 2}.npy")
    predict = Transport(beta, dt, np.sqrt(1.380649e-23 * m["config"]["t_wall"] / 6.63e-26))
    with np.load(path) as z:
        t, x, v, y, hk = (z["hit_" + k] for k in ["step", "x", "v", "lam", "slot"])
        st, sk, nx, nv, lam, c = (z["node_" + k] for k in ["step", "slot", "x", "v", "lam", "coll"])
    indices = np.full(sk.max() + 1, -1)
    pred = np.zeros((len(t), 3))
    partial = np.zeros(len(t))
    live = np.empty(0, int)
    depth = np.zeros(len(t), int)
    error = 0.0
    for s in range(300):
        h = np.flatnonzero(t == s)
        pred[h] = predict(x[h], v[h], 299 - s)
        i, j = np.searchsorted(st, [s, s + 1])
        indices.fill(-1)
        indices[sk[i:j]] = np.arange(i, j)
        live = np.r_[live, h]
        idx = indices[hk[live]]
        same = (
            (idx >= 0)
            & (abs(nv[idx] - v[live]).max(1) < 1e-9)
            & (abs(nx[idx] - x[live] - depth[live, None] * dt * v[live, :2]).max(1) < 1e-8)
        )
        live, idx = live[same], idx[same]
        error += np.sum((partial[live] + lam[idx] - y[live]) ** 2)
        partial[live] += c[idx]
        depth[live] += 1
    end = np.linalg.norm(x - 5 + (298 - t)[:, None] * dt * v[:, :2], axis=1)
    return np.r_[
        len(t),
        depth.max(),
        np.mean(depth > 12),
        np.sqrt(error / depth.sum() / np.mean(y * y)),
        np.mean((end > 3.4) & (t < 299)),
        np.sqrt(np.mean((pred - y[:, None]) ** 2, 0) / np.mean(y * y)),
        pred.mean(0) / y.mean(),
    ]


if __name__ == "__main__":
    import sys

    for gate in sys.argv[1:]:
        data = []
        for seed, path in enumerate(sorted(Path("/mnt/c/fitlab_incoming").glob(gate + "_s*.npz"))):
            data.append(validate(gate, seed, path))
            print(gate, seed, data[-1], flush=True)
        print("mean", gate, np.mean(data, axis=0), flush=True)
