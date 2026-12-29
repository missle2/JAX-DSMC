"""Out-of-fold scale from archived hit targets, with no use of FD data."""

from pathlib import Path
import json
import numpy as np
from return_transport import mirror_average, Transport


def score(gate, seed, p):
    m = json.loads(p.with_suffix(".json").read_text())
    model = Transport(
        mirror_average(np.load(f"/tmp/nose_beta_{gate}_{seed % 2}.npy")),
        m["dt"],
        np.sqrt(1.380649e-23 * m["config"]["t_wall"] / 6.63e-26),
    )
    with np.load(p) as z:
        s, x, v, y = (z["hit_" + key][::10] for key in ("step", "x", "v", "lam"))
    pred = np.empty_like(y)
    for t in range(300):
        i = np.flatnonzero(s == t)
        pred[i] = model(x[i], v[i], 299 - t)[:, 2]
    return np.r_[pred @ y, pred @ pred, y @ y, pred.sum(), y.sum()]


if __name__ == "__main__":
    for gate in ("c10_hot_m2", "c10_diff_kn10_m2", "c25_diff_m2"):
        data = np.array(
            [
                score(gate, i, p)
                for i, p in enumerate(sorted(Path("/mnt/c/fitlab_incoming").glob(gate + "_s*.npz")))
            ]
        )
        a, b, c, d, e = data.sum(0)
        print(
            gate,
            "scale",
            a / b,
            "pred/obs",
            d / e,
            "relative rms",
            np.sqrt((b + c - 2 * a) / c),
            "per seed",
            data[:, 0] / data[:, 1],
            flush=True,
        )
        np.save("/tmp/calib_" + gate + ".npy", data)
