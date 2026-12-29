"""Separate restored derivatives from removed fit slopes on the same hits."""

import json
from pathlib import Path
import sys
import numpy as np
from return_transport import Transport
from return_gate import stats


def split(path, seed, gate, stride):
    m = json.loads(path.with_suffix(".json").read_text())
    thermal = np.sqrt(1.380649e-23 * m["config"]["t_wall"] / 6.63e-26)
    model = Transport(np.load(f"/tmp/return_beta_{gate}_{seed % 2}.npy"), m["dt"], thermal)
    with np.load(path) as z:
        s, x, v = (z["hit_" + k] for k in ("step", "x", "v"))
        dx = z["hit_dx"][[0, 1, 3, 4]]
    with np.load(f"/tmp/retfullv20.4_0.58_{gate}_{stride}_{seed}.npz") as z:
        steps = z["steps"]
        g = z["slope"].sum(0)
    direct = np.zeros((4, 3))
    for t in steps:
        h = np.flatnonzero(s == t)
        u = v[h, :2]
        d = dx[:, h]
        # Project the displacement onto the plane perpendicular to flight.
        d = d - u * ((d * u).sum(-1) / (u * u).sum(-1))[:, :, None]
        delta = 1e-5
        grad = np.stack(
            [
                (model(x[h] + a, v[h], 299 - t) - model(x[h] - a, v[h], 299 - t)) / (2 * delta)
                for a in np.eye(2) * delta
            ],
            1,
        )
        direct += np.einsum("knd,ndr->kr", d, grad) * 3 * stride / m["objective"]
    return np.stack([direct, direct - (g[:, 1:] - g[:, :1])])


if __name__ == "__main__":
    for gate in sys.argv[1:]:
        stride = 25 if gate == "c10_hot_m2" else 75
        paths = sorted(Path("/mnt/c/fitlab_incoming").glob(gate + "_s*.npz"))
        data = [split(p, i, gate, stride) for i, p in enumerate(paths)]
        print(gate, "direct then fitted, rows by control, columns by reference")
        for q in stats(data):
            print(q.round(5), flush=True)
