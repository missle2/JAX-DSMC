"""Planar one-scatter test with outgoing support from archived disk nodes and hits.
Resample local positions/velocities together. Keep synthetic beam, payoff and exact gradient.
"""

import json
from pathlib import Path
import sys
import numpy as np
from return_vss import measure


def patch(x, v, angle, thermal):
    p = x - 5
    r = np.linalg.norm(p, axis=1)
    a = np.arctan2(p[:, 1], -p[:, 0])
    pos = np.stack([r - 3, 3 * (abs(a) - angle)], 1) / 0.5
    q = (abs(pos[:, 1]) < 1) & (pos[:, 0] >= 0) & (pos[:, 0] < 1)
    pos = pos[q]
    a = a[q]
    vx, vy, vz = v[q].T
    vy = vy * np.sign(a)
    c, s = np.cos(a), np.sin(abs(a))
    u = np.stack([-vx * c + vy * s, vx * s + vy * c, vz], 1) / thermal
    return np.column_stack([pos, u])[u[:, 0] > 0]


def run(path):
    cfg = json.loads(path.with_suffix(".json").read_text())["config"]
    sig = np.sqrt(1.380649e-23 * 273.15 / 6.63e-26)
    thermal = sig * np.sqrt(cfg["t_wall"] / 273.15)
    speed = cfg["mach"] * np.sqrt(5 / 3) * sig / thermal
    h = cfg["dt"] * thermal / 0.5
    rng = np.random.default_rng(0)
    with np.load(path) as z:
        x, v, hx, hv = (z[k] for k in ["node_x", "node_v", "hit_x", "hit_v"])
    for angle in [0, np.arccos(0.1)]:
        hits = patch(hx, hv, angle, thermal)
        nodes = patch(x, v, angle, thermal)
        # Exclude first-move points from the bulk pool to avoid double counting.
        nodes = nodes[nodes[:, 0] > h * nodes[:, 2]]

        def sample(a, n):
            return a[rng.choice(len(a), size=(24, n), replace=False)]

        data = np.concatenate([sample(hits, 32), sample(nodes, 480)], axis=1).astype(float)
        b = (-speed * np.cos(angle), speed * np.sin(angle), 0.0)
        print(path.stem, angle, len(hits), len(nodes), flush=True)
        measure(data[:, :, :2], data[:, :, 2:], 32, h, [b], sig / thermal)


if __name__ == "__main__":
    for gate in sys.argv[1:]:
        run(Path("/mnt/c/fitlab_incoming") / (gate + "_s0.npz"))
