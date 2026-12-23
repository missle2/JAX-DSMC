"""Specular dumps: the collision-order term with no fit of either side against production's fit.

own  = -sum_{slots that would hit in their next move} c w / (|v_n| dt) + sum_hits c_slot w / (|v_n| dt)
(the slot's own increment before and after the wall; the phase of the step is uniform, so hits and
would-be hits sample the same flux).  Dimensionless, x R / J.

    python3 scratch/fitgate/own_slot.py CASE
"""

import glob
import json
import sys

import numpy as np

R, C, GRAZE = 3.0, np.array([5.0, 5.0]), 0.01
CTRL = {"radius": np.ones_like, "mode2": lambda t: np.cos(2 * t),
        "bump_nose": lambda t: np.maximum(-np.cos(t), 0) ** 4, "bump_side": lambda t: np.sin(t) ** 4}  # fmt: skip
case = sys.argv[1]
rows, flux = [], []
for f in sorted(glob.glob(f"scratch/fitlab/cache_slim/{case}_s*.npz")):
    meta = json.load(open(f[:-4] + ".json"))
    dt, s = meta["dt"], R / meta["objective"]
    z = np.load(f)
    x, v = z["node_x"] - C, z["node_v"][:, :2]
    b = (x * v).sum(1)
    near = np.flatnonzero(b < 0)
    x, v, b, c = x[near], v[near], b[near], z["node_coll"][near].astype(float)
    a, g = (v * v).sum(1), (x * x).sum(1) - R * R
    disc = b * b - a * g
    t = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / a, np.inf)
    ok = (t >= 0) & (t < dt)
    n_in = (x + np.where(ok, t, 0)[:, None] * v)[ok] / R
    vn_in = np.maximum(-(v[ok] * n_in).sum(1), GRAZE * np.sqrt(a[ok]))
    n = z["hit_normal"][:, :2]
    vp = z["hit_v_pre"][:, :2]
    vn = np.maximum(-(n * vp).sum(1), GRAZE * np.hypot(*vp.T))
    flux.append(ok.sum() / len(n))
    row = []
    for k, d in CTRL.items():
        ci = s * (d(np.arctan2(n_in[:, 1], n_in[:, 0])) * c[ok] / vn_in).sum() / dt
        co = s * (d(np.arctan2(n[:, 1], n[:, 0])) * z["hit_coll"] / vn).sum() / dt
        terms = meta["production"][k]["terms"]
        row.append((-ci + co, s * next(iter(terms.values()))["order"], ci, co))
    rows.append(row)
q = np.array(rows)
se = q.std(0, ddof=1) / len(q) ** 0.5
d = q[:, :, 0] - q[:, :, 1]
print(f"{case:16s} n {len(q)} would-be hits / hits {np.mean(flux):.3f} | " + " | ".join(
    f"{k} own {q[:, i, 0].mean():+.3f}+-{se[i, 0]:.3f} fit {q[:, i, 1].mean():+.3f}+-{se[i, 1]:.3f} diff {d[:, i].mean():+.3f}+-{d[:, i].std(ddof=1) / len(q) ** 0.5:.3f}"
    for i, k in enumerate(CTRL)))  # fmt: skip
