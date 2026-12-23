"""The outgoing collision increment C_out enters the adjoint twice: + through the along-flight slope
(the slot's own increment at the end of the move) and - through the order term (an estimate at the
wall).  A delayed hit only exposes the particle longer as the INCOMING one, so the two must cancel
on average.  Leftover if the order term uses the wall value: sum dt_hit / dt (C_slot - C_slot(t_left -> 0)),
the wall value by regression of the hits' own increments on the time left after the hit.

    python3 scratch/fitgate/out_mismatch.py CASE
"""

import glob
import json
import sys

import numpy as np

R, C, GRAZE = 3.0, np.array([5.0, 5.0]), 0.01
CTRL = {"radius": lambda t: np.ones_like(t), "mode2": lambda t: np.cos(2 * t),
        "nose": lambda t: np.maximum(-np.cos(t), 0) ** 4, "side": lambda t: np.sin(t) ** 4}  # fmt: skip
case = sys.argv[1]
out = []
for f in sorted(glob.glob(f"scratch/fitlab/cache_slim/{case}_s*.npz")):
    meta = json.load(open(f[:-4] + ".json"))
    dt, J = meta["dt"], meta["objective"]
    z = np.load(f)
    n, vp, v, x, c = (z[k] for k in ("hit_normal", "hit_v_pre", "hit_v", "hit_x", "hit_coll"))
    n = n[:, :2]
    s = np.hypot(vp[:, 0], vp[:, 1])
    vn = np.minimum((n * vp[:, :2]).sum(1), -GRAZE * s)
    left = ((x - C - R * n) * v[:, :2]).sum(1) / (v[:, :2] ** 2).sum(1) / dt
    ok = (left > 0) & (left < 1)
    th = np.arctan2(n[:, 1], n[:, 0])
    row = []
    for d in CTRL.values():
        w = np.where(ok, d(th) / vn / dt, 0) * R / J  # dt_hit / dt per unit displacement
        slot = (w * c).sum()
        # weighted regression of w c on `left` (uniform in 0..1): intercept x count
        y, u = (w * c)[ok], left[ok] - 0.5
        slope = (u * (y - y.mean())).sum() / (u**2).sum()
        wall = (y.mean() - 0.5 * slope) * ok.sum()
        row.append((slot, wall, slot - wall))
    out.append(row)
out = np.array(out)
m, se = out.mean(0), out.std(0, ddof=1) / len(out) ** 0.5
print(f"{case:18s} n {len(out)} " + " | ".join(
    f"{k} slot {m[i, 0]:+.3f} leftover {m[i, 2]:+.3f}+-{se[i, 2]:.3f}" for i, k in enumerate(CTRL)))  # fmt: skip
