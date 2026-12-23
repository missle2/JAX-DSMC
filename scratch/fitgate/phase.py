"""Is the time of a hit within its step uniform?  Late-half over early-half share of the hits' weight
1 / |v_n| (the order term's), by region: 1 means the along-flight identities hold.

    python3 scratch/fitgate/phase.py CASE
"""

import glob
import json
import sys

import numpy as np

R, C, GRAZE = 3.0, np.array([5.0, 5.0]), 0.01
out = []
for f in sorted(glob.glob(f"scratch/fitlab/cache_slim/{sys.argv[1]}_s*.npz"))[:8]:
    dt = json.load(open(f[:-4] + ".json"))["dt"]
    z = np.load(f)
    n, vp, v, x = (z[k][:, :2] for k in ("hit_normal", "hit_v_pre", "hit_v", "hit_x"))
    u = 1 - ((x - C - R * n) * v).sum(1) / (v * v).sum(1) / dt  # time of the hit in the step
    vn = np.maximum(-(n * vp).sum(1), GRAZE * np.hypot(*vp.T))
    th = np.abs(np.arctan2(n[:, 1], -n[:, 0]))  # from the nose
    ok = (u > 0) & (u < 1)
    row = []
    for lo, hi in ((0, 0.785), (0.785, 1.571), (1.571, 3.15)):
        for w in (np.ones_like(vn), np.minimum(1 / vn, 20 / np.median(vn))):
            m = ok & (th >= lo) & (th < hi)
            row.append(w[m & (u > 0.5)].sum() / w[m & (u <= 0.5)].sum())
    out.append(row)
q = np.array(out)
m, e = q.mean(0), q.std(0, ddof=1) / len(q) ** 0.5
print(f"{sys.argv[1]:16s}" + " | ".join(
    f"{r}: count {m[2 * i]:.3f}+-{e[2 * i]:.3f} weighted {m[2 * i + 1]:.3f}+-{e[2 * i + 1]:.3f}"
    for i, r in enumerate(("nose", "flank", "rear"))))  # fmt: skip
