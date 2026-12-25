"""Hits' phase in the step, near the flank and elsewhere, from the dumps: density at the end of the step
(what the order term needs) over the mean, and the collision probability per step of near-wall slots.
    python3 scratch/flank/bed_phase.py CASE"""
import json, sys
import numpy as np
c = sys.argv[1]; R = 3.0; out = []
for s in range(3):
    f = f"/mnt/c/fitlab_incoming/{c}_s{s}"; m = json.load(open(f + ".json")); dt = m["dt"]
    with np.load(f + ".npz") as z:
        n, vi, vo, x, co = (z[k] for k in ("hit_normal", "hit_v_pre", "hit_v", "hit_x", "hit_coll"))
    n, vp, w = n[:, :2], vi[:, :2], vo[:, :2]
    left = np.clip(((x[:, :2] - 5 - R * n) * w).sum(1) / (w * w).sum(1) / dt, 0, 1); t = 1 - left
    th = np.degrees(np.arctan2(np.abs(n[:, 1]), n[:, 0])); vn = np.maximum(-(n * vp).sum(1), .01 * np.hypot(*vp.T))
    row = []
    for a, b in ((60, 80), (80, 100), (100, 120), (120, 150), (150, 180)):
        q = (th >= a) & (th < b); sl = q & (vn * dt < .01)
        row.append([q.sum(), t[q].mean(), (6 * t[q] - 2).mean(), sl.mean() / q.mean(), (6 * t[sl] - 2).mean() if sl.any() else np.nan,
                    np.average(6 * t[q] - 2, weights=1 / vn[q])])
    out.append(row)
o = np.array(out)
print(c, "columns: hits, mean phase, edge density/mean, slow share, edge ratio of slow hits, edge ratio weighted 1/v_n")
for i, l in enumerate(("60-80", "80-100", "100-120", "120-150", "150-180")):
    print("  ", l, np.round(np.nanmean(o[:, i], 0), 3), "+-", np.round(np.nanstd(o[:, i], 0, ddof=1) / 3**.5, 3)[[1, 2, 5]])
