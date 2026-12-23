"""Band-width check of the fit-free silhouette on the saved histories: hybrid form at several
half-widths, minus production (0.03 m), with the per-seed pairing kept.

    python3 scratch/fitgate/sil_bands.py CASE [SEED ...] [--linear]
"""

import glob
import json
import sys

import numpy as np

R, C = 3.0, np.array([5.0, 5.0])
BANDS = (0.015, 0.03, 0.045, 0.06, 0.09)
CTRL = {
    "radius": lambda t: np.ones_like(t),
    "mode2": lambda t: np.cos(2 * t),
    "nose": lambda t: np.maximum(-np.cos(t), 0) ** 4,
    "side": lambda t: np.sin(t) ** 4,
}
PROD = {"nose": "bump_nose", "side": "bump_side"}
LINEAR = "--linear" in sys.argv
sys.argv = [a for a in sys.argv if a != "--linear"]
case = sys.argv[1]
want = [f"scratch/fitlab/cache_slim/{case}_s{s}.npz" for s in sys.argv[2:]]
files = want or sorted(glob.glob(f"scratch/fitlab/cache_slim/{case}_s*.npz"))
rows, parts = [], []
for f in files:
    meta = json.load(open(f[:-4] + ".json"))
    cfg, dt, m = meta["config"], meta["dt"], len(meta["steps"])
    J, w = meta["objective"], cfg["window"]
    z = np.load(f)
    hs, hn, vp, hv, hl = (z[k] for k in ("hit_step", "hit_normal", "hit_v_pre", "hit_v", "hit_lam"))
    hn, inw = hn[:, :2], hs >= m - w
    unit = J / (vp[inw, 0] - hv[inw, 0]).sum()
    vhat = vp[:, :2] / np.hypot(vp[:, 0], vp[:, 1])[:, None]
    cp = -(hn * vhat).sum(1)
    depth = R * (1 - np.sqrt(np.clip(1 - cp**2, 0, 1)))
    nt = hn + cp[:, None] * vhat
    nt /= np.maximum(np.hypot(*nt.T), 1e-12)[:, None]
    x, v, nl, ns = z["node_x"], z["node_v"], z["node_lam"], z["node_step"]
    x = x - C
    s2 = v[:, 0] ** 2 + v[:, 1] ** 2
    along = x[:, 0] * v[:, 0] + x[:, 1] * v[:, 1]
    q = np.nonzero((along > 0) & (along < s2 * dt))[0]
    foot = x[q] - (along[q] / s2[q])[:, None] * v[q, :2]
    dist = np.hypot(*foot.T)
    k = (dist > R) & (dist < R + max(BANDS))
    q, foot, dist = q[k], foot[k], dist[k]
    mw, vx, ml = ns[q] >= m - w, v[q, 0], nl[q]
    th, tm = np.arctan2(nt[:, 1], nt[:, 0]), np.arctan2(foot[:, 1], foot[:, 0])
    cw = np.sqrt(2 * 1.380649e-23 * cfg["t_wall"] / 6.63e-26) * np.sqrt(np.pi) / 2
    hi = unit * inw * (vp[:, 0] - cw * nt[:, 0])
    mi = unit * mw * (vx - cw * foot[:, 0] / dist)
    row, part = [], []
    for name, d in CTRL.items():
        dh, dm = d(th), d(tm)
        prod = meta["production"][PROD.get(name, name)]["terms"]["cell_along_pool_plane"]
        a, p = [], []
        for b in BANDS:
            h, g = depth < b, dist < R + b
            # one-sided values: flat average, or the linear boundary kernel (no O(b) error)
            kh, km = (4 - 6 * depth / b, 4 - 6 * (dist - R) / b) if LINEAR else (1.0, 1.0)
            t = (R / J) * np.array([(dh * hi)[h].sum() / (2 * b), (dm * mi)[g].sum() / (2 * b),
                                    (kh * dh * hl)[h].sum() / b, -(km * dm * ml)[g].sum() / b])  # fmt: skip
            a.append(t.sum() - prod["silhouette"] * R / J)
            p.append(t)
        row.append(a)
        part.append(p)
    rows.append(row)
    parts.append(part)
rows, parts = np.array(rows), np.array(parts)
n = len(rows)
print(f"{case} n {n}: fit-free minus production, by half-width " + " ".join(f"{b:>14g}" for b in BANDS))
for i, name in enumerate(CTRL):
    mean, se = rows[:, i].mean(0), rows[:, i].std(0, ddof=1) / n**0.5
    print(f"  {name:7s} " + " ".join(f"{a:+.3f}+-{e:.3f}" for a, e in zip(mean, se, strict=True)))
    d = rows[:, i, 3] - rows[:, i, 1]
    print(f"          0.06 minus 0.03 paired: {d.mean():+.3f}+-{d.std(ddof=1) / n**0.5:.3f}")
i = 0
print("  radius parts (hit impulse, miss impulse, value after hit, -value of miss):")
for j, b in enumerate(BANDS):
    print(f"    {b:<6}", np.round(parts[:, 0, j].mean(0), 3), "+-", np.round(parts[:, 0, j].std(0, ddof=1) / n**0.5, 3))
