"""Collision-order term from the slots' own increments (no fit) on the dumps with incoming particles.

  in   sum_{slots that would hit in their next move} c w / (|v_n| dt)
  out  sum_hits c_slot w / (|v_n| dt)          order = out - in  (R / J units, positive = extra drag)
``wall``: both sides with linear weights 4 - 6 u, u = time from the wall / dt (value AT the wall).
``fit``: the order term the dump's own run stored (paired).

    python3 scratch/fitgate/own_slot_diffuse.py CASE [DIR]
"""

import glob
import json
import sys

import numpy as np

R, C, GRAZE = 3.0, np.array([5.0, 5.0]), 0.01
CTRL = {"radius": np.ones_like, "mode2": lambda t: np.cos(2 * t),
        "bump_nose": lambda t: np.maximum(-np.cos(t), 0) ** 4, "bump_side": lambda t: np.sin(t) ** 4}  # fmt: skip
case = sys.argv[1]
root = sys.argv[2] if len(sys.argv) > 2 else "/mnt/c/fitlab_incoming"
rows, flux = [], []
for f in sorted(glob.glob(f"{root}/{case}_s*.npz")):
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
    n_in = (x[ok] + t[ok, None] * v[ok]) / R
    vn_in = np.maximum(-(v[ok] * n_in).sum(1), GRAZE * np.sqrt(a[ok]))
    th_in, u_in, c = np.arctan2(n_in[:, 1], n_in[:, 0]), t[ok] / dt, c[ok]
    n, vp, vo = (z[k][:, :2] for k in ("hit_normal", "hit_v_pre", "hit_v"))
    vn = np.maximum(-(n * vp).sum(1), GRAZE * np.hypot(*vp.T))
    u = np.clip(((z["hit_x"] - C - R * n) * vo).sum(1) / (vo * vo).sum(1) / dt, 0, 1)
    th, co = np.arctan2(n[:, 1], n[:, 0]), z["hit_coll"].astype(float)
    flux.append(ok.sum() / len(n))
    row = []
    for k, d in CTRL.items():
        wi, wo = s * d(th_in) * c / vn_in / dt, s * d(th) * co / vn / dt
        fit = s * next(iter(meta["production"][k]["terms"].values()))["order"]
        row.append((wi.sum(), wo.sum(), wo.sum() - wi.sum(),
                    ((4 - 6 * u) * wo).sum() - ((4 - 6 * u_in) * wi).sum(), fit))  # fmt: skip
    rows.append(row)
q = np.array(rows)
n = len(q)
m, e = q.mean(0), q.std(0, ddof=1) / n**0.5
d = q[:, :, 2] - q[:, :, 4]
print(f"{case}: {n} seeds, would-be hits / hits {np.mean(flux):.4f}")
for i, k in enumerate(CTRL):
    print(f"   {k:9s} in {m[i, 0]:+.3f} out {m[i, 1]:+.3f} | own {m[i, 2]:+.3f}+-{e[i, 2]:.3f}  at wall {m[i, 3]:+.3f}+-{e[i, 3]:.3f} | "
          f"fit {m[i, 4]:+.3f}+-{e[i, 4]:.3f} | own - fit {d[:, i].mean():+.3f}+-{d[:, i].std(ddof=1) / n**0.5:.3f}")  # fmt: skip
