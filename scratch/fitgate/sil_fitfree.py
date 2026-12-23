"""Production silhouette against fit-free forms on the saved near-wall histories (radius and the
other controls).  The passing distance has a uniform density across zero, so the value of a miss
can be read from the misses themselves and the value after a hit from the hits:

* ``free``   (1/eps) [sum_hits (impulse + value) - sum_misses value]
* ``hybrid`` impulse of both sides with the tangent-point re-emission mean (no tilt), values one-sided

    PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/sil_fitfree.py [--band 0.03]
"""

import argparse
import glob
import json

import numpy as np

R, C = 3.0, np.array([5.0, 5.0])
CTRL = {
    "radius": lambda t: np.ones_like(t),
    "mode2": lambda t: np.cos(2 * t),
    "bump_nose": lambda t: np.maximum(-np.cos(t), 0) ** 4,
    "bump_side": lambda t: np.sin(t) ** 4,
}

ap = argparse.ArgumentParser()
ap.add_argument("--band", type=float, default=0.03)
ap.add_argument("--cases", nargs="+")
args = ap.parse_args()
band = args.band
files = sorted(glob.glob("scratch/fitlab/cache_slim/*.npz"))
rows = {}
for f in files:
    if "diff" not in f and "hot" not in f or "_g2" in f or "heat" in f:
        continue
    if f.split("/")[-1].rsplit("_s", 1)[0] not in args.cases:
        continue
    meta = json.load(open(f[:-4] + ".json"))
    cfg, dt, m = meta["config"], meta["dt"], len(meta["steps"])
    w, J = cfg["window"], meta["objective"]
    z = np.load(f)
    hs, hn, vp, hv, hl = (z[k] for k in ("hit_step", "hit_normal", "hit_v_pre", "hit_v", "hit_lam"))
    hn = hn[:, :2]
    inw = hs >= m - w
    unit = J / (vp[inw, 0] - hv[inw, 0]).sum()
    sp = np.hypot(vp[:, 0], vp[:, 1])
    cosphi = -(hn * vp[:, :2]).sum(1) / sp
    sinphi = np.sqrt(np.clip(1 - cosphi**2, 0, 1))
    h = R * (1 - sinphi) < band
    # tangent point of the undeflected line: the unit normal perpendicular to v on the hit's side
    vhat = vp[:, :2] / sp[:, None]
    nt = hn - (hn * vhat).sum(1)[:, None] * vhat
    nt /= np.maximum(np.hypot(*nt.T), 1e-12)[:, None]
    x, v = z["node_x"] - C, z["node_v"]
    s = np.hypot(v[:, 0], v[:, 1])
    along = (x * v[:, :2]).sum(1) / s
    foot = x - along[:, None] * v[:, :2] / s[:, None]
    dist = np.hypot(*foot.T)
    q = (along > 0) & (along < s * dt) & (dist > R) & (dist < R + band)
    mw = z["node_step"][q] >= m - w
    th, tm = np.arctan2(nt[h, 1], nt[h, 0]), np.arctan2(foot[q, 1], foot[q, 0])
    cw = np.sqrt(2 * 1.380649e-23 * cfg["t_wall"] / 6.63e-26) * np.sqrt(np.pi) / 2
    scale, out = R / J, {}
    for c, d in CTRL.items():
        dh, dm = d(th), d(tm)
        prod = meta["production"][c]["terms"]["cell_along_pool_plane"]["silhouette"] * scale
        free = scale / band * (
            (dh * (unit * (vp[h, 0] - hv[h, 0]) * inw[h] + hl[h])).sum()
            - (dm * z["node_lam"][q]).sum())  # fmt: skip
        # both sides' impulse, re-emission mean along the tangent normal
        imp = (dh * unit * inw[h] * (vp[h, 0] - cw * nt[h, 0])).sum() + (
            dm * unit * mw * (v[q, 0] - cw * foot[q, 0] / dist[q])).sum()  # fmt: skip
        hyb = scale * (imp / (2 * band) + ((dh * hl[h]).sum() - (dm * z["node_lam"][q]).sum()) / band)
        out[c] = (prod, free, hyb)
    case = f.split("/")[-1].rsplit("_s", 1)[0]
    rows.setdefault(case, []).append([out[c] for c in CTRL])
print(f"band {band}: production / free / hybrid, and hybrid - production (paired seeds)")
for case, a in rows.items():
    a = np.array(a)
    for i, c in enumerate(CTRL):
        d = a[:, i, 2] - a[:, i, 0]
        se = f"{d.std(ddof=1) / len(d) ** 0.5:.3f}" if len(d) > 1 else " n/a"
        print(f"seed sd production {a[:, i, 0].std(ddof=1):.3f} hybrid {a[:, i, 2].std(ddof=1):.3f} ", end="") if len(a) > 1 else None
        print(f"{case:24s} n{len(a)} {c:10s} {a[:, i, 0].mean():+.3f} {a[:, i, 1].mean():+.3f} "
              f"{a[:, i, 2].mean():+.3f}   shift {d.mean():+.3f}+-{se}  {np.round(d, 3)}")  # fmt: skip
