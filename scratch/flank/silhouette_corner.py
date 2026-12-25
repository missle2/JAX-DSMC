"""Grazing floor, step-end corner and exclusions next to the silhouette, from the slim dumps.
python3 scratch/flank/silhouette_corner.py CASE SEEDS..."""
import json
import sys

import numpy as np

R, C = 3.0, np.array([5.0, 5.0])
case, seeds = sys.argv[1], sys.argv[2:]
ROOT = "/mnt/c/fitlab_incoming" if case == "c25_diff_m2" else "scratch/fitlab/cache_slim"
rows = []
for s in seeds:
    p = f"{ROOT}/{case}_s{s}"
    meta = json.load(open(p + ".json"))
    dt = meta["dt"]
    z = np.load(p + ".npz")
    hn, vp, hs, sl = z["hit_normal"][:, :2], z["hit_v_pre"], z["hit_step"], z["hit_slot"]
    sp = np.hypot(vp[:, 0], vp[:, 1])
    c = -(hn * vp[:, :2]).sum(1) / sp
    w = hn[:, 1] ** 4
    ok = c > 0
    # int_0^1 h(c)/c dc of the side-weighted hit measure 1/|v| (order-type weight), and the
    # part a floor of 0.01 removes, h(c)/c taken from c < 0.06
    q = np.where(ok, w / sp, 0)
    low = q[ok & (c < 0.06)].sum() / (0.06**2 / 2)  # h(c) = low * c
    tot = q[ok & (c >= 0.06)] @ (1 / c[ok & (c >= 0.06)]) + low * 0.06
    lost = low * 0.01 / 2 / tot
    fast = ok & (sp > 2200)
    # two hits of one slot in one step, among band hits
    band = ok & (R * (1 - np.sqrt(np.clip(1 - c**2, 0, 1))) < 0.03)
    key = hs.astype(np.int64) * 10**8 + sl
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    dbl = (cnt[inv] > 1)[band].mean()
    x, v = z["node_x"] - C, z["node_v"]
    s2 = v[:, 0] ** 2 + v[:, 1] ** 2
    al = x[:, 0] * v[:, 0] + x[:, 1] * v[:, 1]
    k = np.nonzero((al > 0) & (al < s2 * dt))[0]
    foot = x[k] - (al[k] / s2[k])[:, None] * v[k, :2]
    di = np.hypot(*foot.T) - R
    g = (di > 0) & (di < 0.03)
    k, foot = k[g], foot[g]
    wt = (foot[:, 1] / np.hypot(*foot.T)) ** 4
    ph = 1 - al[k] / (s2[k] * dt)
    f2 = s2[k] > 2200**2
    ph_all = [np.average(ph[a], weights=wt[a]) for a in (f2, ~f2)]
    # misses that production drops: tangency within 1e-3 of the reach (0.5 m) of the step's start
    length = np.sqrt(s2[k]) * dt
    drop = [np.average((ph * length)[a] < 5e-4, weights=wt[a]) for a in (f2, ~f2)]
    lm = z["node_lam"][k]
    side = meta["config"]
    scale = R / meta["objective"]
    v0 = scale * (wt * lm).sum() / 0.03
    rows.append([lost, dbl, *ph_all, *drop, v0])
a = np.array(rows)
n = len(a)
for i, name in enumerate(("order weight removed by floor", "double hits in band", "phase fast (0.5)", "phase slow (0.5)",
                          "dropped fast misses", "dropped slow misses", "side miss value J/R")):
    print(f"{case} {name:32s} {a[:, i].mean():+.4f} +- {a[:, i].std(ddof=1) / n**.5:.4f}")
