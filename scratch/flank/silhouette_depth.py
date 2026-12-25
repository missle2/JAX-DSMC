"""Flux of the silhouette's two sides against depth: hits are counted where they enter
(sqrt(2 d R) before tangency), misses at tangency, so collisions in between make the two
one-sided densities differ by O(sqrt d).  python3 scratch/flank/silhouette_depth.py CASE SEEDS..."""
import json
import sys

import numpy as np

R, C = 3.0, np.array([5.0, 5.0])
E = np.array([0, 0.0075, 0.015, 0.03, 0.045, 0.06, 0.09])
CT = {"radius": lambda t: 1 + 0 * t, "mode2": lambda t: np.cos(2 * t),
      "nose": lambda t: np.maximum(-np.cos(t), 0) ** 4, "side": lambda t: np.sin(t) ** 4}
case, seeds = sys.argv[1], sys.argv[2:]
ROOT = "/mnt/c/fitlab_incoming" if case == "c25_diff_m2" else "scratch/fitlab/cache_slim"
res = {}
for s in seeds:
    p = f"{ROOT}/{case}_s{s}"
    meta = json.load(open(p + ".json"))
    dt, m, w, J = meta["dt"], len(meta["steps"]), meta["config"]["window"], meta["objective"]
    tw = meta["config"]["t_wall"]
    z = np.load(p + ".npz")
    hs, hn, vp, hv, hl = (z[k] for k in ("hit_step", "hit_normal", "hit_v_pre", "hit_v", "hit_lam"))
    hn, inw = hn[:, :2], hs >= m - w
    unit = J / (vp[inw, 0] - hv[inw, 0]).sum()
    sp = np.hypot(vp[:, 0], vp[:, 1])
    vh = vp[:, :2] / sp[:, None]
    cp = -(hn * vh).sum(1)
    dep = R * (1 - np.sqrt(np.clip(1 - cp**2, 0, 1)))
    nt = hn + cp[:, None] * vh
    nt /= np.maximum(np.hypot(*nt.T), 1e-12)[:, None]
    x, v = z["node_x"] - C, z["node_v"]
    s2 = v[:, 0] ** 2 + v[:, 1] ** 2
    al = x[:, 0] * v[:, 0] + x[:, 1] * v[:, 1]
    q = np.nonzero((al > 0) & (al < s2 * dt))[0]
    foot = x[q] - (al[q] / s2[q])[:, None] * v[q, :2]
    di = np.hypot(*foot.T) - R
    k = (di > 0) & (di < E[-1])
    q, foot, di = q[k], foot[k], di[k]
    ml, mw, mv = z["node_lam"][q], z["node_step"][q] >= m - w, v[q]
    del x, v, s2, al
    cw = np.sqrt(2 * 1.380649e-23 * tw / 6.63e-26) * np.sqrt(np.pi) / 2
    h = (dep < E[-1]) & (cp > 0)
    th, tm = np.arctan2(nt[h, 1], nt[h, 0]), np.arctan2(foot[:, 1], foot[:, 0])
    f = R / J
    ih = unit * inw[h] * (vp[h, 0] - cw * nt[h, 0])
    im = unit * mw * (mv[:, 0] - cw * foot[:, 0] / (di + R))
    sh, sm = sp[h], np.hypot(mv[:, 0], mv[:, 1])
    dh = dep[h]
    out = res.setdefault("all", [])
    row = []
    for c, d in CT.items():
        for sel_h, sel_m in ((sh > 0, sm > 0), (sh > 2200, sm > 2200), ((sh <= 2200) & (sh > 800), (sm <= 2200) & (sm > 800)), (sh <= 800, sm <= 800)):
            for a, wt, sel in ((dh, d(th) / f / m * 0 + d(th), sel_h), (dh, f * d(th) * ih, sel_h), (dh, f * d(th) * hl[h], sel_h),
                               (di, d(tm), sel_m), (di, f * d(tm) * im, sel_m), (di, f * d(tm) * ml, sel_m)):
                row.append(np.histogram(a[sel], E, weights=wt[sel])[0] / np.diff(E))
    out.append(np.array(row).reshape(4, 4, 6, -1))
a = np.array(res["all"])
n = len(a)
np.set_printoptions(precision=3, suppress=True, linewidth=170)
print(case, "seeds", n, "depth bins", E)
for c in (3, 0):
    print(list(CT)[c])
    for g, gn in enumerate(("all", ">2200", "800-2200", "<800 m/s")):
        cnt = a[:, c, g]
        r = cnt[:, 0].sum(0) / cnt[:, 3].sum(0)
        print(f"  {gn:9s} count hit/miss {r}  +-{(cnt[:, 0] / cnt[:, 3]).std(0, ddof=1) / n**.5 if n > 1 else ''}")
        for j, nm in ((1, "hit impulse"), (4, "miss impulse"), (2, "hit value"), (5, "miss value")):
            print(f"     {nm:12s} {cnt[:, j].mean(0)}  +- {cnt[:, j].std(0, ddof=1) / n**.5 if n > 1 else ''}")
# total: band .03 consistent form against the limit of zero depth (hit a+b sqrt d, miss a+c d)
mid = np.sqrt((E[1:] + E[:-1]) / 2)
sq = (2 / 3) * (E[1:] ** 1.5 - E[:-1] ** 1.5) / np.diff(E)
ln = (E[1:] + E[:-1]) / 2
wd = np.sqrt(np.diff(E))
def icpt(y, base):
    A = np.c_[np.ones_like(base), base]
    return np.linalg.lstsq(A * wd[:, None], y * wd, rcond=None)[0]
b3 = np.diff(E)[:3] / 0.03
print("control: band-0.03 term, zero-depth limit, band - limit")
for i, c in enumerate(CT):
    t = []
    for r in a[:, i, 0]:
        band = 0.5 * (r[1][:3] @ b3 + r[4][:3] @ b3) + r[2][:3] @ b3 - r[5][:3] @ b3
        I0 = [icpt(r[1], sq)[0], icpt(r[4], ln)[0], icpt(r[2], sq)[0], icpt(r[5], ln)[0]]
        t.append((band, 0.5 * (I0[0] + I0[1]) + I0[2] - I0[3], 0.5 * (r[1][:3] @ b3 - r[4][:3] @ b3), r[2][:3] @ b3 - I0[2]))
    t = np.array(t); dd = t[:, 0] - t[:, 1]
    print(f"  {c:7s} {t[:, 0].mean():+.3f} {t[:, 1].mean():+.3f}  {dd.mean():+.3f}+-{dd.std(ddof=1) / n**.5 if n > 1 else 0:.3f} | (hit-miss)/2 impulse {t[:, 2].mean():+.3f}+-{t[:,2].std(ddof=1)/n**.5 if n>1 else 0:.3f}, hit value band-limit {t[:, 3].mean():+.3f}")
