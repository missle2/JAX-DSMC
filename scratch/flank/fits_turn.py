"""Exact slope along the wall (slope_exact.py's turn / mixed) against angular resolution: a kink or
jump in the value of re-emitted particles near 90 deg would show as a drift with the order M.
R / J.  python3 scratch/flank/fits_turn.py CASE SEEDS"""
import json, sys
import numpy as np
R = 3.0
ROOT = sys.argv[3] if len(sys.argv) > 3 else "scratch/fitlab/cache_slim"
CTRL = {"radius": np.ones_like, "mode2": lambda t: np.cos(2 * t),
        "nose": lambda t: np.maximum(-np.cos(t), 0) ** 4, "side": lambda t: np.sin(t) ** 4}
ORD = (6, 12, 20, 30)
case, seeds = sys.argv[1], int(sys.argv[2])
TH, S, G, W, LAM, Q, J = [], [], [], [], [], [], []
for s in range(seeds):
    m = json.load(open(f"{ROOT}/{case}_s{s}.json")); z = np.load(f"{ROOT}/{case}_s{s}.npz")
    n, v, vp, lam = z["hit_normal"][:, :2], z["hit_v"][:, :2], z["hit_v_pre"][:, :2], z["hit_lam"]
    t = n[:, ::-1] * [-1, 1]; th = np.arctan2(n[:, 1], n[:, 0])
    vn = (v * n).sum(1); vt = (v * t).sum(1)
    slide = (vp * t).sum(1) / np.minimum((vp * n).sum(1), -.01 * np.hypot(*vp.T))
    _, k = np.unique(z["hit_step"], return_inverse=True)
    lam = lam - (np.bincount(k, lam) / np.bincount(k))[k]
    TH.append(th); G.append(slide); LAM.append(lam); J.append(m["objective"])
    Q.append(vt / np.maximum(vn, .05 * np.sqrt((vn**2).mean())))
def terms(th, slide, lam, q, M):
    k = np.arange(1, M + 1); c = np.cos(k * th[:, None]); sn = np.sin(k * th[:, None])
    one = np.hstack([np.ones((len(th), 1)), c])
    def ls(A, y): return np.linalg.solve(A.T @ A, A.T @ y)
    ev = ls(one, lam); od = ls(sn, q * (lam - one @ ev))
    dL = (-k * sn) @ ev[1:] / R; dQ = (k * c) @ od / R
    return np.array([[(f(th) * slide * dL).sum(), -(f(th) * dQ).sum()] for f in CTRL.values()]) 
out = np.array([[terms(TH[s], G[s], LAM[s], Q[s], M) * R / J[s] for M in ORD] for s in range(seeds)])
m, e = out.mean(0), out.std(0, ddof=1) / seeds**.5
print(case)
for i, c in enumerate(CTRL):
    for j, p in enumerate(("turn", "mixed")):
        d = out[:, 1:, i, j] - out[:, :1, i, j]
        print(f"  {c:7s}{p:6s}" + " ".join(f"M{M} {m[a,i,j]:+.4f}+-{e[a,i,j]:.4f}" for a, M in enumerate(ORD)) + " | minus M6: " + " ".join(f"{x:+.4f}+-{y:.4f}" for x, y in zip(d.mean(0), d.std(0, ddof=1) / seeds**.5)))
# value of re-emitted particles by angle (all seeds)
th = np.abs(np.degrees(np.concatenate(TH))); lam = np.concatenate([l / j for l, j in zip(LAM, J)]); b = np.arange(0, 181, 7.5)
i = np.digitize(th, b) - 1; n = np.bincount(i, minlength=24)[:24]
mu = np.bincount(i, lam, 24)[:24] / n; sd = np.sqrt(np.bincount(i, lam**2, 24)[:24] / n - mu**2) / np.sqrt(n)
print("  <lam>/J x1e6 by angle", " ".join(f"{x:.0f}:{a*1e6:+.2f}({c*1e6:.2f})" for x, a, c in zip(b[:-1] + 3.75, mu, sd)))
