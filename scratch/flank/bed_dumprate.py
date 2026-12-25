"""Real cases: rate of passings against the passing distance s near grazing (s < 0: hits), weighted with the side
control and the direct impulse of a hit (v_x) that dominates V_hit - V_miss; production's flat +-0.03 m band against
the limit at s = 0.   python3 scratch/flank/bed_dumprate.py CASE U"""
import json, sys
import numpy as np
c, U = sys.argv[1], float(sys.argv[2]); R, S, n = 3.0, .2, 20; ed = np.linspace(-S, S, 2 * n + 1); rows = []
for sd in range(6):
    f = f"/mnt/c/fitlab_incoming/{c}_s{sd}"
    try: m = json.load(open(f + ".json"))
    except OSError: break
    dt, J = m["dt"], m["objective"]
    with np.load(f + ".npz") as z:
        x, v = z["node_x"] - 5, z["node_v"][:, :2]; xn, vi, vo = z["hit_normal"][:, :2], z["hit_v_pre"][:, :2], z["hit_v"][:, :2]
    F = 3 / (vi[:, 0] - vo[:, 0]).sum()  # R / J per unit impulse
    def add(x, v, need, sgn):
        a = (v * v).sum(1); t = -(x * v).sum(1) / a; p = x + t[:, None] * v; r = np.hypot(*p.T); s = r - R
        k = (need(t)) & (np.abs(s) < S) & (s * sgn > 0); w = F * v[k, 0] * (p[k, 1] / r[k]) ** 4; fast = np.sqrt(a[k]) > .4 * U
        return [np.histogram(s[k][q], ed, weights=w[q])[0] / (ed[1] - ed[0]) for q in (fast, ~fast)]
    h = add(R * xn, vi, lambda t: t > 0, -1); g = add(x, v, lambda t: (t > 0) & (t < dt), 1)
    rows.append([h[0] + g[0], h[1] + g[1]])
q = np.array(rows); m, e = q.mean(0), q.std(0, ddof=1) / len(q) ** .5; s = (ed[1:] + ed[:-1]) / 2
print(c, len(q), "seeds: s, rate x v_x fast, slow")
for i in range(0, 2 * n, 2): print(f"  {s[i:i+2].mean():+.2f}  {m[0, i:i+2].mean():+.3f}({(e[0, i:i+2]**2).sum()**.5/2:.3f})  {m[1, i:i+2].mean():+.3f}({(e[1, i:i+2]**2).sum()**.5/2:.3f})")
T = q.sum(1); k = abs(s) < .03; flat = T[:, k].mean(1)
def lim(y, b):  # mean of the two one-sided linear extrapolations to s = 0
    return np.mean([np.array([np.polyval(np.polyfit(s[j], t[j], 1), 0) for t in y]) for j in ((s > 0) & (s < b), (s < 0) & (s > -b))], 0)
for b in (.06, .1):
    d = flat - lim(T, b); print(f"  flat +-0.03 minus limit (linear to {b}): {d.mean():+.4f}+-{d.std(ddof=1)/len(d)**.5:.4f}")
