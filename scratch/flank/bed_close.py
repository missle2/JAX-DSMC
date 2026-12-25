"""Clean closure of the wall terms at the side control: python3 scratch/flank/bed_close.py CASE DT_FACTOR"""
import glob, sys
import numpy as np
c, d = sys.argv[1:3]
def load(k): return np.array([[float(x) for x in l.split()[1:]] for f in sorted(glob.glob(f"/tmp/own/cl/{k}_{c}_{d}_*.txt")) for l in open(f) if l.startswith("batch")])
def jack(B, f):
    t = B.sum(0); j = np.array([f(t - b) for b in B]); return np.array(f(t)), j.std(0) * (len(B) - 1) ** .5
K = 25
def terms(S):
    J, t, q = S[1], S[4:40].reshape(9, 4)[:, 3], S[40:]; m, q = q[:K * K].reshape(K, K), q[K * K:].reshape(-1, K); g = np.linalg.solve(m + 1e-9 * np.trace(m) * np.eye(K), q[:3].T).T
    rest = t[3] + t[4] + q[10] @ g[1] + t[6] + q[6] @ g[0]; ph = q[14] @ g[2]
    return 3 / J * np.array([rest, t[1], t[2] + ph, t[7], t[8] + ph, rest + t[1], rest + t[2] + ph, rest + t[7], rest + t[8] + ph])
v, e = jack(load("terms"), terms); fd, fe = jack(load("fd"), lambda S: 3 * S[7] / S[1])
s = (np.arange(80) + .5) * .005 - .2
def sil(S):
    D = S[160:240] + S[240:320]; return [3 / S[321] * (D[(s > 0) & (s < b)] @ (4 - 6 * s[(s > 0) & (s < b)] / b)) / b for b in (.02, .03, .04, .08)]
z, ze = jack(load("graze"), sil)
print(f"{c} dt x{d}: FD(.025) {fd:+.4f}+-{fe:.4f}; silhouette by band .02/.03/.04/.08", " ".join(f"{a:.4f}({b:.4f})" for a, b in zip(z, ze)))
print("   slope+lift+score %.4f(%.4f) order: hits %.4f(%.4f) hits' edge %.4f(%.4f) would-be %.4f(%.4f) would-be edge %.4f(%.4f)" % tuple(x for p in zip(v[:5], e[:5]) for x in p))
for i, k in enumerate(("hits", "hits' edge", "would-be", "would-be edge")): print(f"   excess, order by {k:14s} {v[5 + i] + z[1] - fd:+.4f}+-{(e[5 + i]**2 + ze[1]**2 + fe**2)**.5:.4f}")
