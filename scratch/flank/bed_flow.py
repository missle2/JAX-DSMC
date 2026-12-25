"""Reads bed_flow's batches: sum of the exact wall terms minus the switched difference, R / J units.
    python3 scratch/flank/bed_flow.py out.txt [...]   (several files of one case are pooled)"""
import sys
import numpy as np
C = ("radius", "mode2", "nose", "side"); T = ("FD", "ORD", "EDGE", "LIFT", "SIDE", "SIL", "ROT", "WOULD", "WEDGE"); K = 25
rows = []
for f in sys.argv[1:]:
    for l in open(f):
        if l.startswith("batch"): rows.append([float(x) for x in l.split()[1:]])
        elif f == sys.argv[1]: print(l.strip())
B = np.array(rows)
def est(S):
    n, J = S[0], S[1]; t = S[4:40].reshape(9, 4); q = S[40:]
    m, q = q[:K * K].reshape(K, K), q[K * K:].reshape(-1, K)
    g = np.linalg.solve(m + 1e-9 * np.trace(m) * np.eye(K), q[:3].T).T
    t = t.copy(); t[4] += q[7:11] @ g[1]
    d = dict(zip((*T, "TURN", "PHASE"), 3 / J * np.vstack([t, q[3:7] @ g[0], q[11:15] @ g[2]])))
    base = d["LIFT"] + d["SIDE"] + d["SIL"] + d["ROT"] + d["TURN"]
    out = [d[k] for k in (*T, "TURN", "PHASE")] + [base + d["ORD"] - d["FD"], base + d["EDGE"] + d["PHASE"] - d["FD"],
        base + d["WOULD"] - d["FD"], base + d["WEDGE"] + d["PHASE"] - d["FD"]]
    return np.array(out)
tot, N = B.sum(0), len(B); jk = np.array([est(tot - b) for b in B]); m = est(tot); e = jk.std(0) * (N - 1) ** 0.5
print(f"{tot[0]:.3g} histories, hits each {tot[2] / tot[0]:.3f}, mean phase {tot[3] / tot[2]:.4f}, J per particle / U-units {tot[1] / tot[0]:.5f}")
for i, k in enumerate((*T, "TURN", "PHASE", "SUM(hit weights) - FD", "SUM(edge + phase) - FD",
        "SUM(would-be) - FD", "SUM(would-be edge) - FD")):
    print(f"{k:24s}" + "  ".join(f"{c} {m[i, j]:+.4f}+-{e[i, j]:.4f}" for j, c in enumerate(C)))
