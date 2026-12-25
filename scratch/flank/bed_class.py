"""Classes of the switched difference against the wall terms of the same grouping (bed_class.cpp); side, R / J.
    python3 scratch/flank/bed_class.py out.txt [...] [--split]"""
import sys
import numpy as np
K, NQ, NS = 25, 11, 8
P = 32 if "--narrow" in sys.argv else 4
fs = [f for f in sys.argv[1:] if f[0] != "-"]
B = np.array([[float(x) for x in l.split()[1:]] for f in fs for l in open(f) if l.startswith("batch")])
def est(S):
    q = S[2:2 + NQ * NS].reshape(NQ, NS); o = 3 + NQ * NS
    m, b, s, r = S[o:o + K * K].reshape(K, K), S[o + K * K:o + K * K + 2 * K].reshape(2, K), S[o + K * K + 2 * K:o + K * K + 2 * K + 2 * NS * K].reshape(2, NS, K)[0], S[o + K * K + 2 * K:o + K * K + 2 * K + 2 * NS * K].reshape(2, NS, K)[1]
    g = np.linalg.solve(m + 1e-9 * np.trace(m) * np.eye(K), b.T).T
    turn = s @ g[0]; q = q.copy(); q[5] += r @ g[1]
    smooth = turn + q[4] + q[5] + q[6] - q[8]; edge = q[7] + q[8]
    rows = [q[0], smooth, q[0] - smooth, q[1] + q[3], edge, q[1] + q[3] - edge, q[2], q[9], q[2] - q[9], q[:4].sum(0), smooth + edge + q[9], smooth + edge + q[9] - q[:4].sum(0),
            turn, q[4], q[5], q[6], q[7], q[10], q[8], q[3]]
    return 3 / S[1] * np.array(rows)
N = ("same step: diff", "  its terms", "  diff - terms", "step edge: diff", "  its terms", "  diff - terms", "hit/miss: diff", "  silhouette", "  diff - terms", "ALL diff", "ALL terms", "EXCESS", "[turn]", "[lift]", "[side]", "[rot]", "[C_in]", "[C_in edge wt]", "[C_out/v_in]", "[start in layer]")
NB = 1440
def fine(S, sig):
    """turn and the tangential lift by parts over fine angle bins (no expansion in the angle)"""
    z = S[-6 * NB:].reshape(6, NB); th = (np.arange(NB) + .5) / NB * 2 * np.pi - np.pi; fr = np.fft.fftfreq(NB, 1 / NB)
    ker = np.exp(-.5 * (fr * np.radians(sig)) ** 2); d = lambda a: np.real(np.fft.ifft(np.fft.fft(a) * ker * 1j * fr))
    sm = lambda a: np.real(np.fft.ifft(np.fft.fft(a) * ker))
    k = np.maximum(z[2], 1e-300); have = z[2] > 0
    G, A = np.where(have, z[3] / k, 0), np.where(have, z[4] / k, 0)
    return 3 / S[1] * np.array([-(G * d(z[1])).sum(), (A * d(z[0] * np.sin(th) ** P)).sum()])
def fourier(S):
    q = S[2:2 + NQ * NS].reshape(NQ, NS); e = est(S); return np.array([e[12].sum(), e[14].sum() - 3 / S[1] * q[5].sum()])
t, n = B.sum(0), len(B)
for sig in (0.25, 0.5, 1.0, 2.0):
    f = fine(t, sig) - fourier(t); jj = np.array([fine(t - b, sig) - fourier(t - b) for b in B]); print(f"fine bins ({sig} deg) - Fourier: turn {f[0]:+.4f}+-{jj[:, 0].std() * (n - 1) ** .5:.4f}  tangential lift {f[1]:+.4f}+-{jj[:, 1].std() * (n - 1) ** .5:.4f}")
t, n = B.sum(0), len(B); m = est(t); j = np.array([est(t - b) for b in B]); d = (n - 1) ** .5
print(f"{fs} {t[0]:.3g} histories, J {t[1] / t[0]:.5f}")
for i, k in enumerate(N):
    s = f"{k:18s} {m[i].sum():+.4f}+-{j[:, i].sum(1).std() * d:.4f}"
    if "--split" in sys.argv and "[" not in k: s += "  | " + " ".join(f"{a:+.3f}({e:.3f})" for a, e in zip(m[i], j[:, i].std(0) * d))
    print(s)
if "--split" in sys.argv: print("columns: fast <75 75-90 90-105 >105, slow the same")
