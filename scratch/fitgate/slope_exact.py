"""Production's slope along the wall against its exact value, on the diffuse particle dumps.

After the along-flight identity a diffuse hit's position term uses the slope along the wall g_s (at
fixed velocity in the wall frame) as sum w (slide - v_t / v_n) g_s, slide = v_in,t / v_in,n.
The re-emitted velocity is independent of the incoming one, so both parts follow from hit averages:
  turn   sum w slide dL/ds,   L(theta) = <lambda>            (flux average over re-emission)
  mixed  -sum w dQ/ds,        Q(theta) = <(v_t / v_n) lambda>
Fits: production's guarded cubic and the older cubicv, on sampled hits.  R / J units.

    PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/slope_exact.py CASE SEEDS COUNT
"""

import json
import sys

import numpy as np
import wall_invariants as W

R, M = 3.0, 6
NAMES = ("radius", "mode2", "nose", "side")
CTRL = (np.ones_like, lambda t: np.cos(2 * t), lambda t: np.maximum(-np.cos(t), 0) ** 4,
        lambda t: np.sin(t) ** 4)  # fmt: skip
GRAZE = 0.01


def exact(case, seed):
    z = np.load(W.ROOT / f"{case}_s{seed}.npz")
    n, v, vp, lam = z["hit_normal"][:, :2], z["hit_v"][:, :2], z["hit_v_pre"][:, :2], z["hit_lam"]
    th = np.arctan2(n[:, 1], n[:, 0])
    t = W.rotate(n)
    q = W.dot(v, t) / np.maximum(W.dot(v, n), 0.05 * np.sqrt((W.dot(v, n) ** 2).mean()))
    slide = W.dot(vp, t) / np.minimum(W.dot(vp, n), -GRAZE * np.linalg.norm(vp, axis=1))
    _, s = np.unique(z["hit_step"], return_inverse=True)
    lam = lam - (np.bincount(s, lam) / np.bincount(s))[s]
    k = np.arange(1, M + 1)
    c, sn = np.cos(k * th[:, None]), np.sin(k * th[:, None])
    one = np.ones((len(th), 1))
    even = np.linalg.lstsq(np.hstack([one, c]), lam, rcond=None)[0]
    dL = (-k * sn) @ even[1:] / R
    odd = np.linalg.lstsq(sn, q * (lam - np.hstack([one, c]) @ even), rcond=None)[0]
    dQ = (k * c) @ odd / R
    return [((f(th) * slide * dL).sum(), -(f(th) * dQ).sum()) for f in CTRL]


def probe(case, seed, x, vel, targets, q, groups, dx, dv, normal, total):
    width = 2 ** int(np.ceil(np.log2(max(len(g[0]) for g in groups))))
    grads = []
    for start in range(0, len(q), 16):
        ids, mask = np.zeros((16, width), int), np.zeros((16, width), bool)
        for j, (ind, m, _) in enumerate(groups[start : start + 16]):
            ids[j, : len(ind)], mask[j, : len(ind)] = ind, m
        p = np.concatenate((x[ids], vel[ids]), axis=-1)
        grads.append(np.asarray(W.solve(p, mask, targets[ids][..., 2:], q[start : start + 16])[0]))
    g = np.concatenate(grads, axis=1)[[3, 0], :, :2, 0]
    a = W.unit(q[:, :2] - 5)
    gs = np.einsum("bhi,hi->bh", g, W.rotate(a))
    th = np.arctan2(normal[:, 1], normal[:, 0])
    u, t = q[:, 2:4], W.rotate(normal)
    ratio = u[:, 1] / np.maximum(u[:, 0], 0.05 * np.sqrt((u[:, 0] ** 2).mean()))
    # the hit's own slide, from the archived radius derivative: dx = (v_in - v) tau, v_in = slide
    lab = u[:, :1] * a + u[:, 1:] * W.rotate(a)
    tau = (1 - W.dot(dx[0], normal)) / W.dot(lab, normal)
    slide = W.dot(dx[0], t) + tau * W.dot(lab, t)
    return np.array([[(total * np.mean(f(th) * slide * b), -total * np.mean(f(th) * ratio * b))
                      for f in CTRL] for b in gs])  # fmt: skip


case, seeds, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ex, fit = [], []
for s in range(seeds):
    J = json.loads((W.ROOT / f"{case}_s{s}.json").read_text())["objective"]
    ex.append(np.array(exact(case, s)) * R / J)
    pr = lambda *a, s=s: probe(case, s, *a)  # noqa: E731
    fit.append(W.sample(case, s, count, probe=pr) * R / J)
ex, fit = np.array(ex), np.array(fit)
se = lambda q: q.std(0, ddof=1) / len(q) ** 0.5  # noqa: E731
print(f"\n{case}: {seeds} seeds, {count} sampled hits each")
for j, part in enumerate(("turn", "mixed")):
    for i, c in enumerate(NAMES):
        line = f"  {part:6s}{c:7s} exact {ex[:, i, j].mean():+.3f}+-{se(ex[:, i, j]):.3f}"
        for b, name in enumerate(("production", "cubicv")):
            d = fit[:, b, i, j]
            line += f" | {name} {d.mean():+.3f}+-{se(d):.3f} gap {(d - ex[:, i, j]).mean():+.3f}"
        print(line)
