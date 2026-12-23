"""The part of the wall slope a fit without position-velocity terms cannot see.  Along-flight transport
gives dV/dn = -(C/dt + v_t dV/ds) / v_n; if the slope along the wall varies with v_t (local frame) its
average does not vanish: missing = -sum_hits w <(v_t / v_n) dV/ds|_local>, = -sum w N dQ/ds, with
Q(theta) the mean of (v_t / v_n) lambda over the re-emitted hits.  Fourier fit of Q; R / J units.

    python3 scratch/fitgate/mixed_slope.py CASE
"""

import glob
import json
import sys

import numpy as np

R, M = 3.0, 6
CTRL = {"radius": np.ones_like, "mode2": lambda t: np.cos(2 * t),
        "nose": lambda t: np.maximum(-np.cos(t), 0) ** 4, "side": lambda t: np.sin(t) ** 4}  # fmt: skip
k = np.arange(1, M + 1)
out = []
for f in sorted(glob.glob(f"scratch/fitlab/cache_slim/{sys.argv[1]}_s*.npz")):
    J = json.load(open(f[:-4] + ".json"))["objective"]
    z = np.load(f)
    n, v, lam = z["hit_normal"][:, :2], z["hit_v"][:, :2], z["hit_lam"]
    th = np.arctan2(n[:, 1], n[:, 0])
    vn, vt = (v * n).sum(1), n[:, 0] * v[:, 1] - n[:, 1] * v[:, 0]
    q = vt / np.maximum(vn, 0.05 * np.sqrt((vn**2).mean()))
    # remove the step's and the angle's mean value: exact, v_t is independent of both
    _, s = np.unique(z["hit_step"], return_inverse=True)
    lam = lam - (np.bincount(s, lam) / np.bincount(s))[s]
    A = np.concatenate([np.ones((len(th), 1)), np.cos(k * th[:, None]), np.sin(k * th[:, None])], 1)
    lam = lam - A @ np.linalg.lstsq(A, lam, rcond=None)[0]
    # V(theta, -v_t) mirror symmetry of the flow about the axis: Q is odd in theta -> sines only
    S = A[:, 1 + M :]
    c = np.linalg.lstsq(S, q * lam, rcond=None)[0]
    dq = (k * np.cos(k * th[:, None])) @ c / R
    out.append([-(d(th) * dq).sum() * R / J for d in CTRL.values()])
q = np.array(out)
m, e = q.mean(0), q.std(0, ddof=1) / len(q) ** 0.5
print(f"{sys.argv[1]:16s} n {len(q)} missing: " + "  ".join(f"{c} {a:+.3f}+-{b:.3f}" for c, a, b in zip(CTRL, m, e, strict=True)))  # fmt: skip
