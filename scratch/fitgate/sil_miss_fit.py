"""Value of the virtual miss: the production fit at the band hits' straight-flight end states
against what particles that really missed there carry, on part of a saved history.

    bash ../run_locked.sh cpu env PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/sil_miss_fit.py STEM FIRST LAST
"""

import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

from jax_dsmc import ensemble_device as ed
from jax_dsmc import shape
from jax_dsmc.state import GridSpec as Grid

jax.config.update("jax_enable_x64", True)
R, C, BAND = 3.0, np.array([5.0, 5.0]), 0.03
stem, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
p = f"scratch/fitlab/cache_slim/{stem}"
meta = json.load(open(p + ".json"))
cfg, dt, m, J = meta["config"], meta["dt"], len(meta["steps"]), meta["objective"]
z = np.load(p + ".npz")
hs, hn, vp, hv, hx = (z[k] for k in ("hit_step", "hit_normal", "hit_v_pre", "hit_v", "hit_x"))
inw = hs >= m - cfg["window"]
unit = J / (vp[inw, 0] - hv[inw, 0]).sum()
ns = z["node_step"]
keep = (ns >= a) & (ns < b)
ns, nx, nv, nl = ns[keep], z["node_x"][keep], z["node_v"][keep], z["node_lam"][keep] / unit
sp = np.hypot(vp[:, 0], vp[:, 1])
vhat = vp[:, :2] / sp[:, None]
cosphi = -(hn[:, :2] * vhat).sum(1)
sinphi = np.sqrt(np.clip(1 - cosphi**2, 0, 1))
nt = hn[:, :2] + cosphi[:, None] * vhat
nt /= np.maximum(np.hypot(*nt.T), 1e-12)[:, None]
sel = np.nonzero((R * (1 - sinphi) < BAND) & (hs >= a) & (hs < b))[0]
# pre-move point: the hit at C + R n, reached after time th; x_post = x_w + v_out (dt - th)
xw = C + R * hn[sel, :2]
out = hv[sel, :2]
left = ((hx[sel] - xw) * out).sum(1) / (out**2).sum(1)
q_x = xw + vp[sel, :2] * left[:, None]
print(stem, "steps", a, b, "band hits", len(sel), "remaining time / dt", np.round(np.percentile(left / dt, [0, 50, 100]), 3))
g = meta["grid"]
grid = Grid(lo=jnp.array(g["lo"]), hi=jnp.array(g["hi"]), n=tuple(g["n"]))
e = shape.VARIANTS["cell_along_pool_plane"]
print("fit", e)
n_max = max(np.bincount(ns - a)) + 1
slots = 1 << int(np.ceil(np.log2(n_max)))
q_max = max(1, np.bincount(hs[sel] - a, minlength=b - a).max())


@jax.jit
def fit(x, v, alive, lam, qx, qv, d):
    return ed.value_query(
        x, v, alive, lam, grid, qx, qv, int(meta["npc_max"]), jnp.array(meta["scale"]), e[1],
        basis=e[4], pool=e[0], direction=d, halfspace=e[3])  # fmt: skip


vals, ref = np.zeros(len(sel)), []
for k in range(a, b):
    i = np.nonzero(ns == k)[0]
    j = np.nonzero(hs[sel] == k)[0]
    if not len(j):
        continue
    x, v, lam = np.full((slots, 2), 5.0), np.zeros((slots, 3)), np.zeros(slots)
    x[: len(i)], v[: len(i)], lam[: len(i)] = nx[i], nv[i], nl[i]
    qx, qv, d = np.full((q_max, 2), 1.0), np.ones((q_max, 3)), np.zeros((q_max, 3))
    d[:, 0] = 1.0
    qx[: len(j)], qv[: len(j)], d[: len(j), :2] = q_x[j], vp[sel[j]], nt[sel[j]]
    vals[j] = np.asarray(fit(x, v, np.arange(slots) < len(i), lam, qx, qv, d))[: len(j)]
rel = nx - C
s = np.hypot(nv[:, 0], nv[:, 1])
along = (rel * nv[:, :2]).sum(1) / s
dist = np.sqrt(np.maximum((rel**2).sum(1) - along**2, 0))
miss = (along > 0) & (along < s * dt) & (dist > R) & (dist < R + BAND)
inc = vp[sel, 0]
wk = hs[sel] >= m - cfg["window"]
print(f"incident impulse per band hit {inc.mean():.1f} m/s; fitted value of the virtual miss {vals.mean():+.1f} "
      f"+- {vals.std() / len(vals) ** 0.5:.1f} (median {np.median(vals):+.1f}); value real misses carry {nl[miss].mean():+.1f} "
      f"+- {nl[miss].std() / miss.sum() ** 0.5:.1f} (n {miss.sum()})")  # fmt: skip
s = R / J * unit
print(f"silhouette shift if replaced: {s * (vals.sum() - nl[miss].mean() * len(sel)) / (2 * BAND) * m / (b - a):+.4f} (scaled to {m} steps)")
# who contaminates: nodes on the leaving side of a hit's tangent plane that are still about to hit
up = np.clip(np.sqrt(np.maximum(R**2 - dist**2, 0)), 0, None)
will = (along < 0) & (dist < R)
near = (np.abs(np.hypot(*rel.T) - R) < 0.5)
print(f"near-wall v_n > 0 nodes that would hit on a straight line: {np.mean(will & near):.4f}")
