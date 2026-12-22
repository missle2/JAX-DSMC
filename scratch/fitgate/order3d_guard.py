"""Value fits of the diffuse order term at wall points of a real 3-D state: noise and bias of the
plain and the bounded quadratic against known increments, and the bias of the order jump's sum.
Usage: NAME COPIES (a state of sparse3d_state.py; COPIES > 1 stacks the sphere's images)."""

import sys

import jax.numpy as jnp
import numpy as np

from jax_dsmc import ensemble_device as dev
from jax_dsmc.mesh import levelset as ls

name, copies = sys.argv[1], int(sys.argv[2])
z = np.load(f"scratch/fitgate/out/state_{name}.npz")
D = z["x"].shape[1]
x, v = z["x"], z["v"]
if copies > 1:
    assert D == 3
    images = [((1, b, c), s) for s in (0, 1) for b in (1, -1) for c in (1, -1)][:copies]
    perm = {0: [0, 1, 2], 1: [0, 2, 1]}
    x, v = (np.concatenate([a[:, perm[s]] * np.array(f) for f, s in images]) for a in (x, v))
dx = ((z["hi"] - z["lo"]) / z["n"])[0]
body = ls.LevelSet(jnp.asarray(z["coef"]), jnp.asarray(z["blo"]), float(z["bh"]), n_sample=16)
rng = np.random.default_rng(0)
sig = np.sqrt(1.380649e-23 * 273.15 / 6.63e-26)
# wall points under the particles next to the body
near = np.flatnonzero(np.asarray(ls.value(body, jnp.asarray(x))) < 0.5 * dx)
near = rng.choice(near, min(3000, len(near)), replace=False)
n = np.asarray(ls.normal(body, jnp.asarray(x[near])))
foot = x[near] - np.asarray(ls.value(body, jnp.asarray(x[near])))[:, None] * n
nd = np.pad(n, ((0, 0), (0, 3 - D)))
q_out = v[near] - np.minimum(2 * (v[near] * nd).sum(1), 0)[:, None] * nd
q_in = v[near] - np.maximum(2 * (v[near] * nd).sum(1), 0)[:, None] * nd
# the fit's velocity scale (forward.TEMP) and the increments' own: the gas next to the body
s = np.sqrt(1.380649e-23 * 273.15 / 6.63e-26)
spread = v[near].std()
cells = z["n"].astype(int)
stride = np.array([np.prod(cells[a + 1 :]) for a in range(D)], int)


def cell(p):
    return np.clip(np.floor((p - z["lo"]) / dx).astype(int), 0, cells - 1) @ stride


c, qc = cell(x), cell(foot)
order = np.argsort(c, kind="stable")
count = np.bincount(c, minlength=int(cells.prod()))
start = np.r_[0, np.cumsum(count)]
width = max(count[qc].max(), 32)
at = np.minimum(start[qc][:, None] + np.arange(width), len(x) - 1)
nodes_of, live = order[at], np.arange(width) < count[qc][:, None]


def truth_of(p, u):
    """A smooth increment: linear and quadratic in velocity, linear over a cell."""
    w = u / spread
    return 1 + 0.5 * w[..., 0] + 0.3 * (w**2).sum(-1) + 0.2 * p[..., 0] / dx


scale = jnp.asarray([dx] * D + [s] * 3)
print(f"{name} copies {copies} median cell occupancy at the wall {np.median(count[qc]):.0f}")
jumps = {k: 0.0 for k in ("truth", "plain", "bounded")}
for side, qv, sign in (("incoming", q_in, -1.0), ("outgoing", q_out, 1.0)):
    nodes = x[nodes_of], v[nodes_of]
    m = live & (sign * np.einsum("qpk,qk->qp", nodes[1], nd) > 0)
    truth = truth_of(foot, qv)
    y = np.stack([truth_of(*nodes), rng.normal(size=m.shape)], -1)
    jumps["truth"] = jumps["truth"] - sign * truth
    line = f"  {side} nodes p50 {np.median(m.sum(1)):.0f} truth mean {truth.mean():.2f}"
    for key, basis in (("plain", "quadratic_full"), ("bounded", "quadratic_full:bounded")):
        val = np.asarray(dev.field_query(
            *(jnp.asarray(a) for a in (*nodes, m, y, foot, qv)), scale, 32, basis
        )[0])  # fmt: skip
        ok = m.any(1)
        err = (val[:, 0] - truth)[ok]
        line += (f"  {key}: bias {err.mean():+.3f} rms {np.sqrt((err**2).mean()):.2f}"
                 f" noise gain {np.sqrt((val[ok, 1] ** 2).mean()):.2f}")  # fmt: skip
        jumps[key] = jumps[key] - sign * val[:, 0]
    print(line)
# the order term weights each hit by 1 / |v_n|
w = 1 / np.maximum(np.abs((q_in * nd).sum(1)), 0.01 * np.linalg.norm(q_in, axis=1))
print("  weighted jump C- - C+ over all hits:",
      {k: round(float((w * a).sum() / w.sum()), 4) for k, a in jumps.items()})  # fmt: skip
