"""The slide identity (invariance_wall.py) for the CURRENT wall fit (frame_gradients, WEIGHTED_ALONG)
on the dumps' nodes: fitted tangential slope + score against d/dtheta of the hits' mean value.
Every --stride-th step is fitted; score and the fit-free side use every hit.  R / J units, by control and by angle (side control).

    bash ../run_locked.sh cpu env JAX_PLATFORMS=cpu PYTHONPATH=.:scratch/fitgate python3 \\
        scratch/flank/invariance_slide.py CASE GATE [stride] [seeds]
"""

import functools
import glob
import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import variant_gate as V

from examples import ensemble_mesh as EM
from jax_dsmc import shape
from jax_dsmc.constants import K_BOLTZ

R, X = 3.0, np.array([5.0, 5.0])
case, gate = sys.argv[1:3]
stride = int(sys.argv[3]) if len(sys.argv) > 3 else 10
most = int(sys.argv[4]) if len(sys.argv) > 4 else 8
EDGE = np.array([0, 0.6, 1.1, 1.4, 1.75, 2.2, np.pi + 1e-9])
CT = {"radius": np.ones_like, "mode2": lambda t: np.cos(2 * t),
      "nose": lambda t: np.maximum(-np.cos(t), 0) ** 4, "side": lambda t: np.sin(t) ** 4,
      "shift": np.cos}  # fmt: skip
cfg = V.reference_config(gate)[0]
grid, mesh, sp, params = EM.build(cfg, "radius", float(EM.nominal(cfg, "radius")), 1)[:4]
dx = (np.asarray(grid.hi) - np.asarray(grid.lo)) / np.asarray(grid.n)
scale = jnp.concatenate((jnp.asarray(dx), jnp.full(3, np.sqrt(K_BOLTZ * 273.15 / float(sp.mass[0])))))
pool, _, _, half, *_ = shape.WEIGHTED_ALONG
basis = shape.WEIGHTED_ALONG[7]


@functools.partial(jax.jit, static_argnames=("npc",))
def fits(x, v, alive, lam, queries, normal, npc):
    framed = shape.frame_gradients(x, v, alive, lam, grid, mesh, npc, scale, 0, basis, 4096, normal,
                                   pool, None, queries, half, compact=True)  # fmt: skip
    return framed[0], framed[2], framed[0]


def fourier(t, n, d=False):
    j = np.arange(1, n + 1)
    k = j * t[:, None]
    if d:
        return np.concatenate([0 * t[:, None], -j * np.sin(k), j * np.cos(k)], 1)
    return np.concatenate([np.ones((len(t), 1)), np.cos(k), np.sin(k)], 1)


T0 = time.time()
rows = []
for f in sorted(glob.glob(f"/mnt/c/fitlab_incoming/{case}_s*.npz"))[:most]:
    M = json.load(open(f[:-4] + ".json"))
    S = R / M["objective"]
    z = np.load(f)
    hs, hk, n3, vp, vo, hx, lam = (z[k] for k in ("hit_step", "hit_slot", "hit_normal", "hit_v_pre", "hit_v",
                                                  "hit_x", "hit_lam"))  # fmt: skip
    n = n3[:, :2]
    t = np.stack([-n[:, 1], n[:, 0]], 1)
    th = np.arctan2(n[:, 1], n[:, 0])
    sp_ = np.hypot(vp[:, 0], vp[:, 1])
    sl = -(vp[:, :2] * t).sum(1) / np.maximum(-(vp[:, :2] * n).sum(1), 0.01 * sp_) / R
    sc = lam * (vo[:, :2] * t).sum(1) / np.maximum((vo[:, :2] * n).sum(1), 0.01 * np.linalg.norm(vo, axis=1))
    dl = fourier(th, 10, True) @ np.linalg.lstsq(fourier(th, 10), lam, rcond=None)[0]
    b = np.digitize(np.abs(np.arctan2(n[:, 1], -n[:, 0])), EDGE) - 1
    st, sk = z["node_step"], z["node_slot"]
    nx, nv, nl = z["node_x"], z["node_v"], z["node_lam"]
    steps = np.unique(st)[stride // 2 :: stride]
    size = 1024 * int(np.ceil(max((st == s).sum() for s in steps) / 1024 + 1))
    if case.startswith("c25") or case.startswith("c10_diff_m2"):
        size = max(size, 32768)
    at, gs = [], [[], []]
    for s in steps:
        i, h = np.flatnonzero(st == s), np.flatnonzero(hs == s)
        o = i[np.argsort(sk[i])]
        p = np.clip(np.searchsorted(sk[o], hk[h]), 0, len(o) - 1)
        good = (sk[o][p] == hk[h])
        h, p = h[good], p[good]
        pad = size - len(o)
        x = jnp.asarray(np.concatenate([nx[o], np.full((pad, 2), 0.1)]))
        v = jnp.asarray(np.concatenate([nv[o], np.zeros((pad, 3))]))
        l_ = jnp.asarray(np.concatenate([nl[o], np.zeros(pad)]))
        alive = jnp.arange(size) < len(o)
        direction = np.zeros((size, 3))
        direction[p] = n3[h]
        q = jnp.full(768, -1).at[: len(p)].set(p)
        cnt = np.bincount((np.floor((nx[o] - np.asarray(grid.lo)) / dx).astype(int) * [1, 10000]).sum(1))
        npc_ = -(-int(cnt.max() + 8) // 512) * 512
        npc = max(npc_, globals().get('npc', 0))
        g, lost, lab = fits(x, v, alive, l_, q, jnp.asarray(direction), npc)
        assert float(lost) == 0
        at.append(h)
        print(s, npc, size, len(p), round(time.time() - T0), flush=True) if s in steps[:3] else None
        gs[0].append(np.asarray(g)[p])
        gs[1].append(np.asarray(lab)[p])
    at = np.concatenate(at)
    k = len(lam) / len(at)
    row = []
    for g in (*[np.concatenate(q) for q in gs], z["hit_gx"][1][at]):
        tang = R * (g * t[at]).sum(1)
        r = [k * S * (d(th[at]) * sl[at] * tang).sum() + S * (d(th) * sl * (sc - dl)).sum() for d in CT.values()]
        d4 = np.sin(th) ** 4 * sl * S
        r += list(k * np.bincount(b[at], d4[at] * tang, 6) + np.bincount(b, d4 * (sc - dl), 6))
        row.append(r)
    rows.append(row)
    print(f[-20:], len(at), "hits fitted", np.round(np.array(row)[:, 3], 4), flush=True)
a = np.array(rows)
print(case, len(a), "seeds: slide fit - fit-free;", *CT, "| side by angle", EDGE.round(2))
for i, name in enumerate(("framed (current)", "(same)", "dump block fit")):
    q = a[:, i]
    e = q.std(0, ddof=1) / len(q) ** 0.5 if len(q) > 1 else q[0] * np.nan
    print(f"  {name:18s}", " ".join(f"{u:+.4f}({1e3 * w:.1f})" for u, w in zip(q.mean(0), e, strict=True)))
