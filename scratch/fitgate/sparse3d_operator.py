"""One-step collision increment of the backward's cell fit against the exact one.

The value is known at every (x, v): the streamwise impulse of the next ballistic hit on the
frozen body ("hit"; the leading part of the real adjoint), or the cubic v_x |v|^2 ("cubic",
inside the basis).  Usage: NAME [COPIES] [BASIS] [CELLS]; COPIES > 1 (sphere only) stacks that many
images under the square symmetry of (y, z): the same flow at COPIES times the density.  Fit and truth share partners and scattering draws, so their ratio is
the fit's error alone.  Near-body cells only (distance of the cell's gas < REACH cells)."""

import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import map_coordinates

from examples.mesh import forward as F
from jax_dsmc import cell_fit, ensemble_device as dev
from jax_dsmc.ensemble_backward import CELL_BASIS

name, copies = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
basis = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else CELL_BASIS
CELLS = int(sys.argv[4]) if len(sys.argv) > 4 else 400
NOISE = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0  # node noise over the value's sd
REACH, PARTNERS, RAY = 2.0, 2, 80
Z = np.load(f"scratch/fitgate/out/state_{name}.npz")
x, v, n = Z["x"], Z["v"], Z["n"]
D = x.shape[1]
if copies > 1:
    assert name.startswith("sphere") and copies <= 8
    images = [((1, b, c), swap) for swap in (0, 1) for b in (1, -1) for c in (1, -1)][:copies]
    perm = {0: [0, 1, 2], 1: [0, 2, 1]}
    x, v = (np.concatenate([a[:, perm[w]] * np.array(f) for f, w in images]) for a in (x, v))
dx = (Z["hi"] - Z["lo"]) / n
SP = F.sd.BY_SYMBOL["Ar"]
sp = F.species_params(*[jnp.array(a) for a in ([SP.mass], [[SP.diam]], [[SP.omega]], [[SP.tref]],
                                               [[SP.alpha]])])
sigma = float(np.sqrt(1.380649e-23 * F.TEMP / SP.mass))


def phi(p):
    return map_coordinates(Z["coef"], ((p - Z["blo"]) / Z["bh"]).T, order=3, prefilter=False,
                           mode="nearest")


def grad(p, e=1e-4):
    g = np.stack([(phi(p + e * np.eye(D)[a]) - phi(p - e * np.eye(D)[a])) / (2 * e)
                  for a in range(D)], 1)
    return g / np.linalg.norm(g, axis=1, keepdims=True)


def hit_value(p, u):
    """2 (u . n) n_x of the first body crossing within 4 body lengths (ray marching)."""
    out = np.zeros(len(p))
    speed = np.linalg.norm(u[:, :D], axis=1)
    length = 3.0 if D == 3 else 9.0
    s = np.linspace(0.0, length, RAY + 1)[1:]
    d = u[:, :D] / speed[:, None]
    prev, live, prev_s = np.maximum(phi(p), 1e-9), np.arange(len(p)), 0.0
    for t in s:
        q = p[live] + t * d[live]
        f = phi(q)
        hit = f < 0
        if hit.any():
            i = live[hit]
            r = prev_s + (t - prev_s) * prev[i] / (prev[i] - f[hit])
            nr = grad(p[i] + r[:, None] * d[i])
            out[i] = 2 * (u[i, :D] * nr).sum(1) * nr[:, 0] * (nr * d[i]).sum(1).__lt__(0)
        prev[live] = f
        live, prev_s = live[~hit], t
    return out


def cubic(p, u):
    return u[:, 0] * (u**2).sum(1) / sigma**2


idx = np.clip(((x - Z["lo"]) / dx).astype(int), 0, n - 1)
cell = np.ravel_multi_index(idx.T, tuple(n))
count = np.bincount(cell, minlength=int(np.prod(n)))
dist = phi(x)
near = dist < REACH * dx[0]
rate = (count / Z["volume"][: len(count)].clip(1e-12))[cell]
print(name, basis, "alive", len(x), "box mean per cell %.1f" % (len(x) / np.prod(n)))
cols = np.cumsum(np.bincount(cell_fit.orders("cubicv", D)))
for label, m in (("all gas", np.ones(len(x), bool)), ("within 2 cells", near),
                 ("within 1 cell, x<0 side", (dist < dx[0]) & (grad(x)[:, 0] < -0.3))):
    k, w = count[cell][m], rate[m]
    q = np.percentile(k, [10, 50, 90])
    cap = (k[:, None] >= 1.5 * cols[None]).sum(1) - 1
    share = [w[cap == o].sum() / w.sum() for o in range(-1, 4)]
    print(f"  {label:26s} occupancy seen by a particle p10/50/90 {q.round()}  "
          f"collision-weighted order<=0/1/2/3 {share[0]+share[1]:.2f}/{share[2]:.2f}/"
          f"{share[3]:.2f}/{share[4]:.2f}")

rng = np.random.default_rng(0)
cells = np.unique(cell[near])
cells = cells[count[cells] >= 2]
cells = rng.choice(cells, min(CELLS, len(cells)), replace=False)
pool = cell_fit.parse(basis).pool
P = int(count[cells].max())
order = np.argsort(cell, kind="stable")
start = np.concatenate(([0], np.cumsum(count)))


def table(c, width):
    ids = np.zeros((len(c), width), int)
    ok = np.zeros((len(c), width), bool)
    for r, j in enumerate(c):
        a = order[start[j] : start[j + 1]]
        ids[r, : len(a)], ok[r, : len(a)] = a, True
    return ids, ok


normals = np.where((dist < dx[0])[:, None], np.pad(grad(x), ((0, 0), (0, 3 - D))), 0.0)
scale = jnp.concatenate((jnp.asarray(dx), jnp.full(3, sigma)))
for fn in (hit_value, cubic):
    lam = np.zeros(len(x))
    sel = np.isin(cell, cells) if not pool else dist < (REACH + 3) * dx[0]
    lam[sel] = fn(x[sel], v[sel])
    carried = lam + NOISE * np.std(lam[sel]) * rng.standard_normal(len(lam))
    rows = []
    for block in np.array_split(cells, max(1, len(cells) // 150)):
        ids, ok = table(block, P)
        ctx = dev._split_context(jnp.asarray(normals), jnp.asarray(ids), jnp.asarray(ok), basis)
        if pool:
            ijk = np.stack(np.unravel_index(block, tuple(n)), 1)
            off = np.stack(np.meshgrid(*[range(-pool, pool + 1)] * D, indexing="ij"), -1)
            nb = ijk[:, None] + off.reshape(1, -1, D)
            inside = ((nb >= 0) & (nb < n)).all(2)
            flat = np.ravel_multi_index(np.clip(nb, 0, n - 1).reshape(-1, D).T, tuple(n))
            w_ids, w_ok = table(flat, int(count[flat].max()))
            w_ids = w_ids.reshape(len(block), -1)
            w_ok = (w_ok & inside.reshape(-1, 1)).reshape(len(block), -1)
        else:
            w_ids, w_ok = ids, ok
        field = cell_fit.fit_split(
            jnp.asarray(x[w_ids]), jnp.asarray(v[w_ids]), jnp.asarray(w_ok),
            jnp.asarray(carried[w_ids]), jnp.asarray(normals[w_ids]), ctx[1], ctx[2], scale, basis,
            **({"own_x": jnp.asarray(x[ids]), "own_valid": jnp.asarray(ok)} if pool else {}))
        r, _ = np.nonzero(ok)
        i = ids[ok]
        for _k in range(PARTNERS):
            nc = count[block][r]
            rank = np.concatenate([np.arange(c) for c in count[block]])
            j = ids[r, (rank + 1 + rng.integers(0, nc - 1)) % nc]
            q, vi, vj = jax.vmap(dev._pair_kernel, in_axes=(0, 0, 0, 0, None))(
                jnp.asarray(v[i]), jnp.asarray(v[j]), jnp.asarray(rng.random(len(i))),
                jnp.asarray(rng.random(len(i))), sp)
            q, vi, vj = map(np.asarray, (q, vi, vj))

            def fitted(p, u, s):
                return np.asarray(cell_fit.evaluate(
                    field, jnp.asarray(r), jnp.asarray(x[p]), jnp.asarray(u), scale, basis,
                    q_normal=jnp.asarray(normals[s])))

            four = fitted(i, vi, i) + fitted(j, vj, j) - fitted(i, v[i], i) - fitted(j, v[j], j)
            true = fn(x[i], vi) + fn(x[j], vj) - lam[i] - lam[j]
            w = q * (nc - 1) / Z["volume"][block][r]
            rows.append(np.stack((w, four, true, nc, block[r]), 1))
    w, four, true, nc, c = np.concatenate(rows).T
    per_fit = np.bincount(c.astype(int), w * four)
    per_true = np.bincount(c.astype(int), w * true)
    print(f"  {fn.__name__:10s} sum fit/exact {per_fit.sum()/per_true.sum():.2f}   "
          f"per-cell regression slope {(per_fit*per_true).sum()/(per_true**2).sum():.2f}  "
          f"corr {np.corrcoef(per_fit, per_true)[0,1]:.2f}")
    for lo, hi in ((2, 11), (11, 24), (24, 39), (39, 80), (80, 10**6)):
        m = (nc >= lo) & (nc < hi)
        if m.sum() > 100:
            print(f"      cells with {lo:>3}-{hi-1:<7} nodes: share of |exact| "
                  f"{np.abs(np.bincount(c[m].astype(int), (w*true)[m])).sum()/np.abs(per_true).sum():.2f}"
                  f"  sum fit/exact {(w*four)[m].sum()/(w*true)[m].sum():.2f}")
