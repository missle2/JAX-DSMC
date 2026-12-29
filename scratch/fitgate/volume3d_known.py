"""The cut-volume term of the diffuse sphere from fitted collision increments against the exact
one, for a known value on the real gas state.

Value: the next hit's mean impulse attenuated by the gas on the way, plus the attenuated share
times a smooth value of a scattered particle.  This proxy uses an untapered sphere impulse,
whereas level_flight uses a finite tapered ray and maps first-move hits.  Fit and truth share partners and
scattering draws.  ``COPIES`` images under the (y, z) square symmetry: the same flow, denser.
Also the increments of the particles leaving the wall (the along-flight part of the wall slope).

    PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/volume3d_known.py COPIES own|pool [SEED] [SHIFT] [--project]
"""

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from examples.mesh import forward as F
from jax_dsmc import cell_fit, ensemble_device as dev
from jax_dsmc.ensemble_backward import CELL_BASIS

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("copies", type=int, choices=range(1, 9))
parser.add_argument("basis", choices=("own", "pool"))
parser.add_argument("seed", type=int, nargs="?", default=0)
parser.add_argument("shift", type=float, nargs="?", default=0.)
parser.add_argument("--project", action="store_true")
args = parser.parse_args()
copies, pooled = args.copies, args.basis == "pool"
rng = np.random.default_rng(args.seed)
basis = CELL_BASIS + (":pool1" if pooled else "")
Z = np.load("scratch/fitgate/out/state_spherediff_f4.npz")
x, v, n = Z["x"], Z["v"], Z["n"]
images = [((1, b, c), w) for w in (0, 1) for b in (1, -1) for c in (1, -1)]
pick = [images[k] for k in rng.permutation(8)[:copies]]
perm = {0: [0, 1, 2], 1: [0, 2, 1]}
x, v = (np.concatenate([a[:, perm[w]] * np.array(f) for f, w in pick]) for a in (x, v))
dx = (Z["hi"] - Z["lo"]) / n
SP = F.sd.BY_SYMBOL["Ar"]
sp = F.species_params(*[jnp.array(a) for a in ([SP.mass], [[SP.diam]], [[SP.omega]], [[SP.tref]],
                                               [[SP.alpha]])])  # fmt: skip
sigma = float(np.sqrt(1.380649e-23 * F.TEMP / SP.mass))
U = 10 * np.sqrt(5 / 3) * sigma
CW = sigma * np.sqrt(np.pi / 2)

# axisymmetric density (over the free stream's) and mean velocity of the state itself
RB = np.array([0, 1.02, 1.05, 1.1, 1.17, 1.27, 1.4, 1.6, 9.0])
MB = np.linspace(-1, 1, 11)
rad = np.linalg.norm(x, axis=1)


def bins(p):
    r = np.linalg.norm(p, axis=-1)
    i = np.searchsorted(RB, r, side="right") - 1
    j = np.clip(((p[..., 0] / np.maximum(r, 1e-9) + 1) / 2 * 10).astype(int), 0, 9)
    return np.clip(i, 0, len(RB) - 2) * 10 + j


cell_probe = (rng.random((3_000_000, 3)) - 0.5) * 4
cell_probe = cell_probe[np.linalg.norm(cell_probe, axis=1) > 1]
box = np.abs(x).max(1) < 2
vol = np.bincount(bins(cell_probe), minlength=80) * 64 / 3_000_000
num = np.bincount(bins(x[box]), minlength=80)
upstream = (np.linalg.norm(x - [-3.5, 0, 0], axis=1) < 1.0).sum() / (4 / 3 * np.pi)
rho = num / np.maximum(vol, 1e-9) / upstream
ubar = np.stack([np.bincount(bins(x[box]), v[box, a], 80) for a in range(3)], 1) / num.clip(1)[:, None]
print("density over free stream, nose to rear, wall bin outward:")
for i in range(0, 8):
    print(f"   r<{RB[i + 1]:<5}", rho[i * 10 : i * 10 + 10].round(1))


def parts(p, u, m=30):
    """(impulse of the next hit, known value) at positions ``p``, velocities ``u``."""
    s = np.linalg.norm(u, axis=1).clip(1e-9)
    d = u / s[:, None]
    t = -(p * d).sum(1)
    b2 = ((p + t[:, None] * d) ** 2).sum(1)
    hits = (t > 0) & (b2 < 1)
    end = np.where(hits, t - np.sqrt(np.maximum(1 - b2, 0)), 1.5).clip(0)
    nx = p[:, 0] + end * d[:, 0]
    imp = np.where(hits, u[:, 0] - CW * nx, 0.0)
    tau = np.zeros(len(p))
    for k in range(m):
        a, b = (k / m) ** 2, ((k + 1) / m) ** 2
        q = p + (0.5 * (a + b) * end)[:, None] * d
        w = bins(q)
        g = np.linalg.norm(u - ubar[w], axis=1) + sigma
        tau += 0.707 * rho[w] * g / s * (b - a) * end
    r = np.linalg.norm(p, axis=1)
    scat = U * np.exp(-(r - 1) / 0.6) * (0.25 - 0.45 * p[:, 0] / r)
    keep = np.exp(-tau)
    return imp, imp * keep + scat * (1 - keep)


idx = np.clip(((x - Z["lo"]) / dx).astype(int), 0, n - 1)
cell = np.ravel_multi_index(idx.T, tuple(n))
N = int(np.prod(n))
count = np.bincount(cell, minlength=N)
order = np.argsort(cell, kind="stable")
start = np.concatenate(([0], np.cumsum(count)))
# wall area per cell with the weights of the three directions (outward velocity +1, -c, P2)
pt = rng.normal(size=(2_000_000, 3))
pt /= np.linalg.norm(pt, axis=1, keepdims=True)
ci = np.ravel_multi_index(np.clip(((pt - Z["lo"]) / dx).astype(int), 0, n - 1).T, tuple(n))
c = pt[:, 0]
patch = np.stack([np.bincount(ci, w * 4 * np.pi / len(pt), N)
                  for w in (np.ones(len(pt)), c, (3 * c * c - 1) / 2)], 1)  # fmt: skip
volume = Z["volume"][:N]
cells = np.flatnonzero((patch[:, 0] > 0) & (count >= 2) & (volume > 0.02 * np.prod(dx)))
print(f"copies {copies} {'pooled' if pooled else 'own'}: {len(cells)} cut cells, "
      f"area covered {patch[cells, 0].sum() / 4 / np.pi:.3f}, median count {np.median(count[cells])}")
near = rad < 1 + 5 * dx[0]
imp, val = np.zeros(len(x)), np.zeros(len(x))
imp[near], val[near] = parts(x[near], v[near])
# Optional momentum-invariance audit. Add a conserved momentum to the
# objective (including the matching change to wall impulse), then remove
# a single common linear component estimated from ballistic misses.
shift = args.shift
beta = 0.0
if args.project:
    missed = near & (imp == 0)
    ux = v[missed, 0]
    du = ux - ux.mean()
    beta = du @ (val[missed] + shift * ux) / (du @ du)
change = shift - beta
print(f"added momentum {shift:.4f}, projected {beta:.4f}")
rest = val + change * v[:, 0] - (1 + change) * imp
normals = np.where((rad < 1 + dx[0])[:, None], x / rad[:, None], 0.0)
scale = jnp.concatenate((jnp.asarray(dx), jnp.full(3, sigma)))


def table(cs, width):
    ids, ok = np.zeros((len(cs), width), int), np.zeros((len(cs), width), bool)
    for r, j in enumerate(cs):
        a = order[start[j] : start[j + 1]]
        ids[r, : len(a)], ok[r, : len(a)] = a, True
    return ids, ok


P, rows = int(count[cells].max()), []
off = np.stack(np.meshgrid(*[range(-1, 2)] * 3, indexing="ij"), -1).reshape(1, -1, 3)
for block in np.array_split(cells, max(1, len(cells) * (P * (8 if pooled else 1)) // 60_000)):
    ids, ok = table(block, P)
    ctx = dev._split_context(jnp.asarray(normals), jnp.asarray(ids), jnp.asarray(ok), basis)
    w_ids, w_ok = ids, ok
    if pooled:
        nb = np.stack(np.unravel_index(block, tuple(n)), 1)[:, None] + off
        inside = ((nb >= 0) & (nb < n)).all(2)
        flat = np.ravel_multi_index(np.clip(nb, 0, n - 1).reshape(-1, 3).T, tuple(n))
        w_ids, w_ok = table(flat, int(count[flat].max()))
        w_ids = w_ids.reshape(len(block), -1)
        w_ok = (w_ok & inside.reshape(-1, 1)).reshape(len(block), -1)
    field = cell_fit.fit_split(
        jnp.asarray(x[w_ids]), jnp.asarray(v[w_ids]), jnp.asarray(w_ok), jnp.asarray(rest[w_ids]),
        jnp.asarray(normals[w_ids]), ctx[1], ctx[2], scale, basis,
        **({"own_x": jnp.asarray(x[ids]), "own_valid": jnp.asarray(ok)} if pooled else {}))  # fmt: skip
    r, k = np.nonzero(ok)
    i, nc = ids[ok], count[block][r]
    for _ in range(4):
        j = ids[r, (k + 1 + (rng.random(len(i)) * (nc - 1)).astype(int)) % nc]
        q, vi, vj = (np.asarray(a) for a in jax.vmap(dev._pair_kernel, in_axes=(0, 0, 0, 0, None))(
            jnp.asarray(v[i]), jnp.asarray(v[j]), jnp.asarray(rng.random(len(i))),
            jnp.asarray(rng.random(len(i))), sp))  # fmt: skip
        fit = true = 0.0
        for a, u, sgn in ((i, vi, 1), (j, vj, 1), (i, v[i], -1), (j, v[j], -1)):
            im, tv = parts(x[a], u)
            fit = fit + sgn * ((1 + change) * im + np.asarray(cell_fit.evaluate(
                field, jnp.asarray(r), jnp.asarray(x[a]), jnp.asarray(u), scale, basis,
                q_normal=jnp.asarray(normals[a]))))  # fmt: skip
            true = true + sgn * tv
        rate = q * (nc - 1) / volume[block][r]
        rows.append(np.stack((rate * fit, rate * true, block[r], i), 1))
f, t, c, i = np.concatenate(rows).T
c, i = c.astype(int), i.astype(int)
C = np.stack([np.bincount(c, a, N) for a in (f, t)], 1) / volume.clip(1e-12)[:, None]
unit = None
for name, k in (("expand", 0), ("nose shift", 1), ("stretch", 2), ("axial", 3)):
    w = patch[:, k] if k < 3 else patch[:, 0] + 2 * patch[:, 2]
    s = (C[cells] * w[cells, None]).sum(0)
    unit = unit or abs(s[1])
    print(f"  volume term {name:11s} fit {s[0] / unit:+.3f}  exact {s[1] / unit:+.3f}  "
          f"error {(s[0] - s[1]) / unit:+.3f}   (units: |exact expand|)")
leave = ((v * x).sum(1) > 0) & (rad < 1.02)
mu = x[:, 0] / rad
for lo, hi in ((-1, -0.7), (-0.7, -0.3), (-0.3, 0.1)):
    m = leave[i] & (mu[i] >= lo) & (mu[i] < hi)
    print(f"  leaving the wall, cos {lo:+.1f}..{hi:+.1f}: increment fit/exact {f[m].sum() / t[m].sum():.3f}")
