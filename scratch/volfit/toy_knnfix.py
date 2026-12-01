"""Toy D (2026-12-01): does a kNN fit over the pooled block rescue the sparse cells?

toy_fit.py / volume_gate on c10_spec_f16: in a sparse cell the production per-cell fit (cubicv,
adapt1.5, guard32) caps or guards the order away and the virtual collision increment collapses
(exactly zero for a plane: momentum conservation) or turns arbitrary.  The proposed fix: the
cells with too few nodes answer their queries with the per-query k-nearest local quadratic
(``ensemble_device.field_query``, the old default fit) over the (2 r + 1)^D block of cells
around them (``pooled_tables``) -- kNN only on those few cells' queries.

Here, with the production code: blocks of 3^D cells, ``N`` nodes per cell (a known value field
Lambda(x, v) with x-dependence, node noise), the centre cell's nodes and ``PARTNERS`` virtual
partners each among the centre cell's other nodes (as ``_partner_pass``); the increment
sum q [F(v_i') + F(v_j') - F(v_i) - F(v_j)] under:

* production: the centre cell's own per-cell fit;
* pool1: the per-cell polynomial over the block (tricube-weighted, the basis' ``pool1``);
* knn<k>: the per-query k-nearest quadratic over the block;

over the exact one (Lambda itself), per N, in 2-D and 3-D.

    PYTHONPATH=. python3 scratch/volfit/toy_knnfix.py [--dim 2 3] [--noise 0.3]
"""

import argparse
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
import variant_gate as V  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc import cell_fit  # noqa: E402
from jax_dsmc.ensemble_device import _pair_kernel, field_query  # noqa: E402

jax.config.update("jax_enable_x64", True)
V_REF = 238.49840532777446
DX = 0.5
PARTNERS = 8
ANISO = (1.0, 0.45, 0.65)  # thermal spread per axis (times ``thermal``)
DRIFT = (-4.0, 1.0, 0.0)  # drift in V_REF
PROD = "cell:cubicv:adapt1.5:guard32"
POOL = "cell:cubicv:adapt1.5:guard32:pool1"


def lam_true(x, v):
    """Linear (carries nothing), anisotropic quadratic and cubic in v, with x-dependence."""
    w = v / V_REF
    xs = x / DX
    return (0.3 * w[..., 0] - 0.2 * w[..., 1] + 0.5 * xs[..., 0]
            + (0.05 + 0.02 * xs[..., 0]) * (w[..., 0] ** 2 - w[..., 1] ** 2)
            + 0.04 * w[..., 0] * w[..., 1] + 0.004 * w[..., 0] ** 3
            + 0.003 * w[..., 0] * jnp.sum(w * w, axis=-1))  # fmt: skip


def block(key, n_blocks, n_per, dim, noise, thermal):
    """Nodes of ``n_blocks`` blocks of 3^D cells: ``(x, v, val, centre)`` with shapes
    ``(B, 3^D N, .)``; ``centre`` marks the middle cell's nodes (cell [0, DX)^D)."""
    nb = 3**dim
    kx, kv, kn = jax.random.split(key, 3)
    offs = jnp.stack(jnp.meshgrid(*[jnp.arange(-1, 2)] * dim, indexing="ij"), -1).reshape(nb, dim)
    u = jax.random.uniform(kx, (n_blocks, nb, n_per, dim))
    x = ((offs[None, :, None, :] + u) * DX).reshape(n_blocks, nb * n_per, dim)
    # a NON-equilibrium gas (an isotropic Maxwellian is stationary under collisions: its
    # expected increment of any field is zero): anisotropic and drifting, as the near-wall beam
    v = (jax.random.normal(kv, (n_blocks, nb * n_per, 3)) * jnp.asarray(ANISO) * thermal
         + jnp.asarray(DRIFT)) * V_REF  # fmt: skip
    val = lam_true(x, v) + noise * jax.random.normal(kn, (n_blocks, nb * n_per))
    centre = jnp.broadcast_to(jnp.all(offs == 0, axis=1)[:, None], (nb, n_per)).reshape(-1)
    return x, v, val, centre


def run(dim, n_per, noise, thermal, sp, ks, n_blocks=256, seed=0):
    key = jax.random.key(seed)
    kb, kp = jax.random.split(key)
    x, v, val, centre = block(kb, n_blocks, n_per, dim, noise, thermal)
    scale = jnp.asarray([DX] * dim + [V_REF] * 3)
    ci = np.flatnonzero(np.asarray(centre))  # the centre cell's node columns
    cx, cv, cval = x[:, ci], v[:, ci], val[:, ci]
    valid_c = jnp.ones(cx.shape[:2], bool)
    prod = cell_fit.fit(cx, cv, valid_c, cval, scale, PROD)
    own = {"own_x": cx, "own_valid": valid_c}
    pool = cell_fit.fit(x, v, jnp.ones(x.shape[:2], bool), val, scale, POOL, **own)
    b_of = jnp.repeat(jnp.arange(n_blocks), n_per)
    qx, qv = cx.reshape(-1, dim), cv.reshape(-1, 3)
    sums = {n: 0.0 for n in ("exact", "production", "pool1", *(f"knn{k}" for k in ks))}

    def values(name, xq, vq):
        if name == "exact":
            return lam_true(xq, vq)
        if name == "production":
            return cell_fit.evaluate(prod, b_of, xq, vq, scale, PROD)
        if name == "pool1":
            return cell_fit.evaluate(pool, b_of, xq, vq, scale, POOL)
        k = int(name[3:])
        return field_query(x[b_of], v[b_of], jnp.ones((len(b_of), x.shape[1]), bool), val[b_of],
                           xq, vq, scale, min(k, x.shape[1]))[0]  # fmt: skip

    n = qx.shape[0]
    rank = jnp.arange(n) % n_per
    base = {name: values(name, qx, qv) for name in sums}
    for kk in jax.random.split(kp, PARTNERS):
        kj, kc, ke = jax.random.split(kk, 3)
        u = jax.random.randint(kj, (n,), 0, n_per - 1)
        j = b_of * n_per + (rank + 1 + u) % n_per
        q, vi_n, vj_n = jax.vmap(_pair_kernel, in_axes=(0, 0, 0, 0, None))(
            qv, qv[j], jax.random.uniform(kc, (n,)), jax.random.uniform(ke, (n,)), sp
        )
        for name in sums:
            fi, fj = values(name, qx, vi_n), values(name, qx[j], vj_n)
            sums[name] += float(jnp.sum(q * (fi + fj - base[name] - base[name][j])))
    return {name: s / sums["exact"] for name, s in sums.items() if name != "exact"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--noise", type=float, default=0.3)
    ap.add_argument("--k", type=int, nargs="+", default=[32, 64])
    args = ap.parse_args()
    cfg, parameter, *_ = V.gate_config("c10_spec")
    sp = EM.build(cfg, parameter, EM.nominal(cfg, parameter), 1)[2]
    for dim in args.dim:
        print(f"--- {dim}-D, node noise {args.noise}: increment / exact (blocks of 3^{dim} cells)")
        names = ("production", "pool1", *(f"knn{k}" for k in args.k))
        print("   N  " + "  ".join(f"{n:>11s}" for n in names))
        for n_per in (6, 10, 16, 24, 40, 64):
            if dim == 3 and n_per > 40:
                continue
            r = run(dim, n_per, args.noise, 3.0, sp, args.k, n_blocks=256 if dim == 2 else 96)
            print(f"  {n_per:3d} " + "  ".join(f"{r[n]:11.3f}" for n in names), flush=True)


if __name__ == "__main__":
    main()
