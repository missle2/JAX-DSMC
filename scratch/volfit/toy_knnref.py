"""Toy C2 (2026-12-01): does the cubic-in-v function class hold the collisional content?

toy_dumps.py: the production per-cell fits give the same virtual collision increment as a DENSE
cubic reference (pooled over seeds and steps) in c10_spec's cut cells -- but both are cubic
polynomials in v.  If the carried value near the wall has collisional structure a cubic cannot
represent, every fit misses it at any occupancy (the specular gap does not move with the grid
or the particle count, and scales with collisionality).  Here a non-parametric reference: per
cut cell and side (ahead / behind of the cell's mean normal), the k-nearest-neighbour mean of
lambda over the pooled nodes (every seed's and step's, lambda minus its per-(seed, step) mean)
in scaled (x, v), against the dense cubic, on the same virtual pairs: the increment ratio per
cell class (kNN / cubic; the kNN's own smoothing bias shrinks with k / pool).

    PYTHONPATH=. python3 scratch/volfit/toy_knnref.py [--seeds 4] [--stride 10] [--k 64 256]
"""

import argparse
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, "scratch/volfit")
import toy_dumps as T  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc import cell_fit  # noqa: E402
from jax_dsmc.ensemble_device import _pair_kernel  # noqa: E402

jax.config.update("jax_enable_x64", True)
SC = np.asarray(T.SCALE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--k", type=int, nargs="+", default=[64, 256])
    args = ap.parse_args()
    gate = T.lab.CASES["spec"]
    cfg, parameter, *_ = T.V.gate_config(gate)
    built = EM.build(cfg, parameter, EM.nominal(cfg, parameter), 1)
    sp = built[2]
    frac = np.asarray(built[0].volume) / T.DX**2
    cells = np.flatnonzero((frac > 0.0) & (frac < 0.999))
    per_seed = []
    for _seed, path in T.lab.seed_files(gate)[: args.seeds]:
        z = T.lab.load(path, ("node_step", "node_x", "node_v", "node_lam"))
        nodes = {"x": z["node_x"].astype(float), "v": z["node_v"].astype(float),
                 "step": z["node_step"], "cell": T.cell_of(z["node_x"])}  # fmt: skip
        nodes["lam"] = T.lab.demeaned(z)
        keep = np.isin(nodes["cell"], cells)
        per_seed.append({k: v[keep] for k, v in nodes.items()})
    pooled = {k: np.concatenate([n[k] for n in per_seed]) for k in per_seed[0]}
    ref, ref_basis = T.reference(cells, pooled)
    # the cells' mean normals (the side rule) and one kd-tree per (cell, side)
    normal = {c: T.radial(pooled["x"][pooled["cell"] == c]).mean(axis=0) for c in cells}
    trees = {}
    for c in cells:
        m = pooled["cell"] == c
        side = np.sum(pooled["v"][m] * normal[c], axis=1) > 0.0
        pts = np.concatenate((pooled["x"][m], pooled["v"][m]), axis=1) / SC
        for s in (True, False):
            if np.sum(side == s) > max(args.k):
                trees[c, s] = (cKDTree(pts[side == s]), pooled["lam"][m][side == s])
    print(f"{gate}: {len(cells)} cut cells, {len(pooled['x'])} pooled nodes, "
          f"{len(trees)} (cell, side) trees", flush=True)  # fmt: skip

    def knn_value(c_arr, x, v, k):
        out = np.full(len(x), np.nan)
        pts = np.concatenate((x, v), axis=1) / SC
        for c in np.unique(c_arr):
            m = c_arr == c
            side = np.sum(v[m] * normal[c], axis=1) > 0.0
            for s in (True, False):
                mm = np.flatnonzero(m)[side == s]
                if len(mm) and (c, s) in trees:
                    tree, lam = trees[c, s]
                    _d, idx = tree.query(pts[mm], k=k)
                    out[mm] = lam[idx].mean(axis=1)
        return out

    sums = {k: np.zeros(len(cells)) for k in [*(f"knn{k}" for k in args.k), "cubic"]}
    key = jax.random.key(1)
    pos = {c: i for i, c in enumerate(cells)}
    for s_i, nodes in enumerate(per_seed):
        for step in range(0, 300, args.stride):
            m = nodes["step"] == step
            cl, x, v = nodes["cell"][m], nodes["x"][m], nodes["v"][m]
            for c in cells:
                mc = np.flatnonzero(cl == c)
                if len(mc) < 2:
                    continue
                key, sub = jax.random.split(key)
                n = len(mc)
                for kk in jax.random.split(sub, T.PARTNERS):
                    kj, kc, ke = jax.random.split(kk, 3)
                    u = np.asarray(jax.random.randint(kj, (n,), 0, n - 1))
                    j = (np.arange(n) + 1 + u) % n
                    vi, vj = v[mc], v[mc][j]
                    q, vi_n, vj_n = jax.vmap(_pair_kernel, in_axes=(0, 0, 0, 0, None))(
                        jnp.asarray(vi), jnp.asarray(vj), jax.random.uniform(kc, (n,)),
                        jax.random.uniform(ke, (n,)), sp)  # fmt: skip
                    q, vi_n, vj_n = np.asarray(q), np.asarray(vi_n), np.asarray(vj_n)
                    xi, xj = x[mc], x[mc][j]
                    allx = np.concatenate((xi, xj, xi, xj))
                    allv = np.concatenate((vi_n, vj_n, vi, vj))
                    nrm = np.concatenate([T.radial(allx)])
                    cidx = np.full(len(allx), pos[c])
                    f = np.asarray(cell_fit.evaluate(ref, jnp.asarray(cidx), jnp.asarray(allx),
                                                     jnp.asarray(allv), T.SCALE, ref_basis,
                                                     q_normal=jnp.asarray(nrm)))  # fmt: skip
                    f4 = f.reshape(4, n)
                    sums["cubic"][pos[c]] += np.sum(q * (f4[0] + f4[1] - f4[2] - f4[3]))
                    for k in args.k:
                        g = knn_value(np.full(len(allx), c), allx, allv, k).reshape(4, n)
                        ok = np.all(np.isfinite(g), axis=0)
                        sums[f"knn{k}"][pos[c]] += np.sum((q * (g[0] + g[1] - g[2] - g[3]))[ok])
        print(f"  seed {s_i} done", flush=True)
    print("class      cells   " + "  ".join(f"{k:>9s}" for k in sums if k != "cubic")
          + "   (increment / dense cubic)")  # fmt: skip
    for lo, hi, name in T.CLASSES:
        m = (frac[cells] > lo) & (frac[cells] <= hi)
        if m.any():
            cols = [np.sum(sums[k][m]) / np.sum(sums["cubic"][m]) for k in sums if k != "cubic"]
            print(f"{name:9s} {m.sum():4d}   " + "  ".join(f"{c:9.3f}" for c in cols))
    np.savez("scratch/volfit/out_toy_knnref.npz", cells=cells, frac=frac[cells], **sums)


if __name__ == "__main__":
    main()
