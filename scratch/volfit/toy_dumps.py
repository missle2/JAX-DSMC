"""Toy C (2026-11-30): the collision increment's attenuation on the real field, from the dumps.

toy_fit.py: under the production per-cell basis (cubicv, adapt1.5, guard32, split at v.n = 0)
a cell side with fewer than ~21 nodes is fitted as a plane, whose virtual collision increment is
exactly zero (a collision conserves momentum); c10_spec's corner cut cells (0.1-0.3 full) hold
~22 nodes, ~11 per side.  Here the real carried value near the body (the c10_spec dumps' nodes
within 0.3 m of the wall: x, v, lambda per step) per cut cell:

* a dense reference Lambda_ref per cell and side (ahead / behind of the cell's mean normal): the
  production polynomial fitted to every seed's and step's nodes pooled (lambda minus its
  per-(seed, step) mean), no adapt / guard -- tens of thousands of nodes per fit;
* per (seed, step), the production split fit of that step's own nodes (and variants), and the
  virtual collision increment sum q [F(v_i') + F(v_j') - F(v_i) - F(v_j)] over every node and
  ``PARTNERS`` partners in the cell, with F the step's fit and with Lambda_ref (the same pairs
  and scatterings): their ratio per cell class.

    PYTHONPATH=. python3 scratch/volfit/toy_dumps.py [--seeds 8] [--steps 300] [--case spec]
"""

import argparse
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
sys.path.insert(0, "scratch/fitlab")
import lab  # noqa: E402
import variant_gate as V  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc import cell_fit  # noqa: E402
from jax_dsmc.ensemble_device import _pair_kernel  # noqa: E402

jax.config.update("jax_enable_x64", True)
DX = 0.5
SCALE = jnp.asarray([DX, DX, lab.V_REF, lab.V_REF, lab.V_REF])
PARTNERS = 8
REF_MAX = 20000  # nodes per cell in the pooled reference
STEP_MAX = 384  # nodes per cell and step (the densest cut cell holds ~280)
PROD = "cell:cubicv:adapt1.5:guard32:align0.9:both"
VARIANTS = {
    "production": PROD,
    "no adapt": "cell:cubicv:guard32:align0.9:both",
    "no guard": "cell:cubicv:adapt1.5:align0.9:both",
    "neither": "cell:cubicv:align0.9:both",
    "pool1": PROD + ":pool1",
}
CLASSES = ((0.0, 0.1, "sliver"), (0.1, 0.3, "corner"), (0.3, 0.6, "half-"), (0.6, 0.999, "half+"))


def cell_of(x):
    return np.floor((x[:, 0] + 10.0) / DX).astype(int) * 20 + np.floor(x[:, 1] / DX).astype(int)


def table(groups, width):
    """``(C, P)`` padded node tables of index groups."""
    idx = np.zeros((len(groups), width), int)
    valid = np.zeros((len(groups), width), bool)
    for c, g in enumerate(groups):
        g = g[:width]
        idx[c, : len(g)] = g
        valid[c, : len(g)] = True
    return idx, valid


def radial(x):
    r = x - lab.CENTRE
    n = np.zeros((len(x), 3))
    n[:, :2] = r / np.linalg.norm(r, axis=1, keepdims=True)
    return n


def reference(cells, nodes):
    """Per cell: the pooled ``SplitField`` of every node in it (no adapt / guard)."""
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(nodes["cell"] == c) for c in cells]
    groups = [rng.permutation(g)[:REF_MAX] for g in groups]
    idx, valid = table(groups, REF_MAX)
    x, v, lam = nodes["x"][idx], nodes["v"][idx], nodes["lam"][idx]
    nn = jnp.asarray(np.where(valid[..., None], radial(nodes["x"][idx].reshape(-1, 2))
                              .reshape(*idx.shape, 3), 0.0))  # fmt: skip
    normal, complex_ = cell_fit.cell_normals(nn, jnp.asarray(valid), 0.9)
    basis = "cell:cubicv:align0.9:both"
    return cell_fit.fit_split(jnp.asarray(x), jnp.asarray(v), jnp.asarray(valid), jnp.asarray(lam),
                              nn, normal, complex_, SCALE, basis), basis  # fmt: skip


def step_increments(step_nodes, cells, ref, ref_basis, sp, key):
    """Per cell ``(C,)`` the increment sums under every variant's step fit and the reference."""
    groups = [np.flatnonzero(step_nodes["cell"] == c) for c in cells]
    idx, valid = table(groups, STEP_MAX)  # a fixed width: one compilation
    xs, vs, ls = step_nodes["x"], step_nodes["v"], step_nodes["lam"]
    nn_all = radial(xs)
    tx, tv, tl = jnp.asarray(xs[idx]), jnp.asarray(vs[idx]), jnp.asarray(ls[idx])
    tvalid = jnp.asarray(valid)
    tn = jnp.asarray(np.where(valid[..., None], nn_all[idx], 0.0))
    normal, complex_ = cell_fit.cell_normals(tn, tvalid, 0.9)
    # the queries: every valid node, PARTNERS partners among the other nodes of its cell
    c_of, r_of = np.nonzero(valid)
    count = valid.sum(axis=1)
    q_ok = count[c_of] >= 2
    c_of, r_of = c_of[q_ok], r_of[q_ok]
    if len(c_of) == 0:
        return None
    i_slot = idx[c_of, r_of]
    out = {name: np.zeros(len(cells)) for name in (*VARIANTS, "reference")}
    fields = {}
    for name, basis in VARIANTS.items():
        if "pool" in basis:  # a pooled fit needs the lattice: approximated by no pool here
            continue
        fields[name] = (cell_fit.fit_split(tx, tv, tvalid, tl, tn, normal, complex_, SCALE, basis),
                        basis)  # fmt: skip
    ci = jnp.asarray(c_of)
    xi, vi, ni = jnp.asarray(xs[i_slot]), jnp.asarray(vs[i_slot]), jnp.asarray(nn_all[i_slot])
    node_vals = {n: cell_fit.evaluate(f, ci, xi, vi, SCALE, b, q_normal=ni)
                 for n, (f, b) in fields.items()}  # fmt: skip
    node_ref = cell_fit.evaluate(ref, jnp.asarray(cells_index(cells, cells)[c_of]), xi, vi, SCALE,
                                 ref_basis, q_normal=ni)  # fmt: skip
    for k in jax.random.split(key, PARTNERS):
        kj, kc, ke = jax.random.split(k, 3)
        u = np.asarray(jax.random.randint(kj, (len(c_of),), 0, np.maximum(count[c_of] - 1, 1)))
        r_j = (r_of + 1 + u) % count[c_of]
        j_slot = idx[c_of, r_j]
        xj, vj, nj = jnp.asarray(xs[j_slot]), jnp.asarray(vs[j_slot]), jnp.asarray(nn_all[j_slot])
        q, vi_n, vj_n = jax.vmap(_pair_kernel, in_axes=(0, 0, 0, 0, None))(
            vi, vj, jax.random.uniform(kc, (len(c_of),)), jax.random.uniform(ke, (len(c_of),)), sp
        )
        for name, (f, b) in fields.items():
            fi = cell_fit.evaluate(f, ci, xi, vi_n, SCALE, b, q_normal=ni)
            fj = cell_fit.evaluate(f, ci, xj, vj_n, SCALE, b, q_normal=nj)
            fj0 = cell_fit.evaluate(f, ci, xj, vj, SCALE, b, q_normal=nj)
            four = fi + fj - node_vals[name] - fj0
            out[name] += np.bincount(c_of, weights=np.asarray(q * four), minlength=len(cells))
        cr = jnp.asarray(cells_index(cells, cells)[c_of])
        fi = cell_fit.evaluate(ref, cr, xi, vi_n, SCALE, ref_basis, q_normal=ni)
        fj = cell_fit.evaluate(ref, cr, xj, vj_n, SCALE, ref_basis, q_normal=nj)
        fj0 = cell_fit.evaluate(ref, cr, xj, vj, SCALE, ref_basis, q_normal=nj)
        four = fi + fj - node_ref - fj0
        out["reference"] += np.bincount(c_of, weights=np.asarray(q * four), minlength=len(cells))
    return out


def cells_index(cells, _same):
    return np.arange(len(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="spec")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--stride", type=int, default=3, help="every stride-th step")
    args = ap.parse_args()
    gate = lab.CASES[args.case]
    cfg, parameter, *_ = V.gate_config(gate.removesuffix("_m2") if gate.endswith("_m2") else gate)
    built = EM.build(cfg, parameter, EM.nominal(cfg, parameter), 1)
    sp = built[2]
    frac = np.asarray(built[0].volume) / DX**2
    cells = np.flatnonzero((frac > 0.0) & (frac < 0.999))
    per_seed = []
    for _seed, path in lab.seed_files(gate)[: args.seeds]:
        z = lab.load(path, ("node_step", "node_x", "node_v", "node_lam"))
        nodes = {"x": z["node_x"].astype(float), "v": z["node_v"].astype(float),
                 "step": z["node_step"], "cell": cell_of(z["node_x"])}  # fmt: skip
        nodes["lam"] = lab.demeaned(z)
        keep = np.isin(nodes["cell"], cells)  # the cut cells' nodes only (memory)
        per_seed.append({k: v[keep] for k, v in nodes.items()})
        del z
    pooled = {k: np.concatenate([n[k] for n in per_seed]) for k in per_seed[0]}
    ref, ref_basis = reference(cells, pooled)
    print(f"{gate}: {len(cells)} cut cells, reference from {len(pooled['x'])} nodes", flush=True)
    totals = {}
    key = jax.random.key(0)
    for s, nodes in enumerate(per_seed):
        for step in range(0, args.steps, args.stride):
            m = nodes["step"] == step
            sn = {k: v[m] for k, v in nodes.items()}
            key, sub = jax.random.split(key)
            out = step_increments(sn, cells, ref, ref_basis, sp, sub)
            if out is None:
                continue
            for k, v in out.items():
                totals[k] = totals.get(k, 0.0) + v
        print(f"  seed {s} done", flush=True)
    ref_tot = totals["reference"]
    print("class      cells   " + "  ".join(f"{n:>11s}" for n in VARIANTS if n in totals)
          + "   (increment / reference)")  # fmt: skip
    for lo, hi, name in CLASSES:
        m = (frac[cells] > lo) & (frac[cells] <= hi)
        if not m.any():
            continue
        cols = [np.sum(totals[n][m]) / np.sum(ref_tot[m]) for n in VARIANTS if n in totals]
        print(f"{name:9s} {m.sum():4d}   " + "  ".join(f"{c:11.3f}" for c in cols))
    np.savez("scratch/volfit/out_toy_dumps.npz", cells=cells, frac=frac[cells],
             **{k.replace(" ", "_"): v for k, v in totals.items()})  # fmt: skip


if __name__ == "__main__":
    main()
