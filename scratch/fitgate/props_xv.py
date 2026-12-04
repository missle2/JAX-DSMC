"""Property check 2 (2026-12-03): does the backward's collision field resolve the x-v
structure the forward implies next to the wall?

The forward's transport gives v . grad_x lam = -(lt + L* lam): the field's x-slope depends on
v.  The production collision field (cell:cubicv, split ahead / behind) has no x-v monomials,
so per cell side its x-dependence is the same for every velocity and the collision increment
c = F(x, v') - F(x, v) + partner terms does not depend on where in the cell the particle is.
The hits sit at the wall end of their cells.

Per captured step (stride) of a specular dump, on the hit cells' nodes (slims: d < 0.3 m):

* node residual lam - F(x, v) per basis, by wall distance d x side (v . n) x |v_n|: an
  unbiased field has zero mean residual at every d, in particular d < 2 cm where the hit
  queries sit;
* c at the hits' post state (wall point, v_out), split form, per basis with common partners
  and scattering draws; the change of pathwise_x's along-flight part,
  -sum (dc/dt) (dx . v) / |v|^2, against production.

    PYTHONPATH=. python3 scratch/fitgate/props_xv.py --case spec --seeds 8 --stride 3
"""

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
sys.path.insert(0, "scratch/fitlab")
import lab  # noqa: E402
import order_closure as OC  # noqa: E402
import variant_gate as V  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc import cell_fit  # noqa: E402
from jax_dsmc.ensemble_device import _pair_kernel  # noqa: E402

jax.config.update("jax_enable_x64", True)
BASES = {
    "prod": OC.PROD,
    "quadfull": "cell:quadfull:adapt1.5:guard32:align0.9:both",
    "cubic": "cell:cubic:adapt1.5:guard32:align0.9:both",
    # the production polynomial in each node's / query's own wall frame u = (v.n, v.t, v_z),
    # sides by u_n (own normal): the near-wall field's rotation symmetry built in
    "prod_wf": "wf|" + OC.PROD,
}
D_EDGES = np.array([0.0, 0.02, 0.05, 0.1, 0.2, 0.3])
VN3 = np.array([0.0, 300.0, 1200.0, np.inf])
PARTNERS = 32
CMAX, WIDTH, HMAX = OC.CMAX, OC.WIDTH, OC.HMAX


def to_frame(v, n):
    """(v . n, v . t, v_z) with t = (-n_y, n_x): the wall frame of the normal ``n``."""
    return jnp.stack([v[..., 0] * n[..., 0] + v[..., 1] * n[..., 1],
                      v[..., 1] * n[..., 0] - v[..., 0] * n[..., 1], v[..., 2]], axis=-1)


def framed_evaluate(field, c, q_x, q_v, q_normal, scale, basis):
    e1 = jnp.where(jnp.any(q_normal != 0, axis=-1, keepdims=True),
                   jnp.asarray([1.0, 0.0, 0.0]), 0.0)
    return cell_fit.evaluate(field, c, q_x, to_frame(q_v, q_normal), scale, basis, q_normal=e1)


@functools.partial(jax.jit, static_argnames=("basis",))
def step_eval(tx, tv, tl, tvalid, tn, count, hc, hx, hn, hvout, hself, scale, sp, key, basis):
    framed = basis.startswith("wf|")
    if framed:
        basis = basis[3:]
        tv_fit = to_frame(tv, tn)
        tn_fit = jnp.where(tvalid[..., None], jnp.asarray([1.0, 0.0, 0.0]), 0.0)
    else:
        tv_fit, tn_fit = tv, tn
    normal, complex_ = cell_fit.cell_normals(tn_fit, tvalid, 0.9)
    field = cell_fit.fit_split(tx, tv_fit, tvalid, tl, tn_fit, normal, complex_, scale, basis)
    cmax, width = tvalid.shape
    cc = jnp.repeat(jnp.arange(cmax), width)
    if framed:
        ev = functools.partial(framed_evaluate, field, scale=scale, basis=basis)
    else:
        ev0 = functools.partial(cell_fit.evaluate, field, scale=scale, basis=basis)

        def ev(c, q_x, q_v, q_normal):
            return ev0(c=c, q_x=q_x, q_v=q_v, q_normal=q_normal)
    f_nodes = ev(cc, tx.reshape(-1, 2), tv.reshape(-1, 3), tn.reshape(-1, 3))
    resid = tl.reshape(-1) - f_nodes
    h = hc.shape[0]
    kj, kc, ke = jax.random.split(key, 3)
    cnt = jnp.maximum(count[hc], 2)
    u = jax.random.randint(kj, (h, PARTNERS), 0, cnt[:, None] - 1)
    j = jnp.where(hself[:, None] >= 0, (hself[:, None] + 1 + u) % cnt[:, None], u)
    flat = (h * PARTNERS,)
    xj = tx[hc[:, None], j].reshape(*flat, 2)
    vj = tv[hc[:, None], j].reshape(*flat, 3)
    nj = tn[hc[:, None], j].reshape(*flat, 3)
    cf = jnp.repeat(hc, PARTNERS)
    xf = jnp.repeat(hx, PARTNERS, axis=0)
    nf = jnp.repeat(hn, PARTNERS, axis=0)
    vf = jnp.repeat(hvout, PARTNERS, axis=0)
    kernel = jax.vmap(_pair_kernel, in_axes=(0, 0, 0, 0, None))
    q, vi_n, vj_n = kernel(vf, vj, jax.random.uniform(kc, flat), jax.random.uniform(ke, flat), sp)
    own = ev(c=cf, q_x=xf, q_v=vi_n, q_normal=nf) - ev(c=cf, q_x=xf, q_v=vf, q_normal=nf)
    partner = ev(c=cf, q_x=xj, q_v=vj_n, q_normal=nj) - ev(c=cf, q_x=xj, q_v=vj, q_normal=nj)
    c_own = jnp.mean((q * own).reshape(h, PARTNERS), axis=1)
    c_par = jnp.mean((q * partner).reshape(h, PARTNERS), axis=1)
    # the same at the cell's node-mean position (where a cell-uniform field is "right")
    return resid, c_own, c_par


def run(case, seeds, stride, names=None, tag=""):
    bases = {k: BASES[k] for k in (names or BASES)}
    gate = OC.CASES[case]
    cfg, parameter, *_ = V.gate_config(gate if gate in V.NEW_GATES else gate.removesuffix("_m2"))
    built = EM.build(cfg, parameter, EM.nominal(cfg, parameter), 1)
    grid, sp, sim = built[0], built[2], built[3]
    vol, fnum = np.asarray(grid.volume), np.asarray(sim.fnum)
    ny, lo = grid.n[1], np.asarray(grid.lo)
    dx = float((np.asarray(grid.hi) - lo)[0] / grid.n[0])
    key = jax.random.key(11)
    shape = (len(bases), 2, len(VN3) - 1, len(D_EDGES) - 1)
    res_acc = np.zeros((*shape, 3))
    rows = []
    for seed, path in lab.seed_files(gate)[:seeds]:
        t0 = time.time()
        meta = json.loads(path.with_suffix(".json").read_text())
        steps, _window = OC.meta_cfg(meta)
        dt = meta["dt"]
        scale = jnp.asarray(meta["scale"])
        z = np.load(path)
        ns, nsl = z["node_step"], z["node_slot"]
        nx_all, nv_all = z["node_x"].astype(float), z["node_v"].astype(float)
        nl_all, nco_all = lab.demeaned(z), z["node_coll"].astype(float)
        ncell = (np.floor((nx_all[:, 0] - lo[0]) / dx).astype(int) * ny
                 + np.floor((nx_all[:, 1] - lo[1]) / dx).astype(int))  # fmt: skip
        hs, hsl, hcell = z["hit_step"], z["hit_slot"], z["hit_cell"]
        hv_out = z["hit_v"].astype(float)
        hxw = OC.hit_points(z["hit_x"].astype(float), hv_out)
        hn_all = OC.radial(hxw)
        hdx, hcoll = z["hit_dx"], z["hit_coll"].astype(float)
        ci = meta["controls"].index("radius")
        cells_all = np.unique(hcell)
        area = dict(zip(cells_all, OC.slim_area(lo, dx, ny, cells_all), strict=True))
        dpx = {b: 0.0 for b in bases}
        cmp_ = np.zeros(4)  # sum c_prod_mine, sum node c (backward), hits, sum along weight
        for step in range(0, steps, stride):
            hm = np.flatnonzero(hs == step)
            if not len(hm):
                continue
            nm = np.flatnonzero(ns == step)
            cells = np.unique(hcell[hm])[:CMAX]
            pos = {c: i for i, c in enumerate(cells)}
            idx = np.zeros((CMAX, WIDTH), int)
            valid = np.zeros((CMAX, WIDTH), bool)
            count = np.zeros(CMAX, int)
            rank_of = {}
            for c in cells:
                g = nm[ncell[nm] == c][:WIDTH]
                i = pos[c]
                idx[i, : len(g)] = g
                valid[i, : len(g)] = True
                count[i] = len(g)
                for r_, s_ in enumerate(nsl[g]):
                    rank_of[c, s_] = r_
            hm = hm[np.isin(hcell[hm], cells)][:HMAX]
            hc = np.array([pos[c] for c in hcell[hm]], dtype=int)
            ok = count[hc] >= 2
            hm, hc = hm[ok], hc[ok]
            if not len(hm):
                continue
            hself = np.array([rank_of.get((c, s_), -1)
                              for c, s_ in zip(hcell[hm], hsl[hm], strict=True)])  # fmt: skip
            tx = nx_all[idx]
            tn = np.where(valid[..., None], OC.radial(tx.reshape(-1, 2)).reshape(CMAX, WIDTH, 3),
                          0.0)  # fmt: skip
            kc_n = np.array([fnum[c] * dt * (count[pos[c]] * vol[c] / max(area[c], 1e-9) - 1.0)
                             / vol[c] for c in cells])  # fmt: skip
            key, sub = jax.random.split(key)
            hmp = OC.pad(hm, HMAX)
            args = (jnp.asarray(tx), jnp.asarray(nv_all[idx]), jnp.asarray(nl_all[idx]),
                    jnp.asarray(valid), jnp.asarray(tn), jnp.asarray(count),
                    jnp.asarray(OC.pad(hc, HMAX)), jnp.asarray(hxw[hmp]),
                    jnp.asarray(hn_all[hmp]), jnp.asarray(hv_out[hmp]),
                    jnp.asarray(OC.pad(hself, HMAX)), scale, sp, sub)  # fmt: skip
            nh = len(hm)
            kh = kc_n[hc]
            vout = hv_out[hm]
            v2 = np.sum(vout[:, :2] ** 2, axis=1)
            along = np.sum(vout[:, :2] * hdx[ci, hm], axis=1) / v2
            # node geometry for the residual bins
            fx = tx.reshape(-1, 2)
            fv = nv_all[idx].reshape(-1, 3)
            fvalid = valid.reshape(-1)
            d = np.linalg.norm(fx - lab.CENTRE, axis=1) - lab.RADIUS
            vn = np.sum(fv[:, :2] * tn.reshape(-1, 3)[:, :2], axis=1)
            side = (vn > 0).astype(int)
            bv = np.clip(np.digitize(np.abs(vn), VN3) - 1, 0, len(VN3) - 2)
            bd = np.clip(np.digitize(d, D_EDGES) - 1, 0, len(D_EDGES) - 2)
            c_by = {}
            for ib, (name, basis) in enumerate(bases.items()):
                resid, c_own, c_par = (np.asarray(a) for a in step_eval(*args, basis=basis))
                r = resid[fvalid]
                np.add.at(res_acc[ib], (side[fvalid], bv[fvalid], bd[fvalid]),
                          np.stack((np.ones(len(r)), r, r * r), 1))
                c_by[name] = kh * (c_own[:nh] + c_par[:nh])
            for name in bases:
                dc = c_by[name] - c_by["prod"]
                dpx[name] += -stride * np.sum((dc / dt) * along)
            cmp_ += [np.sum(c_by["prod"]), np.sum(hcoll[hm]), nh,
                     -stride * np.sum((c_by["prod"] / dt) * along)]
        rows.append({"seed": seed, "dpx": dpx, "cmp": cmp_.tolist(),
                     "px_prod": meta["production"]["radius"]["terms"][lab.BASE_VARIANT]
                     ["pathwise_x"]})  # fmt: skip
        print(f"  {case} s{seed}: c_hit prod mine/backward {cmp_[0] / cmp_[1]:.3f}; along c-part "
              f"(mine, prod basis) {cmp_[3]:+.4f}; d_px " + " ".join(
                  f"{k} {v:+.4f}" for k, v in dpx.items()) + f"  {time.time() - t0:.0f}s",
              flush=True)  # fmt: skip
    out = OC.OUT / f"props_xv_{case}{tag}.json"
    out.write_text(json.dumps({"rows": rows, "res": res_acc.tolist(), "bases": list(bases),
                               "d_edges": D_EDGES.tolist(), "vn": VN3.tolist()}))
    report(case, tag)


def report(case, tag=""):
    o = json.loads((OC.OUT / f"props_xv_{case}{tag}.json").read_text())
    res = np.array(o["res"])
    for ib, name in enumerate(o["bases"]):
        print(f"[{case}] basis {name}: mean node residual (1e-7) +- se by d (cols) | side, |v_n|")
        for s, sname in enumerate(("behind", "ahead")):
            for b in range(len(VN3) - 1):
                cells = []
                for k in range(len(D_EDGES) - 1):
                    n, s1, s2 = res[ib, s, b, k]
                    m = s1 / max(n, 1)
                    se = np.sqrt(max(s2 / max(n, 1) - m * m, 0) / max(n, 1))
                    cells.append(f"{m * 1e7:+7.3f}+-{se * 1e7:5.3f}({int(n):6d})")
                print(f"  {sname:6s} |vn|<{VN3[b + 1]:6.0f} " + " ".join(cells))
    rows = o["rows"]
    for name in o["bases"]:
        x = np.array([r["dpx"][name] for r in rows])
        print(f"  d_px radius {name}: {x.mean():+.4f} +- {x.std(ddof=1) / len(x) ** .5:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="spec")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--bases", nargs="+", default=None, help=f"subset of {list(BASES)}")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.report:
        report(a.case, a.tag)
    else:
        run(a.case, a.seeds, a.stride, a.bases, a.tag)


if __name__ == "__main__":
    main()
