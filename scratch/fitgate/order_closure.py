"""Wall-consistent collision increment at specular hits (2026-12-01): closure on the dumps.

order_fitfree.py: the backward's per-slot collision increment c = dt L* lam jumps across
v . n = 0 at the wall (matched in position, v_t, v_z, step: +0.021..0.026e-6 at M3 Kn0.2,
+0.014e-6 at M10), while the forward's specular identity lam(x_w, v) = lam(x_w, R v) + r(v)
(v . n < 0: the particle hits at once, tallies r, continues as R v) makes it continuous (r -> 0
at grazing).  The split fits (ahead / behind of the wall, independent polynomials) disagree at
v . n = 0, and the order term's 1 / (|v_n| dt) weight turns that offset into most of its value.

Here, per captured step (``--stride``) of each specular dump, the production split field
(cell:cubicv:adapt1.5:guard32:align0.9:both) refitted to the step's nodes in the hit cells (the
slims: nodes within 0.3 m of the wall) and, at every hit's wall point x_w with v_in / v_out =
R v_in, the virtual collision increment over ``PARTNERS`` partners of its cell (common partner
and scattering draws for v_in and v_out):

* split: c(v) = k_c mean_j q [F(x_w, v') + F(x_j, v_j') - F(x_w, v) - F(x_j, v_j)] -- the
  backward's c at the hit point (its order term fits the per-slot c of the nodes instead; the
  run's own order term, in the metadata, checks the two agree);
* wall: F(x_w, .) replaced by Lambda(u) = F_ahead(x_w, u) for u . n >= 0, F_ahead(x_w, R u) +
  r(u) for u . n < 0 -- one field at the wall, continuous at grazing (the leaving side as
  reference); ``wallB`` the same with the approaching side as reference;

k_c = fnum dt (N_c - 1) / V_c (NTC: the backward's per-particle attempt rate over sigma_max),
N_c from the slim's density.  Per control (radius, cos 2 theta):

* order = -sum_hits (c(v_in) - c(v_out)) w / (|v_n| dt) under split / wall / wallB;
* pathwise_x's along-flight part at the hits (-(lt + c / dt) / |v|^2 along v_out, against the
  hit tangent dx): its change with the hit's c split -> wall.

Also the identity residual F_behind(x_w, v_in) - F_ahead(x_w, R v_in) - r(v_in) by |v_n|, and
the reproduction check of the backward's own c (node_coll) by v_n bin near the wall.

    PYTHONPATH=. python3 scratch/fitgate/order_closure.py --cases M3 spec [--stride 3]
    PYTHONPATH=. python3 scratch/fitgate/order_closure.py --report
"""

import argparse
import ast
import functools
import json
import re
import sys
import time
from pathlib import Path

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
PROD = "cell:cubicv:adapt1.5:guard32:align0.9:both"
PARTNERS = 32
CMAX, WIDTH, HMAX, NMAX = 96, 256, 512, 512  # cells, nodes per cell, hits, check nodes / step
D_SLIM = 0.3
VN_EDGES = np.array([0.0, 30.0, 75.0, 150.0, 300.0, 600.0, 1200.0, np.inf])
OUT = Path("scratch/fitgate/out")
# specular dumps with node_coll and both sides (cache_slim): case -> gate
CASES = {
    "M3": "c10_spec_M3_kn02", "spec": "c10_spec", "spec_h1000": "c10_spec_h1000",
    "kn2": "c10_spec_kn2", "kn10": "c10_spec_kn10", "dt2": "c10_spec_dt2",
    "2dt": "c10_spec_2dt", "dt2_h600": "c10_spec_dt2_h600", "2dt_h150": "c10_spec_2dt_h150",
    "m03": "c03_spec_m2", "m25": "c25_spec_m2",
}  # fmt: skip
CONTROLS = ("radius", "mode2")


def meta_cfg(meta):
    cfg = meta["config"]
    if isinstance(cfg, dict):
        return int(cfg["steps"]), int(cfg["window"])
    steps = int(re.search(r"'steps': (\d+)", cfg).group(1))
    window = int(re.search(r"'window': (\d+)", cfg).group(1))
    return steps, window


def hit_points(hit_x, hit_v):
    """Wall points of the hits: back along the outgoing flight to the circle."""
    p0 = hit_x - lab.CENTRE
    d = -hit_v[:, :2]
    a = np.sum(d * d, axis=1)
    b = 2.0 * np.sum(p0 * d, axis=1)
    c = np.sum(p0 * p0, axis=1) - lab.RADIUS**2
    t = (-b - np.sqrt(np.maximum(b * b - 4.0 * a * c, 0.0))) / (2.0 * a)
    return p0 + np.maximum(t, 0.0)[:, None] * d + lab.CENTRE


def radial(x):
    r = x - lab.CENTRE
    n = np.zeros((len(x), 3))
    n[:, :2] = r / np.linalg.norm(r, axis=1, keepdims=True)
    return n


def slim_area(grid_lo, dx, ny, cells):
    """Gas area of each cell within D_SLIM of the circle (the slim's band)."""
    g = (np.arange(40) + 0.5) / 40
    out = np.zeros(len(cells))
    for i, c in enumerate(cells):
        ix, iy = divmod(int(c), ny)
        xx, yy = np.meshgrid(grid_lo[0] + (ix + g) * dx, grid_lo[1] + (iy + g) * dx)
        d = np.hypot(xx - lab.CENTRE[0], yy - lab.CENTRE[1]) - lab.RADIUS
        out[i] = np.mean((d > 0) & (d < D_SLIM)) * dx * dx
    return out


def reflect(v, n):
    return v - 2.0 * jnp.sum(v * n, axis=-1, keepdims=True) * n


def r_of(u, n, a):
    """The tally of an immediate hit with incoming ``u`` (objective units, drag along x)."""
    return a * 2.0 * jnp.sum(u * n, axis=-1) * n[..., 0]


def lam_wall(field, c, x, u, n, a, scale, ref):
    """One field at the wall: the reference side's fit, the other side through the identity
    lam(x_w, u) = lam(x_w, R u) + r(u) (u . n < 0)."""
    un = jnp.sum(u * n, axis=-1)
    if ref == "ahead":
        mirror = un < 0.0
        uq = jnp.where(mirror[:, None], reflect(u, n), u)
        f = cell_fit.evaluate(field, c, x, uq, scale, PROD, q_normal=n)
        return f + jnp.where(mirror, r_of(u, n, a), 0.0)
    mirror = un >= 0.0
    uq = jnp.where(mirror[:, None], reflect(u, n), u)
    f = cell_fit.evaluate(field, c, x, uq, scale, PROD, q_normal=n)
    return f - jnp.where(mirror, r_of(uq, n, a), 0.0)


@jax.jit
def step_terms(tx, tv, tl, tvalid, tn, count, hc, hx, hn, hvin, hself, nc, nx, nv, nn, nself,
               a, scale, sp, key):  # fmt: skip
    """Per hit ``(mean q four)`` for v_in / v_out under split / wall / wallB, the identity
    residual, and per check node its split ``mean q four``."""
    normal, complex_ = cell_fit.cell_normals(tn, tvalid, 0.9)
    field = cell_fit.fit_split(tx, tv, tvalid, tl, tn, normal, complex_, scale, PROD)
    h = hc.shape[0]
    hvout = reflect(hvin, hn)
    kj, kc, ke, kn = jax.random.split(key, 4)
    cnt = jnp.maximum(count[hc], 2)
    # partners: uniform among the cell's other nodes (the hit's own node skipped)
    u = jax.random.randint(kj, (h, PARTNERS), 0, cnt[:, None] - 1)
    j = jnp.where(hself[:, None] >= 0, (hself[:, None] + 1 + u) % cnt[:, None], u)
    xj, vj, nj = tx[hc[:, None], j], tv[hc[:, None], j], tn[hc[:, None], j]
    uc = jax.random.uniform(kc, (h, PARTNERS))
    ue = jax.random.uniform(ke, (h, PARTNERS))
    flat = (h * PARTNERS,)
    cf = jnp.repeat(hc, PARTNERS)
    xf = jnp.repeat(hx, PARTNERS, axis=0)
    nf = jnp.repeat(hn, PARTNERS, axis=0)
    xj, vj, nj = xj.reshape(*flat, 2), vj.reshape(*flat, 3), nj.reshape(*flat, 3)
    kernel = jax.vmap(_pair_kernel, in_axes=(0, 0, 0, 0, None))
    ev = functools.partial(cell_fit.evaluate, field, scale=scale, basis=PROD)
    fj0 = ev(c=cf, q_x=xj, q_v=vj, q_normal=nj)
    out = {}
    for name, v0 in (("in", hvin), ("out", hvout)):
        vf = jnp.repeat(v0, PARTNERS, axis=0)
        q, vi_n, vj_n = kernel(vf, vj, uc.reshape(flat), ue.reshape(flat), sp)
        fj = ev(c=cf, q_x=xj, q_v=vj_n, q_normal=nj)
        partner = fj - fj0
        split = ev(c=cf, q_x=xf, q_v=vi_n, q_normal=nf) - ev(c=cf, q_x=xf, q_v=vf, q_normal=nf)
        out[f"split_{name}"] = jnp.mean((q * (split + partner)).reshape(h, PARTNERS), axis=1)
        for ref, tag in (("ahead", "wall"), ("behind", "wallB")):
            lw = functools.partial(lam_wall, field, cf, xf, n=nf, a=a, scale=scale, ref=ref)
            wall = lw(u=vi_n) - lw(u=vf)
            out[f"{tag}_{name}"] = jnp.mean((q * (wall + partner)).reshape(h, PARTNERS), axis=1)
    # the identity residual at the wall point: behind(v_in) - ahead(R v_in) - r(v_in)
    f_in = cell_fit.evaluate(field, hc, hx, hvin, scale, PROD, q_normal=hn)
    f_out = cell_fit.evaluate(field, hc, hx, hvout, scale, PROD, q_normal=hn)
    out["resid"] = f_in - f_out - r_of(hvin, hn, a)
    out["r"] = r_of(hvin, hn, a)
    # the check nodes: their own split increment (the backward's c up to k_c)
    m = nc.shape[0]
    cn = jnp.maximum(count[nc], 2)
    u = jax.random.randint(kn, (m, PARTNERS), 0, cn[:, None] - 1)
    j = (nself[:, None] + 1 + u) % cn[:, None]
    xj, vj, nj = tx[nc[:, None], j], tv[nc[:, None], j], tn[nc[:, None], j]
    flat = (m * PARTNERS,)
    xj, vj, nj = xj.reshape(*flat, 2), vj.reshape(*flat, 3), nj.reshape(*flat, 3)
    cf = jnp.repeat(nc, PARTNERS)
    vf = jnp.repeat(nv, PARTNERS, axis=0)
    xf = jnp.repeat(nx, PARTNERS, axis=0)
    nf = jnp.repeat(nn, PARTNERS, axis=0)
    kc2, ke2 = jax.random.split(kn)
    q, vi_n, vj_n = kernel(vf, vj, jax.random.uniform(kc2, flat), jax.random.uniform(ke2, flat), sp)
    four = (ev(c=cf, q_x=xf, q_v=vi_n, q_normal=nf) + ev(c=cf, q_x=xj, q_v=vj_n, q_normal=nj)
            - ev(c=cf, q_x=xf, q_v=vf, q_normal=nf) - ev(c=cf, q_x=xj, q_v=vj, q_normal=nj))  # fmt: skip
    out["node"] = jnp.mean((q * four).reshape(m, PARTNERS), axis=1)
    return out


def pad(a, n, fill=0):
    out = np.full((n, *a.shape[1:]), fill, dtype=a.dtype)
    out[: min(len(a), n)] = a[:n]
    return out


def run_case(case, stride, seeds, perhit=False):
    gate = CASES[case]
    cfg, parameter, *_ = V.gate_config(gate if gate in V.NEW_GATES else gate.removesuffix("_m2"))
    built = EM.build(cfg, parameter, EM.nominal(cfg, parameter), 1)
    grid, sp, sim = built[0], built[2], built[3]
    vol = np.asarray(grid.volume)
    fnum = np.asarray(sim.fnum)
    ny = grid.n[1]
    lo = np.asarray(grid.lo)
    dx = float((np.asarray(grid.hi) - lo)[0] / grid.n[0])
    rows = []
    key = jax.random.key(7)
    overflow = 0
    hits = {k: [] for k in ("seed", "hit", "split_in", "split_out", "wall_in", "wall_out")}
    for seed, path in lab.seed_files(gate)[:seeds]:
        t0 = time.time()
        meta = json.loads(path.with_suffix(".json").read_text())
        steps, window = meta_cfg(meta)
        dt = meta["dt"]
        scale = jnp.asarray(meta["scale"])
        prod = meta["production"]
        prod = ast.literal_eval(prod) if isinstance(prod, str) else prod
        z = np.load(path)
        ns, nsl = z["node_step"], z["node_slot"]
        nx_all, nv_all = z["node_x"].astype(float), z["node_v"].astype(float)
        nl_all, nco_all = lab.demeaned(z), z["node_coll"].astype(float)
        ncell = (np.floor((nx_all[:, 0] - lo[0]) / dx).astype(int) * ny
                 + np.floor((nx_all[:, 1] - lo[1]) / dx).astype(int))  # fmt: skip
        hs, hsl, hcell = z["hit_step"], z["hit_slot"], z["hit_cell"]
        hv_pre, hv_out = z["hit_v_pre"].astype(float), z["hit_v"].astype(float)
        hdx, hlt, hcoll = z["hit_dx"], z["hit_lt"], z["hit_coll"].astype(float)
        hxw = hit_points(z["hit_x"].astype(float), hv_out)
        hn_all = radial(hxw)
        theta = np.arctan2(hxw[:, 1] - lab.CENTRE[1], hxw[:, 0] - lab.CENTRE[0])
        w = {"radius": np.ones(len(hs)), "mode2": np.cos(2.0 * theta)}
        ctrl_i = {c: meta["controls"].index(c) for c in CONTROLS}
        # the objective's tally per unit (v_in - v_out)_x: drag over the window's hits
        win = hs >= steps - window
        a = meta["objective"] / np.sum((hv_pre - hv_out)[win, 0])
        cells_all = np.unique(hcell)
        area = dict(zip(cells_all, slim_area(lo, dx, ny, cells_all), strict=True))
        acc = {k: {c: 0.0 for c in CONTROLS} for k in ("split", "wall", "wallB", "dpx", "dpxB")}
        resid = np.zeros((len(VN_EDGES) - 1, 3))
        chk = np.zeros((len(VN_EDGES) * 2, 3))
        for step in range(0, steps, stride):
            hm = np.flatnonzero(hs == step)
            if not len(hm):
                continue
            nm = np.flatnonzero(ns == step)
            cells = np.unique(hcell[hm])[:CMAX]
            overflow += max(0, len(np.unique(hcell[hm])) - CMAX)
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
            if not len(hm):
                continue
            hc = np.array([pos[c] for c in hcell[hm]])
            ok = count[hc] >= 2
            hm, hc = hm[ok], hc[ok]
            if not len(hm):
                continue
            hself = np.array([rank_of.get((c, s_), -1) for c, s_ in zip(hcell[hm], hsl[hm],
                                                                          strict=True)])  # fmt: skip
            # check nodes near the wall in these cells
            d_node = np.linalg.norm(nx_all[idx[valid]] - lab.CENTRE, axis=1) - lab.RADIUS
            vc, vr = np.nonzero(valid)
            near = d_node < 0.05
            pick = np.flatnonzero(near & (count[vc] >= 2))[:NMAX]
            kc_n = np.array([fnum[c] * dt * (count[pos[c]] * vol[c] / max(area[c], 1e-9) - 1.0)
                             / vol[c] for c in cells])  # fmt: skip
            key, sub = jax.random.split(key)
            hmp = pad(hm, HMAX)
            res = step_terms(
                jnp.asarray(nx_all[idx]), jnp.asarray(nv_all[idx]), jnp.asarray(nl_all[idx]),
                jnp.asarray(valid),
                jnp.asarray(np.where(valid[..., None], radial(nx_all[idx].reshape(-1, 2))
                                     .reshape(CMAX, WIDTH, 3), 0.0)),
                jnp.asarray(count), jnp.asarray(pad(hc, HMAX)), jnp.asarray(hxw[hmp]),
                jnp.asarray(hn_all[hmp]), jnp.asarray(hv_pre[hmp]), jnp.asarray(pad(hself, HMAX)),
                jnp.asarray(pad(vc[pick], NMAX)), jnp.asarray(pad(nx_all[idx[valid]][pick], NMAX)),
                jnp.asarray(pad(nv_all[idx[valid]][pick], NMAX)),
                jnp.asarray(pad(radial(nx_all[idx[valid]][pick]), NMAX)),
                jnp.asarray(pad(vr[pick], NMAX)),
                a * float(step + 1 >= steps - window), scale, sp, sub,
            )  # fmt: skip
            res = {k: np.asarray(v) for k, v in res.items()}
            nh = len(hm)
            kh = kc_n[hc]
            vn = np.abs(np.sum(hv_pre[hm, :2] * hn_all[hm, :2], axis=1))
            vout = hv_out[hm]
            v2 = np.sum(vout[:, :2] ** 2, axis=1)
            for tag in ("split", "wall", "wallB"):
                jmp = kh * (res[f"{tag}_in"][:nh] - res[f"{tag}_out"][:nh])
                for c in CONTROLS:
                    acc[tag][c] += -stride * np.sum(jmp * w[c][hm] / (vn * dt))
            for tag, dtag in (("wall", "dpx"), ("wallB", "dpxB")):
                dc = kh * (res[f"{tag}_out"][:nh] - res["split_out"][:nh])
                for c in CONTROLS:
                    along = np.sum(vout[:, :2] * hdx[ctrl_i[c], hm], axis=1)
                    acc[dtag][c] += -stride * np.sum((dc / dt) / v2 * along)
            if perhit:
                hits["seed"].append(np.full(nh, seed))
                hits["hit"].append(hm)
                for k in ("split_in", "split_out", "wall_in", "wall_out"):
                    hits[k].append(kh * res[k][:nh])
            b = np.clip(np.digitize(vn, VN_EDGES) - 1, 0, len(VN_EDGES) - 2)
            np.add.at(resid, b, np.stack((np.ones(nh), res["resid"][:nh], res["r"][:nh]), 1))
            # check: the backward's c of the near-wall nodes against k_c x this script's
            gi = idx[valid][pick]
            vn_n = np.sum(nv_all[gi, :2] * radial(nx_all[gi])[:, :2], axis=1)
            bb = np.clip(np.digitize(np.abs(vn_n), VN_EDGES) - 1, 0, len(VN_EDGES) - 2)
            bb = bb + (vn_n > 0) * len(VN_EDGES)
            mine = kc_n[vc[pick]] * res["node"][: len(pick)]
            np.add.at(chk, bb, np.stack((np.ones(len(pick)), nco_all[gi], mine), 1))
        t = prod["radius"]["terms"][lab.BASE_VARIANT]
        rows.append({
            "seed": seed, "acc": acc, "resid": resid.tolist(), "check": chk.tolist(),
            "prod": {c: prod[c]["terms"][lab.BASE_VARIANT] for c in CONTROLS},
            "prod_volume": {c: prod[c]["volume"] for c in CONTROLS}, "a": a,
            "seconds": time.time() - t0, "px_prod": t["pathwise_x"],
        })  # fmt: skip
        print(f"  {case} seed {seed}: order radius split {acc['split']['radius']:+.4f} wall "
              f"{acc['wall']['radius']:+.4f} wallB {acc['wallB']['radius']:+.4f} (run's own "
              f"{t['order']:+.4f}); dpx {acc['dpx']['radius']:+.4f}  {time.time() - t0:.0f}s",
              flush=True)  # fmt: skip
        if perhit:
            np.savez(OUT / f"order_hits_{case}.npz",
                     **{k: np.concatenate(v) for k, v in hits.items()})
            continue
        out = OUT / f"order_closure_{case}.json"
        out.write_text(json.dumps({"stride": stride, "overflow": overflow, "rows": rows}))


def ms(x):
    x = np.asarray(x, float)
    return x.mean(), (x.std(ddof=1) / len(x) ** 0.5 if len(x) > 1 else np.nan)


def report(cases):
    print("order term and pathwise_x (along-flight at the hits): run's own / split (this script)"
          " / wall / wallB, and the deltas wall - split")  # fmt: skip
    for case in cases:
        p = OUT / f"order_closure_{case}.json"
        if not p.exists():
            continue
        rows = json.loads(p.read_text())["rows"]
        for c in CONTROLS:
            own = ms([r["prod"][c]["order"] for r in rows])
            sp_, wa, wb = (ms([r["acc"][k][c] for r in rows]) for k in ("split", "wall", "wallB"))
            d_or = ms([r["acc"]["wall"][c] - r["acc"]["split"][c] for r in rows])
            dpx = ms([r["acc"]["dpx"][c] for r in rows])
            tot = ms([sum(r["prod"][c][k] for k in r["prod"][c]) + r["prod_volume"][c]
                      for r in rows])  # fmt: skip
            print(f"{case:9s} {c:6s} n {len(rows)}  adjoint {tot[0]:+.4f}  order own "
                  f"{own[0]:+.4f} split {sp_[0]:+.4f} wall {wa[0]:+.4f} wallB {wb[0]:+.4f}  "
                  f"d_order {d_or[0]:+.4f}+-{d_or[1]:.4f}  d_px {dpx[0]:+.4f}+-{dpx[1]:.4f}")
        res = np.sum([r["resid"] for r in rows], axis=0)
        print("   identity residual / mean r by |v_n|: " + "  ".join(
            f"<{VN_EDGES[i + 1]:.0f}: {res[i, 1] / max(res[i, 0], 1):+.2e}/{res[i, 2] / max(res[i, 0], 1):+.2e}"
            for i in range(len(res)) if res[i, 0]))  # fmt: skip
        chk = np.sum([r["check"] for r in rows], axis=0)
        k = len(VN_EDGES)
        print("   backward c / this script's c near the wall (d < 0.05), in | out by |v_n|: "
              + "  ".join(f"{chk[i, 1] / max(chk[i, 0], 1) * 1e6:+.3f}/{chk[i, 2] / max(chk[i, 0], 1) * 1e6:+.3f}"
                          for i in range(k - 1) if chk[i, 0]) + "  |  "
              + "  ".join(f"{chk[k + i, 1] / max(chk[k + i, 0], 1) * 1e6:+.3f}/{chk[k + i, 2] / max(chk[k + i, 0], 1) * 1e6:+.3f}"
                          for i in range(k - 1) if chk[k + i, 0]))  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--perhit", action="store_true",
                    help="every hit's c (k_c x mean q four) to out/order_hits_<case>.npz only")
    args = ap.parse_args()
    if args.report:
        report(args.cases)
        return
    for case in args.cases:
        run_case(case, args.stride, args.seeds, args.perhit)
    if not args.perhit:
        report(args.cases)


if __name__ == "__main__":
    main()
