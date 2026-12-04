"""Size of the hit-within-the-step defect of the collision field (2026-12-04).

The backward's virtual pull-back values a post-collision state (x, u) from the split per-cell
fit.  The forward fixes the value of an approaching state within one flight of the wall
(u . n < 0, d < |u_n| dt): the particle hits during the next move, tallies r(u) and ends where
a leaving particle started at the mirror point x - 2 d n with R u ends, so

    Lambda(x, u) = F_ahead(x - 2 d n, R u) + r(u)        (r on if the next step is in the window)

-- a jump at d = |u_n| dt that no smooth fit holds (props_xv: node residuals -9e-7 at d < 2 cm,
grazing, approaching side, the same for every basis).  Here, per step of a specular dump,
every node of the hit cells gets dc = k_c mean_j q [Delta(v_i') + Delta(v_j') - Delta(v_i)
- Delta(v_j)] (Delta = Lambda - F where the forward hits, else 0; common partners), the
first-order change of the backward's increments; per seed it is carried back along each
particle's own record (dlam_k = sum_{k' >= k} dc_k') and saved for props_wf.py --dlam.
Reported: dc against c (all nodes, cut cells -- the volume term is linear in the cells' c),
dc at the hits (the T of the wall-frame shift split).

    PYTHONPATH=. python3 scratch/fitgate/props_hitfield.py --case spec --seeds 8
"""

import argparse
import functools
import json
import sys
import time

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
PARTNERS = 32
CMAX, WIDTH = OC.CMAX, OC.WIDTH
QMAX = CMAX * WIDTH


def lam_hit(field, c, x, u, n, d, a, dt, scale):
    """Lambda - F at (x, u): nonzero only where the forward hits in the next move."""
    un = jnp.sum(u * n, axis=-1)
    hit = (un < 0.0) & (d < -un * dt) & jnp.any(n != 0, axis=-1)
    ru = OC.reflect(u, n)
    xm = x - 2.0 * d[:, None] * n[:, :2]
    f_hit = cell_fit.evaluate(field, c, xm, ru, scale, OC.PROD, q_normal=n) + OC.r_of(u, n, a)
    f_fit = cell_fit.evaluate(field, c, x, u, scale, OC.PROD, q_normal=n)
    return jnp.where(hit, f_hit - f_fit, 0.0), hit


@jax.jit
def node_dc(tx, tv, tl, tvalid, tn, td, count, a, dt, scale, sp, key):
    normal, complex_ = cell_fit.cell_normals(tn, tvalid, 0.9)
    field = cell_fit.fit_split(tx, tv, tvalid, tl, tn, normal, complex_, scale, OC.PROD)
    cmax, width = tvalid.shape
    q = cmax * width
    cc = jnp.repeat(jnp.arange(cmax), width)
    rank = jnp.tile(jnp.arange(width), cmax)
    kj, kc, ke = jax.random.split(key, 3)
    cnt = jnp.maximum(count[cc], 2)
    u = jax.random.randint(kj, (q, PARTNERS), 0, cnt[:, None] - 1)
    j = (rank[:, None] + 1 + u) % cnt[:, None]
    flat = (q * PARTNERS,)
    cf = jnp.repeat(cc, PARTNERS)
    rep = functools.partial(jnp.repeat, repeats=PARTNERS, axis=0)
    xi, vi, ni, di = (rep(a_.reshape(q, -1)) for a_ in (tx, tv, tn, td))
    di = di[:, 0]
    xj, vj, nj = (a_[cc[:, None], j].reshape(*flat, -1) for a_ in (tx, tv, tn))
    dj = td[cc[:, None], j].reshape(flat)
    kernel = jax.vmap(_pair_kernel, in_axes=(0, 0, 0, 0, None))
    qq, vi_n, vj_n = kernel(vi, vj, jax.random.uniform(kc, flat), jax.random.uniform(ke, flat), sp)
    dl = functools.partial(lam_hit, field, cf, a=a, dt=dt, scale=scale)
    di_post, hit_i = dl(x=xi, u=vi_n, n=ni, d=di)
    dj_post, hit_j = dl(x=xj, u=vj_n, n=nj, d=dj)
    di_pre, _ = dl(x=xi, u=vi, n=ni, d=di)
    dj_pre, _ = dl(x=xj, u=vj, n=nj, d=dj)
    four = di_post + dj_post - di_pre - dj_pre
    dc = jnp.mean((qq * four).reshape(q, PARTNERS), axis=1)
    frac = jnp.mean((hit_i | hit_j).reshape(q, PARTNERS).astype(float), axis=1)
    return dc, frac


def run(case, seeds):
    gate = OC.CASES[case]
    cfg, parameter, *_ = V.gate_config(gate if gate in V.NEW_GATES else gate.removesuffix("_m2"))
    built = EM.build(cfg, parameter, EM.nominal(cfg, parameter), 1)
    grid, sp, sim = built[0], built[2], built[3]
    vol, fnum = np.asarray(grid.volume), np.asarray(sim.fnum)
    ny, lo = grid.n[1], np.asarray(grid.lo)
    dx = float((np.asarray(grid.hi) - lo)[0] / grid.n[0])
    key = jax.random.key(5)
    summary = []
    for seed, path in lab.seed_files(gate)[:seeds]:
        t0 = time.time()
        meta = json.loads(path.with_suffix(".json").read_text())
        steps, window = OC.meta_cfg(meta)
        dt = meta["dt"]
        scale = jnp.asarray(meta["scale"])
        z = np.load(path)
        ns, nsl = z["node_step"], z["node_slot"]
        nx_all, nv_all = z["node_x"].astype(float), z["node_v"].astype(float)
        nl_all, nco = lab.demeaned(z), z["node_coll"].astype(float)
        ncell = (np.floor((nx_all[:, 0] - lo[0]) / dx).astype(int) * ny
                 + np.floor((nx_all[:, 1] - lo[1]) / dx).astype(int))  # fmt: skip
        hs, hcell = z["hit_step"], z["hit_cell"]
        hv_pre, hv_out = z["hit_v_pre"].astype(float), z["hit_v"].astype(float)
        a = meta["objective"] / np.sum((hv_pre - hv_out)[hs >= steps - window, 0])
        cells_all = np.unique(hcell)
        area = dict(zip(cells_all, OC.slim_area(lo, dx, ny, cells_all), strict=True))
        cut = {c for c in cells_all if vol[c] < dx * dx * 0.999}
        dc_node = np.zeros(len(ns))
        frac_node = np.zeros(len(ns))
        done = np.zeros(len(ns), bool)
        for step in range(steps):
            nm = np.flatnonzero(ns == step)
            cells = np.unique(hcell[hs == step])[:CMAX]
            if not len(cells):
                continue
            idx = np.zeros((CMAX, WIDTH), int)
            valid = np.zeros((CMAX, WIDTH), bool)
            count = np.zeros(CMAX, int)
            for i, c in enumerate(cells):
                g = nm[ncell[nm] == c][:WIDTH]
                idx[i, : len(g)] = g
                valid[i, : len(g)] = True
                count[i] = len(g)
            tx = nx_all[idx]
            r = tx - lab.CENTRE
            rn = np.linalg.norm(r, axis=-1)
            tn = np.zeros((CMAX, WIDTH, 3))
            tn[..., :2] = r / np.maximum(rn, 1e-9)[..., None]
            tn = np.where(valid[..., None], tn, 0.0)
            td = np.where(valid, rn - lab.RADIUS, 1.0)[..., None]
            kc = np.array([fnum[c] * dt * (count[i] * vol[c] / max(area[c], 1e-9) - 1.0) / vol[c]
                           for i, c in enumerate(cells)] + [0.0] * (CMAX - len(cells)))  # fmt: skip
            key, sub = jax.random.split(key)
            dc, frac = node_dc(jnp.asarray(tx), jnp.asarray(nv_all[idx]), jnp.asarray(nl_all[idx]),
                               jnp.asarray(valid), jnp.asarray(tn), jnp.asarray(td),
                               jnp.asarray(count), a * float(step + 2 >= steps - window), dt,
                               scale, sp, sub)  # fmt: skip
            dc = np.asarray(dc).reshape(CMAX, WIDTH) * kc[:, None]
            frac = np.asarray(frac).reshape(CMAX, WIDTH)
            dc_node[idx[valid]] = dc[valid]
            frac_node[idx[valid]] = frac[valid]
            done[idx[valid]] = True
        # carry back along each particle's own record: dlam_k = sum_{k' >= k} dc_k'
        order = np.lexsort((-ns, nsl))
        s_sorted, dc_sorted = nsl[order], dc_node[order]
        cum = np.zeros(len(order))
        brk = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
        ends = np.r_[brk[1:], len(order)]
        for b0, b1 in zip(brk, ends, strict=True):
            cum[b0:b1] = np.cumsum(dc_sorted[b0:b1])
        dlam = np.zeros(len(ns))
        dlam[order] = cum
        np.savez(OC.OUT / f"hitfield_{case}_s{seed}.npz", dc=dc_node, dlam=dlam, done=done)
        in_cut = np.isin(ncell, list(cut)) & done
        hit_nodes = {(s_, k_): i for i, (s_, k_) in enumerate(zip(nsl, ns, strict=True))}
        hi = np.array([hit_nodes.get((s_, k_), -1) for s_, k_ in zip(z["hit_slot"], hs,
                                                                         strict=True)])  # fmt: skip
        ok = hi >= 0
        xw = OC.hit_points(z["hit_x"].astype(float), hv_out)
        nh = OC.radial(xw)[:, :2]
        vn = np.sum(hv_out[:, :2] * nh, axis=1)
        row = {"seed": seed, "sum_c": nco[done].sum(), "sum_dc": dc_node[done].sum(),
               "cut_c": nco[in_cut].sum(), "cut_dc": dc_node[in_cut].sum(),
               "abs_c": np.abs(nco[done]).sum(), "frac": frac_node[done].mean(),
               "hit_c": nco[ok].sum() if False else z["hit_coll"][ok].astype(float).sum(),
               "hit_dc": dc_node[hi[ok]].sum(), "hits": int(ok.sum())}
        # the wall-frame shift split's T change at the hits: dpx = -sum (dc/dt) (n . dx) / v_n
        for ci, cn in enumerate(meta["controls"][:2]):
            ndx = np.sum(z["hit_dx"][ci][ok] * nh[ok], axis=1)
            row[f"dpx_T:{cn}"] = float(-np.sum(dc_node[hi[ok]] / dt * ndx / np.maximum(vn[ok], 1e-9)))
            row[f"dlam_hit_rms:{cn}"] = float(np.sqrt(np.mean(dlam[hi[ok]] ** 2)))
        row["lam_hit_rms"] = float(np.std(z["hit_lam"]))
        summary.append(row)
        print(f"  {case} s{seed}: dc/c all {row['sum_dc'] / row['sum_c']:+.3f} cut "
              f"{row['cut_dc'] / row['cut_c']:+.3f} (frac of draws hitting {row['frac']:.3f}); "
              f"hits dc/c {row['hit_dc'] / row['hit_c']:+.3f}; dpx_T radius "
              f"{row['dpx_T:radius']:+.4f} mode2 {row['dpx_T:mode2']:+.4f}; dlam rms at hits "
              f"{row['dlam_hit_rms:radius']:.2e} vs lam sd {row['lam_hit_rms']:.2e}  "
              f"{time.time() - t0:.0f}s", flush=True)  # fmt: skip
    (OC.OUT / f"hitfield_{case}.json").write_text(json.dumps(summary))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="spec")
    ap.add_argument("--seeds", type=int, default=8)
    a = ap.parse_args()
    run(a.case, a.seeds)


if __name__ == "__main__":
    main()
