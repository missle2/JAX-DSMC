"""Property check 6 (2026-12-03): the backward's own slope fit (ensemble_device.node_gradients,
production basis cell:cubicv:adapt1.5:guard32:pool1, one-sided, half-space 0.25) in WALL-FRAME
velocity coordinates, against the same fit in lab coordinates and the pooled reference
(props_gt.py).

The circle is rotation-symmetric: the near-wall population is stationary in the wall frame
u = (v . n, v . t, v_z) along the body, not in the lab frame.  A slope fitted at fixed LAB v and
shared by every velocity (the basis has no x-v products) reads the frame rotation, which is
velocity-dependent, as a population average.  Fitting at fixed u and adding the rotation
exactly,

    g_t(lab v) = t . b_u + (u_t d_{u_n} lam - u_n d_{u_t} lam) / r      (r = |x - centre|),

leaves the fitted slope only the body-scale variation.  The normal slope through the exact
wall-frame split of the shift: g_n = (-T - v_t g_t) / v_n.  On the slims (nodes within 0.3 m):
the lab fit's support is truncated, so it is compared with production's raw fit too.

    PYTHONPATH=. python3 scratch/fitgate/props_wf.py --gate c10_spec --seeds 4 --stride 2
"""

import argparse
import functools
import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitlab")
sys.path.insert(0, "scratch/fitgate")
import lab  # noqa: E402
import order_closure as OC  # noqa: E402
import props_gt  # noqa: E402
import variant_gate as V  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc.ensemble_device import node_gradients  # noqa: E402

jax.config.update("jax_enable_x64", True)
BASIS = "cell:cubicv:adapt1.5:guard32:pool1"
NPAD, QPAD = 8192, 512


@functools.partial(jax.jit, static_argnames=("npc_max",))
def fits(x, v, w, alive, lam, dir_lab, dir_w, queries, scale, grid, npc_max):
    common = dict(grid=grid, npc_max=npc_max, scale=scale, k=0, basis=BASIS, pool=1,
                  queries=queries, halfspace=0.25)
    gl = node_gradients(x, v, alive, lam, direction=dir_lab, **common)
    gw = node_gradients(x, w, alive, lam, direction=dir_w, **common)
    return gl, gw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", default="c10_spec")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()
    gate = a.gate
    cfg, parameter, *_ = V.gate_config(gate if gate in V.NEW_GATES else gate.removesuffix("_m2"))
    grid = EM.build(cfg, parameter, EM.nominal(cfg, parameter), 1)[0]
    res = []
    for seed, path in lab.seed_files(gate)[: a.seeds]:
        t0 = time.time()
        meta = json.loads(path.with_suffix(".json").read_text())
        dt, scale = meta["dt"], jnp.asarray(meta["scale"])
        z = np.load(path)
        ns, nsl = z["node_step"], z["node_slot"]
        nx, nv, nl = z["node_x"].astype(float), z["node_v"].astype(float), lab.demeaned(z)
        hs, hsl = z["hit_step"], z["hit_slot"]
        xw = props_gt.hit_points(z["hit_x"], z["hit_v"])
        n_h = (xw - props_gt.CENTRE) / props_gt.R
        t_h = np.stack([-n_h[:, 1], n_h[:, 0]], 1)
        T = z["hit_lt"] + z["hit_coll"].astype(float) / dt
        dx = z["hit_dx"]
        out = {k: [] for k in ("hit", "gt_lab", "gt_w", "rot_w", "gt_raw")}
        for step in range(0, int(hs.max()) + 1, a.stride):
            hm = np.flatnonzero(hs == step)
            nm = np.flatnonzero(ns == step)
            if not len(hm) or len(nm) > NPAD:
                continue
            slot_pos = {s: i for i, s in enumerate(nsl[nm])}
            q = np.array([slot_pos.get(s, -1) for s in hsl[hm]])
            keep = q >= 0
            hm, q = hm[keep][:QPAD], q[keep][:QPAD]
            x = np.zeros((NPAD, 2))
            x[: len(nm)] = nx[nm]
            v = np.zeros((NPAD, 3))
            v[: len(nm)] = nv[nm]
            alive = np.zeros(NPAD, bool)
            alive[: len(nm)] = True
            lam = np.zeros(NPAD)
            lam[: len(nm)] = nl[nm]
            r = x - props_gt.CENTRE
            rn = np.linalg.norm(r, axis=1)
            nn = r / np.maximum(rn, 1e-9)[:, None]
            w = np.stack([(v[:, :2] * nn).sum(1), v[:, 1] * nn[:, 0] - v[:, 0] * nn[:, 1],
                          v[:, 2]], 1)
            dir_lab = np.zeros((NPAD, 3))
            dir_lab[q, :2] = n_h[hm]
            dir_w = np.zeros((NPAD, 3))
            dir_w[q, 0] = 1.0
            qq = np.full(QPAD, -1)
            qq[: len(q)] = q
            (gxl, _gvl), (gxw, gvw) = (tuple(np.asarray(b) for b in g) for g in fits(
                jnp.asarray(x), jnp.asarray(v), jnp.asarray(w), jnp.asarray(alive),
                jnp.asarray(lam), jnp.asarray(dir_lab), jnp.asarray(dir_w), jnp.asarray(qq),
                scale, grid, meta["npc_max"]))  # fmt: skip
            th = t_h[hm]
            un, ut = w[q, 0], w[q, 1]
            out["hit"].append(hm)
            out["gt_lab"].append((gxl[q] * th).sum(1))
            # the wall-frame fit's slope at fixed u along t, plus the frame rotation
            tq = np.stack([-nn[q, 1], nn[q, 0]], 1)
            out["gt_w"].append((gxw[q] * tq).sum(1))
            out["rot_w"].append((ut * gvw[q, 0] - un * gvw[q, 1]) / rn[q])
            out["gt_raw"].append((z["hit_gx"][1][hm] * th).sum(1))
        o = {k: np.concatenate(v_) for k, v_ in out.items()}
        hm = o["hit"]
        v2 = z["hit_v"][hm, :2]
        un = (v2 * n_h[hm]).sum(1)
        ut = (v2 * t_h[hm]).sum(1)
        row = {"seed": seed, "frac": len(hm) / len(hs)}
        for name, gt in (("raw", o["gt_raw"]), ("lab", o["gt_lab"]),
                         ("wf", o["gt_w"] + o["rot_w"]), ("wf_norot", o["gt_w"])):
            gn = (-T[hm] - ut * gt) / np.maximum(un, 1e-9)
            g = gn[:, None] * n_h[hm] + gt[:, None] * t_h[hm]
            for ci, cn in enumerate(meta["controls"][:2]):
                row[f"{cn}:{name}"] = a.stride * float((g * dx[ci, hm]).sum())
        for ci, cn in enumerate(meta["controls"][:2]):
            row[f"{cn}:prod"] = a.stride * float((z["hit_gx"][0][hm] * dx[ci, hm]).sum())
        res.append(row)
        print(f"  {gate} s{seed} ({row['frac']:.2f} of hits, {time.time() - t0:.0f}s): " + "  ".join(
            f"{k} {v_:+.4f}" for k, v_ in row.items() if ":" in k), flush=True)
    print(f"{gate}: mean over {len(res)} seeds (x stride)")
    for k in [k for k in res[0] if ":" in k]:
        x_ = np.array([r[k] for r in res])
        print(f"  {k:16s} {x_.mean():+.4f} +- {x_.std(ddof=1) / len(x_) ** .5 if len(x_) > 1 else 0:.4f}")
    (OC.OUT / f"props_wf_{gate}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
