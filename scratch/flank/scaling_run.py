"""Radius derivative from the carried value alone (flow similarity, no wall terms): one nominal
backward of a disk_gate.py case, stopped before the shape terms.  Saves, per seed, the sums that
the similarity needs, and the initial state with its value (scaling_report.py reads them).

    bash ../run_locked.sh gpu env PYTHONPATH=.:scratch/fitgate python3 scratch/flank/scaling_run.py c10_hot_m2 --fnum 5 --seeds 2048 2049
"""

import argparse
import time
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import variant_gate as gates
from level_gate import DIFFUSE

from examples import ensemble_mesh as em
from jax_dsmc import ensemble_backward, ensemble_device

OUT = Path("/tmp/own/scaling")
ORIGINAL = em._backwards


class Done(Exception):
    pass


def stop(rec, state0, final, grid, v_scale, sp, key, neighbors, npc_max, hits, timing, *a, **kw):
    t0 = time.time()
    dev, _ = ORIGINAL(rec, state0, final, grid, v_scale, sp, key, neighbors, npc_max, hits,
                      timing, *a, **kw)  # fmt: skip
    total = np.asarray(hits.totals())
    born = np.asarray(rec.born_face) >= 0
    alive = np.asarray(rec.alive)
    lam = np.asarray(dev.lam)
    rows = dict(
        J=total.sum(),
        born=(np.where(born & alive, lam, 0.0) + np.where(born, total, 0.0)).sum(1),
        coll=np.asarray(dev.cell_collision).sum(1),
        cells=np.asarray(dev.cell_collision).sum(0),
        x=np.asarray(state0.x), v=np.asarray(state0.v), alive=np.asarray(state0.alive),
        lam0=np.asarray(dev.lambda0),
    )  # fmt: skip
    # the value's position slope at the first captured state, from its own cell's block fit
    s0 = np.concatenate(((np.asarray(grid.hi) - np.asarray(grid.lo)) / np.asarray(grid.n),
                         np.full(3, v_scale)))  # fmt: skip
    x, al, l0 = state0.x, state0.alive, dev.lambda0
    normals = kw["normals0"] if "normals0" in kw else None
    del normals
    npc = int(np.bincount(np.asarray(ensemble_device.cell_nodes(x, al, grid, npc_max)[2])).max())
    away = np.asarray(x) - np.array([5.0, 5.0])
    away = away / np.linalg.norm(away, axis=1, keepdims=True)
    side = np.sign((away * np.asarray(state0.v)[:, :2]).sum(1))
    direction = np.zeros((len(away), 3))
    direction[:, :2] = away * side[:, None]
    for name, d in (("two", None), ("one", jnp.asarray(direction))):
        gx, _ = ensemble_device.node_gradients(
            x, state0.v, al, l0, grid, npc_max, jnp.asarray(s0), 32,
            basis="cell:quadfull:adapt1.5:guard32", direction=d,
        )  # fmt: skip
        rows["gx_" + name] = np.asarray(gx)
    rows["seconds"] = time.time() - t0
    del npc
    raise Done(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gate")
    p.add_argument("--fnum", type=float, default=5.0)
    p.add_argument("--seeds", type=int, nargs=2, required=True)
    p.add_argument("--slots", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    OUT.mkdir(exist_ok=True)
    cfg, parameter, _, start, _ = gates.reference_config(a.gate)
    cfg.update(
        fnum_scale=a.fnum, hit_map=True, map_wall_partners=True, compact_frame=True,
        level_map=True, level_flight=True, shape_batch=1, membership_band=0.0,
        order_form=DIFFUSE["order_form"] if cfg["acc"] else "wall",
    )  # fmt: skip
    if a.slots:
        cfg["slots"] = a.slots
    if a.smoke:
        cfg.update(fnum_scale=32.0, warmup=190, steps=20, window=10, timing_band=4.0)
    ensemble_backward.configure("virtual", 4, 8, "staged", ensemble_backward.CELL_BASIS)
    for seed in range(*a.seeds):
        path = OUT / f"{a.gate}{'_smoke' if a.smoke else ''}_f{a.fnum:g}_{seed}.npz"
        if path.exists():
            continue
        t0 = time.time()
        try:
            with patch.object(em, "_backwards", stop):
                em.shape_terms(cfg, jax.random.key(start + seed), None, parameter, 32,
                               cfg["timing_band"], ("wf_weight_along",))  # fmt: skip
        except Done as e:
            r = e.args[0]
        np.savez(path, **r)
        i = r["alive"]
        e = r["born"].sum()
        print(a.gate, seed, "J %.4f born %.4f init %.4f half-C %.4f" % (
            r["J"], e, r["lam0"][i].sum(), r["coll"].sum()), "s", round(r["seconds"]),
            round(time.time() - t0), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
