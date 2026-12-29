"""One-step conservation test on known_value's cached records. CPU only.

PYTHONPATH=.:scratch/fitgate JAX_PLATFORMS=cpu python scratch/flank/momentum_balance.py c10_hot_m2
"""

import argparse
import functools
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

import known_value as k
from jax_dsmc import ensemble_device as ed, shape, ensemble_backward
from jax_dsmc.mesh.types import AnalyticBody


def main():
    p = argparse.ArgumentParser()
    p.add_argument("gate")
    p.add_argument("--partners", type=int, default=8)
    p.add_argument("--stages", type=int, default=1)
    p.add_argument("--states", type=Path, default=Path("/tmp/own/states"))
    a = p.parse_args()
    cfg, *_ = k.V.reference_config(a.gate)
    grid, mesh, sp, params, _, faces, _, wall, _ = k.EM.build(cfg, "radius", 3.0, 1)
    mass, dt, fnum = float(sp.mass[0]), float(params.dt), float(params.fnum[0])
    scale = fnum / (dt * cfg["window"])
    ref = k.circle_reference.build(
        {**cfg, "hit_map": True, "circle_hit_map": True}, "flight", dt, fnum
    )
    at = jax.tree.map(lambda q: q[k.STEP], ref)
    hit = ed.HitMap(
        None, None, dt, wall, mass, 0.0, AnalyticBody(jnp.asarray(k.C), jnp.float64(k.R))
    )
    cot = jnp.zeros((3, 2)).at[0, 0].set(scale)
    patterns, _ = k.cell_rate.patterns(grid, mesh)
    fs = jnp.array([0.5, 0.5, *([np.sqrt(k.K_BOLTZ * 273.15 / mass)] * 3)])
    basis = k.V.BASES["base"]
    dump = "c10_diff_kn10_m2" if a.gate == "c10_diff_kn10" else a.gate
    meta = json.loads(Path(k.ROOT, f"{dump}_s0.json").read_text())
    unit = k.R / meta["objective"] * cfg["window"]
    rows = []
    for path in sorted(a.states.glob(a.gate + "_4_*.pkl")):
        with path.open("rb") as f:
            rec = jax.tree.map(jnp.asarray, pickle.load(f))
        normals = shape.local_normals(rec, grid, mesh, faces).astype(jnp.float32)
        npc = -(-(int(ensemble_backward.max_occupancy(rec, grid)) + 8) // 256) * 256
        spare = ed.fallback_capacity(rec, normals, grid, npc, basis)
        pull = jax.jit(
            functools.partial(
                ed._step_pullback_virtual,
                grid=grid,
                npc_max=npc,
                scale=fs,
                k=32,
                basis=basis,
                chunk=4096,
                sp=sp,
                substeps=a.stages,
                partners=a.partners,
                nodes="staged",
                pair_score=None,
                collision_out=True,
                columns_out=True,
                fallback_capacity=spare,
                hit_map=hit,
            )
        )
        for i in range(1, 4):
            rk = jax.tree.map(lambda q: q[i], rec)
            prev = jax.tree.map(lambda q: q[i - 1], rec)
            post = ed.step_v_post(rk)
            mu = jnp.where(rk.alive, post[:, 0] * mass * scale, 0.0)
            carry = (
                jnp.stack((mu, jnp.zeros_like(mu)), 1),
                jax.random.key(i + 100 * int(path.stem[-1])),
            )
            ok, w, n = k.about_and_left(rk, None, dt)
            left, b, m = k.about_and_left(
                k.dataclass_with(prev, np.asarray(ed.step_v_post(prev))), None, dt
            )
            left &= np.asarray(rk.alive)
            for name, r in [("flight", at), ("bare", None)]:
                xs = (rk, None, None, normals[i], (jnp.zeros(len(mu), jnp.float32), cot), r)
                lam, _, (c, cells) = jax.tree.map(np.asarray, pull(carry, xs)[1])
                error = lam[0] - np.asarray(rk.v[:, 0]) * mass * scale
                sel = np.asarray(rk.alive) & (np.linalg.norm(np.asarray(rk.x) - 5, axis=1) < 3.5)
                row = unit * np.array(
                    [
                        -(w * n[:, 1] ** 4 * c)[ok].sum(),
                        (b * m[:, 1] ** 4 * c)[left].sum(),
                        -cells @ patterns["side"],
                        (w * n[:, 1] ** 4 * error)[ok].sum(),
                    ]
                )
                print(
                    path.stem,
                    i,
                    name,
                    row,
                    "relative sd",
                    np.std(error[sel]) / (mass * scale * k.EM.stream_speed(cfg)),
                    flush=True,
                )
                rows.append(row)
    # Average adjacent moves within each independently warmed history.
    y = np.stack(rows).reshape(-1, 3, 2, 4).mean(1)
    print(
        "in, out, capped volume, incoming value defect; flight then bare",
        y.mean(0),
        y.std(0, ddof=1) / len(y) ** 0.5,
    )


if __name__ == "__main__":
    main()
