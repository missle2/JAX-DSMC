"""Reverse the three recoverable moves of a cached four-move disk record for physical drag."""

import functools
from pathlib import Path
import pickle
import sys
import jax
import jax.numpy as jnp
import numpy as np
import known_value as k
from jax_dsmc import ensemble_device as ed, shape, ensemble_backward as eb
from jax_dsmc.mesh.types import AnalyticBody


def run(gate, seed):
    cfg = k.V.reference_config(gate)[0]
    grid, mesh, sp, params, _, faces, _, wall, _ = k.EM.build(cfg, "radius", 3.0, 1)
    mass, dt, fnum = map(float, (sp.mass[0], params.dt, params.fnum[0]))
    with Path(f"/tmp/own/states/{gate}_4_{seed}.pkl").open("rb") as f:
        rec = jax.tree.map(jnp.asarray, pickle.load(f))
    normals = shape.local_normals(rec, grid, mesh, faces).astype(jnp.float32)
    npc = -(-(int(eb.max_occupancy(rec, grid)) + 8) // 256) * 256
    basis = eb.CELL_BASIS
    spare = ed.fallback_capacity(rec, normals, grid, npc, basis)
    ref = k.circle_reference.build(
        dict(cfg, steps=4, window=3, timing_band=1, hit_map=True, circle_hit_map=True),
        "flight",
        dt,
        fnum,
    )
    hit = ed.HitMap(
        None, None, dt, wall, mass, 0.0, AnalyticBody(jnp.asarray(k.C), jnp.float64(k.R))
    )
    fs = jnp.array([0.5, 0.5, *([np.sqrt(k.K_BOLTZ * 273.15 / mass)] * 3)])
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
            substeps=4,
            partners=8,
            nodes="staged",
            pair_score=None,
            collision_out=True,
            columns_out=True,
            fallback_capacity=spare,
            hit_map=hit,
        )
    )
    carry = (jnp.zeros((*rec.alive.shape[1:], 2)), jax.random.key(912 + seed))
    print(gate, seed, rec.x.shape, npc, sp.prefactor, sp.omega, fnum, mass, dt, flush=True)
    for i in (3, 2, 1):
        rk, prev = (jax.tree.map(lambda q: q[j], rec) for j in (i, i - 1))
        vi = ed.step_v_post(prev)
        # A surviving non-newborn changes velocity during this move only at a wall.
        ok = prev.alive & rk.alive & (rk.born_face < 0) & jnp.any(vi != rk.v, axis=1)
        analytic, _, n = k.about_and_left(k.dataclass_with(prev, np.asarray(vi)), None, dt)
        print(
            i,
            "hits",
            int(ok.sum()),
            "circle differences",
            int(jnp.sum(ok != (analytic & rk.alive & (rk.born_face < 0)))),
            flush=True,
        )
        scale = fnum / (dt * 3)
        reward = jnp.where(ok, (vi[:, 0] - rk.v[:, 0]) * mass * scale, 0.0)
        pay = jnp.stack([reward, -reward / dt if i == 3 else jnp.zeros_like(reward)], 1)[None]
        if i == 3:
            carry = (ed._move_pullback(carry[0], rk, pay)[0], carry[1])
            continue
        cot = jnp.zeros((3, 2)).at[0, 0].set(scale).at[0, 1].set(-scale / dt if i == 2 else 0.0)
        xs = (
            rk,
            None,
            pay,
            normals[i],
            (jnp.zeros(len(ok), jnp.float32), cot),
            jax.tree.map(lambda q: q[i], ref),
        )
        carry, ((lam, lt), _, (c, _)) = pull(carry, xs)
        sel = np.asarray(rk.alive) & (np.linalg.norm(np.asarray(rk.x) - 5, axis=1) < 4.5)
        print(
            i,
            "mean hit value",
            float(lam[ok].mean()),
            "finite",
            bool(jnp.isfinite(lam).all()),
            flush=True,
        )
        assert np.isfinite(np.asarray(lam)).all()
        np.savez(
            f"/tmp/return_{gate}_{seed}_{i}.npz",
            x=rk.x[sel],
            v=rk.v[sel],
            vi=vi[sel],
            hit=ok[sel],
            n=n[sel],
            lam=lam[sel],
            lt=lt[sel],
            c=c[sel],
            scale=mass * scale,
            dt=dt,
            fnum=fnum,
            pref=sp.prefactor[0, 0],
            omega=sp.omega[0, 0],
        )


if __name__ == "__main__":
    for gate in sys.argv[1:]:
        for seed in range(2):
            run(gate, seed)
