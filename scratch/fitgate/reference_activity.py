"""Count eligible invariant projections on the exact staged velocity clouds."""

import argparse
import functools
import jax
import jax.numpy as jnp
import variant_gate as gates
from circle_reference import cut, protected_beta
from examples import ensemble_mesh as em
from jax_dsmc import ensemble_device as dev, shape
from jax_dsmc.constants import K_BOLTZ


@functools.partial(jax.jit, static_argnames=("width",))
def eligibility(rec, normals, grid, thermal, width):
    def step(inputs):
        r, n = inputs
        ids, valid, cell, _, _ = dev.cell_nodes(r.x, r.alive, grid, width)
        normal = dev._split_context(n, ids, valid, gates.BASES["base"])[1]
        keep = valid & cut(r.x[ids])
        stages = dev.staged_velocities(r.pairs, r.v, dev.step_v_post(r), cell, 4)

        def accepted(v):
            # A known invariant as target. Eligibility depends only on the cloud.
            w = v[ids] / thermal
            return protected_beta(w, w[..., :1], keep, normal)[0, 0] > 0.5

        return jax.lax.map(accepted, stages[1:]), keep.sum()

    return jax.lax.map(step, (rec, normals))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gate", default="c25_spec_m2")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--local",
        action="store_true",
        help="Intermediate density, 80 steps, separate result directory",
    )
    args = p.parse_args()
    if args.local and args.smoke:
        p.error("choose one reduced size")
    cfg, parameter, _, start, _ = gates.gate_config(args.gate)
    if args.local:
        cfg.update(fnum_scale=8.0, warmup=360, steps=80, window=50, a_max=96)
    if args.smoke:
        cfg.update(fnum_scale=32.0, warmup=190 if cfg["mach"] >= 10 else 600, steps=40, window=20)
    key = jax.random.key(start + args.seed)
    _, _, diag, rec, tallies, s = em.forward(cfg, parameter, em.nominal(cfg, parameter), key, True)
    em._check(diag)
    grid = s["grid"]
    normals = shape.local_normals(rec, grid, s["mesh"], s["faces"]).astype(jnp.float32)
    width = int(em.ensemble_backward.max_occupancy(rec, grid)) + 8
    width = -(-width // em.NPC_BUCKET) * em.NPC_BUCKET
    thermal = jnp.sqrt(K_BOLTZ * em.F.TEMP / s["sp"].mass[0])
    ok, n = eligibility(rec, normals, grid, thermal, width)
    scale = s["params"].fnum[0] / (cfg["window"] * cfg["dt"])
    print(
        args.gate,
        args.seed,
        em.objective_value(cfg, tallies, 2, scale),
        int(ok.sum()),
        ok.size,
        float(n.mean()),
    )


if __name__ == "__main__":
    main()
