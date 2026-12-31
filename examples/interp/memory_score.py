"""The bench's backward chain with other rules for the values the particles carry (interp-memory).

score.py follows production: a particle whose velocity changed in a collision keeps its residual
``value - field`` for ever.  Here a share ``keep`` of it survives a collision and a share
``1 - relax`` every step:

    e_k = [B_method(before) - B_exact(before)] + keep (value - B_method(after)) + C_method - C_exact

    python3 -m examples.interp.memory_score --case slab --methods main main:reset mem.9+lin:reset \\
        --seeds 0 8 [--module memory_fields]          (":reset" keep = 0, ":relax.1" relax = 0.1)
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from examples.interp import bench, cases, score


def backward_step(carry, xs, method, case, partners, hits, keep, relax):
    """score.backward_step with the residual rules above."""
    error_next, memory, key = carry
    k, frame = xs
    key, k_pairs, k_field, k_move, k_lost = jax.random.split(key, 5)
    ctx = score.step_context(case.ctx, k, frame, k_field, memory)
    sign = jax.random.rademacher(k_lost, frame.fresh.shape, dtype=jnp.float64)
    error = jnp.where((frame.slot >= 0)[:, None], error_next[frame.slot], frame.fresh * sign)
    nodes = score.step_nodes(frame, ctx, error)
    pairs = bench.draw_pairs(k_pairs, nodes, ctx, partners, case.width)
    field = method.fit(nodes, ctx)
    inc = method.increments(field, nodes, pairs, ctx)
    live = (frame.cell < ctx.C)[:, None]
    miss = jnp.where(live, inc - frame.exact, 0.0)
    k_a, k_b = jax.random.split(k_move)
    moved = jnp.any(frame.v_before != frame.v, 1) | (frame.species_before != frame.species)
    before = nodes.points._replace(v=frame.v_before, species=frame.species_before)
    residual = nodes.value - field.query(nodes.points, k_b)
    jumped = field.query(before, k_a) + keep * residual - (frame.base + frame.shifted)
    stayed = nodes.value - relax * residual - frame.base
    new = jnp.where(live, jnp.where(moved[:, None], jumped, stayed) + miss, 0.0)
    memory = method.update(field, nodes, inc, ctx)
    sums, truth = score.slope_scores(method, frame, nodes, new, miss, ctx, hits)
    out = {
        "terms": jnp.concatenate([frame.weights.T @ miss[:, 0], sums]),
        "exact": jnp.concatenate([frame.weights.T @ frame.exact[:, 0], truth]),
        "rms": score._rms(new, frame), "size": score._rms(frame.after, frame),
        "mean": score._mean(new, frame), "miss": score._rms(miss, frame),
        "inc": score._rms(frame.exact, frame),
    }  # fmt: skip
    return (new, memory, key), out


@functools.partial(jax.jit, static_argnames=("method", "partners", "hits", "width"))
def backward(case, key, keep, relax, method, partners, hits, width):
    case = case._replace(width=width)
    start = jnp.zeros((case.frames.x.shape[1], 1)) if case.start is None else case.start
    body = functools.partial(backward_step, method=method, case=case, partners=partners, hits=hits,
                             keep=keep, relax=relax)  # fmt: skip
    steps = jnp.arange(case.frames.x.shape[0])
    first = (start, method.init_memory(case.ctx), key)
    return jax.lax.scan(body, first, (steps, case.frames), reverse=True)[1]


def rules(name):
    """``(method name, keep, relax)`` of "method[:reset][:relax<share>]"."""
    head, *opts = name.split(":")
    keep = 0.0 if "reset" in opts else 1.0
    relax = sum(float(o[5:]) for o in opts if o.startswith("relax"))
    return head, keep, relax


def run_seed(case, label, method, seed, hits, partners):
    _, keep, relax = rules(label)
    t = time.time()
    out = backward(case._replace(width=0), jax.random.key(1000 + seed), keep, relax, method,
                   partners, hits, case.width)  # fmt: skip
    out = jax.tree.map(np.asarray, jax.block_until_ready(out))
    row = score.with_sums(score.reduce_seed(out, case, time.time() - t, seed))
    memory = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 1e6
    return row | {"method": label, "step_seconds": row["seconds"] / row["steps"],
                  "megabytes": memory}  # fmt: skip


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default="slab")
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--module", nargs="+", default=["memory_fields"])
    ap.add_argument("--seeds", type=int, nargs=2, default=(0, 4))
    ap.add_argument("--partners", type=int, default=score.PARTNERS)
    ap.add_argument("--out")
    a = ap.parse_args()
    seeds = range(*a.seeds)
    loaded = {s: cases.load(a.case, s) for s in seeds}
    most = max(int(jnp.sum(jnp.any(c.frames.shift != 0, -1), 1).max()) for c in loaded.values())
    hits, width = -(-most // 128) * 128, max(c.width for c in loaded.values())
    rows = []
    for label in a.methods:  # the same method under two rules compiles once
        method = score.find_methods([rules(label)[0]], a.module, a.case)[0]
        method = dataclasses.replace(method, width=width)
        mine = [run_seed(loaded[s]._replace(width=width), label, method, s, hits, a.partners)
                for s in seeds]  # fmt: skip
        mine[0]["step_seconds"] = mine[-1]["step_seconds"]
        mine = [r | {"case": a.case} for r in mine]
        rows += mine
        if a.out:
            with Path(a.out).open("a") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in mine)
        print(score.table(rows[-len(mine) :]).splitlines()[-1], flush=True)
    print("\n" + score.table(rows))


if __name__ == "__main__":
    main()
