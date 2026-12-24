#!/usr/bin/env python3
"""Which speed options of sparta_jax.sim3d pay, on one GPU (a few minutes).

    python3 bench/opt_gate.py --out $RESULTS_DIR/opt [--smoke] [--parts KR]

K  kernels alone on random keys at the sizes of collide (33M) and sphere (4M): sort full / narrow /
   pack with their bucket starts, the cells' sort by attempt count (int64 as before / uint32 now)
R  collide (33M) and sphere (4M) end to end, today's fp64 code, one row per option set
Each result is one JSON row in <out>/rows.jsonl, printed as well."""

import argparse
import dataclasses
import json
import math
import os
import sys
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import sparta_jax  # noqa: E402, F401  (x64)
from sparta_jax import decks as D  # noqa: E402
from sparta_jax import driver  # noqa: E402
from sparta_jax import sim3d as S  # noqa: E402

SORTS = (("full", "scatter"), ("full", "edges"), ("narrow", "scatter"), ("pack", "scatter"))


def timed(fn, x, reps):
    f = jax.jit(fn)
    r = jax.block_until_ready(f(x))
    best = math.inf
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(reps):
            r = f(x)
        jax.block_until_ready(r)
        best = min(best, (time.perf_counter() - t) / reps)
    return r, 1e3 * best


def kernels(out, a):
    r = np.random.default_rng(0)
    for what, N, Cl, alive, lam in a.keys:
        key = np.full(N, Cl, np.int32)
        key[r.permutation(N)[:alive]] = r.integers(0, Cl, alive)
        key, ref = jnp.asarray(key), None
        for sort, starts in SORTS:
            cfg = types.SimpleNamespace(capacity=N, ncell_local=Cl, sort=sort, starts=starts)

            def f(key, cfg=cfg):
                o = S.sort_full(S.State(*[None] * len(S.State._fields))._replace(cell=key), cfg)
                return o.order, o.start

            try:
                o, ms = timed(f, key, a.reps)
            except ValueError as e:  # too many bits for "narrow"
                out("K", what=what, sort=sort, starts=starts, error=str(e))
                continue
            o = [np.asarray(q) for q in o]
            ref = ref or o
            out("K", what=what, sort=sort, starts=starts, ms=ms, identical=all(map(np.array_equal, o, ref)))
        n = jnp.asarray(r.poisson(lam, Cl), jnp.int32)
        old = lambda n: jnp.sort(((-n).astype(jnp.int64) << 32) | jnp.arange(len(n), dtype=jnp.int64))  # noqa: E731
        out("K", what=what, sort="cells by count, int64", ms=timed(old, n, a.reps)[1])
        out("K", what=what, sort="cells by count, uint32", ms=timed(lambda n: S._prefix_order(n, len(n)), n, a.reps)[1])


# option sets of the end-to-end runs; reorder_every is only statistically equivalent, the rest
# must give identical results
LOOP = {"collide_ladder": 4, "collide_tail": 4}
ALL = {"starts": "edges", "hits": "store", **LOOP}
OPTIONS = ({}, {"starts": "edges"}, {"sort": "narrow"}, {"hits": "store"}, {"collide_ladder": 4}, {"collide_tail": 4},
           {"collide_scatter": "one"}, ALL, {**ALL, "collide_scatter": "one"}, {**ALL, "reorder_every": 1},
           {**ALL, "reorder_every": 10})


def runs(out, a):
    for name, n, warm in a.runs:
        deck = D.make(name, *D.size_xyz(n))
        _geo, cfg, consts, st, _t = driver.setup(deck, 1, collide_mode="prefix", sort="full")
        dt = deck.runs[-1].dt
        st, _ = S.run(S.reset_vremax(st, cfg), 0, deck.runs[0].dt, 1, consts, cfg, warm)  # developed, slots mixed
        st0, base, ref = S.reset_vremax(st, cfg), None, None
        for kw in OPTIONS:
            if name == "sphere" and "hits" in kw and len(kw) == 1:
                continue  # an outflow box has no wall hits
            c = dataclasses.replace(cfg, **kw)
            st, best, s0, ncoll = jax.tree.map(jnp.copy, st0), math.inf, warm, 0
            if c.hits == "store":
                st = st._replace(hits=jnp.zeros(cfg.capacity, jnp.int8))
            for rep in range(4):  # the first compiles
                jax.block_until_ready(st)
                t = time.perf_counter()
                st, stats = S.run(st, s0, dt, 1, consts, c, a.steps)
                jax.block_until_ready((st, stats))
                best = min(best, time.perf_counter() - t) if rep else best
                s0 += a.steps
                ncoll += int(np.asarray(stats.ncoll, np.int64).sum())
            ms = 1e3 * best / a.steps
            chk = [ncoll, *(float(jnp.sum(jnp.where(st.cell < cfg.ncell_local, q, 0.0))) for q in (st.x, st.vx, st.vy))]
            base, ref = base or ms, ref or chk
            out("R", deck=name, n=n, options=kw, ms_per_step=ms, speedup=base / ms, ncoll=ncoll, identical=chk == ref,
                exact_expected="reorder_every" not in kw)
            del st, stats
        del st0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--parts", default="KR")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    a.keys = (("collide 33M", 32_815_104, 3_276_800, 32_768_000, 1.0), ("sphere 4M", 4_907_008, 409_600, 3_958_000, 0.148))
    a.reps, a.steps = 40, 200
    a.runs = (("collide", 32_768_000, 30), ("sphere", 4_096_000, 1000))
    if a.smoke:
        a.keys, a.reps, a.steps = (("smoke", 12_000, 1000, 9_700, 1.0),), 2, 10
        a.runs = (("collide", 10_000, 10), ("sphere", 10_000, 50))
    os.makedirs(a.out, exist_ok=True)

    def out(part, **kw):
        row = {"part": part, "device": jax.devices()[0].device_kind, "jax": jax.__version__, "job": os.environ.get("SLURM_JOB_ID", ""), **kw}
        with open(os.path.join(a.out, "rows.jsonl"), "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(part, " ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items()), flush=True)

    for c in a.parts:
        {"K": kernels, "R": runs}[c](out, a)


if __name__ == "__main__":
    main()
