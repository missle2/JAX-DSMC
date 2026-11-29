"""Run a 3-D benchmark deck the way SPARTA's input runs it, and log it the way SPARTA logs it.

Each ``run`` of the deck executes in chunks of ``stats_every`` steps (the deck's ``stats N``):
one compiled chunk (``sim3d.run`` with traced dt and step0) serves every chunk of every run, and
the deck's stats columns (``sim3d.diagnostics``) are evaluated at the chunk boundaries, as SPARTA
evaluates them at its output steps.  The loop time of a run is the wall time from its first
chunk's dispatch to the device finishing its last, with the executable already compiled -- the
same span SPARTA's ``Loop time`` measures.

The log has SPARTA's stats block and ``Loop time of T on P procs for N steps with M particles``
line, so one parser reads both codes' logs (``bench/parse_logs.py``).
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import geometry3d as G3
from . import sim3d as S


@dataclasses.dataclass
class RunResult:
    dt: float
    nsteps: int
    timed: bool
    loop_time: float
    nparticles_end: int
    stats: dict  # per-step counters (numpy)
    rows: list  # stats rows at the output steps


def _stats_row(step, cpu, diag, last):
    return {
        "step": int(step),
        "cpu": float(cpu),
        "np": int(diag["np"]),
        "nattempt": int(last["nattempt"]),
        "ncoll": int(last["ncoll"]),
        "nscoll": int(last["nscoll"]),
        "temp": float(diag["temp"]),
        "maxpercell": int(diag["maxpercell"]),
    }


def setup(deck, seed=12345, geo=None, **cfg_overrides):
    """Geometry, config and the initial (created, sorted) state on one device."""
    t0 = time.perf_counter()
    geo = geo or G3.build_cached(deck)
    t_geo = time.perf_counter() - t0
    cfg, consts, geo = S.make(deck, geo, **cfg_overrides)
    t1 = time.perf_counter()
    state = S.create_particles(cfg, consts, geo, deck.temp, deck.vstream, seed)
    state = jax.block_until_ready(state)
    t_create = time.perf_counter() - t1
    return geo, cfg, consts, state, {"geometry_s": t_geo, "create_s": t_create}


# Compiled chunk executables, keyed by everything that fixes their shapes (the static Config,
# which holds the capacity, cell counts and table sizes, and the chunk length).  The runs CALL
# these executables, so a run compiles once -- before, the ahead-of-time compile used for the
# timing was thrown away and the first jitted call compiled again -- and further reps of the
# same size in the process (other seeds) compile nothing.
_EXECUTABLES = {}


def compile_chunk(state, consts, cfg, deck, nsteps=None):
    """The executable for chunks of ``nsteps`` steps (default: the stats period), compiled once
    per process; returns (executable, compile seconds -- 0 when it was already compiled)."""
    nsteps = nsteps or deck.stats_every
    key = ("single", cfg, nsteps)
    if key in _EXECUTABLES:
        return _EXECUTABLES[key], 0.0
    t0 = time.perf_counter()
    exe = S.run.lower(state, 0, deck.runs[0].dt, 0, consts, cfg, nsteps).compile()
    _EXECUTABLES[key] = exe
    return exe, time.perf_counter() - t0


def chunk_plan(nsteps, every):
    """Chunk lengths of a run: full stats periods, then the remainder (SPARTA prints stats every
    ``every`` steps and at the end of a run; stats 100 with in.collide's 30-step equilibration
    run, 2026-11-28 -- before, the single-device driver refused and the decomposed one ran 0
    steps)."""
    return [every] * (nsteps // every) + ([nsteps % every] if nsteps % every else [])


def run_deck(deck, seed=12345, log=None, **cfg_overrides):
    """All runs of the deck.  Returns a dict: timings, per-run results, config summary."""
    geo, cfg, consts, state, setup_t = setup(deck, seed, **cfg_overrides)
    exe, t_compile = compile_chunk(state, consts, cfg, deck)
    every = deck.stats_every
    out = {
        "deck": deck.name,
        "x": deck.x,
        "y": deck.y,
        "z": deck.z,
        "n_create": geo.n_create,
        "capacity": cfg.capacity,
        "lane": cfg.lane,
        "devices": 1,
        "backend": jax.default_backend(),
        "device_kind": jax.devices()[0].device_kind,
        "compile_s": t_compile,
        **setup_t,
        "runs": [],
    }
    w = log.write if log is not None else (lambda s: None)
    w(f"sparta_jax 3-D deck {deck.name} {deck.x} {deck.y} {deck.z} on {out['device_kind']}\n")
    w(f"Created {geo.n_create} particles\n")
    step0 = 0
    for r in deck.runs:
        if r.vre_start and cfg.collide:
            state = S.reset_vremax(state, cfg)
        plan = chunk_plan(r.nsteps, every)
        nchunk, ends = len(plan), np.cumsum(plan)
        exes = {}
        for n in set(plan):  # the remainder's executable, compiled before the timer starts
            exes[n], t_c = compile_chunk(state, consts, cfg, deck, n)
            out["compile_s"] += t_c
        diag0 = jax.device_get(S.diagnostics(state, cfg))
        jax.block_until_ready(state)
        chunks, diags = [], []
        t_start = time.perf_counter()
        for c, n in enumerate(plan):
            state, st = exes[n](state, step0 + int(ends[c]) - n, r.dt, seed, consts)
            chunks.append(st)
            diags.append(S.diagnostics(state, cfg))
        jax.block_until_ready((state, diags))
        loop = time.perf_counter() - t_start
        stats = {k: np.concatenate([np.asarray(getattr(st, k)) for st in chunks]) for k in S.Stats._fields}
        diags = jax.device_get(diags)
        # stats rows (cpu column: the wall time is only known at the end; spread uniformly)
        rows = [_stats_row(step0, 0.0, diag0, {k: 0 for k in stats})]
        for c in range(nchunk):
            last = {k: stats[k][int(ends[c]) - 1] for k in stats}
            rows.append(_stats_row(step0 + int(ends[c]), loop * int(ends[c]) / r.nsteps, diags[c], last))
        w("Step CPU Np Natt Ncoll Nscoll temp maxpercell\n")
        for row in rows:
            w(
                f"{row['step']:8d} {row['cpu']:12.6g} {row['np']:9d} {row['nattempt']:9d} "
                f"{row['ncoll']:9d} {row['nscoll']:7d} {row['temp']:12.8g} {row['maxpercell']:6d}\n"
            )
        nend = int(rows[-1]["np"])
        w(f"Loop time of {loop:g} on 1 procs for {r.nsteps} steps with {nend} particles\n\n")
        bad = int(stats["overflow"].sum()), int(stats["emit_fail"].sum()), int(stats["nstuck"].sum())
        if bad[0]:
            raise RuntimeError(f"capacity/buffer overflow: {bad[0]} particles lost")
        out["runs"].append(
            {
                "dt": r.dt,
                "nsteps": r.nsteps,
                "timed": r.timed,
                "loop_time": loop,
                "np_end": nend,
                "particle_moves": S.moves(S.Stats(**{k: stats[k] for k in S.Stats._fields})),
                "totals": {k: int(v.sum()) for k, v in stats.items() if k != "np"},
                "max_nlane": int(stats["nlane"].max()),
                "max_nwalk": int(stats["nwalk"].max()),
                "rows": rows,
            }
        )
        step0 += r.nsteps
    timed = [r for r in out["runs"] if r["timed"]][-1]
    out["loop_time"] = timed["loop_time"]
    out["mpsps"] = timed["particle_moves"] / timed["loop_time"] / 1e6
    w(f"Particle moves = {timed['particle_moves']}\n")
    w(f"Particle-moves/CPUsec/proc: {timed['particle_moves'] / timed['loop_time']:.4g}\n")
    return out


def dump_json(result, path):
    with open(path, "w") as fh:
        json.dump(result, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# ---------------------------------------------------------------------------------------------
# decomposed (multi-device / multi-process) runs
# ---------------------------------------------------------------------------------------------


_EXIT_STATUS = [1]  # set to 0 by mpi_exit_ok() when the program finished normally


def mpi_exit_after_finalize():
    """With MPI CPU collectives (jax_cpu_collectives_implementation="mpi"): call BEFORE the CPU
    backend exists (before jax.distributed.initialize / the first jax.devices()).  JAX registers
    MPI_Finalize with atexit when it creates the backend; XLA's cached communicators are freed
    later, when the interpreter tears the collectives object down -- "MPI_Comm_free() called
    after MPI_FINALIZE", every process aborts (local Open MPI test, 2026-11-29).  atexit runs
    last-in first-out, so this handler runs right AFTER MPI_Finalize and leaves with os._exit
    before that teardown; the status is 0 only if mpi_exit_ok() was called."""
    import atexit

    def leave():
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(_EXIT_STATUS[0])

    atexit.register(leave)


def mpi_exit_ok():
    _EXIT_STATUS[0] = 0


_BARRIERS = [0]


def _sync(tag, timeout_s=3600):
    """Coordination-service barrier across processes (no-op in one process).  Every process
    must reach a collective together: XLA:CPU's gloo context setup waits a fixed time for all
    ranks, so a process still compiling (the other loaded the executable from the cache) or
    building geometry timed the others out ("Gloo context initialization failed:
    GetKeyValue() timed out", 2-node CPU job 62191950, 2026-11-28).  Barrier ids are single use."""
    if jax.process_count() == 1:
        return
    from jax._src import distributed

    _BARRIERS[0] += 1
    distributed.global_state.client.wait_at_barrier(f"sparta_jax_{tag}_{_BARRIERS[0]}", int(timeout_s * 1000))


def run_deck_decomposed(deck, nrank, seed=12345, log=None, layout=None, headroom=None, **cfg_overrides):
    """All runs of the deck over ``nrank`` devices (``decomp3d``).  Same outputs as
    ``run_deck``, plus the layout and the per-rank particle-count imbalance."""
    from . import decomp3d as DD

    t0 = time.perf_counter()
    geo = G3.build_cached(deck)
    t_geo = time.perf_counter() - t0
    t0 = time.perf_counter()
    dec = DD.build(deck, nrank, geo=geo, layout=layout, headroom=headroom, **cfg_overrides)
    _sync("create")  # geometry may be built here and loaded from the cache there
    state = DD.create_particles(dec, seed)
    seeds = DD.rank_seeds(dec, seed)
    jax.block_until_ready(state)
    t_create = time.perf_counter() - t0
    every = deck.stats_every
    t_compile = 0.0

    def exe_for(n, LM):
        nonlocal t_compile
        key = ("decomp", dec.cfg, dec.layout, LM, n, nrank)
        if key not in _EXECUTABLES:
            t0 = time.perf_counter()
            fn = DD._run_fn(dec.cfg, dec.layout, LM[0], LM[1], n, dec.mesh, DD._spec_key(dec.consts))
            _EXECUTABLES[key] = fn.lower(state, dec.consts, seeds, jnp.int32(0), jnp.float64(deck.runs[0].dt)).compile()
            t_compile += time.perf_counter() - t0
        return _EXECUTABLES[key]

    exe_for(every, dec.buffers(deck.runs[-1].dt))
    out = {
        "deck": deck.name,
        "x": deck.x,
        "y": deck.y,
        "z": deck.z,
        "n_create": geo.n_create,
        "capacity": dec.cfg.capacity,
        "lane": dec.cfg.lane,
        "devices": nrank,
        "processes": jax.process_count(),
        "layout": dec.layout.P,
        "bdim": dec.layout.bdim,
        "L": dec.L,
        "M": dec.M,
        "LM_runs": [dec.buffers(r.dt) for r in deck.runs],
        "backend": jax.default_backend(),
        "device_kind": jax.devices()[0].device_kind,
        "compile_s": t_compile,
        "geometry_s": t_geo,
        "create_s": t_create,
        "runs": [],
    }
    w = log.write if log is not None else (lambda s: None)
    w(f"sparta_jax 3-D deck {deck.name} {deck.x} {deck.y} {deck.z} on {nrank} x {out['device_kind']} layout {dec.layout.P}\n")
    w(f"Created {geo.n_create} particles\n")
    step0 = 0
    for r in deck.runs:
        if r.vre_start and dec.cfg.collide:
            state = DD.reset_vremax(dec, state)
        plan = chunk_plan(r.nsteps, every)
        nchunk, ends = len(plan), np.cumsum(plan)
        LM = dec.buffers(r.dt)  # migration buffers for this run's dt
        exes = {n: exe_for(n, LM) for n in set(plan)}  # compiled before the timer starts
        out["compile_s"] = t_compile
        _sync("run")  # compile times differ per process; also lines up the timer starts
        diag0 = jax.device_get(DD.diagnostics(dec, state))
        jax.block_until_ready(state)
        chunks, diags = [], []
        t_start = time.perf_counter()
        for c, n in enumerate(plan):
            state, st = exes[n](state, dec.consts, seeds, jnp.int32(step0 + int(ends[c]) - n), jnp.float64(r.dt))
            chunks.append(st)
            diags.append(DD.diagnostics(dec, state))
        jax.block_until_ready((state, diags))
        loop = time.perf_counter() - t_start
        stats, np_rank = DD.reduce_stats(dec, chunks)
        diags = jax.device_get(diags)
        rows = [_stats_row(step0, 0.0, diag0, {k: 0 for k in stats})]
        for c in range(nchunk):
            last = {k: stats[k][int(ends[c]) - 1] for k in stats}
            rows.append(_stats_row(step0 + int(ends[c]), loop * int(ends[c]) / r.nsteps, diags[c], last))
        w("Step CPU Np Natt Ncoll Nscoll temp maxpercell\n")
        for row in rows:
            w(
                f"{row['step']:8d} {row['cpu']:12.6g} {row['np']:9d} {row['nattempt']:9d} "
                f"{row['ncoll']:9d} {row['nscoll']:7d} {row['temp']:12.8g} {row['maxpercell']:6d}\n"
            )
        nend = int(rows[-1]["np"])
        w(f"Loop time of {loop:g} on {nrank} procs for {r.nsteps} steps with {nend} particles\n\n")
        if int(stats["overflow"].sum()):
            raise RuntimeError(f"capacity/buffer overflow: {int(stats['overflow'].sum())} particles lost")
        out["runs"].append(
            {
                "dt": r.dt,
                "nsteps": r.nsteps,
                "timed": r.timed,
                "loop_time": loop,
                "np_end": nend,
                "particle_moves": S.moves(S.Stats(**{k: stats[k] for k in S.Stats._fields})),
                "totals": {k: int(v.sum()) for k, v in stats.items() if k != "np"},
                "max_nlane": int(stats["nlane"].max()),
                "imbalance": float(np_rank.max() / max(np_rank.mean(), 1)),
                "np_rank_max": int(np_rank.max()),
                "rows": rows,
            }
        )
        step0 += r.nsteps
    timed = [r for r in out["runs"] if r["timed"]][-1]
    out["loop_time"] = timed["loop_time"]
    out["mpsps"] = timed["particle_moves"] / timed["loop_time"] / 1e6
    w(f"Particle moves = {timed['particle_moves']}\n")
    w(f"Particle-moves/CPUsec/proc: {timed['particle_moves'] / timed['loop_time'] / nrank:.4g}\n")
    return out
