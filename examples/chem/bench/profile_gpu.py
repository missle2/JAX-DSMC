"""Where the shock tube's time goes on one GPU, at 1-64 times the gate's tube length.

    python3 -m examples.chem.bench.profile_gpu time  --cases reacting --scales 1 4 16 64
    python3 -m examples.chem.bench.profile_gpu lanes --cases reacting --scales 16
    XLA_FLAGS=--xla_gpu_enable_command_buffer= \\
        python3 -m examples.chem.bench.profile_gpu trace --cases reacting --scales 1

``time``: ms/step over steps 0-250, 250-350 and 350-500, the segments ``in.tube_bench`` runs in
SPARTA.  ``lanes``: steps 250-350 with other lane sizes.  ``trace``: kernels and copies of 50
steps after step 250, summed by the function of the collision step they come from; idle is wall
time with nothing on the device (launches, loop tests read back by the host).  Compilation is
reported apart.  ``--output`` is rewritten after every row.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import glob
import gzip
import itertools
import json
import re
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from examples.chem import shock_tube as tube
from jax_dsmc import initialize
from jax_dsmc.chem import collide as scan
from jax_dsmc.chem import rounds
from jax_dsmc.validation import require_valid

START = 250
SEGMENTS = ((0, START), (START, 100), (START + 100, 150))
BLOCK = 50
"""Steps of the one program compiled per case, size and lane choice."""
STAGES = {
    rounds: (
        "_layout", "_certain", "_commit_chunk", "_round", "_undo", "_again", "_record_lanes",
        "_tally_pass", "_reaction_step", "_pass", "_relabel", "_start", "collide",
        "_empty_log", "_read_log", "_unfinished", "_more", "_more_chunks",
    ),
    scan: ("collision_cap", "member_lists", "dead_slots", "_attempts"),
}  # fmt: skip
MARK = "stage:"
LANES = {
    "default": {},
    "attempts/2": {"attempts": 1 << 15},
    "attempts*2": {"attempts": 1 << 17},
    "again/4": {"again": 1 << 12},
    "again*4": {"again": 1 << 16},
    "commit*2": {"commit": 1 << 12},
    "commit*8": {"commit": 1 << 14},
    "reactions*4": {"reactions": 256},
    "one size": {"shrink": (1,)},
    "two sizes": {"shrink": (1, 8)},
}
"""Per unit of tube length."""
_OP = re.compile(r"^\s*(?:ROOT )?%?([\w.\-]+) = .*?(?:calls=%?([\w.\-]+).*)?$")
_NAME = re.compile(r'op_name="([^"]*)"')


def lanes_for(scale, **change):
    """The default lanes (or ``change``) times ``scale``: the load of a lane stays the same."""
    lanes = dataclasses.replace(rounds.DEFAULT_LANES, **change)
    sizes = ("attempts", "again", "commit", "born", "reactions")
    return dataclasses.replace(lanes, **{k: getattr(lanes, k) * scale for k in sizes})


def compiled(setup, begin, lanes):
    """The program for ``BLOCK`` steps from a state like ``begin``, and its compile seconds."""
    f = functools.partial(tube.advance, setup=setup, n_steps=BLOCK, lanes=lanes, stats=True)
    t0 = time.perf_counter()
    program = jax.jit(f).lower(*begin, jnp.int32(0), jax.random.key(0)).compile()
    return program, time.perf_counter() - t0


def beginning(name, setup, scale, seed):
    v = tube.variables(name, scale)
    init = jax.jit(functools.partial(tube.initial_state, setup=setup, v=v))
    return init(jax.random.key(seed)), initialize.initial_collide_state(
        setup.flow, setup.grid, setup.chem[0].vss, setup.static
    )


def timed(program, begin, step, n_steps, seed, repeats):
    """Seconds of each repeat of ``n_steps`` steps, and ``(state, cstate, diagnostics)``."""
    seconds, key = [], jax.random.key(seed)
    for _ in range(repeats):
        now, diags = begin, []
        t0 = time.perf_counter()
        for first in range(step, step + n_steps, BLOCK):
            *now, diag = program(*now, jnp.int32(first), key)
            diags.append(diag)
        jax.block_until_ready((now, diags))
        seconds.append(time.perf_counter() - t0)
    diag = jax.tree.map(_joined, *diags)
    require_valid(diag)
    return seconds, (*now, diag)


def _joined(*parts):
    return np.concatenate([np.asarray(x) for x in parts])


def counts(diag, state):
    """Work per step, to compare with SPARTA's stats columns."""
    out = {k: float(np.mean(diag.chem[k])) for k in ("passes", "rounds", "waves", "collisions")}
    out["max_attempts"] = int(np.max(diag.max_attempts))
    out["reactions"] = float(np.sum(diag.chem["reactions"])) / len(diag.max_attempts)
    out["particles"] = int(jnp.sum(state.alive))
    return out


def time_rows(case, scale, args):
    """One row per segment; the clock is read after a first, discarded call."""
    name = f"shock_tube_{case}"
    setup = tube.build(name, args.attempts, scale=scale)
    begin = beginning(name, setup, scale, args.seed)
    program, comp = compiled(setup, begin, lanes_for(scale))
    for step, n_steps in SEGMENTS:
        seconds, out = timed(program, begin, step, n_steps, args.seed, args.repeats + 1)
        yield row(case, scale, "default", step, n_steps, seconds[1:], comp, out)
        begin = out[:2]


def row(case, scale, lanes, step, n_steps, seconds, comp, out):
    work = counts(out[2], out[0])
    stats = jax.devices()[0].memory_stats() or {}
    return {
        "case": case, "scale": scale, "lanes": lanes, "step": step, "n_steps": n_steps,
        "ms_per_step": [1e3 * s / n_steps for s in seconds],
        "mpsps": work["particles"] * n_steps / min(seconds) / 1e6,
        "compile_s": comp, "peak_gb": stats.get("peak_bytes_in_use", 0) / 1e9, **work,
    }  # fmt: skip


def developed(case, scale, args):
    """Setup, state at step ``START`` and the default program."""
    name = f"shock_tube_{case}"
    setup = tube.build(name, args.attempts, scale=scale)
    begin = beginning(name, setup, scale, args.seed)
    program, comp = compiled(setup, begin, lanes_for(scale))
    _, out = timed(program, begin, 0, START, args.seed, 1)
    return setup, out[:2], (program, comp)


def lane_rows(case, scale, args):
    setup, begin, default = developed(case, scale, args)
    for label, change in LANES.items():
        if args.only and label not in args.only:
            continue
        lanes = lanes_for(scale, **change)
        program, comp = compiled(setup, begin, lanes) if change else default
        seconds, out = timed(program, begin, START, 100, args.seed, args.repeats + 1)
        yield row(case, scale, label, START, 100, seconds[1:], comp, out)


# --- trace --------------------------------------------------------------------


def mark_stages():
    """Name the stages inside the compiled program (metadata only: the arithmetic is the same)."""
    for module, names in STAGES.items():
        for name in names:
            setattr(module, name, jax.named_scope(MARK + name)(getattr(module, name)))


def stage_of(op_name):
    """The innermost marked function of an ``op_name`` path, or the part of the step outside."""
    found = re.findall(rf"{MARK}(\w+)", op_name)
    return found[-1] if found else "outside collide"


def stages_of_ops(hlo):
    """``{instruction: stage}``.  A fusion without a name takes the commonest one inside it."""
    stage, calls, inside, computation = {}, {}, defaultdict(lambda: defaultdict(int)), None
    for line in hlo.splitlines():
        if line and not line.startswith((" ", "}")):
            computation = line.removeprefix("ENTRY ").split(" ", 1)[0].lstrip("%")
            continue
        op = _OP.match(line)
        if not op:
            continue
        name = _NAME.search(line)
        if name:
            stage[op[1]] = stage_of(name[1])
            inside[computation][stage[op[1]]] += 1
        elif op[2]:
            calls[op[1]] = op[2]
    for op, body in calls.items():
        if inside[body]:
            stage[op] = max(inside[body], key=inside[body].get)
    return stage


def device_events(folder):
    """Chrome-trace events of the GPU's streams that name an HLO instruction."""
    path = max(glob.glob(f"{folder}/**/*.trace.json.gz", recursive=True))
    with gzip.open(path) as fh:
        events = json.load(fh)["traceEvents"]
    gpu = {
        e["pid"]
        for e in events
        if e.get("name") == "process_name" and "/device:GPU" in e["args"]["name"]
    }
    return [
        e
        for e in events
        if e.get("ph") == "X" and e["pid"] in gpu and "correlation_id" in e.get("args", {})
    ]


def covered(events):
    """Microseconds during which at least one event runs."""
    total, end = 0.0, -np.inf
    for a, b in sorted((e["ts"], e["ts"] + e["dur"]) for e in events):
        total += max(0.0, b - max(a, end))
        end = max(end, b)
    return total


def summarise(events, stage, n_steps):
    """Per step: launches and busy ms by stage (kernels, copies apart), and the ten worst ops."""
    stages = defaultdict(lambda: {"kernels": 0.0, "kernel_ms": 0.0, "copies": 0.0, "copy_ms": 0.0})
    ops = defaultdict(lambda: [0.0, 0.0])
    for e in events:
        op = e["args"].get("hlo_op", "?")
        size = re.search(r"size:(\d+)", e["args"].get("memcpy_details", ""))
        op += f" ({int(size[1]) / 1e6:.2f} MB)" if size else ""
        name = e["args"].get("name", "")
        where = stage_of(name) if MARK in name else stage.get(op.split(" ")[0], "unnamed")
        copy = e["name"].startswith(("Memcpy", "Memset"))
        entry = stages[where]
        entry["copies" if copy else "kernels"] += 1 / n_steps
        entry["copy_ms" if copy else "kernel_ms"] += e["dur"] / 1e3 / n_steps
        ops[f"{where}: {op}"][0] += 1 / n_steps
        ops[f"{where}: {op}"][1] += e["dur"] / 1e3 / n_steps
    worst = sorted(ops.items(), key=_busy)[:15]
    return dict(stages), [{"op": k, "launches": n, "ms": ms} for k, (n, ms) in worst]


def _busy(item):
    return -item[1][1]


def trace_rows(case, scale, args):
    _, begin, (program, _) = developed(case, scale, args)
    seconds, out = timed(program, begin, START, BLOCK, args.seed, args.repeats + 1)
    with tempfile.TemporaryDirectory() as folder:
        with jax.profiler.trace(folder):
            timed(program, begin, START, BLOCK, args.seed, 1)
        events = [e for e in device_events(folder) if "advance" in e["args"].get("hlo_module", "")]
    if not events:
        raise SystemExit("the trace has no kernels: run with command buffers off")
    stages, worst = summarise(events, stages_of_ops(program.as_text()), BLOCK)
    wall = 1e3 * min(seconds[1:]) / BLOCK  # untraced: tracing slows the launches
    busy = covered(events) / 1e3 / BLOCK
    yield {
        "case": case, "scale": scale, "wall_ms": wall, "busy_ms": busy, "idle_ms": wall - busy,
        "stages": stages, "worst": worst, **counts(out[2], out[0]),
    }  # fmt: skip


def show(r):
    if "stages" not in r:
        ms = " ".join(f"{x:.2f}" for x in r["ms_per_step"])
        print(
            f"{r['case']} x{r['scale']} {r['lanes']} steps {r['step']}+{r['n_steps']}: {ms} "
            f"ms/step, {r['mpsps']:.1f} Mpsps, {r['passes']:.1f} passes {r['rounds']:.1f} rounds, "
            f"{r['peak_gb']:.1f} GB, compile {r['compile_s']:.0f} s",
            flush=True,
        )
        return
    print(
        f"{r['case']} x{r['scale']}: {r['wall_ms']:.2f} ms/step, device busy {r['busy_ms']:.2f}, "
        f"idle {r['idle_ms']:.2f}; {r['passes']:.1f} passes {r['rounds']:.1f} rounds "
        f"{r['waves']:.1f} waves"
    )
    print(f"  {'stage':18s} {'kernels':>8s} {'ms':>7s} {'copies':>7s} {'ms':>7s}  per step")
    for name, s in sorted(r["stages"].items(), key=_stage_busy):
        print(
            f"  {name:18s} {s['kernels']:8.1f} {s['kernel_ms']:7.3f} {s['copies']:7.1f} "
            f"{s['copy_ms']:7.3f}"
        )
    for w in r["worst"]:
        print(f"    {w['ms']:.3f} ms {w['launches']:6.1f}x {w['op']}")
    print(flush=True)


def _stage_busy(item):
    return -item[1]["kernel_ms"] - item[1]["copy_ms"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("mode", choices=("time", "lanes", "trace"))
    p.add_argument("--cases", nargs="+", choices=("inert", "reacting"), default=["reacting"])
    p.add_argument("--scales", nargs="+", type=int, default=[1])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--only", nargs="+", choices=tuple(LANES), help="of the lane choices")
    p.add_argument("--attempts", type=int, default=384, help="A_max; clipping raises")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args(argv)
    if args.mode == "trace":
        mark_stages()
    make = {"time": time_rows, "lanes": lane_rows, "trace": trace_rows}[args.mode]
    device, rows = jax.devices()[0].device_kind, []
    print(device, flush=True)
    failed = []
    for case, scale in itertools.product(args.cases, args.scales):
        try:
            for r in make(case, scale, args):
                rows.append(r)
                show(r)
                if args.output:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(json.dumps({"device": device, "rows": rows}) + "\n")
        except RuntimeError as e:  # clipped attempts, out of memory: the other sizes still run
            failed.append(f"{case} x{scale}")
            print(f"FAILED {failed[-1]}: {str(e)[:500]}", flush=True)
    if failed:
        raise SystemExit("failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
