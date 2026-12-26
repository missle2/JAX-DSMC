"""SPARTA runs of an H2/O2 case (``reactor.CASES``), in the form ``reactor.py`` compares with.

    python3 -m examples.chem.h2o2.sparta_ref box2500 --seeds 16 --jobs 16 --spa SPA \
        --output examples/mesh/cluster/logs/chemfwd/h2o2_box2500_sparta.json

``--launch`` prefixes every run (``srun -n 1 ...``, ``run_locked.sh cpu``).  A Kokkos build
runs on the host without ``-k on``; ``--kokkos`` adds the GPU switches.  The output is rewritten
after every finished seed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

import numpy as np

from examples.chem.h2o2 import reactor

HERE = Path(__file__).resolve().parent
SPA = "/home/aakash/sparta/sparta/build/src/spa_serial"
KOKKOS = ["-k", "on", "g", "1", "-sf", "kk", "-pk", "kokkos", "react/retry", "yes"]
_TALLY = re.compile(r"^\s+reaction (.+): (\S+)$")


def variables(case, seed):
    """The ``-var`` values of the case's deck."""
    left, right = reactor.per_side(case)
    steps = case.every * case.outputs
    out = {
        "seed": seed,
        "datadir": str(HERE),
        "dt": case.dt,
        "steps": steps,
        "every": case.every,
        "rboost": reactor.RBOOST,
    }
    if case.periodic:
        side = (case.cells * case.dx * case.area) ** (1.0 / 3.0)
        return out | {"n0": case.nrho[0], "T": case.temps[0], "L": side, "npart": left + right}
    out |= {
        "fnum": reactor.fnum_of(case),
        "lx": case.cells * case.dx,
        "nx": case.cells,
        "ly": case.area,
        "window": case.window,
    }
    out |= {"nl": case.nrho[0], "tl": case.temps[0], "nr": case.nrho[1], "tr": case.temps[1]}
    return out | {f"x{s}": case.mix.get(s, 0.0) for s in ("H2", "O2", "H", "AR")}


def read_dump(path):
    """``[(step, values[C, K])]`` of a grid dump with columns ``id xc ...``, cells by id."""
    out = []
    lines = Path(path).read_text().splitlines()
    i = 0
    while i < len(lines):
        step, n = int(lines[i + 1]), int(lines[i + 3])
        rows = np.array([lines[i + 9 + j].split() for j in range(n)], float)
        out.append((step, rows[np.argsort(rows[:, 0]), 2:]))
        i += 9 + n
    return out


def read_reactions(path):
    """Counts per reaction formula at the end of the log."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("Gas reaction tallies"):
            out = {}
        m = _TALLY.match(line)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


def fields_of(values, t):
    """Per-cell fields as ``reactor.cell_fields``; columns: u, trot, evib, temp, nrho per
    species."""
    out = {f"nrho_{n}": values[:, 4 + s] for s, n in enumerate(reactor.NAMES)}
    out |= {"u": values[:, 0], "t_rot": values[:, 1], "evib": values[:, 2], "temp": values[:, 3]}
    return out


def run_seed(seed, name, case, args):
    """One SPARTA run: ``{"times", "samples", "reaction_counts"}``."""
    work = args.output.parent / f"{args.output.stem}_work" / f"seed{seed}"
    work.mkdir(parents=True, exist_ok=True)
    deck = HERE / ("in.ignite" if case.periodic else "in.tube")
    cmd = [*shlex.split(args.launch), str(Path(args.spa).resolve()), "-in", str(deck)]
    cmd += ["-log", "log.sparta", "-screen", "none", *(KOKKOS if args.kokkos else [])]
    for key, value in variables(case, seed).items():
        cmd += ["-var", key, value if isinstance(value, str) else f"{value:.10g}"]
    env = os.environ | {"MPICH_GPU_SUPPORT_ENABLED": "1" if args.kokkos else "0"}
    proc = subprocess.run(cmd, cwd=work, capture_output=True, text=True, env=env, check=False)
    log = work / "log.sparta"
    text = log.read_text() if log.exists() else ""
    if proc.returncode != 0 or "Loop time" not in text:
        raise RuntimeError(f"SPARTA seed {seed} failed:\n{text[-600:]}\n{proc.stderr[-600:]}")
    frames = read_dump(work / "grid.out")
    t = reactor.load_tables()[0]
    profiles = [reactor.block_profiles(fields_of(v, t), t, case.blocks) for _, v in frames]
    if case.periodic:
        for p in profiles:
            p.pop("u")
    return {
        "times": [s * case.dt for s, _ in frames],
        "samples": {k: [p[k].tolist() for p in profiles] for k in profiles[0]},
        "reaction_counts": read_reactions(log),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("case", choices=list(reactor.CASES))
    p.add_argument("--seeds", type=int, default=16)
    p.add_argument("--jobs", type=int, default=1, help="SPARTA processes at a time")
    p.add_argument("--spa", default=os.environ.get("SPA", SPA))
    p.add_argument("--launch", default="")
    p.add_argument("--kokkos", action="store_true")
    p.add_argument("--outputs", type=int)
    p.add_argument("--every", type=int)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    args.output = args.output.resolve()
    case = reactor.with_overrides(reactor.CASES[args.case], args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {"case": args.case, "code": "sparta", "batches": []}
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        futures = {
            pool.submit(run_seed, 1000 + i, args.case, case, args): 1000 + i
            for i in range(args.seeds)
        }
        for future in concurrent.futures.as_completed(futures):
            run = future.result()
            result["batches"].append(
                {
                    "seeds": [futures[future]],
                    "times": run["times"],
                    "samples": {k: [v] for k, v in run["samples"].items()},
                    "reaction_counts": [run["reaction_counts"]],
                }
            )
            args.output.write_text(json.dumps(result) + "\n")
            print(f"seed {futures[future]} done, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
