"""Run the SPARTA reference cases over several seeds and store means and standard errors.

    python examples/chem/sparta/run.py --list
    python examples/chem/sparta/run.py pair_rates relax_const --seeds 16
    python examples/chem/sparta/run.py relax_const --show        # print the stored table
    python examples/chem/sparta/run.py circle_both --dry-run      # print the commands only

One serial SPARTA process at a time, each through ``run_locked.sh cpu``.  To hold the lock for a
whole case instead, run ``RUN_LOCKED= run_locked.sh cpu python run.py CASE``.  Everything SPARTA
writes goes to ``--work``; only ``results/<case>.json`` is kept: deck, SPARTA commit, variables,
seeds, the stats table, reaction counts, coarse profiles and derived quantities.  A finished
seed (same variables, same deck) is reused.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "mesh"))

from cases import CASES  # noqa: E402
from sparta_io import read_grid_dump, read_surf_dump  # noqa: E402

SPARTA = os.environ.get("SPARTA_DIR", "/home/aakash/sparta/sparta")
LOCK = os.environ.get("RUN_LOCKED", "/home/aakash/jax_dsmc/run_locked.sh")
_TALLY = re.compile(r"^\s+reaction (.+): (\S+)$")


def read_stats(path):
    """Columns of the last stats table of a log, as floats (``c_``/``f_`` columns included)."""
    header, rows, inside = [], [], False
    with open(path) as fh:
        for raw in fh:
            w = raw.split()
            if w[:1] == ["Step"]:
                header, rows, inside = w, [], True
            elif raw.startswith("Loop time"):
                inside = False
            elif inside and len(w) == len(header):
                rows.append([float(v) for v in w])
    if not rows:
        raise ValueError(f"{path}: no stats table; last line: {raw.strip()!r}")
    return dict(zip(header, np.array(rows).T, strict=True))


def read_tallies(path):
    """(gas, surface) reaction counts printed at the end of the last run."""
    gas, surf, current = {}, {}, None
    warnings = set()
    with open(path) as fh:
        for raw in fh:
            if raw.startswith("Gas reaction tallies"):
                gas, current = {}, "gas"
            elif raw.startswith("Surface reaction tallies"):
                surf, current = {}, "surf"
            elif raw.startswith("WARNING"):
                warnings.add(raw.strip()[:200])
            m = _TALLY.match(raw)
            if m and current:
                (gas if current == "gas" else surf)[m.group(1)] = float(m.group(2))
    return gas, surf, sorted(warnings)


def stage_data(work):
    """One flat directory with SPARTA's air files and this suite's own data."""
    data = os.path.join(work, "data")
    shutil.copytree(os.path.join(HERE, "data"), data, dirs_exist_ok=True)
    shutil.copytree(os.path.join(HERE, "..", "data"), data, dirs_exist_ok=True)
    return data


def command(case, seed, data):
    deck = os.path.join(HERE, "decks", case["deck"])
    binary = os.environ.get("SPA") or os.path.join(SPARTA, "build", "src", "spa_serial")
    cmd = [
        *([LOCK, "cpu"] if LOCK else []),
        *os.environ.get("SPA_LAUNCH", "").split(),
        binary,
        "-in",
        deck,
        "-log",
        "log.sparta",
        "-screen",
        "none",
    ]
    for name, value in {**case["vars"], "seed": seed, "datadir": data}.items():
        cmd += ["-var", name, value if isinstance(value, str) else f"{value:.10g}"]
    return cmd


def run_seed(name, case, seed, work, data):
    """Run one seed unless an identical finished run exists; returns its directory."""
    with open(os.path.join(HERE, "decks", case["deck"])) as fh:
        key = hashlib.sha1((fh.read() + repr(sorted(case["vars"].items()))).encode()).hexdigest()
    out = os.path.join(work, "runs", name, f"{seed}-{key[:10]}")
    done = os.path.join(out, "done")
    if os.path.exists(done):
        return out
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    start = time.time()
    proc = subprocess.run(
        command(case, seed, data), cwd=out, capture_output=True, text=True, check=False
    )
    log = os.path.join(out, "log.sparta")
    text = ""
    if os.path.exists(log):
        with open(log) as fh:
            text = fh.read()
    if proc.returncode != 0 or "ERROR" in text:
        raise RuntimeError(
            f"{name} seed {seed} failed in {out}:\n{text[-800:]}{proc.stderr[-800:]}"
        )
    with open(done, "w") as fh:
        fh.write(f"{time.time() - start:.1f}")
    return out


def load_seed(case, out):
    """Everything parsed from one run directory."""
    log = os.path.join(out, "log.sparta")
    gas, surf, warnings = read_tallies(log)
    run = {"stats": read_stats(log), "gas": gas, "surf_reactions": surf, "warnings": warnings}
    grid, surf_file = os.path.join(out, "grid.out"), os.path.join(out, "surf.out")
    if os.path.exists(grid):
        g = read_grid_dump(grid)
        order = np.argsort(g["id"], kind="stable")
        run["grid"] = {k: v[order] for k, v in g.items() if k != "step"}
    if os.path.exists(surf_file):
        g = read_surf_dump(surf_file)
        order = np.argsort(g["id"])
        run["surf"] = {k: v[order] for k, v in g.items() if k != "step"}
    return run


def _round(x):
    return [float(f"{v:.6g}") for v in np.atleast_1d(x)]


def mean_sem(samples):
    """``{"mean", "sem"}`` over the first axis; lists for profiles, floats for scalars."""
    x = np.asarray(samples, dtype=float)
    mean, sem = x.mean(axis=0), x.std(axis=0, ddof=1) / np.sqrt(len(x))
    if mean.ndim == 0:
        return {"mean": float(f"{mean:.8g}"), "sem": float(f"{sem:.4g}")}
    return {"mean": _round(mean), "sem": _round(sem)}


def average(dicts):
    """``mean_sem`` of each key over the seeds; a key absent from a seed counts as 0."""
    keys = list(dict.fromkeys(k for d in dicts for k in d))
    zero = {k: 0.0 * np.asarray(next(d[k] for d in dicts if k in d)) for k in keys}
    return {k: mean_sem([d.get(k, zero[k]) for d in dicts]) for k in keys}


def commit():
    """SPARTA's commit, or ``unknown`` where ``SPARTA_DIR`` is not a checkout (a cluster)."""
    out = subprocess.run(
        ["git", "-C", SPARTA, "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return out.stdout.strip() or "unknown"


def run_case(name, n_seeds, work, first=0, jobs=1, results=None, keep=()):
    """``keep``: keys of the case's profile whose per-seed values are stored under ``samples``."""
    case = CASES[name]
    data = stage_data(work)
    seeds = [12345 + 1000 * i for i in range(first, first + n_seeds)]
    one = functools.partial(run_seed, name, case, work=work, data=data)
    with ThreadPoolExecutor(jobs) as pool:
        dirs = list(pool.map(one, seeds))
    runs = [load_seed(case, d) for d in dirs]
    derived = [case["derive"](case, r) for r in runs] if case.get("derive") else []
    table = {
        "case": name,
        "deck": f"examples/chem/sparta/decks/{case['deck']}",
        "about": case["about"],
        "sparta_commit": commit(),
        "binary": os.path.basename(os.environ.get("SPA") or "spa_serial"),
        "vars": case["vars"],
        "seeds": seeds,
        "seconds_per_seed": float(np.mean([float(np.loadtxt(f"{d}/done")) for d in dirs])),
        "warnings": sorted({w for r in runs for w in r["warnings"]}),
        "derived": average(derived) if derived else {},
        "stats": average([{k: v for k, v in r["stats"].items() if k != "CPU"} for r in runs]),
        "gas_tally": average([r["gas"] for r in runs]),
        "surface_tally": average([r["surf_reactions"] for r in runs]),
    }
    if case.get("theory"):
        table["theory"] = case["theory"](case, table)
    if case.get("profile"):
        profiles = [case["profile"](case, r["grid"]) for r in runs]
        table["grid"] = average(profiles)
        if keep:
            table["samples"] = {k: [_round(p[k]) for p in profiles] for k in keep}
    if "surf" in runs[0]:
        table["surf"] = average([r["surf"] for r in runs])
    results = results or os.path.join(HERE, "results")
    os.makedirs(results, exist_ok=True)
    path = os.path.join(results, f"{name}.json")
    with open(path, "w") as fh:
        text = json.dumps(table, indent=1)
        fh.write(re.sub(r"\n\s+(?=[-\d])|(?<=\d)\n\s+(?=\])", " ", text) + "\n")
    return table


def show(table):
    """Derived quantities beside theory, in combined standard errors."""
    print(f"\n{table['case']}: {len(table['seeds'])} seeds, {table['seconds_per_seed']:.1f} s each")
    for w in table["warnings"]:
        print("  ", w)
    theory = table.get("theory", {})
    for k, v in table["derived"].items():
        if isinstance(v["mean"], list):
            continue
        line = f"  {k:<34}{v['mean']:>13.5g} +- {v['sem']:<10.2g}"
        if theory.get(k):
            t = theory[k]
            line += f" theory {t:<12.5g} ratio {v['mean'] / t:.4f} +- {v['sem'] / abs(t):.4f}"
            line += f" ({(v['mean'] - t) / v['sem']:+.1f} s.e.)" if v["sem"] > 0 else ""
        print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cases", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--show", action="store_true", help="print stored results, run nothing")
    ap.add_argument("--seeds", type=int, default=None, help="default: the case's own number")
    ap.add_argument("--work", default="/tmp/chem-reference")
    ap.add_argument("--first-seed", type=int, default=0, help="index of the first seed")
    ap.add_argument("--jobs", type=int, default=1, help="SPARTA processes at a time")
    ap.add_argument("--results", default=None, help="directory of the JSON (default: results/)")
    ap.add_argument("--keep", nargs="*", default=(), help="profile keys stored per seed")
    args = ap.parse_args()
    if args.list or not args.cases:
        for name, c in CASES.items():
            print(f"{name:<28}{c['seeds']:>3} seeds  {c['about']}")
        return
    for name in args.cases:
        n = args.seeds or CASES[name]["seeds"]
        if args.show:
            with open(os.path.join(HERE, "results", f"{name}.json")) as fh:
                show(json.load(fh))
        elif args.dry_run:
            print(" ".join(command(CASES[name], 12345, os.path.join(args.work, "data"))))
        else:
            show(run_case(name, n, args.work, args.first_seed, args.jobs, args.results, args.keep))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
