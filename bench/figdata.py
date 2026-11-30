#!/usr/bin/env python3
"""The study's numbers as tidy CSVs: the one place that selects result rows for figures.

    python3 bench/figdata.py [--alpine cluster_logs/alpine/results] [--perlmutter cluster_logs/perlmutter/results]
                             [--out bench/figures/data] [--paper docs/sc_paper/data]

Every point is a run bench/matrix.py plans (the platform's tuned per-deck settings; GPU
protocol on GPUs), matched to its rows exactly as the planner's done_reps does, so tuning rows,
other variants, other stats protocols and other JAX versions never enter.  Median over reps.

  single_gpu.csv    one GPU: platform, deck, code, particles, Mpsps (per GPU)
  peak_gpu.csv      each (GPU, deck, code)'s best Mpsps and where; jax_over_sparta on the JAX rows
  cpu_node.csv      one Perlmutter CPU node (tuned layout), Mpsps per node
  cpu_core.csv      one CPU core (bench.html's per-core numbers)
  scaling_<p>.csv   strong 8M / 64M and weak 1M / 16M per node: Mpsps, per node, per GPU, efficiency
  sparta_sections.csv  SPARTA's time per step by timer section at 16.4M particles per GPU
  series/<file>.csv two-column (x, y) files, one per plotted series, for pgfplots

jax_rev: "current" or "pre-fix" -- collide / sphere rows measured before the collide-prefix fix
(commit "Collide prefix mode", 2026-11-29; the Alpine single-GPU rows are not rerun).
"""

from __future__ import annotations

import argparse
import csv
import functools
import os
import re
import shutil
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matrix  # noqa: E402

DECKS = ("free", "collide", "sphere")
CODES = ("sparta", "jax")
GPUS = ["alp-h200", "alp-rtx6000", "pm-gpu", "alp-l40", "alp-mi100"]  # A100: Perlmutter's
LABEL = {
    "alp-h200": "H200",
    "alp-rtx6000": "RTX PRO 6000",
    "pm-gpu": "A100 40GB",
    "alp-l40": "L40",
    "alp-mi100": "MI100",
    "pm-cpu": "2x EPYC 7763",
}
SITE = {p: ("perlmutter" if p.startswith("pm-") else "alpine") for p in LABEL}
CODE_LABEL = {"sparta": "SPARTA/Kokkos", "jax": "sparta_jax"}
PREFIX_FIX = "Collide prefix mode"  # sparta_jax collide/sphere rows before this commit: pre-fix
SECTIONS = ["Move", "Coll", "Sort", "Comm", "Modify", "Output"]
SEC_RE = re.compile(r"^(Move|Coll|Sort|Comm|Modify|Output)\s*\|\s*([\d.eE+-]+)\s*\|\s*([\d.eE+-]+)")
SECTION_SIZE = 16_384_000
UNSUPPORTED = {("alp-mi100", "sphere", "sparta")}  # SPARTA's HIP build aborts (docs/sparta_devs/mi100_bug_report.md)


# ---------------------------------------------------------------------------------------------
# row matching (bench/matrix.done_reps)
# ---------------------------------------------------------------------------------------------


def matching_rows(run, platform, rows):
    """The rows recorded for exactly this planned run."""
    variants = matrix.same_variants(run)
    steps = run.steps or matrix.DECK_STEPS[run.deck]
    procs = matrix.row_procs(run, platform)
    jv = matrix.jax_headline(platform)
    return [
        r
        for r in rows
        if r.get("machine", "").startswith(platform)
        and (run.code != "jax" or r.get("jax") == jv)
        and r["code"] == run.code
        and r["variant"] in variants
        and r["deck"] == run.deck
        and r["particles"] == run.particles
        and r["procs"] == procs
        and r["steps"] == steps
        and r.get("stats_every", matrix.DECK_STATS[r["deck"]]) == (run.stats or matrix.DECK_STATS[run.deck])
        and matrix._row_reorder(r) == (matrix._reorder(run.accel) if run.code == "sparta" else 0)
    ]


def matching(run, platform, rows):
    """Mpsps of the matching rows (scaling_fig.py's original interface)."""
    return [r["mpsps"] for r in matching_rows(run, platform, rows)]


@functools.lru_cache(maxsize=None)
def _fix_commit():
    out = subprocess.run(["git", "-C", matrix.ROOT, "log", "--format=%H", f"--grep={PREFIX_FIX}", "-1"],
                         capture_output=True, text=True).stdout.strip()
    return out or None


@functools.lru_cache(maxsize=None)
def _has_fix(rev):
    fix = _fix_commit()
    if not fix or not rev:
        return False
    return subprocess.run(["git", "-C", matrix.ROOT, "merge-base", "--is-ancestor", fix, rev],
                          capture_output=True).returncode == 0


def jax_rev(rows):
    """'current' if every row has the collide-prefix fix (or the deck has no collisions)."""
    if not rows or rows[0]["code"] != "jax" or rows[0]["deck"] == "free":
        return "current" if rows and rows[0]["code"] == "jax" else ""
    return "current" if all(_has_fix(r.get("rev", "")) for r in rows) else "pre-fix"


def point(run, platform, rows):
    """(median Mpsps, reps, jax_rev, matched rows) or None."""
    m = matching_rows(run, platform, rows)
    if not m:
        return None
    return statistics.median(r["mpsps"] for r in m), len(m), jax_rev(m), m


# ---------------------------------------------------------------------------------------------
# series
# ---------------------------------------------------------------------------------------------


SIZES_DEVICE = [32_000 * 2**k for k in range(16)]  # matrix.runs_single's per-device sweep
SIZES_NODE = [1_000_000 * 2**k for k in range(12)]  # its per-node sweep


def sweep(platform, rows, per_device):
    """One device (GPU) / one core (CPU), or one whole node: matrix.runs_single's points without
    its estimate / memory cut-offs (rows decide what exists)."""
    cfg = matrix.best_config(platform)
    pf = matrix.PLATFORMS[platform]
    rpn = 1 if per_device else (pf["devices"] if pf["gpu"] else cfg.get("cpu_ranks_per_node", pf["cores"]))
    out = []
    for code in CODES:
        for deck in DECKS:
            for n in (SIZES_DEVICE if per_device else SIZES_NODE):
                if per_device and not pf["gpu"]:
                    run = matrix.core_run(platform, code, deck, n, cfg)
                else:
                    run = matrix.mk_run(platform, code, deck, n, 1, rpn, cfg)
                p = point(run, platform, rows)
                if p:
                    out.append((code, deck, n, run.variant, p))
    return out


def scaling(platform, rows):
    """{(kind, code, deck, size): {nodes: (median Mpsps, reps, variant, jax_rev)}}; size = total
    particles (strong) or particles per node (weak)."""
    cfg = matrix.best_config(platform)
    out = {}
    for kind, fn in (("strong", matrix.runs_strong), ("weak", matrix.runs_weak)):
        for n in matrix.NODES:
            for run in fn(platform, n, [], 1e12, list(CODES), cfg):
                p = point(run, platform, rows)
                if not p:
                    continue
                size = run.particles if kind == "strong" else run.particles // n
                out.setdefault((kind, run.code, run.deck, size), {})[n] = (p[0], p[1], run.variant, p[2])
    return out


def sections(path):
    """Seconds per section of the LAST run (the timed one) in a SPARTA log."""
    out, cur = {}, {}
    try:
        for ln in open(path):
            if ln.startswith("Loop time"):
                cur = {}
                out = cur
            m = SEC_RE.match(ln)
            if m:
                cur[m.group(1)] = float(m.group(3))  # avg time
    except OSError:
        return {}
    return out


# ---------------------------------------------------------------------------------------------
# writers
# ---------------------------------------------------------------------------------------------


def write(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def series_file(out, name, pts):
    """Two-column x,y file for pgfplots (sorted by x)."""
    d = os.path.join(out, "series")
    os.makedirs(d, exist_ok=True)
    write(os.path.join(d, f"{name}.csv"), ["x", "y"], sorted(pts))


def write_paper_tables(out, peak):
    """peak_<deck>.csv: one row per GPU (bar charts): idx, gpu, sparta, jax, ratio, prefix flag."""
    for deck in DECKS:
        rows = []
        for i, plat in enumerate(GPUS):
            s = next((r for r in peak if r[0] == plat and r[2] == deck and r[3] == "sparta"), None)
            j = next((r for r in peak if r[0] == plat and r[2] == deck and r[3] == "jax"), None)
            rows.append([i, LABEL[plat], s[4] if s else "nan", j[4] if j else "nan", j[6] if j and j[6] != "" else "nan",
                         int(bool(j and j[7] == "pre-fix"))])
        write(os.path.join(out, f"peak_{deck}.csv"), ["idx", "gpu", "sparta", "jax", "ratio", "prefix"], rows)


def _num(v, digits=0):
    if isinstance(v, str):
        return v
    if digits == 0:
        return f"{v:,.0f}".replace(",", "{,}")
    return f"{v:.{digits}f}"


FREE_BYTES = 80  # 6 doubles read + 3 written, the cell read and written (int32)
BW_MIN_N = 32_768_000
PEAK_GBS = {"alp-h200": 4800, "alp-rtx6000": 1792, "pm-gpu": 1555, "alp-l40": 864, "alp-mi100": 1229}  # vendor peaks
PROFILE_DIR = "cluster_logs/perlmutter/results/pm-gpu/profile"  # bench/profile_plan.py, one A100, 4M
PROFILE_STEPS = {"free": 230, "collide": 230, "sphere": 1200}  # equilibration/first run + 200 timed


def profile_numbers():
    """Kernel launches and GPU kernel time per step (whole profiled run / its steps), one A100, 4M
    particles, both codes (Nsight Systems; sparta_jax with XLA command buffers off)."""
    vals = {}
    for code in CODES:
        for deck in DECKS:
            f = os.path.join(matrix.ROOT, PROFILE_DIR, f"{code}_{deck}_4M_cuda_gpu_kern_sum.csv")
            if not os.path.exists(f):
                continue
            with open(f) as fh:
                k = list(csv.DictReader(fh))
            n = PROFILE_STEPS[deck]
            vals[f"prof-{code}-{deck}-launch"] = _num(sum(int(r["Instances"]) for r in k) / n)
            vals[f"prof-{code}-{deck}-ms"] = _num(sum(float(r["Total Time (ns)"]) for r in k) / n / 1e6, 2)
    return vals


def validation_numbers(out):
    """bench/validate.py compare on the committed 10K validation rows (8 seeds sparta_jax, 32 seeds
    serial SPARTA): per-move event rates and z per (deck, quantity) -> validation.csv + macros."""
    vdir = os.path.join(matrix.ROOT, "bench", "validation")
    rows_files = [os.path.join(vdir, "sparta_serial_rows.jsonl"), os.path.join(vdir, "jax_laptop_rows.jsonl")]
    res = subprocess.run([sys.executable, os.path.join(HERE, "validate.py"), "compare", "--rows", *rows_files,
                          "--out", os.path.join(out, "_validate")], capture_output=True, text=True)
    vals, table, zmax = {}, [], 0.0
    for ln in res.stdout.splitlines():
        m = re.match(r"(\w+)\s+(\d+K)\s+(\w+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+(-?[\d.]+)$", ln.strip())
        if m:
            deck, size, q, j, sp, z = m.groups()
            table.append([deck, size, q, j, sp, z])
            zmax = max(zmax, abs(float(z)))
    shutil.rmtree(os.path.join(out, "_validate"), ignore_errors=True)
    if table:
        write(os.path.join(out, "validation.csv"), ["deck", "size", "quantity", "jax", "sparta", "z"], table)
        vals["val-zmax"] = f"{zmax:.2f}"
        vals["val-n"] = str(len(table))
    return vals


def write_numbers(out, peak, single):
    """numbers.tex: every number the paper's text quotes, as \\val{key} (key: peak-<platform>-<deck>-<code>,
    ratio-<platform>-<deck>, eff-<kind>-<platform>-<deck>-<code>-<size>-<nodes>, core-/node-<deck>-<code>)."""
    vals = {}
    for r in peak:
        vals[f"peak-{r[0]}-{r[2]}-{r[3]}"] = _num(r[4])
        vals[f"peaksize-{r[0]}-{r[2]}-{r[3]}"] = matrix.label(int(r[5]))
        if r[3] == "jax" and r[6] != "":
            vals[f"ratio-{r[0]}-{r[2]}"] = _num(r[6], 1)
    # performance portability (Pennycook, Sewall & Lee 2019): harmonic mean over platforms of the
    # application efficiency, here each code's best Mpsps / the better of the two codes' best on that
    # platform; 0 if the code does not run on one of them.  NVIDIA GPUs, and all five GPUs.
    best = {(r[0], r[2], r[3]): r[4] for r in peak}
    for deck in DECKS:
        for tag, plats in (("nvidia", [p for p in GPUS if p != "alp-mi100"]), ("all", GPUS)):
            for code in CODES:
                # a missing point is "not yet measured" (no value: the text shows ??), except a
                # combination known not to run (UNSUPPORTED), whose efficiency is 0
                if any((pl, deck, c) not in best and (pl, deck, c) not in UNSUPPORTED for pl in plats for c in CODES):
                    continue
                effs = []
                for plat in plats:
                    top = max([best[k] for k in ((plat, deck, "sparta"), (plat, deck, "jax")) if k in best], default=0)
                    effs.append(best.get((plat, deck, code), 0.0) / top if top else 0.0)
                pp = 0.0 if min(effs) == 0 else len(effs) / sum(1 / e for e in effs)
                vals[f"pp-{tag}-{deck}-{code}"] = _num(pp, 2)
    # free flight against the memory bound: a free step reads position + velocity + cell and writes
    # position + cell, at least FREE_BYTES per particle-step; fraction of the GPU's peak bandwidth at
    # >= BW_MIN_N particles (2.6 GB of state: no cache holds it -- the A100's free peak at 256K
    # particles is 20 MB, inside its 40 MB L2)
    for plat in PEAK_GBS:
        for code in CODES:
            xs = [r[6] for r in single if r[0] == plat and r[2] == "free" and r[3] == code and r[5] >= BW_MIN_N]
            if xs:
                vals[f"bw-{plat}-{code}"] = _num(100 * max(xs) * 1e6 * FREE_BYTES / (PEAK_GBS[plat] * 1e9))
                vals[f"bwmps-{plat}-{code}"] = _num(max(xs))
    for k, v in PEAK_GBS.items():
        vals[f"gbs-{k}"] = _num(v)
    vals.update(profile_numbers())
    vals.update(validation_numbers(out))
    for plat in ("pm-gpu", "pm-cpu"):
        f = os.path.join(out, f"scaling_{plat}.csv")
        if os.path.exists(f):
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    size = matrix.label(int(r["size"]))
                    base = f"{r['kind']}-{plat}-{r['deck']}-{r['code']}-{size}-{r['nodes']}"
                    vals[f"eff-{base}"] = _num(100 * float(r["efficiency"]))
                    vals[f"per-{base}"] = _num(float(r["mpsps_per_device"] if plat == "pm-gpu" else r["mpsps_per_node"]))
    for name in ("cpu_node", "cpu_core"):
        f = os.path.join(out, f"{name}.csv")
        if os.path.exists(f):
            best = {}
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    k = (r["deck"], r["code"])
                    if k not in best or float(r["mpsps"]) > best[k]:
                        best[k] = float(r["mpsps"])
            for (deck, code), v in best.items():
                vals[f"{name.split('_')[1]}-{deck}-{code}"] = _num(v, 1 if v < 100 else 0)
    with open(os.path.join(out, "numbers.tex"), "w") as fh:
        fh.write("% generated by bench/figdata.py -- do not edit\n")
        fh.write("\\makeatletter\n\\providecommand{\\val}[1]{\\@ifundefined{v@#1}{\\textbf{??}}{\\csname v@#1\\endcsname}}\n")
        for k in sorted(vals):
            fh.write(f"\\expandafter\\def\\csname v@{k}\\endcsname{{{vals[k]}}}\n")
        fh.write("\\makeatother\n")


def collect(roots):
    rows = {}
    for plat in list(LABEL):
        root = roots[SITE[plat]]
        rows[plat] = matrix.load_rows(os.path.join(root, plat))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--alpine", default="cluster_logs/alpine/results")
    p.add_argument("--perlmutter", default="cluster_logs/perlmutter/results")
    p.add_argument("--out", default="bench/figures/data")
    p.add_argument("--paper", default=None, help="also copy every CSV here (the paper's data/)")
    a = p.parse_args()
    roots = {"alpine": a.alpine, "perlmutter": a.perlmutter}
    os.makedirs(a.out, exist_ok=True)
    shutil.rmtree(os.path.join(a.out, "series"), ignore_errors=True)
    rows = collect(roots)

    # single GPU (+ SPARTA sections at 16.4M)
    single, secs = [], []
    for plat in GPUS:
        for code, deck, n, variant, (mps, reps, rev, matched) in sweep(plat, rows[plat], True):
            single.append([plat, LABEL[plat], deck, code, variant, n, round(mps, 2), reps, rev])
            if code == "sparta" and n == SECTION_SIZE:
                logs = [sections(os.path.join(roots[SITE[plat]], plat, "logs", r.get("log", ""))) for r in matched]
                logs = [s for s in logs if s]
                if logs:
                    ms = {k: statistics.median(s.get(k, 0.0) for s in logs) / matched[0]["steps"] * 1e3 for k in SECTIONS}
                    secs.append([plat, LABEL[plat], deck] + [round(ms[k], 4) for k in SECTIONS]
                                + [round(sum(ms.values()), 4)])
    hdr = ["platform", "label", "deck", "code", "variant", "particles", "mpsps", "reps", "jax_rev"]
    write(os.path.join(a.out, "single_gpu.csv"), hdr, single)
    write(os.path.join(a.out, "sparta_sections.csv"),
          ["platform", "label", "deck"] + [f"{k}_ms" for k in SECTIONS] + ["total_ms"], secs)
    peak = []
    for plat in GPUS:
        for deck in DECKS:
            best = {}
            for r in single:
                if r[0] == plat and r[2] == deck and (r[3] not in best or r[6] > best[r[3]][6]):
                    best[r[3]] = r
            for code in CODES:
                if code in best:
                    r = best[code]
                    ratio = (round(r[6] / best["sparta"][6], 3) if code == "jax" and "sparta" in best else "")
                    peak.append([plat, LABEL[plat], deck, code, r[6], r[5], ratio, r[8]])
    write(os.path.join(a.out, "peak_gpu.csv"),
          ["platform", "label", "deck", "code", "peak_mpsps", "particles", "jax_over_sparta", "jax_rev"], peak)
    for plat in GPUS:
        for deck in DECKS:
            for code in CODES:
                pts = [(r[5], r[6]) for r in single if r[0] == plat and r[2] == deck and r[3] == code]
                if pts:
                    series_file(a.out, f"gpu_{plat}_{deck}_{code}", pts)

    # one CPU node and one core (Perlmutter CPU)
    for per_device, name in ((False, "cpu_node"), (True, "cpu_core")):
        out = []
        for code, deck, n, variant, (mps, reps, rev, _m) in sweep("pm-cpu", rows["pm-cpu"], per_device):
            out.append(["pm-cpu", LABEL["pm-cpu"], deck, code, variant, n, round(mps, 2), reps, rev])
        write(os.path.join(a.out, f"{name}.csv"), hdr, out)
        for deck in DECKS:
            for code in CODES:
                pts = [(r[5], r[6]) for r in out if r[2] == deck and r[3] == code]
                if pts:
                    series_file(a.out, f"{name}_{deck}_{code}", pts)

    # multi-node scaling
    for plat in ("pm-gpu", "pm-cpu"):
        data = scaling(plat, rows[plat])
        per = matrix.PLATFORMS[plat]["devices"] or 1
        out = []
        for (kind, code, deck, size), pts in sorted(data.items()):
            ns = sorted(pts)
            base = pts[ns[0]][0] / ns[0]
            for n in ns:
                mps, reps, variant, rev = pts[n]
                out.append([plat, kind, deck, code, variant, size, n, reps, round(mps, 1), round(mps / n, 1),
                            round(mps / (n * per), 1), round(mps / n / base, 3), rev])
            series_file(a.out, f"{kind}_{plat}_{deck}_{code}_{matrix.label(size)}",
                        [(n, round(pts[n][0] / (n * per), 2)) for n in ns])
        write(os.path.join(a.out, f"scaling_{plat}.csv"),
              ["platform", "kind", "deck", "code", "variant", "size", "nodes", "reps", "mpsps", "mpsps_per_node",
               "mpsps_per_device", "efficiency", "jax_rev"], out)
    write_paper_tables(a.out, peak)
    write_numbers(a.out, peak, single)
    print(f"{len(single)} single-GPU points, {len(peak)} peaks, {len(secs)} section rows -> {a.out}")
    if a.paper:
        os.makedirs(a.paper, exist_ok=True)
        shutil.copytree(a.out, a.paper, dirs_exist_ok=True)
        print(f"copied to {a.paper}")


if __name__ == "__main__":
    main()
