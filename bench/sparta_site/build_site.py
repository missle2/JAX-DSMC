#!/usr/bin/env python3
"""Add this study's SPARTA/Kokkos results to a clone of the SPARTA web site (sparta.github.io).

    python3 bench/sparta_site/build_site.py --site /home/aakash/sparta/sparta.github.io [--check]

SPARTA results only (no sparta_jax), and no MI100 (its SPARTA/HIP build is broken: see
docs/sparta_devs/mi100_bug_report.md).  New "machines" (columns) on the site's existing pages:

  EPYC 7763     Perlmutter CPU node, 2x AMD EPYC 7763 (core, node, strong, weak)
  A100-4        Perlmutter GPU node, 4x A100 40GB (node, strong, weak)
  A100-1        one A100 of a Perlmutter GPU node (node)
  H200-1, RTX PRO 6000-1, L40-1   one GPU of a CU Boulder Alpine node (node)

What it does (idempotent: it starts from the clone's git HEAD versions of the files it edits):
  * src/bench/plot_<deck>_<mode>[_<size>]_best.rst: our columns appended to the published table
    (the site's values are kept verbatim), plus "Run commands and logfile links" sections;
  * bench/plot_<deck>_<mode>[_<size>]_best.jpg and _small.jpg: regenerated from the table (the
    site's series in their original colours and circles; ours as squares);
  * per-machine pages src/bench/plot_<deck>_<machine>_<mode>[_<size>]_<HW>.rst + bench/*.jpg;
  * bench/log.sparta.date=24Sep25.model=...: our logs under the site's naming scheme (paths
    sanitised), linked from the tables;
  * src/bench.rst: our rows in each "performance details" table, the new hardware in "Machines
    and node hardware", how we built and ran SPARTA in "How to build ...";
  * bench/repro_2026/: build recipes, the decks we ran and every run command.

The values are each point's median over reps of the tuned configuration (bench/figdata.py: the
same selection as every other figure of the study).  --check verifies a few published values
against the site's own logs (the "Loop time" of the timed run) and the regenerated tables'
values against the originals.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
sys.path.insert(0, BENCH)
import figdata  # noqa: E402
import matrix  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DECKS = ["free", "collide", "sphere"]
DATE = "24Sep25"  # SPARTA_VERSION "24 Sep 2025" (git af66be39)
COMMIT = "af66be394ef31c63a76781ae6c5dd7854a3b5d1d"
DECK_NAME = {"free": "Free", "collide": "Collide", "sphere": "Sphere"}

# our columns: (column label, platform, per-device sweep?, site machine name, hardware word, hw tag)
COLUMNS = [
    ("EPYC 7763", "pm-cpu", None, "perlmutter", "EPYC 7763", "CPU"),
    ("A100-4", "pm-gpu", False, "perlmutter", "A100", "GPU"),
    ("A100-1", "pm-gpu", True, "perlmutter", "A100", "GPU"),
    ("H200-1", "alp-h200", True, "alpine-h200", "H200", "GPU"),
    ("RTX PRO 6000-1", "alp-rtx6000", True, "alpine-rtx6000", "RTX PRO 6000", "GPU"),
    ("L40-1", "alp-l40", True, "alpine-l40", "L40", "GPU"),
]
NEW_COLOR = {"EPYC 7763": "m", "A100-4": "#ff7f0e", "A100-1": "#9467bd", "H200-1": "#8c564b",
             "RTX PRO 6000-1": "#e377c2", "L40-1": "#7f7f7f"}
OLD_COLOR = {"SandyBridge": "c", "Haswell": "k", "Broadwell": "y", "KNL": "r", "K80-1": "b", "P100-1": "g"}
EDITED = ["src/bench.rst"]  # plus the best pages; restored from git HEAD before editing


# ---------------------------------------------------------------------------------------------
# reStructuredText grid tables
# ---------------------------------------------------------------------------------------------


def parse_grid(lines):
    """Rows (lists of stripped cells) of a grid table given as its lines (+--- and | lines)."""
    rows = []
    for ln in lines:
        if ln.startswith("|"):
            rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
    return rows


def render_grid(rows):
    """A grid table (every row separated, like the site's), as lines."""
    n = max(len(r) for r in rows)
    rows = [r + [""] * (n - len(r)) for r in rows]
    w = [max(len(r[i]) for r in rows) for i in range(n)]
    sep = "+" + "+".join("-" * (x + 2) for x in w) + "+"
    out = [sep]
    for r in rows:
        out.append("| " + " | ".join(c.ljust(x) for c, x in zip(r, w)) + " |")
        out.append(sep)
    return out


def first_table(text):
    """(start, end) line indices of the first grid table, and its lines."""
    lines = text.split("\n")
    s = next(i for i, ln in enumerate(lines) if ln.startswith("+-"))
    e = s
    while e < len(lines) and (lines[e].startswith("+") or lines[e].startswith("|")):
        e += 1
    return lines, s, e


def esc(s):
    return s.replace("\\", "\\\\").replace("_", "\\_").replace("*", "\\*")


def value_of(cell):
    m = re.match(r"\s*([0-9.]+)", cell)
    return float(m.group(1)) if m else None


def fmt(v):
    return f"{v:.4g}" if v < 1000 else f"{v:.0f}"


# ---------------------------------------------------------------------------------------------
# our points
# ---------------------------------------------------------------------------------------------


def config_label(variant, platform, row):
    """The site's configuration notation, e.g. "Kokkos/Cuda,mpi=4", "Kokkos/OMP,mpi=16,thread=8"."""
    pf = matrix.PLATFORMS[platform]
    if pf["gpu"]:
        per_node = row["procs"] // max(1, row.get("nodes") or 1)
        return f"Kokkos/Cuda,mpi={per_node}"
    m = re.match(r"kkomp(\d+)x(\d+)", variant)
    if m:
        return f"Kokkos/OMP,mpi={m.group(1)},thread={m.group(2)}"
    m = re.match(r"kkser(\d+)", variant)
    if m:
        return f"Kokkos/serial,mpi={m.group(1)}"
    if variant == "mpi_core":
        return "CPU,mpi=1"
    m = re.match(r"mpi(\d+)(smt)?", variant)
    if m:
        return f"CPU,mpi={m.group(1)}" + (",hyper=2" if m.group(2) else "")
    return variant


def pkg_of(platform, variant):
    if matrix.PLATFORMS[platform]["gpu"]:
        return "kokkos_cuda"
    if variant.startswith("kkomp"):
        return "kokkos_omp"
    if variant.startswith("kkser"):
        return "kokkos_serial"
    return "cpu"


def sanitize(text):
    """Cluster paths out of logs and commands (user names, scratch layout)."""
    text = re.sub(r"\S*/sparta-scaling/src/sparta", "sparta", text)
    text = re.sub(r"\S*/sparta-scaling/builds/sparta-[a-z0-9_-]+/spa", "spa", text)
    text = re.sub(r"\S*/bench/decks/(in\.[a-z]+)", r"\1.2026", text)
    text = re.sub(r"\S*/results/[a-z0-9-]+/(check/)?logs/(\S+)", r"\2", text)
    return text


class Point:
    def __init__(self, x, value, label, command, log_src, log_name):
        self.x, self.value, self.label, self.command, self.log_src, self.log_name = x, value, label, command, log_src, log_name


def median_row(rows):
    """The rep whose Mpsps is the median (its log and command represent the point)."""
    s = sorted(rows, key=lambda r: r["mpsps"])
    return s[(len(s) - 1) // 2]


def make_point(x, platform, rows, kind, size_label, nodes, per_node_value, machine, root):
    r = median_row(rows)
    mps = statistics.median(q["mpsps"] for q in rows)
    value = mps / nodes if per_node_value else mps
    variant = r["variant"]
    ppn = r["procs"] // max(1, nodes)
    gpu = matrix.PLATFORMS[platform]["gpu"]
    name = (f"log.sparta.date={DATE}.model={r['deck']}.machine={machine}.pkg={pkg_of(platform, variant)}"
            f".kind={kind}.size={size_label}.node={nodes}.mpi={ppn}" + (f".gpu={ppn}" if gpu else ""))
    m = re.search(r"-k on t (\d+)", r.get("command", ""))
    if m and not gpu:
        name += f".thread={m.group(1)}"
    cmd = sanitize(r.get("command", ""))
    cmd = re.sub(r"\s-log\s+\S+", "", cmd)
    cmd = cmd.replace("--mem=0 ", "")
    if not gpu:  # the environment the jobs set (bench/env/runtime.sh; OMP_NUM_THREADS per configuration)
        nt = m.group(1) if m else "1"
        cmd = f"OMP_NUM_THREADS={nt} OMP_PROC_BIND=spread OMP_PLACES=threads {cmd}"
    src = os.path.join(root, platform, "logs", r.get("log", ""))
    return Point(x, value, config_label(variant, platform, r), cmd, src, name)


def our_points(roots):
    """{(deck, page): {column: [Point]}}; page = 'core' | 'node' | 'strong_8M' | ... ."""
    out = {}
    rows = {p: matrix.load_rows(os.path.join(roots[figdata.SITE[p]], p))
            for p in {c[1] for c in COLUMNS}}
    for col, plat, per_device, machine, _hw, _tag in COLUMNS:
        root = os.path.join(roots[figdata.SITE[plat]])
        sweeps = []
        if plat == "pm-cpu":
            sweeps = [("core", True), ("node", False)]
        else:
            sweeps = [("node", per_device)]
        for page, pdv in sweeps:
            for code, deck, n, _variant, (_mps, _reps, _rev, matched) in figdata.sweep(plat, rows[plat], pdv):
                if code != "sparta":
                    continue
                pt = make_point(n, plat, matched, page, matrix.label(n), 1, False, machine, root)
                out.setdefault((deck, page), {}).setdefault(col, []).append(pt)
        if col in ("EPYC 7763", "A100-4"):  # multi-node series
            cfg = matrix.best_config(plat)
            for kind, fn in (("strong", matrix.runs_strong), ("weak", matrix.runs_weak)):
                for nodes in matrix.NODES:
                    for run in fn(plat, nodes, [], 1e12, ["sparta"], cfg):
                        p = figdata.point(run, plat, rows[plat])
                        if not p:
                            continue
                        size = run.particles if kind == "strong" else run.particles // nodes
                        page = f"{kind}_{matrix.label(size)}"
                        pt = make_point(nodes, plat, p[3], kind, matrix.label(size), nodes, True, machine, root)
                        out.setdefault((run.deck, page), {}).setdefault(col, []).append(pt)
    return out


# ---------------------------------------------------------------------------------------------
# pages and plots
# ---------------------------------------------------------------------------------------------


def xlabel(n):
    """The site's particle-count labels: K = 1000, M = 1024K (1024000 -> 1M)."""
    if n >= 1_024_000:
        return f"{n / 1_024_000:g}M"
    if n >= 1000:
        return f"{n / 1000:g}K"
    return str(n)


def plot(path, title, xname, series, size, legend_out, small=None):
    """series: [(label, color, marker, [(x, y)])] in legend order."""
    with plt.style.context("classic"):
        fig, ax = plt.subplots(figsize=size, dpi=100)
        xs_all = set()
        for lab, color, mk, pts in series:
            pts = sorted(p for p in pts if p[1] is not None)
            if not pts:
                continue
            xs, ys = zip(*pts)
            xs_all |= set(xs)
            ax.plot(xs, ys, color=color, marker=mk, ms=8, lw=2, mec=color, label=lab)
        ax.set_xscale("log", base=2)
        ticks = sorted(xs_all)
        if xname == "Node count":
            ax.set_xticks(ticks, [str(int(t)) for t in ticks])
        else:
            keep = [64_000 * 4**j for j in range(8) if 64_000 * 4**j <= max(ticks) * 1.5]
            ax.set_xticks(keep, [xlabel(t) for t in keep])
            ax.minorticks_off()
        lo, hi = min(ticks), max(ticks)
        ax.set_xlim(lo / 1.6, hi * 1.6)
        ax.set_ylim(bottom=0)
        ax.set_title(title)
        ax.set_xlabel(xname)
        ax.set_ylabel("Millions of particle-steps/sec" + ("/node" if xname == "Node count" else ""))
        if legend_out:
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), numpoints=1, fontsize=11)
        else:
            ax.legend(loc="best", numpoints=1, fontsize=10)
        fig.savefig(path, bbox_inches="tight", dpi=100)
        if small:
            fig.savefig(small, bbox_inches="tight", dpi=46)
        plt.close(fig)


PAGE_TITLE = {"core": "single core", "node": "single node", "strong_8M": "strong scaling, 8M particles",
              "strong_64M": "strong scaling, 64M particles", "weak_1M": "weak scaling, 1M particles/node",
              "weak_16M": "weak scaling, 16M particles/node"}


def update_best_page(site, deck, page, ours):
    """Append our columns to src/bench/plot_<deck>_<page>_best.rst; regenerate its plots."""
    rst = os.path.join(site, "src", "bench", f"plot_{deck}_{page}_best.rst")
    text = open(rst).read()
    lines, s, e = first_table(text)
    table = parse_grid(lines[s:e])
    header, body = table[0], table[1:]
    xname = header[0]
    old_cols = [c for c in header[1:] if c]
    old = {row[0]: row[1:1 + len(old_cols)] for row in body}
    cols = [c for c, *_ in COLUMNS if c in ours]
    mine = {c: {p.x: p for p in ours[c]} for c in cols}
    xs = sorted({int(x) for x in old} | {x for c in cols for x in mine[c]})
    out = [[xname] + old_cols + cols + [""]]
    for x in xs:
        o = old.get(str(x), ["None"] * len(old_cols))
        o = o + ["None"] * (len(old_cols) - len(o))
        out.append([str(x)] + o + [f"{fmt(mine[c][x].value)} ({mine[c][x].label})" if x in mine[c] else "None"
                                   for c in cols] + [""])
    new_lines = lines[:s] + render_grid(out) + lines[e:]
    sections = []
    for c in cols:
        rows = [[str(x), (esc(mine[c][x].command) + f" -log `{esc(mine[c][x].log_name)} <{mine[c][x].log_name}>`_")
                 if x in mine[c] else "None"] for x in xs]
        sections += ["", "|", f"| Run commands and logfile links for column {c}", "|", ""] + render_grid(rows)
    text = "\n".join(new_lines).rstrip("\n") + "\n" + "\n".join(sections) + "\n"
    with open(rst, "w") as fh:
        fh.write(text)
    # plot: the site's series from the (published) table, ours from our points
    series = []
    for i, c in enumerate(old_cols):
        series.append((c, OLD_COLOR.get(c, "0.5"), "o", [(int(x), value_of(old[x][i]) if i < len(old[x]) else None)
                                                        for x in old]))
    for c in cols:
        series.append((c, NEW_COLOR[c], "s", [(x, mine[c][x].value) for x in mine[c]]))
    title = f"{DECK_NAME[deck]}: {PAGE_TITLE[page]}"
    xl = "Node count" if xname == "Nodes" else "Particle count"
    bench = os.path.join(site, "bench")
    plot(os.path.join(bench, f"plot_{deck}_{page}_best.jpg"), title, xl, series, (8.6, 4.6), True,
         small=os.path.join(bench, f"plot_{deck}_{page}_best_small.jpg"))
    return {c: mine[c] for c in cols}


def machine_page(site, deck, page, machine, tag, hw, cols_pts):
    """src/bench/plot_<deck>_<machine>_<page>_<tag>.rst + its plot, for one of our machines."""
    name = f"plot_{deck}_{machine}_{page}_{tag}"
    kind = page.split("_")[0]
    size = page.split("_")[1] if "_" in page else None
    unit = "/ node" if kind in ("strong", "weak") else ""
    what = {"core": "Single core performance", "node": "Single node performance",
            "strong": "Strong scaling performance", "weak": "Weak scaling performance"}[kind]
    head = f"| {what}, {DECK_NAME[deck]} benchmark, {hw}" + (f", {size} particles" + ("/node" if kind == "weak" else "")
                                                             if size else "")
    xname = "Nodes" if kind in ("strong", "weak") else "Nparticles"
    xs = sorted({x for pts in cols_pts.values() for x in pts})
    rows = [[xname] + list(cols_pts) + [""]]
    for x in xs:
        rows.append([str(x)] + [f"{fmt(cols_pts[c][x].value)} ({cols_pts[c][x].label})" if x in cols_pts[c] else "None"
                                for c in cols_pts] + [""])
    lines = [head, f"| Performance in millions of particle-timesteps / second {unit}".rstrip(), "|", ""] + render_grid(rows)
    for c, pts in cols_pts.items():
        r = [[str(x), esc(pts[x].command) + f" -log `{esc(pts[x].log_name)} <{pts[x].log_name}>`_" if x in pts else "None"]
             for x in xs]
        lines += ["", "|", f"| Run commands and logfile links for column {c}", "|", ""] + render_grid(r)
    with open(os.path.join(site, "src", "bench", name + ".rst"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    series = [(c, NEW_COLOR[c], "s", [(x, p.value) for x, p in pts.items()]) for c, pts in cols_pts.items()]
    title = f"{DECK_NAME[deck]}: {PAGE_TITLE.get(page, page)}, {hw}"
    plot(os.path.join(site, "bench", name + ".jpg"), title, "Node count" if xname == "Nodes" else "Particle count",
         series, (8.6, 4.6), True)
    return name


# ---------------------------------------------------------------------------------------------
# bench.rst
# ---------------------------------------------------------------------------------------------


def insert_details_rows(text, deck, rows):
    """Append rows to the deck's "performance details" table."""
    key = f"**{DECK_NAME[deck]} performance details**"
    i = text.index(key)
    lines = text[i:].split("\n")
    s = next(k for k, ln in enumerate(lines) if ln.startswith("+-"))
    e = s
    while e < len(lines) and (lines[e].startswith("+") or lines[e].startswith("|")):
        e += 1
    table = parse_grid(lines[s:e])
    new = render_grid(table + rows)
    lines = lines[:s] + new + lines[e:]
    return text[:i] + "\n".join(lines)


MACHINES_RST = """
**perlmutter** (NERSC; AMD EPYC CPUs, or AMD EPYC CPUs with NVIDIA A100 GPUs):

* CPU nodes: dual-socket AMD EPYC 7763 (Milan) 2.45 GHz, 128 cores + 2x hyperthreading, 512 GB DDR4
* GPU nodes: one AMD EPYC 7763, 64 cores, and 4 NVIDIA A100 SXM4 40 GB GPUs (NVLink); the 40 GB nodes only
* interconnect = HPE Slingshot 11 (Dragonfly)

**alpine** (CU Boulder Research Computing; single GPUs of shared GPU nodes):

* alpine-h200: NVIDIA H200 (141 GB HBM3e)
* alpine-rtx6000: NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB GDDR7)
* alpine-l40: NVIDIA L40 (48 GB GDDR6)
* one GPU per run (Alpine's role in these results is the single-GPU comparison)
"""

HOWTO_RST = f"""
**Results added in 2026 (perlmutter, alpine):**

* SPARTA git {COMMIT[:8]} (version 24 Sep 2025), CMake presets from ``cmake/presets``
  with the bundled Kokkos 5.0.2: ``kokkos_cuda`` (``Kokkos_ARCH_AMPERE80``, ``HOPPER90``,
  ``BLACKWELL120``, ``ADA89``), ``kokkos_omp`` and ``mpi`` (``Kokkos_ARCH_ZEN3`` on the CPU nodes), ``-O3``
* perlmutter: ``PrgEnv-gnu/8.7.0`` (GCC 14), ``cray-mpich/9.1.0``, ``cudatoolkit/13.2``;
  alpine: ``gcc/14.2.0``, ``openmpi/5.0.6``, CUDA 12.8
* the build recipes, the input scripts and every run command are in
  `bench/repro_2026 <bench/repro_2026/README.md>`_; each table links the log file of every point
* input scripts: ``in.free.2026``, ``in.collide.2026``, ``in.sphere.2026`` are ``bench/in.free``,
  ``in.collide``, ``in.sphere`` of the SPARTA repository with ``-v seed``, ``-v steps`` (the timed run's
  length), ``-v statsevery`` and ``-v reorder`` (``global particle/reorder``) added, defaults unchanged
* GPU runs follow the ``*.gpu.steps`` decks: stats every 100 steps and ``global particle/reorder 10``
  (for Free too, which made it faster); 1000 timed steps for Free and Collide (the per-step rate after
  the equilibration does not depend on the run length), the deck's 1000 for Sphere.  CPU runs follow
  ``in.free`` / ``in.collide`` / ``in.sphere`` above: stats every 100 steps, 100 / 1000 timed steps
* each value is the median over 2-5 repetitions of the configuration tuned per machine and benchmark
  (ranks x threads, build, reorder period); the configuration is given with each value
* sizes: "8M" here is 8.0M particles (an 80x100x100 grid), "1M/node" 1.0M per node, and the node
  sweeps double from 32K (one GPU) or 1M (a node); the 2017 results used 8.192M (128x80x80) etc.
* in the plots, the 2026 additions are the square markers
"""


def update_bench_rst(site, details):
    p = os.path.join(site, "src", "bench.rst")
    text = open(p).read()
    for deck in DECKS:
        text = insert_details_rows(text, deck, details[deck])
    m = text.index("Machines and node hardware")
    nxt = text.index("How to build SPARTA and run the benchmarks", m + 30)
    # insert before the next section's title block (keep the underline intact)
    cut = text.rfind("\n\n", m, nxt - 2)
    text = text[:cut] + "\n" + MACHINES_RST + text[cut:]
    h = text.index("How to build SPARTA and run the benchmarks", nxt)
    nxt2 = text.index("How to interpret the plots", h + 30)
    cut = text.rfind("\n\n", h, nxt2 - 2)
    text = text[:cut] + "\n" + HOWTO_RST + text[cut:]
    # accelerator-package table: one row per new machine
    acc = re.search(r"^\| Machine +\| Hardware", text, re.M).start()  # the accelerator table's header row
    lines = text[acc:].split("\n")
    e = 0
    while e < len(lines) and (lines[e].startswith("+") or lines[e].startswith("|")):
        e += 1
    start = text.rfind("\n", 0, text.rfind("\n", 0, acc)) + 1  # the table's top border, above the header
    tbl = text[start:acc] + "\n".join(lines[:e])
    tlines = tbl.split("\n")
    t = parse_grid(tlines)
    t += [["perlmutter", "EPYC 7763", "yes", "yes", "no", "no"], ["perlmutter", "A100", "no", "no", "no", "yes"],
          ["alpine", "H200, RTX PRO 6000, L40", "no", "no", "no", "yes"]]
    text = text[:start] + "\n".join(render_grid(t)) + "\n" + "\n".join(lines[e:])
    with open(p, "w") as fh:
        fh.write(text)


# ---------------------------------------------------------------------------------------------
# reproducibility package
# ---------------------------------------------------------------------------------------------


def repro(site, all_points, roots):
    d = os.path.join(site, "bench", "repro_2026")
    os.makedirs(d, exist_ok=True)
    for deck in DECKS:  # the decks we ran, our header comment replaced by a neutral one
        src = open(os.path.join(BENCH, "decks", f"in.{deck}")).read().split("\n")
        first = next(i for i, ln in enumerate(src) if not ln.startswith("#"))
        with open(os.path.join(site, "bench", f"in.{deck}.2026"), "w") as fh:
            fh.write(f"# bench/in.{deck} of the SPARTA repository ({COMMIT[:8]}), unchanged except that the seed, the\n"
                     "# timed run's length (-v steps), the stats period (-v statsevery) and global particle/reorder\n"
                     "# (-v reorder) are index variables whose defaults are the original values.\n"
                     + "\n".join(src[first:]))
    cmds = {}
    for (deck, page), cols in all_points.items():
        for c, pts in cols.items():
            for x, pt in sorted(pts.items()):
                cmds.setdefault(c, []).append(f"# {deck} {page} x={x}: {fmt(pt.value)} ({pt.label}) -> {pt.log_name}\n"
                                              f"{pt.command} -log {pt.log_name}")
    for c, lines in cmds.items():
        fn = "run_" + re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_") + ".sh"
        with open(os.path.join(d, fn), "w") as fh:
            fh.write("#!/bin/bash\n# Every run behind the column '" + c + "' (one rep each; we ran 2-5 with -v seed 12345, "
                     "12346, ...).\n# spa = the build of build_sparta.sh for this machine; in.*.2026 from bench/.\n\n"
                     + "\n\n".join(lines) + "\n")
    shutil.copy(os.path.join(HERE, "build_sparta.sh"), d)
    shutil.copy(os.path.join(HERE, "README_repro.md"), os.path.join(d, "README.md"))


# ---------------------------------------------------------------------------------------------


def restore(site):
    """The clone's committed versions of what this script edits, and none of its own output."""
    files = EDITED + [f"src/bench/plot_{d}_{p}_best.rst" for d in DECKS for p in PAGE_TITLE]
    files += [f"bench/plot_{d}_{p}_best{s}.jpg" for d in DECKS for p in PAGE_TITLE for s in ("", "_small")]
    have = subprocess.run(["git", "-C", site, "ls-files", *files], capture_output=True, text=True).stdout.split()
    subprocess.run(["git", "-C", site, "checkout", "HEAD", "--", *have], check=True)
    machines = {m for _c, _p, _d, m, _h, _t in COLUMNS}
    pats = ["bench/repro_2026", f"bench/log.sparta.date={DATE}.*", "bench/in.*.2026"]
    pats += [f"{d}/plot_*_{m}_*" for d in ("src/bench", "bench") for m in machines]
    subprocess.run(["git", "-C", site, "clean", "-fdq", "--", *pats], check=True)


def check(site):
    """A few published values against the site's own logs."""
    ok = True
    for deck, page, col, x in (("free", "strong_8M", "SandyBridge", "1"), ("collide", "node", "P100-1", "1024000"),
                               ("sphere", "weak_16M", "Haswell", "4")):
        text = subprocess.run(["git", "-C", site, "show", f"HEAD:src/bench/plot_{deck}_{page}_best.rst"],
                              capture_output=True, text=True, check=True).stdout
        lines, s, e = first_table(text)
        t = parse_grid(lines[s:e])
        ci = t[0].index(col)
        row = next(r for r in t[1:] if r[0] == x)
        pub = value_of(row[ci])
        m = re.search(r"Run commands and logfile links for column " + re.escape(col) + r".*?\n\| " + x + r" +\|.*?<(log\.[^>]+)>",
                      text, re.S)
        log = os.path.join(site, "bench", m.group(1))
        loops = [ln for ln in open(log) if ln.startswith("Loop time")]
        mm = re.match(r"Loop time of ([\d.eE+-]+) on (\d+) procs for (\d+) steps with (\d+) particles", loops[-1])
        t_, _p, steps, npart = float(mm.group(1)), int(mm.group(2)), int(mm.group(3)), int(mm.group(4))
        nodes = int(x) if page.startswith(("strong", "weak")) else 1
        got = npart * steps / t_ / 1e6 / nodes
        # sphere's particle count changes during the run and "Loop time ... with N particles" is the
        # final count, not the one the site used: 2 % there, exact (< 1 %) for free / collide
        good = abs(got - pub) / pub < (0.02 if deck == "sphere" else 0.01)
        ok &= good
        print(f"check {deck} {page} {col} x={x}: published {pub}, log {got:.1f} -> {'OK' if good else 'MISMATCH'}")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--site", default="/home/aakash/sparta/sparta.github.io")
    p.add_argument("--alpine", default="cluster_logs/alpine/results")
    p.add_argument("--perlmutter", default="cluster_logs/perlmutter/results")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check and not check(a.site):
        sys.exit("published values do not match the site's logs")
    roots = {"alpine": a.alpine, "perlmutter": a.perlmutter}
    restore(a.site)
    ours = our_points(roots)
    all_points, details = {}, {d: [] for d in DECKS}
    for deck in DECKS:
        for page in PAGE_TITLE:
            cols = ours.get((deck, page), {})
            if not cols:
                continue
            all_points[(deck, page)] = update_best_page(a.site, deck, page, cols)
    for col, plat, _pd, machine, hw, tag in COLUMNS:  # per-machine pages (A100-1 shares perlmutter's GPU page)
        if col == "A100-1":
            continue
        for deck in DECKS:
            for page in PAGE_TITLE:
                pts = all_points.get((deck, page), {})
                cols = {c: pts[c] for c in pts if c == col or (col == "A100-4" and c == "A100-1")}
                if not cols:
                    continue
                name = machine_page(a.site, deck, page, machine, tag, hw, cols)
                kind = page.split("_")[0]
                if kind in ("core", "node"):  # the sweep's range, in the site's notation
                    size = (f"{xlabel(min(min(v) for v in cols.values()))}-"
                            f"{xlabel(max(max(v) for v in cols.values()))}")
                else:
                    size = page.split("_")[1] + ("/node" if kind == "weak" else "")
                details[deck].append([kind, "24Sep25", hw, machine, size, f"`plot <bench/{name}.jpg>`_",
                                      f"`table <bench/{name}.html>`_"])
    nlog = 0
    for (deck, page), cols in all_points.items():  # logs under the site's names
        for c, pts in cols.items():
            for pt in pts.values():
                dst = os.path.join(a.site, "bench", pt.log_name)
                with open(pt.log_src, errors="replace") as fi, open(dst, "w") as fo:
                    fo.write(sanitize(fi.read()))
                nlog += 1
    update_bench_rst(a.site, details)
    repro(a.site, all_points, roots)
    print(f"{len(all_points)} best pages, {sum(len(v) for v in details.values())} machine pages, {nlog} logs -> {a.site}")


if __name__ == "__main__":
    main()
