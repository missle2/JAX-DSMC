#!/usr/bin/env python3
"""Multi-node strong and weak scaling figures from the synced results.

    python3 bench/scaling_fig.py [--results cluster_logs/perlmutter/results] [--out bench/figures/scaling]

Points are the runs bench/matrix.py plans for `strong` / `weak` (the platform's tuned per-deck
settings, GPU protocol on GPUs, full nodes), matched to rows exactly as the planner's done_reps
does -- so tuning rows, other variants and other stats protocols never enter.  Median over reps.

  scaling_<platform>.png / .csv   Mpsps per GPU (per node on CPU) vs nodes; strong 8M and 64M,
                                  weak 1M and 16M per node.  Ideal scaling is a horizontal line;
                                  the label at each series' last point is its parallel efficiency
                                  against the series' first (smallest) node count.
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matrix  # noqa: E402

DECKS = ["free", "collide", "sphere"]
BLUE, ORANGE = "#257de0", "#f47230"  # dataviz reference palette: slot 1 SPARTA, slot 2 sparta_jax
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
NAME = {"pm-gpu": "Perlmutter GPU (4x A100 40GB per node)", "pm-cpu": "Perlmutter CPU (2x EPYC 7763 per node)"}


def matching(run, platform, rows):
    """Mpsps of the rows recorded for exactly this planned run (bench/matrix.done_reps)."""
    steps = run.steps or matrix.DECK_STEPS[run.deck]
    procs = matrix.row_procs(run, platform)
    jv = matrix.jax_headline(platform)
    return [
        r["mpsps"]
        for r in rows
        if r.get("machine", "").startswith(platform)
        and (run.code != "jax" or r.get("jax") == jv)
        and r["code"] == run.code
        and r["variant"] == run.variant
        and r["deck"] == run.deck
        and r["particles"] == run.particles
        and r["procs"] == procs
        and r["steps"] == steps
        and r.get("stats_every", matrix.DECK_STATS[r["deck"]]) == (run.stats or matrix.DECK_STATS[run.deck])
        and matrix._row_reorder(r) == (matrix._reorder(run.accel) if run.code == "sparta" else 0)
    ]


def collect(platform, rows):
    """{(kind, code, deck, size): {nodes: median Mpsps of the whole run}}; size = total particles
    (strong) or particles per node (weak)."""
    cfg = matrix.best_config(platform)
    out = {}
    for kind, fn in (("strong", matrix.runs_strong), ("weak", matrix.runs_weak)):
        for n in matrix.NODES:
            for run in fn(platform, n, [], 1e12, ["sparta", "jax"], cfg):
                x = matching(run, platform, rows)
                if not x:
                    continue
                size = run.particles if kind == "strong" else run.particles // n
                out.setdefault((kind, run.code, run.deck, size), {})[n] = (statistics.median(x), len(x), run.variant)
    return out


def dodge(ax, ends, gap=0.045):
    """Efficiency labels right of their series' last point, pushed apart vertically (in axes
    fraction) where series end close together."""
    lo, hi = ax.get_ylim()
    pts = sorted(((y - lo) / (hi - lo), x, t) for x, y, t in ends)
    placed = []
    for f, x, t in pts:
        f2 = max(f, placed[-1] + gap) if placed else f
        placed.append(f2)
        ax.annotate(t, (x, lo + f * (hi - lo)), xycoords="data", xytext=(x * 1.12, lo + f2 * (hi - lo)),
                    textcoords="data", va="center", fontsize=7.5, color=TEXT2)


def label(n):
    return f"{n // 1_000_000}M" if n % 1_000_000 == 0 else f"{n / 1e6:g}M"


def fig(platform, data, out):
    pf = matrix.PLATFORMS[platform]
    per = pf["devices"] if pf["gpu"] else 1  # per GPU on GPU nodes, per node on CPU
    unit = "GPU" if pf["gpu"] else "node"
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2), sharex=True, squeeze=False)
    csvrows = []
    for i, kind in enumerate(("strong", "weak")):
        sizes = sorted({k[3] for k in data if k[0] == kind})
        for j, deck in enumerate(DECKS):
            ax = axes[i][j]
            ymax = 0.0
            ends = []  # (x, y, efficiency label) of each series' last point
            for code, color, cname in (("sparta", BLUE, "SPARTA/Kokkos"), ("jax", ORANGE, "sparta_jax")):
                for s_i, size in enumerate(sizes):
                    pts = data.get((kind, code, deck, size))
                    if not pts:
                        continue
                    ns = sorted(pts)
                    ys = [pts[n][0] / (n * per) for n in ns]
                    ymax = max(ymax, max(ys))
                    big = s_i == len(sizes) - 1
                    tag = label(size) + ("" if kind == "strong" else "/node")
                    ax.plot(ns, ys, color=color, lw=2, ls="-" if big else "--", marker="o" if code == "sparta" else "s",
                            ms=6, mfc=color if big else "white", mec=color, mew=1.5, zorder=3,
                            label=f"{cname}, {tag}")
                    if len(ns) > 1:
                        ends.append((ns[-1], ys[-1], f"{ys[-1] / ys[0]:.0%}"))
                    for n, y in zip(ns, ys):
                        csvrows.append([platform, kind, deck, code, pts[n][2], size, n, pts[n][1],
                                        round(pts[n][0], 1), round(y, 1), round(y / ys[0], 3)])
            ax.set_xscale("log", base=2)
            ax.set_xticks(matrix.NODES, [str(n) for n in matrix.NODES])
            ax.set_xlim(0.8, 45)
            ax.set_ylim(0, ymax * 1.15 if ymax else 1)
            dodge(ax, ends)
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color("#bbbbbb")
            ax.tick_params(colors=TEXT2, labelsize=8)
            if i == 0:
                ax.set_title(deck, fontsize=11, color=TEXT)
            if j == 0:
                what = "strong (fixed total)" if kind == "strong" else "weak (fixed per node)"
                ax.set_ylabel(f"{what}\nMpsps per {unit}", fontsize=9, color=TEXT)
            if i == 1:
                ax.set_xlabel("nodes", fontsize=9, color=TEXT)
    seen = {}
    for row in axes:
        for ax in row:
            for h, lab in zip(*ax.get_legend_handles_labels()):
                seen.setdefault(lab, h)
    order = sorted(seen, key=lambda s: (not s.startswith("SPARTA"), "/node" in s, float(s.split(", ")[1].split("M")[0])))
    fig.legend([seen[k] for k in order], order, loc="upper center", ncol=4, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"{NAME.get(platform, platform)}: multi-node scaling (preliminary; ideal = flat; "
                 "labels = efficiency vs the first point)", y=1.045, fontsize=11.5, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    png = os.path.join(out, f"scaling_{platform}.png")
    fig.savefig(png, dpi=150, bbox_inches="tight")
    with open(os.path.join(out, f"scaling_{platform}.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([["platform", "kind", "deck", "code", "variant", "size", "nodes", "reps",
                                   "mpsps_median", f"mpsps_per_{unit}", "efficiency"]] + csvrows)
    return png, csvrows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="cluster_logs/perlmutter/results")
    p.add_argument("--platform", nargs="+", default=["pm-gpu", "pm-cpu"])
    p.add_argument("--out", default="bench/figures/scaling")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for plat in a.platform:
        rows = matrix.load_rows(os.path.join(a.results, plat))
        data = collect(plat, rows)
        if not any(len(v) > 1 for v in data.values()):
            print(f"{plat}: no multi-node series yet")
            continue
        png, csvrows = fig(plat, data, a.out)
        print(f"{plat}: {len(csvrows)} points -> {png}")


if __name__ == "__main__":
    main()
