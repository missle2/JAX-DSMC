#!/usr/bin/env python3
"""Presentation figures (16:9, one slide each) from bench/figdata.py's CSVs.

    python3 bench/figdata.py && python3 bench/slide_figs.py [--data bench/figures/data] [--out bench/figures/slides]

  single_gpu.{png,pdf}     slide 1: best Mpsps per GPU, SPARTA/Kokkos vs sparta_jax, per deck and GPU,
                           with the sparta_jax / SPARTA ratio above each pair
  single_gpu_ratio.{png,pdf}  backup: sparta_jax / SPARTA throughput vs particles per GPU, per GPU
  gpu_scaling.{png,pdf}    slide 2: Perlmutter A100 strong (8M, 64M) and weak (1M, 16M per node)
                           scaling, Mpsps per GPU vs nodes, efficiency at each series' end

Colours: SPARTA slot 1 (blue), sparta_jax slot 2 (orange) as in every figure of the study; the
GPUs of the ratio plot take slots 3-7 (validated, light mode; contrast WARN -> direct labels and
distinct markers).
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DECKS = ["free", "collide", "sphere"]
GPUS = ["alp-h200", "alp-rtx6000", "pm-gpu", "alp-l40", "alp-mi100"]
GPU_LABEL = {"alp-h200": "H200", "alp-rtx6000": "RTX PRO\n6000", "pm-gpu": "A100", "alp-l40": "L40", "alp-mi100": "MI100"}
GPU_COLOR = {"alp-h200": "#00b894", "alp-rtx6000": "#f2a600", "pm-gpu": "#ee7fac", "alp-l40": "#008a17",
             "alp-mi100": "#6a4ce2"}
GPU_MARK = {"alp-h200": "o", "alp-rtx6000": "s", "pm-gpu": "D", "alp-l40": "^", "alp-mi100": "v"}
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#bbbbbb"
W, H = 13.333, 7.5  # 16:9 slide, inches

plt.rcParams.update({"font.size": 14, "axes.titlesize": 17, "axes.labelsize": 14, "xtick.labelsize": 12.5,
                     "ytick.labelsize": 12.5, "legend.fontsize": 13, "font.family": "DejaVu Sans"})


def read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def style(ax, grid_axis="y"):
    ax.grid(True, axis=grid_axis, color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)
    ax.tick_params(colors=TEXT2)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def kfmt(v):
    return f"{v / 1000:.1f}k" if v >= 10_000 else f"{v:,.0f}"


def slide_single(data, out):
    peak = {(r["platform"], r["deck"], r["code"]): r for r in read(os.path.join(data, "peak_gpu.csv"))}
    fig, axes = plt.subplots(1, 3, figsize=(W, H))
    pre_fix = False
    for ax, deck in zip(axes, DECKS):
        gpus = [g for g in GPUS if (g, deck, "jax") in peak or (g, deck, "sparta") in peak]
        ymax = max(float(peak[(g, deck, c)]["peak_mpsps"]) for g in gpus for c in ("sparta", "jax") if (g, deck, c) in peak)
        w = 0.38
        for i, g in enumerate(gpus):
            s, j = peak.get((g, deck, "sparta")), peak.get((g, deck, "jax"))
            if s:
                ax.bar(i - w / 2, float(s["peak_mpsps"]), w * 0.94, color=BLUE, zorder=3)
            else:
                ax.text(i - w / 2, ymax * 0.02, "n/a*", ha="center", va="bottom", fontsize=11, color=TEXT2, rotation=90)
            if j:
                ax.bar(i + w / 2, float(j["peak_mpsps"]), w * 0.94, color=ORANGE, zorder=3)
                pre_fix |= j["jax_rev"] == "pre-fix" and g.startswith("alp-")
            if s and j:
                top = max(float(s["peak_mpsps"]), float(j["peak_mpsps"]))
                ax.text(i, top + ymax * 0.02, f"{float(j['jax_over_sparta']):.1f}×", ha="center", va="bottom",
                        fontsize=13, color=TEXT, fontweight="bold")
        ax.set_xticks(range(len(gpus)), [GPU_LABEL[g] for g in gpus])
        ax.set_ylim(0, ymax * 1.14)
        ax.set_title(deck, color=TEXT, pad=10)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: kfmt(v)))
        style(ax)
    axes[0].set_ylabel("best Mpsps per GPU (any size)", color=TEXT)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
    fig.legend(handles, ["SPARTA/Kokkos", "sparta_jax"], loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    notes = ["×: sparta_jax / SPARTA (best vs best).  GPU protocol: stats every 100 steps; SPARTA with particle/reorder 10.",
             "* MI100: SPARTA's sphere deck aborts on the device (HIP); its free/collide throughput is also suspect (bug report)."]
    if pre_fix:
        notes.append("Alpine GPUs (H200, RTX PRO 6000, L40, MI100): sparta_jax collide/sphere from the revision before the "
                     "collision-loop fix.")
    fig.text(0.01, -0.02, "\n".join(notes), ha="left", va="top", fontsize=10.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out, "single_gpu")


def slide_ratio(data, out):
    rows = read(os.path.join(data, "single_gpu.csv"))
    by = defaultdict(dict)
    for r in rows:
        by[(r["platform"], r["deck"], r["code"])][int(r["particles"])] = float(r["mpsps"])
    fig, axes = plt.subplots(1, 3, figsize=(W, H), sharey=True)
    for ax, deck in zip(axes, DECKS):
        ends = []
        for g in GPUS:
            s, j = by.get((g, deck, "sparta"), {}), by.get((g, deck, "jax"), {})
            ns = sorted(set(s) & set(j))
            if not ns:
                continue
            ys = [j[n] / s[n] for n in ns]
            ax.plot(ns, ys, color=GPU_COLOR[g], marker=GPU_MARK[g], ms=6, lw=2.2, zorder=3)
            ends.append((ns[-1], ys[-1], GPU_LABEL[g].replace("\n", " "), GPU_COLOR[g]))
        ax.axhline(1.0, color=TEXT2, lw=1.2, ls="--", zorder=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(0.25, 40)
        x0, x1 = ax.get_xlim()
        ax.set_xlim(x0, x1 * 6)  # room for the end labels
        ax.set_xticks([t for t in (1e5, 1e6, 1e7, 1e8) if t <= x1])
        # end labels pushed apart (log axis: in decades) where lines end close together
        placed = []
        for x, y, lab, _c in sorted(ends, key=lambda e: e[1]):
            ly = np.log10(y)
            ly2 = max(ly, placed[-1] + 0.085) if placed else ly
            placed.append(ly2)
            ax.annotate(lab, (x, y), xytext=(x * 1.35, 10**ly2), textcoords="data", va="center", fontsize=11,
                        color=TEXT, arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.8) if ly2 - ly > 0.03 else None)
        ax.set_title(deck, color=TEXT, pad=10)
        ax.set_xlabel("particles per GPU", color=TEXT)
        style(ax, "both")
    axes[0].set_ylabel("sparta_jax / SPARTA throughput", color=TEXT)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: f"{v:g}×"))
    fig.text(0.01, -0.01, "Same particle count on one GPU; above the dashed line sparta_jax is faster.  MI100 SPARTA "
             "sphere aborts (no ratio).", ha="left", va="top", fontsize=10.5, color=TEXT2)
    fig.tight_layout()
    save(fig, out, "single_gpu_ratio")


def slide_scaling(data, out):
    rows = [r for r in read(os.path.join(data, "scaling_pm-gpu.csv"))]
    series = defaultdict(dict)
    for r in rows:
        series[(r["kind"], r["code"], r["deck"], int(r["size"]))][int(r["nodes"])] = float(r["mpsps_per_device"])
    fig, axes = plt.subplots(2, 3, figsize=(W, H), sharex=True)
    nodes = [1, 2, 4, 8, 16, 32]
    for i, kind in enumerate(("strong", "weak")):
        sizes = sorted({k[3] for k in series if k[0] == kind})
        for j, deck in enumerate(DECKS):
            ax = axes[i][j]
            ymax, ends = 0.0, []
            for code, color, mk in (("sparta", BLUE, "o"), ("jax", ORANGE, "s")):
                for s_i, size in enumerate(sizes):
                    pts = series.get((kind, code, deck, size))
                    if not pts:
                        continue
                    ns = sorted(pts)
                    ys = [pts[n] for n in ns]
                    ymax = max(ymax, max(ys))
                    big = s_i == len(sizes) - 1
                    ax.plot(ns, ys, color=color, lw=2.4, ls="-" if big else "--", marker=mk, ms=7,
                            mfc=color if big else "white", mec=color, mew=1.8, zorder=3)
                    if len(ns) > 1:
                        ends.append((ns[-1], ys[-1], f"{ys[-1] / ys[0]:.0%}"))
            ax.set_xscale("log", base=2)
            ax.set_xticks(nodes, [str(n) for n in nodes])
            ax.set_xlim(0.8, 52)
            ax.set_ylim(0, ymax * 1.12 if ymax else 1)
            lo, hi = ax.get_ylim()
            placed = []
            for f, x, t in sorted(((y - lo) / (hi - lo), x, t) for x, y, t in ends):
                f2 = max(f, placed[-1] + 0.075) if placed else f
                placed.append(f2)
                ax.annotate(t, (x, lo + f * (hi - lo)), xytext=(x * 1.13, lo + f2 * (hi - lo)), textcoords="data",
                            va="center", fontsize=11, color=TEXT2)
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _p: kfmt(v)))
            style(ax, "both")
            if i == 0:
                ax.set_title(deck, color=TEXT, pad=8)
            if j == 0:
                ax.set_ylabel(("strong" if kind == "strong" else "weak") + "\nMpsps per GPU", color=TEXT)
            if i == 1:
                ax.set_xlabel("nodes (4 GPUs each)", color=TEXT)
    from matplotlib.lines import Line2D

    h = [Line2D([], [], color=BLUE, lw=2.4, marker="o", ms=7), Line2D([], [], color=ORANGE, lw=2.4, marker="s", ms=7),
         Line2D([], [], color=TEXT2, lw=2.4, ls="-", marker="o", ms=7, mfc=TEXT2),
         Line2D([], [], color=TEXT2, lw=2.4, ls="--", marker="o", ms=7, mfc="white")]
    fig.legend(h, ["SPARTA/Kokkos", "sparta_jax", "64M strong · 16M/node weak", "8M strong · 1M/node weak"],
               loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.text(0.01, -0.01, "Perlmutter, 4× A100 40GB per node.  Flat = ideal scaling; label = parallel efficiency at the "
             "last point vs the first.", ha="left", va="top", fontsize=10.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, out, "gpu_scaling")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="bench/figures/data")
    p.add_argument("--out", default="bench/figures/slides")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    slide_single(a.data, a.out)
    slide_ratio(a.data, a.out)
    slide_scaling(a.data, a.out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
