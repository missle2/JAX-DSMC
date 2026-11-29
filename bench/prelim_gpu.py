#!/usr/bin/env python3
"""Preliminary single-GPU analysis from synced results (cluster_logs/<site>/results).

    python3 bench/figdata.py && python3 bench/prelim_gpu.py [--data bench/figures/data] [--out bench/figures/prelim]

Plots bench/figdata.py's single-GPU points and SPARTA timer sections (Move / Coll / Sort / Comm /
Modify / Output of the timed run).  Writes:
  single_gpu.png / .csv   Mpsps per GPU vs particles: SPARTA as run, SPARTA without its Output
                          section, sparta_jax (median over reps; per-deck tuned JAX variant)
  sparta_sections.png/.csv SPARTA's time per step by section, 16.4M particles per GPU
Series: SPARTA under the GPU protocol (stats 100, particle/reorder 10) and sparta_jax at stats 100
(its per-deck tuned variant).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figdata  # noqa: E402

PLATFORMS = ["alp-h200", "alp-rtx6000", "pm-gpu", "alp-l40", "alp-mi100"]  # A100: Perlmutter's (Alpine's queue)
NAME = {"alp-h200": "H200", "alp-rtx6000": "RTX PRO 6000", "alp-a100": "A100 40GB", "alp-l40": "L40",
        "alp-mi100": "MI100", "pm-gpu": "A100 40GB (Perlmutter)"}
DECKS = ["free", "collide", "sphere"]
# dataviz reference palette (light), validated: slot 1 blue = SPARTA, slot 2 orange = sparta_jax
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SECTIONS = figdata.SECTIONS
SEC_COLOR = {"Move": "#257de0", "Coll": "#00b894", "Sort": "#6a4ce2", "Comm": "#f2a600", "Modify": "#ee7fac",
             "Output": "#f47230"}


def load(data_dir):
    """bench/figdata.py's single_gpu.csv and sparta_sections.csv."""
    data = defaultdict(dict)  # (plat, deck, code) -> particles -> mpsps
    with open(os.path.join(data_dir, "single_gpu.csv")) as fh:
        for r in csv.DictReader(fh):
            data[(r["platform"], r["deck"], r["code"])][int(r["particles"])] = float(r["mpsps"])
    secs = {}
    with open(os.path.join(data_dir, "sparta_sections.csv")) as fh:
        for r in csv.DictReader(fh):
            secs[(r["platform"], r["deck"])] = {k: float(r[f"{k}_ms"]) for k in SECTIONS}
    return data, secs


def fig_single(data, out):
    plats = [p for p in PLATFORMS if any((p, d, c) in data for d in DECKS for c in ("sparta", "jax"))]
    fig, axes = plt.subplots(len(plats), 3, figsize=(12, 2.6 * len(plats)), sharex=True, squeeze=False)
    rows = []
    styles = {
        "sparta": dict(color=BLUE, ls="-", marker="o", mfc=BLUE, label="SPARTA/Kokkos, GPU protocol"),
        "jax": dict(color=ORANGE, ls="-", marker="s", mfc=ORANGE, label="sparta_jax (tuned), stats 100"),
    }
    for i, p in enumerate(plats):
        for j, d in enumerate(DECKS):
            ax = axes[i][j]
            ymax = 0
            for s, st in styles.items():
                pts = sorted(data.get((p, d, s), {}).items())
                if not pts:
                    continue
                xs, ys = zip(*pts)
                ymax = max(ymax, max(ys))
                ax.plot(xs, ys, lw=2, ms=5, mec=st["color"], mew=1.5, color=st["color"], ls=st["ls"],
                        marker=st["marker"], mfc=st["mfc"], label=st["label"], zorder=3)
                k = max(range(len(ys)), key=ys.__getitem__)
                if True:  # peak labels
                    ax.annotate(f"{ys[k]:.0f}", (xs[k], ys[k]), textcoords="offset points",
                                xytext=(0, 6 if s == "jax" else -12), ha="center", fontsize=7.5, color=TEXT)
                for x, y in pts:
                    rows.append([NAME[p], d, s, x, round(y, 2)])
            ax.set_xscale("log")
            ax.set_ylim(0, ymax * 1.18 if ymax else 1)
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color("#bbbbbb")
            ax.tick_params(colors=TEXT2, labelsize=8)
            if i == 0:
                ax.set_title(d, fontsize=11, color=TEXT)
            if j == 0:
                ax.set_ylabel(f"{NAME[p]}\nMpsps per GPU", fontsize=9, color=TEXT)
            if i == len(plats) - 1:
                ax.set_xlabel("particles per GPU", fontsize=9, color=TEXT)
    seen = {}
    for row in axes:
        for ax in row:
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                seen.setdefault(ll, hh)
    order = [st["label"] for st in styles.values() if st["label"] in seen]
    h, lab = [seen[x] for x in order], order
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Single GPU throughput (preliminary; GPU protocol: stats 100, SPARTA particle/reorder 10)", y=1.025, fontsize=12,
                 color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(out, "single_gpu.png"), dpi=150, bbox_inches="tight")
    with open(os.path.join(out, "single_gpu.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([["gpu", "deck", "series", "particles", "mpsps_median"]] + rows)


def fig_sections(secs, out):
    keys = [(p, d) for d in ("free", "collide", "sphere") for p in PLATFORMS if (p, d) in secs]
    if not keys:
        return
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(keys) + 1.4))
    rows = []
    for y, (p, d) in enumerate(keys):
        s = secs[(p, d)]
        left = 0.0
        for k in SECTIONS:
            if s[k] <= 0:
                continue
            ax.barh(y, s[k], left=left, height=0.62, color=SEC_COLOR[k], edgecolor="white", linewidth=2,
                    label=k if y == 0 or k not in [t.get_label() for t in ax.patches] else None)
            left += s[k]
        ax.text(left, y, f"  {left:.2f} ms", va="center", fontsize=8, color=TEXT)
        rows.append([NAME[p], d] + [round(s[k], 4) for k in SECTIONS] + [round(left, 4)])
    ax.set_yticks(range(len(keys)), [f"{d} · {NAME[p]}" for p, d in keys], fontsize=8.5, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlabel("SPARTA time per step at 16.4M particles, GPU protocol (ms), by timer section", fontsize=9,
                  color=TEXT)
    ax.grid(True, axis="x", color=GRID)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SEC_COLOR[k]) for k in SECTIONS]
    ax.legend(handles, SECTIONS, ncol=6, frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "sparta_sections.png"), dpi=150, bbox_inches="tight")
    with open(os.path.join(out, "sparta_sections.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([["gpu", "deck"] + [f"{k}_ms" for k in SECTIONS] + ["total_ms"]] + rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="bench/figures/data", help="bench/figdata.py's output")
    p.add_argument("--out", default="bench/figures/prelim")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data, secs = load(a.data)
    fig_single(data, a.out)
    fig_sections(secs, a.out)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
