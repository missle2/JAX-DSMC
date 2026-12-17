"""hitsel figures (2026-12-11): where the wall-hit normal slope is mispriced, from the shift
route by bin (shift_fd.py --route sel / selt) against each estimator's sum of g . n over the
same hits (hitbins_adj.py).  PNGs to examples/mesh/figures/fitgate/; the numbers behind them
to scratch/fitgate/out/hitsel_bins.json (read by adjoint_tables.py).

    PYTHONPATH=. python3 scratch/fitgate/hitsel_figures.py
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, "scratch/fitgate")
import hitbins as HB  # noqa: E402

RES = "examples/mesh/results/fitgate"
FIG = Path("examples/mesh/figures/fitgate")
OUT = Path("scratch/fitgate/out/hitsel_bins.json")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {  # estimator: (colour, marker) -- categorical slots 1-3, shape as secondary encoding
    "production": ("#257de0", "s"),
    "own c": ("#f47230", "D"),
    "wall c": ("#00b894", "^"),
}
EST = {"production": "cell_along_pool_plane", "own c": "cellwf_split_pool_plane",
       "wall c": "cellwf_split_wall_pool_plane"}  # fmt: skip
CASES = (("c10_spec", "c10_spec_hm", "Specular wall, M 10 Kn 0.5"),
         ("c10_diff", "c10_diff_wf", "Diffuse wall, M 10 Kn 0.5"))  # fmt: skip
BIN_LABELS = [f"{r}\n{m}" for r in ("0-22°", "22-45°", "45-90°", ">90°") for m in ("obl", "nrm")]
EPS = 0.2


def merged(pattern):
    rows = {}
    for p in sorted(glob.glob(f"{RES}/{pattern}")):
        for line in open(p):
            r = json.loads(line)
            rows.setdefault(r["seed"], {}).update(r)
    return list(rows.values())


def mse(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1) / len(x) ** 0.5)


def region_weights():
    """Uniform-in-angle means of the controls' weights over each region (``|theta - pi|``
    bins): cos 2 theta and the nose bump's max(0, -cos theta)^4."""
    edges = (0.0, *HB.REGION_EDGES, 180.0)
    out = {"cos2": [], "cos4": [], "radius": []}
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        d = np.radians(np.linspace(a, b, 2001))
        theta = np.pi - d
        out["cos2"].append(float(np.mean(np.cos(2 * theta))))
        out["cos4"].append(float(np.mean(np.maximum(0.0, -np.cos(theta)) ** 4)))
        out["radius"].append(1.0)
    return out


def collect(fd_gate, adj_gate):
    fd = merged(f"sel_{fd_gate}_s*.jsonl")
    adj = merged(f"hitadj_{adj_gate}_s*.jsonl")
    fdt = merged(f"selt_{fd_gate}_s*.jsonl")
    res = {"fd_seeds": len(fd), "adj_seeds": len(adj), "rows": list(HB.ROWS), "fd": {},
           "fd_seed": {}, "adj": {}, "tan_fd": {}, "tan_adj": {}}  # fmt: skip
    for row in HB.ROWS:
        res["fd"][row] = mse([r[f"fd_sel_{row}_{EPS}"] for r in fd])
        res["fd_seed"][row] = [r[f"fd_sel_{row}_{EPS}"] for r in fd]
    res["fd"]["all_0.1"] = mse([r["fd_sel_all_0.1"] for r in fd])
    for name, v in EST.items():
        b = np.stack([np.asarray(r["bins"][v]) for r in adj])  # seeds, rows, cols
        res["adj"][name] = {
            row: {c: mse(b[:, i, j]) for j, c in enumerate(HB.COLS)}
            for i, row in enumerate(HB.ROWS)
        }
        if fdt:
            t = np.stack([np.asarray(r["tan"][v]) for r in adj])
            res["tan_adj"][name] = {
                row: {c: mse(t[:, i, j]) for j, c in enumerate(HB.TAN_COLS)}
                for i, row in enumerate(HB.TAN_ROWS)
            }
    for row in HB.TAN_ROWS:
        k = f"fd_selt_{row}_0.1"
        if fdt and k in fdt[0]:
            res["tan_fd"][row] = mse([r[k] for r in fdt])
    return res


def implied(res, weights):
    """The control-level error of the shift part of pathwise_x implied by the bins (specular:
    a wall move delta w shifts each reflected particle by 2 delta w): ``2 sum_b (adj_b -
    FD_b) w_b`` over the 8 region x mu bins, the FD's seed-to-seed spread propagated."""
    rows = HB.ROWS[:8]
    fd_seed = np.array([res["fd_seed"][r] for r in rows])  # bins, seeds
    out = {}
    for name in res["adj"]:
        out[name] = {}
        for ctrl, w in weights.items():
            wb = np.repeat(np.asarray(w), 2)
            adj = sum(2 * res["adj"][name][r]["n_tot"][0] * wb[i] for i, r in enumerate(rows))
            fd_c = 2 * (wb[:, None] * fd_seed).sum(axis=0)
            m, se = mse(fd_c)
            out[name][ctrl] = (adj - m, se)
    return out


def style(ax):
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.axhline(0.0, color=INK2, lw=0.8)


def fig_bins(data):
    fig, axes = plt.subplots(2, 1, figsize=(11, 8.2), sharex=True)
    x = np.arange(8)
    for ax, (fd_gate, _adj, title) in zip(axes, CASES, strict=True):
        res = data[fd_gate]
        style(ax)
        m = np.array([res["fd"][r][0] for r in HB.ROWS[:8]])
        s = np.array([res["fd"][r][1] for r in HB.ROWS[:8]])
        ax.errorbar(x - 0.24, m, yerr=2 * s, fmt="o", ms=8, color=INK, mec="white", mew=1.5,
                    elinewidth=2, capsize=0, label="shift-route FD (±2σ)", zorder=4)  # fmt: skip
        for k, (name, (col, mk)) in enumerate(SERIES.items()):
            a = np.array([res["adj"][name][r]["n_tot"][0] for r in HB.ROWS[:8]])
            ae = np.array([res["adj"][name][r]["n_tot"][1] for r in HB.ROWS[:8]])
            ax.errorbar(x - 0.08 + 0.16 * k, a, yerr=2 * ae, fmt=mk, ms=8, color=col, mec="white",
                        mew=1.5, elinewidth=2, capsize=0, label=f"adjoint, {name}", zorder=3)  # fmt: skip
        for b in (1.5, 3.5, 5.5):
            ax.axvline(b, color=GRID, lw=1.0, zorder=0)
        ax.set_title(f"{title}: {res['fd_seeds']} FD seeds, {res['adj_seeds']} adjoint seeds",
                     loc="left", color=INK, fontsize=12)  # fmt: skip
        ax.set_ylabel("d J / d ε per bin\n(Σ g·n over the bin's hits)", color=INK)
    axes[0].legend(loc="upper right", frameon=False, ncol=2, fontsize=10, labelcolor=INK)
    axes[1].set_xticks(x, BIN_LABELS)
    axes[1].set_xlabel("hit bin: angle from the nose, outgoing direction (obl: v_n/|v| < 0.7, "
                       "nrm: ≥ 0.7)", color=INK)  # fmt: skip
    fig.suptitle("Normal slope of the value at wall hits, by bin: shift route vs adjoint",
                 x=0.01, ha="left", color=INK, fontsize=14)  # fmt: skip
    fig.tight_layout()
    fig.savefig(FIG / "hitsel_normal_slope.png", dpi=150, facecolor="white")
    plt.close(fig)


def fig_parts(data):
    """The wall-frame split (own c) per bin: its T part (-T / v_n: flight advance) and the
    tangential correction (-v_t . g_t / v_n), against the FD."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(8)
    for ax, (fd_gate, _adj, title) in zip(axes, CASES, strict=True):
        res = data[fd_gate]
        style(ax)
        a = res["adj"]["own c"]
        tp = np.array([a[r]["n_T"][0] for r in HB.ROWS[:8]])
        tot = np.array([a[r]["n_tot"][0] for r in HB.ROWS[:8]])
        rest = tot - tp
        ax.bar(x - 0.19, tp, 0.36, color="#f47230", label="split: T part, −T/v_n")
        ax.bar(x + 0.19, rest, 0.36, color="#6a4ce2", label="split: tangential part, −v_t·g_t/v_n")
        m = np.array([res["fd"][r][0] for r in HB.ROWS[:8]])
        s = np.array([res["fd"][r][1] for r in HB.ROWS[:8]])
        ax.errorbar(x, m, yerr=2 * s, fmt="o", ms=8, color=INK, mec="white", mew=1.5,
                    elinewidth=2, capsize=0, label="FD (±2σ)", zorder=4)  # fmt: skip
        ax.plot(x, tot, "D", ms=7, color="#f47230", mec=INK, mew=1.0, label="split total",
                zorder=5)  # fmt: skip
        ax.set_xticks(x, BIN_LABELS, fontsize=9)
        ax.set_title(title, loc="left", color=INK, fontsize=12)
    axes[0].set_ylabel("d J / d ε per bin", color=INK)
    axes[0].legend(loc="upper right", frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("Wall-frame split (own c), per bin: which part of n·g = (−T − v_t·g_t)/v_n "
                 "misses the FD", x=0.01, ha="left", color=INK, fontsize=13)  # fmt: skip
    fig.tight_layout()
    fig.savefig(FIG / "hitsel_split_parts.png", dpi=150, facecolor="white")
    plt.close(fig)


def fig_tangential(data):
    res = data["c10_diff"]
    if not res["tan_fd"]:
        return
    fig, ax = plt.subplots(figsize=(8, 4.4))
    style(ax)
    x = np.arange(len(HB.TAN_ROWS))
    m = np.array([res["tan_fd"][r][0] for r in HB.TAN_ROWS])
    s = np.array([res["tan_fd"][r][1] for r in HB.TAN_ROWS])
    ax.errorbar(x - 0.24, m, yerr=2 * s, fmt="o", ms=8, color=INK, mec="white", mew=1.5,
                elinewidth=2, capsize=0, label="tangential-shift FD (±2σ)", zorder=4)  # fmt: skip
    for k, (name, (col, mk)) in enumerate(SERIES.items()):
        a = np.array([res["tan_adj"][name][r]["t_tot"][0] for r in HB.TAN_ROWS])
        ae = np.array([res["tan_adj"][name][r]["t_tot"][1] for r in HB.TAN_ROWS])
        ax.errorbar(x - 0.08 + 0.16 * k, a, yerr=2 * ae, fmt=mk, ms=8, color=col, mec="white",
                    mew=1.5, elinewidth=2, capsize=0, label=f"adjoint, {name}", zorder=3)  # fmt: skip
    ax.set_xticks(x, ["0-22°", "22-45°", "45-90°", ">90°", "all"])
    ax.set_ylabel("d J / d ε (Σ g·t over the region's hits)", color=INK)
    ax.set_title("Diffuse wall: tangential slope at re-emission, by region (eps 0.1)", loc="left",
                 color=INK, fontsize=12)  # fmt: skip
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "hitsel_diffuse_tangential.png", dpi=150, facecolor="white")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    data = {fd: collect(fd, adj) for fd, adj, _t in CASES}
    data["c10_spec_M032"] = collect("c10_spec_M032", "c10_spec_M032_hm")
    data["implied_c10_spec"] = implied(data["c10_spec"], region_weights())
    fig_bins(data)
    fig_parts(data)
    fig_tangential(data)
    for d in data.values():
        d.pop("fd_seed", None) if isinstance(d, dict) else None
    OUT.write_text(json.dumps(data, indent=1))
    print("implied shift-part control errors (adjoint - FD), specular M10:")
    for name, v in data["implied_c10_spec"].items():
        print(f"  {name:10s} " + "  ".join(f"{c} {m:+.4f} ± {s:.4f}" for c, (m, s) in v.items()))
    print(f"wrote {OUT} and {FIG}/hitsel_*.png")


if __name__ == "__main__":
    main()
