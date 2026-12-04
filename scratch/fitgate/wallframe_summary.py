"""wallframe (2026-12-04 cluster group): the wall-frame slope, the wall order form and the hit
map in the collision field, scored against the finite differences.

Estimators (one backward per gate, several slope fits on it):

* ``production``: ``cell_along_pool_plane`` with the fitted order form (``order_alt``);
* ``order wall``: the same fit, the order term through the wall map;
* ``lab split``: the normal slope from the forward's split of a normal shift on the lab fit
  (``cell_split_wall_pool_plane``);
* ``frame split``: the same on the wall-frame fit (``cellwf_split_wall_pool_plane``: the
  order term's wall-point increment in T; ``cellwf_split_pool_plane``: the backward's own);

each from the ``_wf`` gate (the backward as before) and the ``_hw`` gate (the forward's wall
map in the backward's collision field, ``ensemble_device.HitMap``).

FDs: each parent's own unswitched central FD (h 0.1, seed-paired: ``lab.finite_differences``;
the excess is the mean of the per-seed ``adjoint - FD`` over the FD mean, its error from the
paired differences) and the switched FD where measured (body moved with the state held at the
capture's start: no captured-horizon truncation; split_fd --switch).

Outputs: ``scratch/fitgate/out/wallframe.md`` (tables) and, in
``examples/mesh/figures/fitgate/``, ``wallframe_forest.png`` (every gate x estimator over
its FD, 2 sigma bars), ``wallframe_hitmap.png`` (the hit map's paired effect against the
dump estimate), ``wallframe_terms.png`` (the term budget at M 10 and M 3).

    PYTHONPATH=. python3 scratch/fitgate/wallframe_summary.py
"""

import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, "scratch/fitlab")
import lab  # noqa: E402

RES = Path("examples/mesh/results/fitgate")
FIG = Path("examples/mesh/figures/fitgate")
OUT = Path("scratch/fitgate/out")
BASE = "cell_along_pool_plane"
TERMS = ("pathwise_x", "pathwise_v", "pathwise_tally", "score", "timing", "silhouette", "order")
# (label, variant, order key)
EST = (
    ("production", BASE, "order_alt"),
    ("order wall", BASE, "order"),
    ("lab split", "cell_split_wall_pool_plane", "order"),
    ("frame split", "cellwf_split_wall_pool_plane", "order"),
    ("frame split, own c", "cellwf_split_pool_plane", "order"),
)
# (parent gate, control, lab case for the unswitched FD, note)
GATES = (
    ("c10_spec", "radius", "spec", "M 10 Kn 0.5"),
    ("c10_spec_m2", "mode2", "spec", "M 10 Kn 0.5"),
    ("c10_spec_h1000", "radius", "spec", "M 10, 1000 steps"),
    ("c10_spec_M3_kn02", "radius", None, "M 3 Kn 0.2"),
    ("c10_spec_kn2", "radius", "spec_kn2", "M 10 Kn 2"),
    ("c10_spec_dt2", "radius", "spec_dt2", "M 10, dt / 2"),
    ("c10_spec_2dt", "radius", "spec_2dt", "M 10, 2 dt"),
    ("c03_spec_m2", "mode2", "m03_spec", "M 0.32"),
    ("c25_spec_m2", "mode2", "m25_spec", "M 25"),
    ("c10_diff", "radius", "drag", "diffuse M 10"),
    ("c10_diff_m2", "mode2", "drag", "diffuse M 10"),
)
LABEL = {"radius": "radius", "mode2": "cos 2θ"}


def switched_fd():
    """``{gate: (mean, s.e.)}`` of the switched FDs (inverse-variance over h where several)."""
    def load(pattern, key):
        xs = [json.loads(x)[key] for p in glob.glob(str(RES / pattern))
              for x in open(p)]  # fmt: skip
        x = np.asarray(xs)
        return x.mean(), x.std(ddof=1) / len(x) ** 0.5

    def pool(*ms):
        w = np.array([1 / s**2 for _, s in ms])
        return float(np.sum(w * np.array([m for m, _ in ms])) / w.sum()), float(w.sum() ** -0.5)

    return {
        "c10_spec": pool(load("splitsw_c10_spec_h0.05_s*.jsonl", "fd_L300"),
                         load("splitsw_c10_spec_h0.025_s*.jsonl", "fd_L300")),
        "c10_spec_h1000": pool(load("splitsw_c10_spec_h0.05_s*.jsonl", "fd_L1000"),
                               load("splitsw_c10_spec_h0.025_s*.jsonl", "fd_L1000")),
        "c10_spec_m2": load("splitsw_c10_spec_m2_*.jsonl", "fd_L300"),
        "c10_spec_M3_kn02": load("splitsw_c10_spec_M3_kn02_h0.05_s*.jsonl", "fd_L300"),
    }  # fmt: skip


def rows(gate):
    out = {}
    for p in glob.glob(str(RES / f"{gate}_base_s*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            if r.get("gate") == gate and "terms" in r:
                out[r["seed"]] = r
    return out


def total(r, variant, order_key):
    t = r["terms"][variant]
    return sum(t[k] for k in TERMS if k != "order") + t[order_key] + r["volume"]


def score(adj, fd_by_seed, seeds, sw):
    """``{"un": (excess, se, n), "sw": (ratio, se)}``: the paired excess over the unswitched
    FD and the ratio to the switched one."""
    out = {}
    have = [i for i, s in enumerate(seeds) if s in fd_by_seed]
    if len(have) >= 2:
        a = adj[have]
        f = np.array([fd_by_seed[seeds[i]] for i in have])
        d = a - f
        out["un"] = (d.mean() / f.mean(), d.std(ddof=1) / len(d) ** 0.5 / abs(f.mean()), len(d))
    if sw is not None:
        m, s = sw
        r = adj.mean() / m
        se = abs(r) * np.hypot(adj.std(ddof=1) / len(adj) ** 0.5 / abs(adj.mean()), s / abs(m))
        out["sw"] = (r, se)
    return out


def collect():
    sw_all = switched_fd()
    res = []
    for gate, control, case, note in GATES:
        fd = lab.finite_differences(case).get(control, {}) if case else {}
        for tag in ("wf", "hw"):
            rs = rows(f"{gate}_{tag}")
            if not rs:
                continue
            seeds = sorted(rs)
            for name, variant, okey in EST:
                if variant not in rs[seeds[0]]["terms"]:
                    continue
                adj = np.array([total(rs[s], variant, okey) for s in seeds])
                terms = {k: np.array([rs[s]["terms"][variant][k] for s in seeds])
                         for k in ("pathwise_x", "pathwise_v", "order")}  # fmt: skip
                terms["order"] = np.array([rs[s]["terms"][variant][okey] for s in seeds])
                terms["volume"] = np.array([rs[s]["volume"] for s in seeds])
                res.append({"gate": gate, "control": control, "note": note, "tag": tag,
                            "est": name, "seeds": seeds, "adj": adj, "terms": terms,
                            **score(adj, fd, seeds, sw_all.get(gate))})  # fmt: skip
    return res, sw_all


def find(res, gate, tag, est):
    for r in res:
        if (r["gate"], r["tag"], r["est"]) == (gate, tag, est):
            return r
    return None


def fmt(x):
    if x is None:
        return "–"
    v, s = x[0], x[1]
    flag = "" if abs(v - (0.0 if len(x) == 3 else 1.0)) <= 2 * s else " ✗"
    return f"{v:+.3f} ± {s:.3f}{flag}" if len(x) == 3 else f"{v:.3f} ± {s:.3f}{flag}"


def hit_effect(res, gate, est):
    """Paired ``hw - wf`` of one estimator over the gate's FD scale (seeds in both)."""
    a, b = find(res, gate, "wf", est), find(res, gate, "hw", est)
    if a is None or b is None:
        return None
    common = sorted(set(a["seeds"]) & set(b["seeds"]))
    ia = [a["seeds"].index(s) for s in common]
    ib = [b["seeds"].index(s) for s in common]
    d = b["adj"][ib] - a["adj"][ia]
    return d.mean(), d.std(ddof=1) / len(d) ** 0.5, len(d)


def write_md(res, sw_all):
    OUT.mkdir(parents=True, exist_ok=True)
    names = [e[0] for e in EST]
    lines = [
        "# wallframe (2026-12-04): wall-frame slope + wall order form + hit map", "",
        "Excess = mean(adjoint − FD) / mean(FD), seed-paired with the parent's own unswitched "
        "central FD (h 0.1; the captured horizon's truncation included). Switched = adjoint "
        "mean / switched FD (no truncation). ✗: outside 2σ of exact.", "",
        "Switched FDs: " + ", ".join(f"{g} {m:.4f} ± {s:.4f}" for g, (m, s) in sw_all.items()),
        "",
    ]  # fmt: skip
    for kind, head in (("sw", "Adjoint / switched FD"), ("un", "Excess over own unswitched FD")):
        lines += [f"## {head}", "", "| Gate | Control | Backward | " + " | ".join(names) + " |",
                  "|---|---|---|" + "---|" * len(names)]  # fmt: skip
        for gate, control, _case, note in GATES:
            for tag in ("wf", "hw"):
                cells = [find(res, gate, tag, n) for n in names]
                if all(c is None or kind not in c for c in cells):
                    continue
                cells = [fmt(c.get(kind)) if c else "–" for c in cells]
                lab_ = "as before" if tag == "wf" else "+ hit map"
                lines.append(f"| {gate} ({note}) | {LABEL[control]} | {lab_} | "
                             + " | ".join(cells) + " |")  # fmt: skip
        lines.append("")
    lines += ["## Hit map: paired hw − wf, frame split (own c), over |FD|", "",
              "| Gate | n | Δ pathwise_x | Δ volume | Δ total |", "|---|---|---|---|---|"]
    for gate, control, case, _note in GATES:
        parts = hit_parts(res, gate)
        sc = fd_scale(gate, control, case, sw_all)
        if parts is None or not sc:
            continue
        n = len(find(res, gate, "hw", "frame split, own c")["seeds"])
        cells = [f"{parts[k][0] / sc:+.3f} ± {parts[k][1] / sc:.3f}"
                 for k in ("pathwise_x", "volume", "total")]  # fmt: skip
        lines.append(f"| {gate} | {n} | " + " | ".join(cells) + " |")
    (OUT / "wallframe.md").write_text("\n".join(lines) + "\n")


# categorical slots (review.py's validated palette), fixed order; markers + direct labels too
SERIES = (
    ("production", "wf", "#5e5e5e", "o", "production"),
    ("order wall", "wf", "#f2a600", "D", "+ wall order"),
    ("frame split, own c", "wf", "#257de0", "s", "+ frame split"),
    ("frame split, own c", "hw", "#00b894", "^", "+ hit map"),
)
INK, INK2, GRID = "#1a1a1a", "#5e5e5e", "#e6e6e6"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_forest(res):
    """Every gate's adjoint over its FD (switched where measured, else 1 + paired excess),
    2 sigma bars, four estimators side by side."""
    gates = [g for g in GATES if any(r["gate"] == g[0] for r in res)]
    fig, ax = plt.subplots(figsize=(7.6, 0.55 * len(gates) + 1.4))
    for gi, (gate, control, _case, note) in enumerate(gates):
        for si, (est, tag, col, mk, _lab) in enumerate(SERIES):
            r = find(res, gate, tag, est)
            if r is None:
                continue
            if "sw" in r:
                v, s = r["sw"]
                open_ = False
            elif "un" in r:
                v, s = 1 + r["un"][0], r["un"][1]
                open_ = True
            else:
                continue
            y = gi + (si - 1.5) * 0.17
            ax.errorbar([v], [y], xerr=[2 * s], color=col, marker=mk, ms=5, lw=1.4, capsize=0,
                        mfc="white" if open_ else col, mec=col, zorder=3)  # fmt: skip
    ax.axvline(1.0, color=INK, lw=1.0, zorder=1)
    ax.set_yticks(range(len(gates)))
    ax.set_yticklabels([f"{n}  ({LABEL[c]})" for _g, c, _k, n in gates], fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("adjoint / FD  (bars: 2σ; filled: switched FD, open: own unswitched FD)",
                  fontsize=8.5, color=INK)  # fmt: skip
    style(ax)
    handles = [plt.Line2D([], [], color=c, marker=m, lw=1.4, label=lab_)
               for _e, _t, c, m, lab_ in SERIES]  # fmt: skip
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.955), ncol=4,
               frameon=False, fontsize=8)  # fmt: skip
    fig.suptitle("wallframe: adjoint over FD per gate", fontsize=10, color=INK, x=0.02,
                 ha="left", y=0.99)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "wallframe_forest.png", dpi=150)
    plt.close(fig)


# the dump estimate of the hit map's effect on pathwise_x (props_hitfield.py, 8 seeds)
HIT_DUMP = {"c10_spec": (0.0104, 0.0005), "c10_spec_m2": (0.0104, 0.0005),
            "c10_spec_M3_kn02": (0.0112, 0.0008)}  # fmt: skip


def fd_scale(gate, control, case, sw_all):
    if gate in sw_all:
        return abs(sw_all[gate][0])
    fd = lab.finite_differences(case).get(control, {}) if case else {}
    return abs(np.mean(list(fd.values()))) if fd else None


def hit_parts(res, gate, est="frame split, own c"):
    """Paired hw - wf of pathwise_x, volume and the total (mean, s.e.) for one estimator."""
    a, b = find(res, gate, "wf", est), find(res, gate, "hw", est)
    if a is None or b is None:
        return None
    common = sorted(set(a["seeds"]) & set(b["seeds"]))
    ia = [a["seeds"].index(s) for s in common]
    ib = [b["seeds"].index(s) for s in common]
    out = {}
    for name in ("pathwise_x", "volume", "total"):
        xa = a["adj"][ia] if name == "total" else a["terms"][name][ia]
        xb = b["adj"][ib] if name == "total" else b["terms"][name][ib]
        d = xb - xa
        out[name] = (d.mean(), d.std(ddof=1) / len(d) ** 0.5)
    return out


def fig_hitmap(res, sw_all):
    """The hit map's paired effect on the frame-split (own c) adjoint, by term, over |FD|."""
    gates = [(g, c, k) for g, c, k, _n in GATES
             if hit_parts(res, g) is not None and fd_scale(g, c, k, sw_all)]  # fmt: skip
    fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(gates) + 1.5))
    series = (("pathwise_x", "#257de0", "o", "Δ pathwise_x"), ("volume", "#00b894", "v",
              "Δ volume"), ("total", "#1a1a1a", "^", "Δ total"))  # fmt: skip
    for gi, (gate, control, case) in enumerate(gates):
        sc = fd_scale(gate, control, case, sw_all)
        parts = hit_parts(res, gate)
        for si, (name, col, mk, _l) in enumerate(series):
            m, e = parts[name]
            ax.errorbar([m / sc], [gi + (si - 1) * 0.2], xerr=[2 * e / sc], color=col,
                        marker=mk, ms=5, lw=1.4, capsize=0, zorder=3)  # fmt: skip
        if gate in HIT_DUMP:
            m, e = HIT_DUMP[gate]
            ax.errorbar([m / sc], [gi - 0.2], xerr=[2 * e / sc], color="#f47230", marker="x",
                        ms=7, lw=0, elinewidth=1.2, capsize=0, zorder=4)  # fmt: skip
    ax.axvline(0.0, color=INK, lw=1.0, zorder=1)
    ax.set_yticks(range(len(gates)))
    ax.set_yticklabels([g for g, _c, _k in gates], fontsize=8, color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("hit map: paired Δ (hw − wf) / |FD|, frame split (own c); 2σ bars",
                  fontsize=8.5, color=INK)  # fmt: skip
    style(ax)
    handles = [plt.Line2D([], [], color=c, marker=m, lw=1.4, label=lab_)
               for _n, c, m, lab_ in series]  # fmt: skip
    handles.append(plt.Line2D([], [], color="#f47230", marker="x", lw=0,
                              label="dump estimate of Δ pathwise_x"))  # fmt: skip
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=8)
    ax.set_title("What the hit map changes: pathwise_x up, the cut-cell volume term down",
                 fontsize=10, color=INK, loc="left")  # fmt: skip
    fig.tight_layout()
    fig.savefig(FIG / "wallframe_hitmap.png", dpi=150)
    plt.close(fig)


def fig_terms(res, sw_all):
    """The changing terms (pathwise_x, pathwise_v, order) and the total minus the switched FD,
    over the switched FD, step by step from production, at M 10 and M 3 (radius)."""
    steps = (("production", "wf", "production"), ("order wall", "wf", "+ wall order"),
             ("frame split, own c", "wf", "+ frame split"),
             ("frame split, own c", "hw", "+ hit map"))  # fmt: skip
    parts = (("pathwise_x", "#257de0", "o"), ("pathwise_v", "#f47230", "s"),
             ("order", "#f2a600", "D"), ("volume", "#00b894", "v"),
             ("error", "#1a1a1a", "^"))  # fmt: skip
    gates = [g for g in ("c10_spec", "c10_spec_M3_kn02")
             if find(res, g, "hw", "frame split, own c")]  # fmt: skip
    fig, axes = plt.subplots(1, len(gates), figsize=(4.2 * len(gates), 3.4), squeeze=False)
    for ax, gate in zip(axes[0], gates, strict=True):
        m, _s = sw_all[gate]
        ends = []
        for name, col, mk in parts:
            ys, es = [], []
            for est, tag, _l in steps:
                r = find(res, gate, tag, est)
                x = r["adj"] - m if name == "error" else r["terms"][name]
                ys.append(x.mean() / m)
                es.append(2 * x.std(ddof=1) / len(x) ** 0.5 / abs(m))
            xs = np.arange(len(steps))
            ax.errorbar(xs, ys, yerr=es, color=col, marker=mk, ms=5, lw=1.6, capsize=0)
            ends.append([ys[-1], name if name != "error" else "total − FD"])
        # direct labels at the line ends, nudged apart (no overlaps)
        ends.sort()
        span = np.ptp([e[0] for e in ends]) or 1.0
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.07 * span)
        for y, label in ends:
            ax.annotate(label, (len(steps) - 1, y), xytext=(8, 0), textcoords="offset points",
                        fontsize=7.5, color=INK, va="center")  # fmt: skip
        ax.axhline(0.0, color=INK2, lw=0.8)
        ax.set_xticks(range(len(steps)))
        ax.set_xticklabels([s[2] for s in steps], fontsize=7.5, rotation=20, ha="right")
        ax.set_xlim(-0.3, len(steps) - 0.1)
        ax.set_ylabel("term / switched FD", fontsize=8.5, color=INK)
        ax.set_title({"c10_spec": "M 10 Kn 0.5, radius",
                      "c10_spec_M3_kn02": "M 3 Kn 0.2, radius"}[gate], fontsize=9.5, color=INK,
                     loc="left")  # fmt: skip
        style(ax)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "wallframe_terms.png", dpi=150)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    res, sw_all = collect()
    write_md(res, sw_all)
    fig_forest(res)
    fig_hitmap(res, sw_all)
    fig_terms(res, sw_all)
    print((OUT / "wallframe.md").read_text())


if __name__ == "__main__":
    main()
