"""The adjoint review (2026-12-01): term trends with Mach and Kn, the specular error trends, and
every finite-difference check in one place.

Figures (examples/mesh/figures/fitgate/):

* ``review_terms.png``: each adjoint term over the switched FD, c10_spec radius, against Mach
  at Kn 0.5 (M 0.32-20, machsw / machsw2), the M 3 Kn 0.2 case marked apart; tally panel apart
  (its scale is ~1.2);
* ``review_error.png``: the adjoint's excess over the FD against Mach and against Kn (M 10,
  the gates' own unswitched FDs), and measured excess against 0.57 pathwise_x + 0.97 order.

Tables (scratch/fitgate/out/adjoint_review.md): the specular diagnosis's checks (what each FD
perturbed and what it isolated), and every gate's production adjoint / FD.

    PYTHONPATH=. python3 scratch/fitgate/review.py
"""

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES = Path("examples/mesh/results/fitgate")
FIG = Path("examples/mesh/figures/fitgate")
OUT = Path("scratch/fitgate/out")
PROD = "cell_along_pool_plane"
# categorical slots 1-5 (validated: dataviz validate_palette, light) -- every series also
# carries a marker and a direct label (contrast WARN below 3:1)
COL = {"pathwise_x": "#257de0", "pathwise_v": "#f47230", "volume": "#00b894",
       "order": "#f2a600", "tally": "#ee7fac"}  # fmt: skip
MARK = {"pathwise_x": "o", "pathwise_v": "s", "volume": "^", "order": "D", "tally": "v"}
INK, INK2, GRID = "#1a1a1a", "#5e5e5e", "#e6e6e6"
# the switched FD (h 0.05, L300, 128 seeds) per Mach gate (split_fd --switch --report)
SWITCHED = {
    "c10_spec_M032": (0.32, 0.0024, 0.0001), "c10_spec_M1": (1.0, 0.0087, 0.0002),
    "c10_spec_M3": (3.0, 0.0441, 0.0006), "c10_spec_M5": (5.0, 0.1215, 0.0017),
    "c10_spec": (10.0, 0.5336, 0.0035), "c10_spec_M20": (20.0, 2.3510, 0.0188),
}  # fmt: skip
KN02 = ("c10_spec_M3_kn02", 3.0, 0.0849, 0.0015)


def rows(gate, basis="base"):
    out = {}
    for p in glob.glob(str(RES / f"{gate}_*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            if r.get("gate") == gate and r.get("basis", "base") == basis and "terms" in r:
                out[r["seed"]] = r
    return list(out.values())


def terms(rs, variant=PROD):
    t = {k: np.array([r["terms"][variant][k] for r in rs])
         for k in rs[0]["terms"][variant] if k != "membership"}  # fmt: skip
    t["volume"] = np.array([r["volume"] for r in rs])
    t["total"] = sum(t[k] for k in t)
    return t


def mach_table():
    out = []
    for gate, (m, fd, fs) in SWITCHED.items():
        rs = [r for r in rows(gate) if r["seed"] < 16]
        out.append((gate, m, fd, fs, terms(rs)))
    g, m, fd, fs = KN02
    return out, (g, m, fd, fs, terms([r for r in rows(g) if r["seed"] < 16]))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_terms(mt, kn02):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [2.2, 1]})
    ms = np.array([m for _g, m, *_ in mt])
    ax = axes[0]
    for k in ("pathwise_x", "pathwise_v", "volume", "order"):
        y = np.array([t[k].mean() / fd for _g, _m, fd, _s, t in mt])
        ax.plot(ms, y, color=COL[k], lw=2, marker=MARK[k], ms=7, mec="white", mew=1.5)
        ax.annotate(k.replace("pathwise_", "pathwise "), (ms[-1], y[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)  # fmt: skip
        g, m, fd, _s, t = kn02
        ax.plot([m], [t[k].mean() / fd], marker=MARK[k], ms=9, mfc="white", mec=COL[k], mew=2)
    ax.annotate("open: M 3 at Kn 0.2", (3.0, kn02[4]["order"].mean() / kn02[2]),
                xytext=(10, 6), textcoords="offset points", fontsize=8, color=INK2)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Mach number (Kn 0.5)", color=INK, fontsize=9)
    ax.set_ylabel("adjoint term / switched FD", color=INK, fontsize=9)
    ax.set_title("Gas-response terms of the radius derivative (c10_spec)", fontsize=10,
                 color=INK, loc="left")  # fmt: skip
    ax.set_xlim(0.25, 40)
    style(ax)
    ax = axes[1]
    y = np.array([t["pathwise_tally"].mean() / fd for _g, _m, fd, _s, t in mt])
    ax.plot(ms, y, color=COL["tally"], lw=2, marker=MARK["tally"], ms=7, mec="white", mew=1.5)
    g, m, fd, _s, t = kn02
    ax.plot([m], [t["pathwise_tally"].mean() / fd], marker=MARK["tally"], ms=9, mfc="white",
            mec=COL["tally"], mew=2)  # fmt: skip
    ax.set_xscale("log")
    ax.set_xlabel("Mach number", color=INK, fontsize=9)
    ax.set_title("Direct impulse (tally)", fontsize=10, color=INK, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "review_terms.png", dpi=150)
    plt.close(fig)


def kn_series():
    """M 10: excess over the gate's own unswitched FD (h 0.05) at Kn 0.5 / 2 / 10."""
    out = []
    for gate, kn in (("c10_spec", 0.5), ("c10_spec_kn2", 2.0), ("c10_spec_kn10", 10.0)):
        rs = rows(gate)
        t = terms(rs)
        fd = np.array([r["fd"][1] for r in rs])
        ratio = t["total"].mean() / fd.mean()
        se = ratio * np.hypot(t["total"].std(ddof=1) / len(rs) ** 0.5 / t["total"].mean(),
                              fd.std(ddof=1) / len(rs) ** 0.5 / fd.mean())  # fmt: skip
        out.append((kn, ratio - 1.0, se))
    return out


def fig_error(mt, kn02, kns):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    ax = axes[0]
    ms, ex, se = [], [], []
    for _g, m, fd, fs, t in mt:
        ms.append(m)
        ex.append(t["total"].mean() / fd - 1)
        se.append(np.hypot(t["total"].std(ddof=1) / len(t["total"]) ** 0.5, fs) / fd)
    ax.errorbar(ms, ex, yerr=se, color=COL["pathwise_x"], lw=2, marker="o", ms=7, mec="white",
                capsize=3, label="Kn 0.5")  # fmt: skip
    g, m, fd, fs, t = kn02
    e = np.hypot(t["total"].std(ddof=1) / len(t["total"]) ** 0.5, fs) / fd
    ax.errorbar([m], [t["total"].mean() / fd - 1], yerr=[e], color=COL["pathwise_v"], marker="s",
                ms=8, mec="white", capsize=3, lw=0, elinewidth=1.5, label="Kn 0.2")  # fmt: skip
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Mach number", color=INK, fontsize=9)
    ax.set_ylabel("adjoint / FD - 1", color=INK, fontsize=9)
    ax.set_title("Radius error vs Mach", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    ax = axes[1]
    k, e, s = zip(*kns, strict=True)
    ax.errorbar(k, e, yerr=s, color=COL["pathwise_x"], lw=2, marker="o", ms=7, mec="white",
                capsize=3)  # fmt: skip
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Knudsen number (M 10)", color=INK, fontsize=9)
    ax.set_title("Radius error vs Kn (unswitched FD)", fontsize=10, color=INK, loc="left")
    style(ax)
    ax = axes[2]
    allc = [*mt, kn02]
    meas = np.array([t["total"].mean() / fd - 1 for _g, _m, fd, _s, t in allc])
    err = np.array([np.hypot(t["total"].std(ddof=1) / 4, fs) / fd for _g, _m, fd, fs, t in allc])
    pred = np.array([(0.57 * t["pathwise_x"].mean() + 0.97 * t["order"].mean()) / fd
                     for _g, _m, fd, _s, t in allc])  # fmt: skip
    lim = [0, max(meas.max(), pred.max()) * 1.1]
    ax.plot(lim, lim, color=INK2, lw=0.8, ls="--")
    ax.errorbar(pred[:-1], meas[:-1], yerr=err[:-1], color=COL["pathwise_x"], marker="o", ms=7,
                mec="white", capsize=3, lw=0, elinewidth=1.5, label="Kn 0.5, M 0.32-20")
    ax.errorbar(pred[-1:], meas[-1:], yerr=err[-1:], color=COL["pathwise_v"], marker="s", ms=8,
                mec="white", capsize=3, lw=0, elinewidth=1.5, label="M 3, Kn 0.2")
    ax.set_xlabel("0.57 pathwise_x + 0.97 order  (/ FD)", color=INK, fontsize=9)
    ax.set_ylabel("measured excess (/ FD)", color=INK, fontsize=9)
    ax.set_title("Excess vs the two-term fit (chi2 3.6 / 5)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "review_error.png", dpi=150)
    plt.close(fig)


GATES = (
    # (gate, wall, control, paper-relevant note)
    ("c10_spec", "specular", "radius", "M 10 Kn 0.5 circle (the open case)"),
    ("c10_spec_m2", "specular", "cos 2 theta", "h300 truncation: closes at h1000 (0.989): CLOSED"),
    ("c10_spec_h1000", "specular", "radius", "captured 1000 steps"),
    ("c10_spec_kn2", "specular", "radius", "Kn 2"),
    ("c10_spec_kn10", "specular", "radius", "Kn 10 (near collisionless)"),
    ("c10_spec_dt2", "specular", "radius", "dt / 2"),
    ("c10_spec_2dt", "specular", "radius", "2 dt"),
    ("c10_spec_g2n", "specular", "radius", "grid x2, same N"),
    ("c10_spec_g4n", "specular", "radius", "grid x4, same N"),
    ("sq_spec", "specular", "squash", "M 0.32 ellipse squash"),
    ("c10_diff", "diffuse", "radius", "M 10 Kn 0.5 circle"),
    ("c10_diff_h600", "diffuse", "radius", "captured 600 steps"),
    ("c10_diff_m2", "diffuse", "cos 2 theta", "shape mode"),
    ("c10_diff_kn2", "diffuse", "radius", "Kn 2"),
    ("c10_diff_kn10", "diffuse", "radius", "Kn 10"),
    ("c10_diff_dt2", "diffuse", "radius", "dt / 2"),
    ("c10_diff_lift_m2s", "diffuse", "sin 2 theta (lift)", "drag + lift objective"),
    ("sq_diff", "diffuse", "squash", "M 0.32 ellipse squash"),
)


def gate_rows():
    out = []
    for gate, wall, control, note in GATES:
        rs = [r for r in rows(gate) if r.get("fd") and PROD in r["terms"]]
        if len(rs) < 2:
            continue
        t = terms(rs)
        fd = np.array([r["fd"][1] for r in rs])
        ratio = t["total"].mean() / fd.mean()
        se = abs(ratio) * np.hypot(t["total"].std(ddof=1) / len(rs) ** 0.5 / t["total"].mean(),
                                   fd.std(ddof=1) / len(rs) ** 0.5 / fd.mean())  # fmt: skip
        out.append((gate, wall, control, note, len(rs), t["total"].mean(), fd.mean(), ratio, se))
    return out


CHECKS = [
    ("Switched total FD", "Body moved by +-h from the state held fixed at the capture's start "
     "(the adjoint's horizon); h 0.1 / 0.05 / 0.025", "The derivative the adjoint should equal",
     "0.534 / 0.536 / 0.532: flat in h; = unswitched FD at L1000 (0.507-0.511)", "Truth: solid"),
    ("Tally geometry (tally_geom)", "Deterministic: each dumped hit re-reflected off the "
     "forward's own level-set wall at R +- 1e-4, no DSMC", "Direct impulse dv_out / dR",
     "0.6269 / 0.6311 vs adjoint 0.6267 / 0.6308; 2e-9 per hit", "Closed"),
    ("Shift route (shift, shift4, shiftx)", "Every reflected particle moved eps n further out "
     "at the step's end; wall, volumes, everything else nominal; one-sided eps 0.4 / 0.2 / 0.1",
     "pathwise_x's 2 delta n shift (grad_x lambda along n)", "0.028 per delta, flat in eps; "
     "production prices 0.039, tuned kNN 0.024-0.027", "Production over-priced -> kNN tuned; "
     "eps 0.05 never measured (shiftf pending)"),
    ("Velocity route (velfd)", "Each hit's v_out reflected about the moved wall's normal, "
     "impulse difference tallied; eps 0.2 / 0.1 / 0.05", "tally + pathwise_v + flight",
     "0.500 / 0.543 / 0.574 (sqrt-eps grazing curvature) vs 0.576", "Closed (+-0.02)"),
    ("Velocity gas response (vgas)", "v_out turned by eps * omega (circle rate, |omega|<=5), "
     "speed kept, NO tally impulse; central eps 0.1 / 0.05, 448 seeds",
     "pathwise_v alone (the gas's response)", "-0.0697 / -0.0571 -> -0.053 +- 0.004 (eps->0) "
     "vs -0.050", "Closed"),
    ("Hit-slip route (slipt)", "Hits within eps/|v_n| of a step boundary collide with their "
     "other-side velocity; their wall impulse moved accordingly; central eps 0.1 / 0.05",
     "order (collision ordering around a hit)", "+0.004 +- 0.0014 vs +0.003 at M 10 (tiny there)",
     "Closed at M 10; suspect at Kn 0.2 (orderkn pending)"),
    ("Silhouette (specsil)", "Adjoint with the silhouette band term on at band 0.03 / 0.06, "
     "same forwards", "Grazing-hit silhouette term", "+0.0076 / +0.0135 (~band^0.8 -> 0)",
     "Closed: vanishes, keep off"),
    ("Timing edges", "Adjoint's window-edge terms at both horizons", "Hits crossing the window "
     "boundary", "+-0.145 per edge, net -0.0005 +- 0.0014", "Closed"),
    ("Majorant / validity", "require_valid in every forward (2051 logs)", "NTC attempt bound "
     "violations", "zero violations", "Closed"),
    ("Volume route (volo)", "Body nominal, collision volumes set to the forward's V(R +- h), "
     "switched start; h 0.05 / 0.025, 256 seeds", "Volume term alone (NTC 1/V)",
     "-0.087 vs -0.077; the adjoint's own 1/V finite-h prediction -0.088 / -0.079",
     "Closed: FD curvature, term correct"),
    ("Uniform volume gates", "All / near-wall / cut cells' volumes scaled by (1+eps)",
     "Collision weights C_c of the virtual pull-back", "0.97 / 1.10+-0.09 / 1.03+-0.05",
     "Closed (production occupancy)"),
    ("Tangent audit (local)", "One step from the real state at R +- 1e-3 / 1e-4, collisions "
     "off then on, every particle compared with the route composite", "Completeness of the "
     "route decomposition", "dv to 2e-5, shift 2 delta exact; only slips / covered change, "
     "no other particle", "Routes complete per step"),
    ("Offset radii (roff)", "Adjoint at R0 + {+-0.01, +-0.025, +-0.05}", "Point vs smoothed "
     "derivative (sliver configuration)", "0.572-0.585, smooth, mean = R0", "Ruled out"),
    ("Collision-fit toys (scratch/volfit)", "Per-cell fit of the real field vs dense pooled "
     "cubic and kNN references; synthetic sparse cells", "Collision increment's fit error",
     "Production = reference at c10 occupancy; 0 below ~21 (2-D) / 24 (3-D) nodes per fit",
     "Not the c10 cause; sparse-cell error path found"),
    ("Mach / Kn sweep", "Adjoint vs switched FD at M 0.32-20 (Kn 0.5) and M 3 Kn 0.2",
     "Which term tracks the error", "excess = 0.57 pathwise_x + 0.97 order (chi2 3.6 / 5)",
     "Suspects: order term, near-wall grad_x lambda"),
]


# specular tuned kNN (C100_0.5_0.1_0.6_T0.01_k128) vs production, adjoint / unswitched FD
# (spec_tune.py --holdout, 2026-12-01; nan s.e.: the FD from the dumps' json, one value)
SPEC_TUNED = (
    ("spec", 1.131, 1.084, 0.025, 1.079, 1.096, 0.021),
    ("spec_h1000", 1.099, 1.042, 0.026, 0.994, 1.008, 0.022),
    ("m25_spec", 1.049, 1.051, None, 1.034, 1.055, 0.012),
    ("m25_spec_h600", 1.028, 1.007, None, 0.984, 1.012, 0.014),
    ("m03_spec", 1.064, 0.999, None, 1.093, 1.055, 0.073),
    ("spec_kn2", 1.011, 1.008, 0.014, 1.038, 1.041, 0.007),
    ("spec_kn10", 1.007, 1.009, 0.005, 1.013, 1.012, 0.003),
    ("spec_dt2", 1.132, 1.124, 0.031, 1.129, 1.133, 0.032),
    ("spec_2dt", 1.081, 1.016, 0.016, 1.017, 1.036, 0.010),
)


def tuned_md():
    tune = json.loads(Path("scratch/fitlab/out/tune.json").read_text())
    best = tune[0]
    prod = next(t for t in tune if t["fit"] == PROD)
    out = ["", f"## Diffuse lab cases: tuned kNN (`{best['fit']}`) vs production, "
           "adjoint / unswitched FD (h300 captures; scratch/fitlab/tune.py)", "",
           "| Case | radius tuned | radius prod | cos 2 theta tuned | cos 2 theta prod | "
           "direction cosine |", "|---|---|---|---|---|---|"]  # fmt: skip
    for case in best["cosine"]:
        r = [best["ratios"][f"{case}:{c}"] for c in ("radius", "mode2")]
        q = [prod["ratios"][f"{case}:{c}"] for c in ("radius", "mode2")]
        out.append(f"| {case} | {r[0]:.3f} | {q[0]:.3f} | {r[1]:.3f} | {q[1]:.3f} | "
                   f"{best['cosine'][case]:.4f} |")  # fmt: skip
    out += ["", "## Specular lab cases: tuned kNN vs production, adjoint / unswitched FD "
            "(spec_tune.py --holdout)", "",
            "| Case | radius prod | radius tuned | +- | cos 2 theta prod | cos 2 theta tuned | +- |",
            "|---|---|---|---|---|---|---|"]  # fmt: skip
    for c, rp, rt, rs, mp, mtn, msd in SPEC_TUNED:
        out.append(f"| {c} | {rp:.3f} | {rt:.3f} | {'-' if rs is None else f'{rs:.3f}'} | "
                   f"{mp:.3f} | {mtn:.3f} | {msd:.3f} |")  # fmt: skip
    return out


def write_md(gr):
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Adjoint review (2026-12-01)", "",
             "Figures: `examples/mesh/figures/fitgate/review_terms.png`, `review_error.png`.", "",
             "## Checks run on the specular radius error", "",
             "| Check | Perturbation (what the FD changed) | Isolates | Result | Verdict |",
             "|---|---|---|---|---|"]  # fmt: skip
    lines += [f"| {a} | {b} | {c} | {d} | {e} |" for a, b, c, d, e in CHECKS]
    lines += ["", "## Every gate: production adjoint (`cell_along_pool_plane`) / own FD",
              "", "Unswitched FD at h 0.05 (captured-horizon truncation included). Heat "
              "objectives left out.", "",
              "| Gate | Wall | Control | Note | Seeds | Adjoint | FD | Ratio |",
              "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for g, w, c, n, k, a, f, r, s in gr:
        flag = "" if abs(r - 1) < 2 * s + 0.03 else " **"
        lines.append(f"| {g} | {w} | {c} | {n} | {k} | {a:.4g} | {f:.4g} | {r:.3f} +- {s:.3f}"
                     f"{flag} |")  # fmt: skip
    lines += tuned_md()
    wf = OUT / "wallframe.md"
    if wf.exists():  # wallframe_summary.py: the 2026-12-04 fixes, gate by gate
        lines += ["", "#" + wf.read_text().replace("\n## ", "\n### ")]
    (OUT / "adjoint_review.md").write_text("\n".join(lines) + "\n")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    mt, kn02 = mach_table()
    fig_terms(mt, kn02)
    fig_error(mt, kn02, kn_series())
    gr = gate_rows()
    write_md(gr)
    for g in gr:
        print(f"{g[0]:22s} {g[2]:18s} n{g[4]:3d} ratio {g[7]:.3f} +- {g[8]:.3f}")


if __name__ == "__main__":
    main()
