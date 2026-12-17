"""The adjoint-error accounting tables (2026-12-11), regenerated from the result files.

Table 1: adjoint / FD per condition and control (switched FD where one exists; the rows with
only an unswitched FD are carried over from the 12-04 table).  Table 2: the per-term FD tests
(construction, result, status).  Table 3: hitsel, the wall-hit normal slope by bin (needs
hitsel_figures.py's scratch/fitgate/out/hitsel_bins.json).  CSV (UTF-8 BOM, Excel) and TSV
(PowerPoint paste) per table, and all three as sheets of one workbook.

    PYTHONPATH=. python3 scratch/fitgate/hitsel_figures.py && \\
        PYTHONPATH=. python3 scratch/fitgate/adjoint_tables.py
"""

from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

sys.path.insert(0, "scratch/fitgate")
import wfmem_summary as W  # noqa: E402

OUT = Path("scratch/fitgate/out")
RES = "examples/mesh/results/fitgate"
TERMS = W.TERMS
EST = (("production", "cell_along_pool_plane", "order_alt"),
       ("own c", "cellwf_split_pool_plane", "order"),
       ("wall c", "cellwf_split_wall_pool_plane", "order"))  # fmt: skip
SPEC = (  # gate, condition, control
    ("c10_spec", "Specular M10 Kn0.5", "radius"),
    ("c10_spec_m2", "Specular M10 Kn0.5", "cos 2θ"),
    ("c10_spec_bn", "Specular M10 Kn0.5", "nose bump"),
    ("c10_spec_bs", "Specular M10 Kn0.5", "side bumps"),
    ("c10_spec_h1000", "Specular M10 Kn0.5, 1000-step horizon", "radius"),
    ("c10_spec_M20", "Specular M20 Kn0.5", "radius"),
    ("c10_spec_M5", "Specular M5 Kn0.5", "radius"),
    ("c10_spec_M3", "Specular M3 Kn0.5", "radius"),
    ("c10_spec_M1", "Specular M1 Kn0.5", "radius"),
    ("c10_spec_M032", "Specular M0.32 Kn0.5", "radius"),
    ("c10_spec_M3_kn02", "Specular M3 Kn0.2", "radius"),
)
DIFF = (("c10_diff_wf", "splitsw_c10_diff_h0.05_s*.jsonl", "radius"),
        ("c10_diff_m2_wf", "splitsw_c10_diff_m2_h0.05_s*.jsonl", "cos 2θ"))  # fmt: skip
CARRIED = ("Specular M10 Kn2", "Specular M10, dt/2", "Specular M10, 2dt", "Specular M0.32",
           "Specular M25", "Specular M10 Kn10 (near collisionless)", "Diffuse M10 Kn2",
           "Diffuse M10 Kn10", "Specular M0.32 ellipse", "Diffuse M0.32 ellipse")  # fmt: skip


def ratio(a, f, fse):
    a = np.asarray(a, float)
    r = a.mean() / f
    se = abs(r) * np.hypot(a.std(ddof=1) / len(a) ** 0.5 / abs(a.mean()), fse / abs(f))
    return f"{r:.3f} ± {se:.3f}", f"{(r - 1) / se:+.1f}"


def total(r, v, okey):
    t = r["terms"][v]
    return sum(t[k] for k in TERMS) + t[okey] + r["volume"]


def table1():
    head = ["Condition", "Control", "FD reference", "Production fit (adjoint / FD)", "σ off",
            "Wall-frame split, own c", "σ off", "Wall-frame split, wall c", "σ off",
            "Adjoint seeds", "Note"]  # fmt: skip
    sw, _ = W.switched()
    rows = []
    notes = {
        "c10_spec_m2": "Fully explained by the hit bins: nose near-normal hits over-priced, "
        "22-45° under-priced (table 3)",
        "c10_spec_bn": "Same bins: nose near-normal over-priced",
        "c10_spec": "Closes by cancellation of the two bin errors (table 3)",
        "c10_spec_M032": "Every route within 1σ (table 2, loo); residual unlocated, ~2σ",
    }
    for gate, cond, ctrl in SPEC:
        rs = W.W.rows(f"{gate}_hm")
        s = sorted(rs)
        f, fse, n = sw[gate]
        cells = []
        for _name, v, okey in EST:
            cells += list(ratio([total(rs[i], v, okey) for i in s], f, fse))
        rows.append([cond, ctrl, f"switched, {n} seeds", *cells, len(s), notes.get(gate, "")])
    rs = W.W.rows("c10_spec_m2s_hm")
    sym = [f"{np.mean([total(rs[i], v, o) for i in rs]):+.4f} ± "
           f"{np.std([total(rs[i], v, o) for i in rs], ddof=1) / len(rs) ** 0.5:.4f}"
           for _n, v, o in EST]  # fmt: skip
    rows.append(["Specular M10 Kn0.5", "sin 2θ (exact 0)", "symmetry", sym[0], "", sym[1], "",
                 sym[2], "", len(rs), "Absolute values; zero by symmetry: passes"])  # fmt: skip
    for gate, pat, ctrl in DIFF:
        rs = {}
        for p in glob.glob(f"{RES}/{gate}_base_s*.jsonl"):
            for line in open(p):
                r = json.loads(line)
                rs[r["seed"]] = r
        x = np.array([json.loads(line)["fd_L300"] for p in glob.glob(f"{RES}/{pat}")
                      for line in open(p)])  # fmt: skip
        f, fse = x.mean(), x.std(ddof=1) / len(x) ** 0.5
        cells = []
        for _name, v, _o in EST:  # diffuse: the fitted order form throughout (user decision)
            cells += list(ratio([total(rs[i], v, "order_alt") for i in rs], f, fse))
        note = ("Split fails in the oblique re-emission bins (table 3); production -6 %"
                if ctrl == "radius" else "Production closes; split fails in the oblique bins")
        rows.append(["Diffuse M10 Kn0.5", ctrl, f"switched, {len(x)} seeds", *cells, len(rs),
                     note])  # fmt: skip
    with open(OUT / "table1_adjoint_vs_fd_2026-12-04.csv", encoding="utf-8-sig") as fh:
        old = list(csv.DictReader(fh))
    for r in old:
        if r["Condition"] in CARRIED and not (r["Condition"] == "Specular M0.32"
                                              and r["Control"] == "radius"):  # fmt: skip
            rows.append([r["Condition"], r["Control"], r["FD reference (all values adjoint / FD; "
                         "exact = 1)"], r["Production adjoint"], r["Production σ off"],
                         r["New adjoint (wall-frame split)"], r["New σ off"], "", "", "",
                         "Carried from 12-04 (unswitched FD, no hit map); " + r["Note"]])  # fmt: skip
    return head, rows


def table2():
    head = ["Term", "FD construction (perturbed / held fixed)", "FD result", "Adjoint", "Status"]
    with open(OUT / "table2_term_fd_tests_2026-12-04.csv", encoding="utf-8-sig") as fh:
        old = [list(r.values()) for r in csv.DictReader(fh)]
    status = {
        "pathwise_x (normal shift, ∇ₓλ)": "Totals match only by cancellation: see the by-bin row",
        "Volume (NTC 1/V in cut cells)": "Closed: on volo's own construction (vanished slivers "
        "kept at V0) the adjoint predicts −0.0877 (map off) / −0.0861 (on) vs −0.0874 ± 0.0041",
    }
    for r in old:
        r[4] = status.get(r[0], r[4])
    b = json.loads((OUT / "hitsel_bins.json").read_text())

    def cell(case, est, row, col="n_tot"):
        return b[case]["adj"][est][row][col][0]

    def fd(case, row):
        m, s = b[case]["fd"][row]
        return f"{m:+.4f} ± {s:.4f}"

    sp, df = "c10_spec", "c10_diff"
    new = [
        ["Membership (cell-face crossing)", "Adjoint term on vs off, all 11 switched-FD gates",
         "Worsens all 11 gates under the hit map (+3.8 % radius, +22 % M3 Kn0.2)", "—",
         "Excluded: double counts what the smoothed along-flight / split identity carries"],
        ["Frame / grid symmetry", "sin 2θ mode, drag derivative exactly 0 by symmetry",
         "0 (exact)", "+0.005 ± 0.004 (all terms within 2σ)", "Closed"],
        ["Virtual pull-back linearisation", "1000-step horizon at 8 × 16 vs 4 × 8 sub-steps × "
         "partners, paired", "—", "−0.0012 ± 0.0013 of FD", "Closed (not the horizon growth)"],
        ["Normal slope by hit bin, specular (hitsel)",
         "Shift route on one bin of reflected particles at a time (angle from nose × v_n/|v|), "
         "ε = 0.2, 128 seeds, vs Σ g·n over the same hits (16 seeds)",
         f"nose near-normal {fd(sp, '0_nrm')}; 22-45° near-normal {fd(sp, '1_nrm')}, oblique "
         f"{fd(sp, '1_obl')}; all {fd(sp, 'all')}",
         f"split own c {cell(sp, 'own c', '0_nrm'):+.4f} (T part "
         f"{cell(sp, 'own c', '0_nrm', 'n_T'):+.4f}) / {cell(sp, 'own c', '1_nrm'):+.4f} / "
         f"{cell(sp, 'own c', '1_obl'):+.4f}; production {cell(sp, 'production', '0_nrm'):+.4f}"
         f" / {cell(sp, 'production', '1_nrm'):+.4f} / {cell(sp, 'production', '1_obl'):+.4f}",
         "OPEN: −T/v_n ~3× too large at near-normal nose hits (+6σ); the split's tangential term "
         "too negative at 22-45° (−4σ); cancel on radius, explain the cos 2θ residual exactly"],
        ["Normal slope by hit bin, diffuse (hitsel)", "As above on re-emitted particles",
         f"nose oblique {fd(df, '0_obl')}; 45-90° oblique {fd(df, '2_obl')}; near-normal bins "
         f"{fd(df, '0_nrm')} … {fd(df, '2_nrm')}",
         f"split own c {cell(df, 'own c', '0_obl'):+.4f} / {cell(df, 'own c', '2_obl'):+.4f}; "
         f"production {cell(df, 'production', '0_obl'):+.4f} / "
         f"{cell(df, 'production', '2_obl'):+.4f}; near-normal: all within ~1σ",
         "OPEN: oblique re-emissions — split wrong sign (6-9σ), production −5σ at 45-90°"],
        ["Tangential slope, diffuse (hitsel)",
         "Re-emitted particles moved ε = 0.1 along the surface away from the nose, by region, "
         "128 seeds",
         f"all {b[df]['tan_fd']['all'][0]:+.4f} ± {b[df]['tan_fd']['all'][1]:.4f}",
         f"raw fit (split keeps it) {b[df]['tan_adj']['own c']['all']['t_tot'][0]:+.4f}; "
         f"production {b[df]['tan_adj']['production']['all']['t_tot'][0]:+.4f}",
         "Fitted tangential slope right; production's along-flight identity destroys it (−4.8σ)"],
        ["Leave-one-out routes, M10 specular",
         "True move and the route composite at +h 0.05, each route left out, 400 seeds",
         "true 0.544 ± 0.006; true − composite +0.026 ± 0.007",
         "own c total 0.538",
         "Total closes; routes in place disagree ±0.03 with their own FDs: finite-h interactions, "
         "too coarse to locate 1-3 % errors"],
        ["Leave-one-out routes, M0.32 specular", "As above, 128 seeds",
         "true 0.00233 ± 0.00025; true − composite −0.00049 ± 0.00025",
         "own c 0.00282 (= the composite)",
         "Every route within 1σ except slip (+1.4σ); residual ~2σ, unlocated"],
        ["Diffuse truncation (switched vs unswitched)",
         "Switched FD (start state fixed) vs the old unswitched FD, h 0.05 / 0.1",
         "radius 0.478 vs 0.465; cos 2θ −0.550 vs −0.458 (L1000 −0.481)", "—",
         "The old diffuse cos 2θ +21 % was truncation of the FD, not adjoint error"],
    ]  # fmt: skip
    return head, old + new


def table3():
    b = json.loads((OUT / "hitsel_bins.json").read_text())
    head = ["Wall", "Hit bin (angle from nose, outgoing)", "Hits / step", "FD (shift route)",
            "Production", "σ", "Split own c", "of which T part", "σ", "Split wall c", "σ"]
    rows = []
    names = {"c10_spec": "Specular M10", "c10_diff": "Diffuse M10", "c10_spec_M032":
             "Specular M0.32"}  # fmt: skip
    labels = {f"{i}_{m}": f"{r}, {'oblique' if m == 'obl' else 'near-normal'}"
              for i, r in enumerate(("0-22°", "22-45°", "45-90°", ">90°")) for m in ("obl", "nrm")}
    labels |= {"cut": "end cell cut", "full": "end cell full", "all": "all hits"}
    for case in ("c10_spec", "c10_diff", "c10_spec_M032"):
        d = b[case]
        for row in d["rows"]:
            m, s = d["fd"][row]
            out = [names[case], labels[row], f"{d['adj']['production'][row]['count'][0] / 300:.0f}",
                   f"{m:+.4f} ± {s:.4f}"]  # fmt: skip
            for est in ("production", "own c", "wall c"):
                a, ae = d["adj"][est][row]["n_tot"]
                out.append(f"{a:+.4f}")
                if est == "own c":
                    out.append(f"{d['adj'][est][row]['n_T'][0]:+.4f}")
                out.append(f"{(a - m) / np.hypot(s, ae):+.1f}")
            rows.append(out)
    imp = b["implied_c10_spec"]
    rows.append([])
    rows.append(["Specular M10", "Control error implied by the 8 bins (2 Σ (adj − FD) w̄)", "",
                 "observed: own c +0.023, wall c +0.016, production +0.013 (cos 2θ)",
                 *(f"cos 2θ {imp[e]['cos2'][0]:+.4f} ± {imp[e]['cos2'][1]:.4f}"
                   for e in ("production", "own c", "wall c"))])  # fmt: skip
    return head, rows


def write(name, head, rows, wb, sheet):
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerows([head, *rows])
    with open(OUT / f"{name}.tsv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh, delimiter="\t").writerows([head, *rows])
    ws = wb.create_sheet(sheet)
    ws.append(head)
    for r in rows:
        ws.append(r)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="191919")
        c.alignment = Alignment(wrap_text=True, vertical="top")
    for col in ws.columns:
        width = min(60, max(len(str(c.value or "")) for c in col) + 2)
        ws.column_dimensions[col[0].column_letter].width = width
        for c in col[1:]:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "C2"


def main():
    wb = Workbook()
    wb.remove(wb.active)
    t1, t2, t3 = table1(), table2(), table3()
    write("table1_adjoint_vs_fd", *t1, wb, "1 Adjoint vs FD")
    write("table2_term_fd_tests", *t2, wb, "2 Term FD tests")
    write("table3_hit_bins", *t3, wb, "3 Hit bins")
    wb.save(OUT / "adjoint_error_accounting.xlsx")
    print(f"wrote {OUT}/table1-3 (.csv, .tsv) and adjoint_error_accounting.xlsx")


if __name__ == "__main__":
    main()
