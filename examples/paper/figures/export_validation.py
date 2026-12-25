"""Data of the paper's finite-difference validation and forward figures, as CSV / TeX rows for
pgfplots, from the archived gate runs (examples/mesh/results/fitgate) and the SPARTA
duplicates (examples/mesh/results):

* ``fdv_sweep_<case>.csv``: drag change against the perturbation, percent of the nominal drag,
  the seeds' paired mean and 1.96 standard errors, per control;
* ``fdv_steps_<case>.csv``: central differences of the radius against the step, with the standard
  error of the paired difference and of one from independent runs;
* ``fdv_agree_<case>.csv``: the central differences at 0.05 and 0.025 m and the adjoint, as
  dimensionless derivatives ``R0 / J0 dJ/dh``;
* the two Kn 10 cases (:data:`LIMITS`) compare with the collision-free adjoint, and carry the
  general one in the columns ``*_gen``; their table rows are ``fdv_{linear,z,vector}_limit.tex``;
* ``fdv_z.tex``, ``fdv_vector.tex``, ``fdv_omit.tex``, ``fdv_budget.tex``,
  ``fdv_linear.tex``: table rows;
* ``fwd_*.csv``: density fields, surface pressure and fill of the SPARTA comparison.

    PYTHONPATH=.:scratch/fitgate:examples/mesh python3 examples/paper/figures/export_validation.py
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import regime_report as regime
from departure_report import CASES as TRACED
from departure_report import fit, indexed, root, rows, totals
from fm_fitfree import estimate

REPO = Path(__file__).resolve().parents[3]
FITGATE = REPO / "examples/mesh/results/fitgate"
TABLES = REPO / "scratch/fitgate/figures"
CASES = {  # gate -> (label, nominal label in the omission table)
    "c10_spec_M3_kn02": r"specular, $\Ma$ 3, $\Kn$ 0.2",
    "c10_spec": r"specular, $\Ma$ 10, $\Kn$ 0.5",
    "c25_spec_m2": r"specular, $\Ma$ 25, $\Kn$ 0.5",
    "c10_diff_M3_kn02": r"diffuse, $\Ma$ 3, $\Kn$ 0.2",
    "c10_hot_m2": r"diffuse, $\Ma$ 10, $\Kn$ 0.5, 1000\,K",
    "c25_diff_m2": r"diffuse, $\Ma$ 25, $\Kn$ 0.5",
}
LIMITS = {  # gate -> (label, diffuse): Mach 10, compared with the collision-free adjoint
    "c10_spec_kn10": (r"specular, $\Ma$ 10, $\Kn$ 10", False),
    "c10_diff_kn10": (r"diffuse, $\Ma$ 10, $\Kn$ 10", True),
}
CONTROLS = ("radius", "mode2", "mode2s", "bump_nose", "bump_side")
WIDTHS = (0.1, 0.05, 0.025, 0.0125)
R0 = 3.0
TERMS = ("Direct tally", "Position", "Velocity", "Normal score", "Silhouette", "Order", "Volume",
         "Timing")  # fmt: skip
TERM_NAMES = ("impulse (tally)", "pathwise, position", "pathwise, velocity", "re-emission score",
              "silhouette", "collision order", "cut volume", "window timing")  # fmt: skip


def write(path, header, table):
    with path.open("w", newline="") as fp:
        out = csv.writer(fp)
        out.writerow(header)
        out.writerows(table)


def ladder(gate):
    seeds = {}
    for path in glob.glob(str(FITGATE / f"matched/reffd_{gate}_shape_ladder_s*.jsonl")):
        for line in Path(path).read_text().splitlines():
            r = json.loads(line)
            seeds[r["seed"]] = r
    return [seeds[s] for s in sorted(seeds)]


def endpoints(records, control):
    """``(x f64[8], J f64[seeds, 8])``, the signed perturbations in increasing order."""
    e = np.array([[r["endpoints"][f"{control}_{h:g}"] for h in WIDTHS] for r in records])
    x = np.array([-h for h in WIDTHS] + list(WIDTHS[::-1]))
    return x, np.concatenate((e[:, :, 1], e[:, ::-1, 0]), axis=1)


def polynomial(x, d, degree):
    """GLS fit ``sum_k b_k x^k`` (k >= 1) of the paired changes ``d``: ``(b, se)``."""
    cov = np.linalg.inv(np.cov(d.T) / d.shape[0])
    a = np.stack([x**k for k in range(1, degree + 1)], axis=1)
    c = np.linalg.inv(a.T @ cov @ a)
    return c @ a.T @ cov @ d.mean(0), np.sqrt(np.diag(c))


def adjoint_values():
    """``{(gate, control): (value, se)}`` and ``{(gate, control, h): (fd, se, z)}``."""
    adj, fd = {}, {}
    for r in csv.DictReader((TABLES / "signed_comparisons.csv").open()):
        key, h = (r["gate"], r["control"]), float(r["h"])
        adj[key] = (float(r["adj"]), float(r["adj_se"]))
        fd[(*key, h)] = (float(r["central"]), float(r["central_se"]),
                         float(r["central_gap"]) / float(r["central_gap_se"]))  # fmt: skip
    gaps = {(r["gate"], r["control"], float(r["h"])): r
            for r in csv.DictReader((TABLES / "trace_balanced.csv").open())}  # fmt: skip
    for gate in TRACED:
        cohorts = [indexed(rows(p / "signed_adj/matched_plane",
                                f"reference_{gate}_slopes*_mapped_flight_s*.jsonl", False))
                   for p in (root, root / "departure", root / "trace_source")]  # fmt: skip
        for c in CONTROLS:
            base = [np.array([totals(r, c)[fit] + r["order_summary"]["shifts"]["direct1"][c]
                              for r in d.values()]) for d in cohorts]  # fmt: skip
            shift = np.array([totals(r, c)["trace_arrival"] - totals(r, c)[fit]
                              for r in cohorts[2].values()])  # fmt: skip
            n = sum(map(len, base))
            both = base[2] / n + shift / len(shift)
            var = sum(b.var(ddof=1) * len(b) / n**2 for b in base[:2]) + (
                both.var(ddof=1) * len(both))  # fmt: skip
            value = sum(b.sum() for b in base) / n + shift.mean()
            r = gaps[(gate, c, 0.05)]
            assert math.isclose(value, float(r["adjusted"]), rel_tol=1e-9)
            adj[gate, c] = (value, math.sqrt(var))
            for h in (0.05, 0.025):
                r = gaps[(gate, c, h)]
                samples = [v["fd"][f"{c}_{h}"] for p in (root, root / "departure")
                           for v in indexed(rows(p / "matched",
                                                 f"reffd_{gate}*shape_ladder_s*.jsonl",
                                                 False)).values() if f"{c}_{h}" in v["fd"]]  # fmt: skip
                assert math.isclose(np.mean(samples), float(r["fd"]), rel_tol=1e-9)
                fd[gate, c, h] = (float(r["fd"]), np.std(samples, ddof=1) / len(samples) ** 0.5,
                                  float(r["z"]))  # fmt: skip
    return adj, fd


def limit_values(batches=8, rays=2_000_000):
    """``(adj, fd, general)`` of :data:`LIMITS`, the first two as :func:`adjoint_values`: the
    collision-free adjoint sampled on the nominal cylinder, independent of the differences,
    and the general adjoint ``{(gate, control): (value, se)}`` on the simulated gas."""
    adj, fd, general = {}, {}, {}
    for gate, (_, diffuse) in LIMITS.items():
        records = ladder(gate)
        j0 = np.mean([r["objective"] for r in records])
        draws = [estimate(10.0, diffuse, rays, np.random.default_rng(k)) for k in range(batches)]
        folder = root / "trace_source" if diffuse else root
        runs = regime.load(folder / "signed_adj/matched_plane",
                           f"reference_{gate}_slopes*_mapped_flight_s*.jsonl", gate)  # fmt: skip
        for c in CONTROLS:
            value, se = regime.mean_se([j0 / drag * np.mean(parts[c][0] + parts[c][1])
                                        for drag, parts in draws])  # fmt: skip
            adj[gate, c] = (value, se)
            general[gate, c] = regime.mean_se([regime.adjoint(r, c, diffuse)
                                               for r in runs.values()])  # fmt: skip
            for h in (0.05, 0.025):
                f, fse = regime.mean_se([r["fd"][f"{c}_{h}"] for r in records])
                fd[gate, c, h] = (f, fse, (value - f) / math.hypot(se, fse))
    return adj, fd, general


def sweeps(out, cases, adj, general, name):
    steps, linear = [], []
    for gate, label in cases.items():
        records = ladder(gate)
        j0 = np.array([r["objective"] for r in records])
        scale = 100.0 / j0.mean()
        x, _ = endpoints(records, "radius")
        columns, header, worst = [x], ["h"], []
        for c in CONTROLS:
            _, j = endpoints(records, c)
            d = j - j0[:, None]
            mean = d.mean(0)
            se = d.std(0, ddof=1) / len(j0) ** 0.5
            columns += [scale * mean, 1.96 * scale * se, scale * adj[gate, c][0] * x]
            header += [c, f"{c}_err", f"{c}_adj"]
            if general:
                columns.append(scale * general[gate, c][0] * x)
                header.append(f"{c}_gen")
            if c != "mode2s":
                b, _ = polynomial(x, d, 2)
                slope = x @ mean / (x @ x)
                r2 = 1.0 - ((mean - slope * x) ** 2).sum() / (mean**2).sum()
                worst.append((r2, abs(b[1] * 0.1 / b[0])))
        table = np.array(columns).T
        k = len(WIDTHS)
        write(out / f"fdv_sweep_{gate}.csv", header,
              [*table[:k], [0.0] * len(header), *table[k:]])  # fmt: skip
        r2, curve = np.array(worst).T
        _, j = endpoints(records, "radius")
        plus, minus = j[:, -2], j[:, 1]
        gain = (plus.var(ddof=1) + minus.var(ddof=1)) / (plus - minus).var(ddof=1)
        linear.append(f"{label} & {len(j0)} & {j0.mean():.3g} & {r2.min():.3f} & "
                      f"{100 * curve.max():.0f}\\,\\% & {gain:.1f} \\\\")  # fmt: skip
        for i, h in enumerate(WIDTHS):
            plus, minus = j[:, 7 - i], j[:, i]
            q = (plus - minus) / (2 * h)
            s = R0 / j0.mean()
            independent = math.sqrt(plus.var(ddof=1) + minus.var(ddof=1)) / (2 * h)
            steps.append([gate, h, s * q.mean(), s * q.std(ddof=1) / len(q) ** 0.5,
                          s * independent / len(q) ** 0.5, s * adj[gate, "radius"][0],
                          s * adj[gate, "radius"][1]])  # fmt: skip
    for gate in cases:
        write(out / f"fdv_steps_{gate}.csv", ["h", "fd", "se", "independent", "adj", "adj_se"],
              [r[1:] for r in steps if r[0] == gate])  # fmt: skip
    (out / f"fdv_linear{name}.tex").write_text("\n".join(linear) + "\n")


def shade(value, small, moderate):
    """The paper's cell colour (macros.tex) of a deviation."""
    return "\\devA " if value <= small else "\\devB " if value <= moderate else "\\devC "


def agreement(out, cases, adj, fd, general, name):
    zrows, vrows, inside = [], [], defaultdict(int)
    for gate, label in cases.items():
        j0 = np.mean([r["objective"] for r in ladder(gate)])
        s = R0 / j0
        table = []
        for i, c in enumerate(CONTROLS):
            a, ase = adj[gate, c]
            row = [i, s * a, 1.96 * s * ase]
            for h in (0.05, 0.025):
                f, fse, _ = fd[gate, c, h]
                row += [s * f, 1.96 * s * fse]
            if general:
                row += [s * general[gate, c][0], 1.96 * s * general[gate, c][1]]
            table.append(row)
        header = ["i", "adj", "adj_err", "fd05", "fd05_err", "fd025", "fd025_err"]
        write(out / f"fdv_agree_{gate}.csv", header + ["gen", "gen_err"] * bool(general), table)
        if general:
            g = np.array([general[gate, c][0] for c in CONTROLS])
            f = np.array([fd[gate, c, 0.05][0] for c in CONTROLS])
            print(f"{gate}: general adjoint, vector error "
                  f"{100 * np.linalg.norm(g - f) / np.linalg.norm(f):.1f} %")  # fmt: skip
        cells, vector = [], []
        for h in (0.05, 0.025):
            z = [fd[gate, c, h][2] for c in CONTROLS]
            inside[h] += sum(abs(v) <= 1.96 for v in z)
            cells += [shade(abs(v), 1.0, 1.96) + f"${v:+.1f}$" for v in z]
            a = np.array([adj[gate, c][0] for c in CONTROLS])
            f = np.array([fd[gate, c, h][0] for c in CONTROLS])
            noise = math.sqrt(sum(fd[gate, c, h][1] ** 2 + adj[gate, c][1] ** 2 for c in CONTROLS))
            error = 100 * np.linalg.norm(a - f) / np.linalg.norm(f)
            vector += [shade(error, 2.0, 5.0) + f"{error:.1f}",
                       f"{100 * noise / np.linalg.norm(f):.1f}",
                       f"{a @ f / np.linalg.norm(a) / np.linalg.norm(f):.4f}"]  # fmt: skip
        zrows.append(f"{label} & " + " & ".join(cells) + r" \\")
        vrows.append(f"{label} & " + " & ".join(vector) + r" \\")
    (out / f"fdv_z{name}.tex").write_text("\n".join(zrows) + "\n")
    (out / f"fdv_vector{name}.tex").write_text("\n".join(vrows) + "\n")
    print("within 1.96 SE:", dict(inside), "of", len(cases) * len(CONTROLS))


def omissions(out):
    """Per term, the compatible case and control in which leaving it out shows most (the smaller
    |z| of the two widths; both widths compatible with every term in)."""
    widths = defaultdict(dict)
    for r in csv.DictReader((TABLES / "term_checks.csv").open()):
        widths[r["term"], r["case"], r["control"]][float(r["h"])] = r
    cases = {**CASES, "c10_spec_M032_h1000": r"specular, $\Ma$ 0.32, $\Kn$ 0.5"}
    names = {"radius": "radius", "mode2": r"$\cos2\vartheta$", "bump_nose": "nose",
             "bump_side": "sides"}  # fmt: skip
    lines = []
    for term, name in zip(TERMS, TERM_NAMES, strict=True):
        best = (-1.0,)
        for (t, case, control), w in widths.items():
            if t != term or control == "mode2s" or case not in cases:
                continue
            if 0.05 not in w or 0.025 not in w:
                continue
            pair = [w[0.05], w[0.025]]
            if any(abs(float(r["gap"])) >= 2 * float(r["gap_se"]) for r in pair):
                continue
            z = [float(r["omitted_gap"]) / float(r["omitted_se"]) for r in pair]
            if z[0] * z[1] > 0 and min(map(abs, z)) > best[0]:
                share = 100 * float(pair[0]["mean"]) / float(pair[0]["fd"])
                best = (min(map(abs, z)), case, control, z, share)
        _, case, control, z, share = best
        share = f"{share:+.0f}".replace("-0", "0") if abs(share) < 0.5 else f"{share:+.0f}"
        lines.append(f"{name} & {cases[case].strip()} & {names[control]} & ${share}$ & "
                     f"${z[0]:+.1f}$ & ${z[1]:+.1f}$ \\\\")  # fmt: skip
    (out / "fdv_omit.tex").write_text("\n".join(lines) + "\n")


def budget(out):
    """The terms' shares of the adjoint's radius derivative, percent, per case."""
    table = {}
    for r in csv.DictReader((TABLES / "term_checks.csv").open()):
        if r["control"] == "radius" and float(r["h"]) == 0.05:
            table[r["case"], r["term"]] = float(r["mean"]) / float(r["total"])
    cases = list(CASES)
    lines = []
    for term, name in zip(TERMS, TERM_NAMES, strict=True):
        cells = [100 * table.get((c, term), 0.0) for c in cases]
        cells = [f"${v:+.0f}$" if abs(v) >= 0.5 else ("--" if v == 0.0 else "$0$") for v in cells]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    (out / "fdv_budget.tex").write_text("\n".join(lines) + "\n")


def forward(out):
    import report  # noqa: PLC0415 -- examples/mesh on the path

    case = "circle"
    ours, logs = report.load_ours(case), report.load_sparta_logs(case)
    sp = report.sparta_surface(case, list(logs))
    _, (mp, sep, mq, seq) = report.gate_surface(case, ours, sp)
    from jax_dsmc.mesh import surface as S  # noqa: PLC0415

    body = report.CASES[case]
    surf = S.read_sparta_surf(str(Path(report.SPARTA) / body["surf"]), 2)
    cen = np.asarray(S.centroids(surf.points, surf.elements)) - np.asarray(body["centre"])
    angle = np.degrees(np.arctan2(cen[:, 1], -cen[:, 0]))  # 0 = windward
    order = np.argsort(angle)
    write(out / "fwd_pressure.csv", ["angle", "sparta", "sparta_err", "ours", "ours_err"],
          np.stack([angle, 1e21 * mq, 1.96e21 * seq, 1e21 * mp, 1.96e21 * sep], 1)[order])  # fmt: skip
    _, (steps, onp, _, snp, _) = report.gate_fill(case, ours, logs)
    write(out / "fwd_fill.csv", ["step", "sparta", "ours"],
          np.stack([steps, snp.mean(0) / 1e3, onp.mean(0) / 1e3], 1))  # fmt: skip
    grid = report.grid_for(case)
    fields = report.sparta_fields(case, list(logs), grid)
    a = np.array([f["nrho"] for f in fields])
    b = np.array([r["fields"]["nrho"] for r in ours])
    nx, ny = grid.n
    xc = (np.arange(nx) + 0.5) * 10.0 / nx
    yc = (np.arange(ny) + 0.5) * 10.0 / ny
    cells = []
    for j in range(ny):
        for i in range(nx):
            c = int(report.cell_of(report.jnp.array([[xc[i], yc[j]]]), grid)[0])
            se = math.sqrt((a[:, c].var(ddof=1) + b[:, c].var(ddof=1)) / 4)
            z = (b[:, c].mean() - a[:, c].mean()) / se if se > 0 else 0.0
            cells.append([xc[i], yc[j], a[:, c].mean(), b[:, c].mean(), z])
    write(out / "fwd_density.csv", ["x", "y", "sparta", "ours", "z"], cells)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPO / "docs/paper/figures/data")
    out = ap.parse_args().out
    adj, fd = adjoint_values()
    sweeps(out, CASES, adj, {}, "")
    agreement(out, CASES, adj, fd, {}, "")
    adj, fd, general = limit_values()
    limits = {gate: label for gate, (label, _) in LIMITS.items()}
    sweeps(out, limits, adj, general, "_limit")
    agreement(out, limits, adj, fd, general, "_limit")
    omissions(out)
    budget(out)
    forward(out)


if __name__ == "__main__":
    main()
