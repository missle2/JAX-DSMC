"""Signed objective values at the actual control settings and current diffuse gaps."""

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from fd_study import GATES, LABELS
from signed_audit import COUNTS
from trace_balance import balanced
from scipy.stats import t as student
from departure_report import root, rows, CONTROLS, CASES, read

OUT = Path("scratch/fitgate/figures")
BLUE, RED, GREEN = "#185b8a", "#be4c21", "#108266"


def series(ax, records, control, offset, color, label, case, source, table):
    pts = {0.0: [r["objective"] for r in records]}
    for r in records:
        for key, (plus, minus) in r["endpoints"].items():
            name, w = key.rsplit("_", 1)
            if name != control:
                continue
            h = float(w)
            for x, y in [(h, plus), (-h, minus)]:
                pts.setdefault(x, []).append(y)
    assert all(len(v) == len(records) for v in pts.values())
    x = np.array(sorted(pts))
    a = np.array([pts[i] for i in x])
    se = a.std(1, ddof=1) / np.sqrt(a.shape[1])
    ax.errorbar(
        offset + x,
        a.mean(1),
        yerr=1.96 * se,
        fmt="o-" if color == BLUE else "s--",
        color=color,
        lw=1.35,
        ms=4,
        capsize=2,
        label=label,
    )
    for t, y, e in zip(x, a.mean(1), se, strict=True):
        table.append(
            dict(
                case=case,
                control=control,
                source=source,
                n=len(records),
                parameter=t + offset,
                h=t,
                objective=y,
                se=e,
            )
        )
    ax.axvline(offset, lw=0.7, color="#455566", alpha=0.35)
    ax.grid(axis="y", alpha=0.16)
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    ax.spines[["top", "right"]].set_visible(False)


def values(pdf):
    table = []
    nominal = json.loads(Path("scratch/fitgate/adjoint_profile.json").read_text())[
        "nominal_controls_m"
    ]
    for gate, (n, _) in COUNTS.items():
        a = list(rows(root / "matched", f"reffd_{gate}_shape_ladder_s*.jsonl", False))
        b = list(rows(root / "departure/matched", f"reffd_{gate}*ladder_s*.jsonl", False))
        assert len(a) == n
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), layout="constrained")
        for ax, c, title in zip(axes.flat, CONTROLS, LABELS):
            off = nominal[c]
            series(ax, a, c, off, BLUE, f"Full ladder  ·  {len(a)} seeds", gate, "ladder", table)
            if b and c in ("radius", "mode2", "bump_nose"):
                series(ax, b, c, off, RED, f"Targeted  ·  {len(b)} seeds", gate, "targeted", table)
            ax.set_xlabel("Radius (m)" if c == "radius" else title + " amplitude (m)")
            ax.set_ylabel("Drag (N/m)")
        ax = axes.flat[-1]
        ax.axis("off")
        ax.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper left", frameon=False)
        ax.text(
            0.03,
            0.52,
            "Bars show pointwise 95% intervals.\nEach line uses the same seeds at every\npoint, including the nominal shape.\n\nLines connect measured means.\nSmall changes share sampling noise.",
            transform=ax.transAxes,
            va="center",
        )
        fig.suptitle(GATES[gate] + "   /   signed shape study", fontsize=16)
        pdf.savefig(fig)
        if gate == "c10_diff_M3_kn02":
            fig.savefig(OUT / "drag_M3.png", dpi=155)
        plt.close(fig)
    fig, axes = plt.subplots(3, 3, figsize=(12, 10), layout="constrained")
    for i, case in enumerate(("sphere", "drag", "ldfl")):
        a = [
            json.loads(f.read_text())
            for f in sorted((root / "level/study").glob(f"{case}_fd_*.json"))
        ]
        for ax, c in zip(axes[i], ("expand", "stretch", "bend"), strict=True):
            series(ax, a, c, 0.0, BLUE, "", case, "level", table)
            ax.set_title(f"{case}   ·   {c}   ·   n = {len(a)}")
            ax.set_ylabel("−Lift / Drag" if case == "ldfl" else "Drag (N)")
            ax.set_xlabel("Coefficient amplitude (m)")
    fig.suptitle(
        "3D frozen bodies   /   signed objectives with 95% intervals\nOptimized shapes use completed histories only",
        fontsize=14,
    )
    pdf.savefig(fig)
    plt.close(fig)
    with (OUT / "signed_values.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=table[0])
        w.writeheader()
        w.writerows(table)


def derivatives(pdf):
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout="constrained")
    for i, case in enumerate(("sphere", "drag", "ldfl")):
        folder = root / "level/study"
        for j, control in enumerate(("expand", "stretch", "bend")):
            ax = axes[i, j]
            for k, (m, key, color) in enumerate(
                [
                    ("fd", control + "_0.02", BLUE),
                    ("fd", control + "_0.01", BLUE),
                    ("plane", control, "#43494f"),
                    ("surface", control, RED),
                    ("flight", control, GREEN),
                ]
            ):
                a = np.array(
                    [
                        json.loads(f.read_text())["values"][key]
                        for f in folder.glob(f"{case}_{m}_*.json")
                    ]
                )
                ax.errorbar(
                    k,
                    a.mean(),
                    yerr=student.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)),
                    fmt="o",
                    color=color,
                    capsize=3,
                )
                if k == 0:
                    n = len(a)
            ax.set_xticks(range(5), ["FD .02", "FD .01", "Plane", "Surface", "Flight"], fontsize=9)
            ax.set_title(f"{case}   ·   {control}   ·   {n} FDs")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.2)
            if j == 0:
                ax.set_ylabel("d(−L/D) / dh" if i == 2 else "d Drag / dh")
    fig.suptitle(
        "3D directional sensitivities   /   individual 95% t intervals\nFour seeds per adjoint   ·   optimized shapes use completed FD histories only",
        fontsize=14,
    )
    pdf.savefig(fig)
    fig.savefig(OUT / "level_derivatives.png", dpi=155)
    plt.close(fig)


def traces(pdf):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharey=True)
    for i, g in enumerate(CASES):
        data = list(read(root, g, False, True))
        data += [dict(**r, variant="balanced", source="pooled") for r in balanced(g)]
        for ax, h in zip(axes[i], (0.05, 0.025), strict=True):
            ax.axvline(0, color="#344", lw=1)
            for j, (m, label, color) in enumerate(
                [
                    ("wf_weight_along", "Slot", BLUE),
                    ("trace_stay", "Stayers", "#785492"),
                    ("trace_local", "Impact cell", RED),
                    ("trace_arrival", "Arrival cell", GREEN),
                    ("balanced", "Arrival with pooled baseline", "#43494f"),
                ]
            ):
                r = [v for v in data if v["h"] == h and v["variant"] == m and v["source"] != "new"]
                assert [v["control"] for v in r] == list(CONTROLS)
                ax.errorbar(
                    [v["gap"] for v in r],
                    np.arange(5) + 0.153 * (j - 2),
                    xerr=[1.96 * v["se"] for v in r],
                    fmt="o",
                    capsize=2,
                    color=color,
                    label=label,
                    ms=4,
                )
            ax.set_yticks(range(5), LABELS)
            ax.set_title(f"{GATES[g]}   ·   h = {h} m")
            ax.grid(axis="y", alpha=0.16)
    axes[0, 0].invert_yaxis()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=5)
    fig.suptitle(
        "Walltrace   /   adjoint minus central FD with 95% intervals\nPooled radius, cosine and nose FDs   ·   original sine and side FDs"
    )
    pdf.savefig(fig)
    fig.savefig(OUT / "walltrace.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    with (
        plt.rc_context(
            {"figure.constrained_layout.w_pad": 0.15, "figure.constrained_layout.h_pad": 0.15}
        ),
        PdfPages(OUT / "signed_values.pdf") as pdf,
    ):
        values(pdf)
        derivatives(pdf)
        traces(pdf)
