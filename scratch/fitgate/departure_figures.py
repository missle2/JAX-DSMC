"""Update the signed-study plot book. Preserve the original cohort in its own panels."""

import csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pymupdf
from departure_report import CASES, CONTROLS, fit, gap, root, indexed, read, rows, totals

OUT = Path("scratch/fitgate/figures")
LABELS = ("Radius", "Cosine", "Sine", "Nose", "Side")
TITLES = ("M3  ·  Kn 0.2", "Hot M10  ·  Kn 0.5")
COLORS = ("#175a86", "#c45022", "#137461", "#61488f")


def gather():
    results = []
    for g, (n, _, _) in CASES.items():
        results.extend(read(root, g, False))
        old = indexed(rows(root / "matched", f"reffd_{g}_shape_ladder_s*.jsonl", False))
        new = indexed(rows(root / "departure/matched", f"reffd_{g}*ladder_s*.jsonl", False))
        aa = [
            indexed(
                rows(
                    d / "signed_adj/matched_plane",
                    f"reference_{g}_slopes*_mapped_flight_s*.jsonl",
                    False,
                )
            )
            for d in [root, root / "departure"]
        ]
        assert set(aa[0]) == set(range(512, 512 + n)) and not set(aa[0]) & set(aa[1])
        for c in CONTROLS:
            for h in (0.1, 0.05, 0.025, 0.0125):
                field = f"{c}_{h}"
                fd = {i: r for i, r in {**old, **new}.items() if field in r["fd"]}
                y = {i: r["fd"][field] for i, r in fd.items()}
                for name, records, variant in [
                    ("all_base", {**aa[0], **aa[1]}, fit),
                    ("old_wall", aa[0], "wf_weight_along_wall"),
                    ("replace", aa[1], "departure_replace"),
                ]:
                    x = {
                        i: totals(r, c)[variant] + r["order_summary"]["shifts"]["direct1"][c]
                        for i, r in records.items()
                    }
                    diff, err = gap(x, y)
                    results.append(
                        dict(
                            gate=g,
                            control=c,
                            h=h,
                            source="all_available",
                            variant=name,
                            adj_n=len(x),
                            fd_n=len(y),
                            adj=np.mean(list(x.values())),
                            fd=np.mean(list(y.values())),
                            gap=diff,
                            se=err,
                            z=diff / err,
                            adj_sd=np.std(list(x.values()), ddof=1),
                        )
                    )
    return results


def select(table, g, c, h, name):
    return next(
        r
        for r in table
        if (r["gate"], r["control"], r["h"], r["variant"]) == (g, c, h, name)
        and r["source"] != "new"
    )


def plot(table, pdf):
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharey=True, layout="constrained")
    for i, (g, title) in enumerate(zip(CASES, TITLES, strict=True)):
        for ax, h in zip(axs[i], (0.05, 0.025), strict=True):
            ax.axvline(0, color="#333333", lw=1)
            for j, (name, label) in enumerate(
                [
                    ("all_base", "Baseline, both cohorts"),
                    ("wf_weight_along", "Baseline, new cohort"),
                    ("departure_replace", "Impact replacement, new"),
                    ("old_wall", "Wall source, original"),
                ]
            ):
                rr = [select(table, g, c, h, name) for c in CONTROLS]
                ax.errorbar(
                    [r["gap"] for r in rr],
                    np.arange(5) + (j - 1.5) * 0.165,
                    xerr=[1.96 * r["se"] for r in rr],
                    fmt="o",
                    ms=4,
                    capsize=2,
                    color=COLORS[j],
                    label=label,
                )
            ax.set_title(f"{title}     h = {h:g} m")
            ax.set_yticks(range(5), LABELS)
            ax.grid(axis="y", alpha=0.18)
            ax.spines[["right", "top"]].set_visible(False)
            ax.set_xlim((-0.026, 0.026) if i == 0 else (-0.047, 0.047))
    axs[0, 0].invert_yaxis()
    fig.suptitle(
        "Diffuse wall   /   adjoint minus central FD per metre\n95% intervals   ·   sine and side use earlier FDs only",
        fontsize=14,
    )
    fig.legend(
        *axs[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=9
    )
    pdf.savefig(fig)
    fig.savefig(OUT / "departure_summary.png", dpi=175)
    plt.close(fig)


def ladder(table, pdf):
    for g, title in zip(CASES, TITLES, strict=True):
        old = indexed(rows(root / "matched", f"reffd_{g}_shape_ladder_s*.jsonl", False))
        new = indexed(rows(root / "departure/matched", f"reffd_{g}*ladder_s*.jsonl", False))
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
        for ax, c, label in zip(axes.flat, CONTROLS, LABELS):
            for j, h in enumerate((0.1, 0.05, 0.025, 0.0125)):
                key = f"{c}_{h}"
                vals = []
                for r in {**old, **new}.values():
                    if key in r["fd"]:
                        p, m = r["endpoints"][key]
                        vals.append(
                            [r["fd"][key], (p - r["objective"]) / h, (r["objective"] - m) / h]
                        )
                a = np.asarray(vals)
                for k, name in enumerate(["Central", "Forward", "Backward"]):
                    ax.errorbar(
                        j + 0.10 * (k - 1),
                        a[:, k].mean(),
                        1.96 * a[:, k].std(ddof=1) / np.sqrt(len(a)),
                        fmt="o",
                        color=COLORS[k],
                        capsize=2,
                        label=name if j == 0 else None,
                    )
            for name, desc, color in [
                ("all_base", "Baseline, both cohorts", "#444444"),
                ("replace", "Replacement, new cohort", COLORS[3]),
            ]:
                r = select(table, g, c, 0.05, name)
                e = 1.96 * r["adj_sd"] / np.sqrt(r["adj_n"])
                ax.axhline(r["adj"], color=color, label=desc)
                ax.axhspan(r["adj"] - e, r["adj"] + e, color=color, alpha=0.09)
            ax.set_xticks(range(4), [".10", ".05", ".025", ".0125"])
            ax.set_title(label)
            ax.spines[["right", "top"]].set_visible(False)
        axes.flat[-1].axis("off")
        axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center")
        fig.suptitle(
            f"{title}   /   signed sensitivity vs step (m)\n95% intervals · new FD seeds at .05 and .025 for radius, cosine and nose",
            fontsize=14,
        )
        pdf.savefig(fig)
        plt.close(fig)


def shifts(table, pdf):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, layout="constrained")
    for ax, g, title in zip(axes, CASES, TITLES, strict=True):
        ax.axvline(0, color="#333333", lw=1)
        for j, (name, label) in enumerate(
            [
                (fit, "FD target minus baseline"),
                ("departure_replace", "Impact replacement"),
                ("departure", "Gated difference"),
                ("departure_full", "Full difference"),
            ]
        ):
            rr = [select(table, g, c, 0.05, name) for c in CONTROLS]
            ax.errorbar(
                [r["shift"] if j else -r["gap"] for r in rr],
                np.arange(5) + (j - 1.5) * 0.17,
                xerr=[1.96 * r["shift_se" if j else "se"] for r in rr],
                fmt="o",
                color=COLORS[j],
                capsize=2,
                label=label,
            )
        ax.set_title(title)
        ax.set_yticks(range(5), LABELS)
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=9)
    fig.suptitle(
        "Changes from the new baseline cohort   /   sensitivity per metre\n95% intervals · paired adjoint shifts and pooled FD target at h = .05 m"
    )
    pdf.savefig(fig)
    plt.close(fig)


def update():
    table = gather()
    with (OUT / "departure_comparison.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=table[0])
        w.writeheader()
        w.writerows(table)
    with PdfPages(OUT / "departure.pdf") as pdf:
        plot(table, pdf)
        shifts(table, pdf)
        ladder(table, pdf)
    with (
        pymupdf.open() as book,
        pymupdf.open(OUT / "signed_study.pdf") as old,
        pymupdf.open(OUT / "departure.pdf") as new,
    ):
        assert len(old) in (11, 14, 15)
        book.insert_pdf(old, to_page=10)
        book.insert_pdf(new)
        book.save(OUT / "combined.tmp", garbage=4, deflate=True)
    (OUT / "combined.tmp").replace(OUT / "signed_study.pdf")


if __name__ == "__main__":
    update()
