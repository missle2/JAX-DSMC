"""Signed term budgets and sensitivity to errors in a single term."""

import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from signed_audit import COUNTS, FULL, H, OUT, data, gap, root, rows, history, fit, totals, se
from fd_study import LABELS

NAMES = [
    "Direct tally",
    "Position",
    "Velocity",
    "Normal score",
    "Silhouette",
    "Timing",
    "Order",
    "Volume",
]
CASES = {
    "c10_spec_M032": "M0.32 specular · 300",
    "c10_spec_M032_h1000": "M0.32 specular · 1000",
    "c10_spec_M3_kn02": "M3 specular",
    "c10_spec": "M10 specular · 300",
    "c10_spec_h1000": "M10 specular · 1000",
    "c25_spec_m2": "M25 specular",
    "c10_diff_M3_kn02": "M3 diffuse",
    "c10_hot_m2": "M10 diffuse · hot",
    "c25_diff_m2": "M25 diffuse",
}


def parts(r, c):
    t = r["controls"][c]
    p = t["terms"][fit]
    order = p["order"]
    if r["diffuse"]:
        order = p["order_alt"] + r["order_summary"]["shifts"]["direct1"][c]
    return [
        p[k]
        for k in ["pathwise_tally", "pathwise_x", "pathwise_v", "score", "silhouette", "timing"]
    ] + [order, t["volume"]]


def load(g):
    if g in COUNTS:
        a, f = data(g)
        rec = sorted(
            rows(
                root / "signed_adj" / "matched_plane",
                f"reference_{g}_slopes_*_mapped_flight_s*.jsonl",
                False,
            ),
            key=lambda r: r["seed"],
        )
        f = f[:, :, :, 0]
        widths = H
    else:
        rec = history(g)
        a = np.array([[totals(r, c)[fit] for c in FULL] for r in rec])
        fd = sorted(
            rows(root / "focus", "focus_c10_spec_M032_factorial_s*.jsonl", False),
            key=lambda r: r["seed"],
        )
        assert [r["seed"] for r in fd] == list(range(128))
        widths = H[1:]
        label = "both" if "1000" in g else "late"
        f = np.array([[[r["fd"][f"{label}_{h}"] for h in widths]] for r in fd])
    v = np.array([[parts(r, c) for c in FULL] for r in rec])
    np.testing.assert_allclose(v.sum(2), a, atol=1e-10)
    return v, f, widths


def case_plot(g, v, f, widths, pdf):
    fig, axes = plt.subplots(1, 5, figsize=(14, 5.2), sharey=True)
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.19, top=0.78, wspace=0.19)
    fig.text(0.024, 0.925, CASES[g], fontsize=18, weight="bold")
    fig.text(
        0.024,
        0.862,
        f"{len(v)} adjoint seeds    /    {len(f)} FD seeds    /    central difference at h = 0.05 where available",
        fontsize=11,
    )
    for i, ax in enumerate(axes):
        a = v[:, i]
        z = np.column_stack([a, a.sum(1)])
        mu = z.mean(0)
        st = se(z)
        dim = 1 if max(abs(mu)) >= 0.1 else 0.001
        ax.axvline(0, color="#a1aab5", lw=1)
        ax.axhline(7.5, color="#c5cad1", lw=1)
        for j, (x, s) in enumerate(zip(mu, st)):
            if x == 0 and s == 0:
                continue
            color = "#222e40" if j == 8 else "#147d83" if x >= 0 else "#ae4334"
            ax.barh(j, x / dim, color=color, height=0.52)
            ax.errorbar(x / dim, j, xerr=1.96 * s / dim, fmt="|", color="#1d2b37", capsize=2)
        if i < f.shape[1]:
            y = f[:, i, list(widths).index(0.05)]
            ax.errorbar(
                y.mean() / dim,
                9,
                xerr=1.96 * se(y) / dim,
                fmt="D",
                ms=5,
                color="#6047a4",
                capsize=3,
            )
        ax.set_title(LABELS[i], fontsize=12)
        ax.set_xlabel("× 10⁻³" if dim < 1 else " ", fontsize=10)
        ax.locator_params(axis="x", nbins=4)
        ax.set_yticks(range(10), NAMES + ["Adjoint sum", "Central FD"])
        ax.set_ylim(9.65, -0.7)
        ax.tick_params(length=0, labelsize=9)
        ax.spines[:].set_visible(False)
        ax.margins(x=0.13)
    fig.text(
        0.024,
        0.04,
        "Each panel uses its own scale. Whiskers show ±1.96 seed SE. Blank FD rows lack matched data in this study. The sum uses within-seed covariance.",
        fontsize=10,
    )
    pdf.savefig(fig)
    plt.close(fig)


def assess(g, v, f, widths):
    for i in range(f.shape[1]):
        a = v[:, i]
        for j, h in enumerate(widths):
            y = f[:, i, j]
            t = a.sum(1)
            d, s = gap(t, y)
            for k, name in enumerate(NAMES):
                u = a[:, k]
                r, w = gap(t - u, y)
                down, down_se = gap(t - 0.1 * u, y)
                yield dict(
                    down10_gap=down,
                    down10_se=down_se,
                    case=g,
                    control=FULL[i],
                    h=h,
                    term=name,
                    mean=u.mean(),
                    term_se=se(u),
                    total=t.mean(),
                    total_se=se(t),
                    fd=y.mean(),
                    fd_se=se(y),
                    gap=d,
                    gap_se=s,
                    omitted_gap=r,
                    omitted_se=w,
                    shift_10pct_SE=0.1 * abs(u.mean()) / s,
                )


def summary(table, pdf):
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.subplots_adjust(left=0.22, right=0.98, top=0.74, bottom=0.18)
    fig.text(0.03, 0.91, "Which single-term errors would be visible?", fontsize=19, weight="bold")
    fig.text(
        0.03,
        0.85,
        "Largest shift from a 10% scale error, in units of the baseline adjoint–FD standard error at h = 0.05",
        fontsize=12,
    )
    matrix = []
    for g in CASES:
        row = []
        for name in NAMES:
            xs = [
                r
                for r in table
                if r["case"] == g
                and r["term"] == name
                and r["h"] == 0.05
                and r["control"] != "mode2s"
            ]
            best = max(xs, key=lambda r: r["shift_10pct_SE"])
            row.append(best["shift_10pct_SE"])
        matrix.append(row)
    a = np.array(matrix)
    ax.imshow(np.minimum(a, 4), aspect="auto", cmap="BuGn", vmin=0, vmax=4)
    for (i, j), x in np.ndenumerate(a):
        ax.text(
            j,
            i,
            "—" if x == 0 else "<0.1" if x < 0.05 else f"{x:.1f}",
            ha="center",
            va="center",
            color="white" if x > 2.4 else "#172a3c",
            weight="bold" if x >= 2 else "normal",
        )
    ax.set_xticks(range(8), NAMES)
    ax.xaxis.tick_top()
    ax.set_yticks(range(9), CASES.values())
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.axhline(5.5, color="white", lw=3)
    fig.text(
        0.03,
        0.083,
        "Maximum across radius, cosine and the two bumps. M0.32 uses radius only. A dash marks a zero contribution. Color saturates at 4 SE.",
        fontsize=10,
    )
    fig.text(
        0.03,
        0.042,
        "This measures sensitivity to an isolated rescaling. Other errors can cancel it. Selecting the largest shift does not give a significance test.",
        fontsize=10,
    )
    fig.savefig(OUT / "term_sensitivity.png", dpi=180)
    pdf.savefig(fig)
    plt.close(fig)
    print(np.round(a, 2))


def radius(cases, pdf):
    fig, ax = plt.subplots(figsize=(13, 6))
    fig.subplots_adjust(left=0.2, right=0.99, top=0.75, bottom=0.17)
    fig.text(0.025, 0.91, "How the radius derivative is assembled", fontsize=19, weight="bold")
    fig.text(
        0.025,
        0.85,
        "Signed contribution as a percentage of the adjoint total. Each row sums to 100% before rounding.",
        fontsize=12,
    )
    a = np.array([100 * v[:, 0].mean(0) / v[:, 0].sum(1).mean() for v, _, _ in cases.values()])
    ax.imshow(a, cmap="RdBu", vmin=-100, vmax=100, aspect="auto")
    for (i, j), x in np.ndenumerate(a):
        ax.text(
            j,
            i,
            "—" if x == 0 else f"{x:+.1f}",
            ha="center",
            va="center",
            color="white" if abs(x) > 62 else "#172a3c",
        )
    ax.set_xticks(range(8), NAMES)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(cases)), CASES.values())
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.axhline(5.5, color="white", lw=3)
    fig.text(
        0.025,
        0.082,
        "Blue increases drag sensitivity. Red decreases it. Color saturates at ±100%. Dashes indicate zero terms.",
        fontsize=11,
    )
    fig.text(
        0.025,
        0.04,
        "M3 uses Kn = 0.2. All other cases use Kn = 0.5. Diffuse order uses direct1. The case panels give absolute scales and uncertainty.",
        fontsize=10,
    )
    fig.savefig(OUT / "term_radius.png", dpi=180)
    pdf.savefig(fig)
    plt.close(fig)


def omit(table, pdf):
    fig, ax = plt.subplots(figsize=(13, 6.4))
    fig.subplots_adjust(left=0.46, right=0.96, top=0.77, bottom=0.23)
    fig.text(
        0.025, 0.92, "What happens if one contribution is omitted?", fontsize=19, weight="bold"
    )
    fig.text(
        0.025,
        0.859,
        "Largest discrepancy sustained across both widths on the same control, among comparisons initially within 2 SE at both widths",
        fontsize=11,
    )
    labels = []
    for i, name in enumerate(NAMES):
        options = []
        for g in CASES:
            if g == "c10_spec_h1000":
                continue
            for k, c in enumerate(FULL):
                if c == "mode2s":
                    continue
                pair = [
                    r
                    for r in table
                    if r["term"] == name
                    and r["case"] == g
                    and r["control"] == c
                    and r["h"] in (0.05, 0.025)
                ]
                if len(pair) != 2 or not pair[0]["mean"]:
                    continue
                before = np.array([r["gap"] / r["gap_se"] for r in pair])
                after = np.array([r["omitted_gap"] / r["omitted_se"] for r in pair])
                if max(abs(before)) <= 2 and np.prod(after) > 0:
                    options.append((min(abs(after)), g, k, before, after))
        _, g, k, before, after = max(options, key=lambda p: p[0])
        print(name, g, LABELS[k], before, after)
        labels.append(f"{name}     /     {CASES[g]} · {LABELS[k]}")
        for j, col in enumerate(["#126f75", "#ae4334"]):
            x = abs(after[j])
            ax.scatter(
                x,
                i + 0.26 * j - 0.13,
                color=col,
                s=40,
                marker=["o", "D"][j],
                label=["h = .05", "h = .025"][j] if i == 0 else None,
            )
            ax.annotate(
                f"{x:.1f}",
                (x, i + 0.26 * j - 0.13),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )
    ax.axvspan(0.1, 2, color="#e9eef3", zorder=-1)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 300)
    ax.set_xticks(
        [0.1, 0.5, 1, 2, 5, 10, 20, 50, 100, 200],
        ["0.1", "0.5", "1", "2", "5", "10", "20", "50", "100", "200"],
    )
    ax.set_xlabel("Absolute gap after omission, in SE units (log scale)")
    ax.set_yticks(range(8), labels)
    ax.set_ylim(7.6, -0.6)
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(-0.86, -0.28), frameon=False)
    fig.text(
        0.025,
        0.046,
        "Even controls, excluding 1000-step M10. Widths share seeds. SE is recomputed after omission. Both gaps must have the same sign.",
        fontsize=10,
    )
    fig.savefig(OUT / "term_omissions.png", dpi=180)
    pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    cases = {g: load(g) for g in CASES}
    short, long_ = [cases[g][0][:, 0] for g in list(CASES)[:2]]
    np.testing.assert_allclose(short[:, [0, 5]], long_[:, [0, 5]], atol=1.0e-14)
    print("long minus short", (long_ - short).mean(0), se(long_ - short))
    table = [row for g, z in cases.items() for row in assess(g, *z)]
    with (OUT / "term_checks.csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=table[0])
        w.writeheader()
        w.writerows(table)
    with PdfPages(OUT / "term_audit.pdf") as pdf:
        radius(cases, pdf)
        summary(table, pdf)
        omit(table, pdf)
        for g, z in cases.items():
            case_plot(g, *z, pdf)
            a = z[0][:, 0]
            print(g, a.mean(0).round(7), a.sum(1).mean(), se(a.sum(1)))
