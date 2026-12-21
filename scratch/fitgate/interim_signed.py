"""Interim check of the fresh diffuse adjoints using independent historical FDs."""

from pathlib import Path
import csv
import numpy as np
from diffuse_signed import CASES, FULL, recover, signed
from fd_study import plot, specular_archive, LABELS, GATES
from reference_report import rows
from signed_order import study_replay
from wallnext_checks import root, load, fit
from wallscale_report import bootstrap, bound, read_case, CASES as SCALE

OUT = Path("scratch/fitgate/figures/interim")


def se(x):
    return x.std(axis=0, ddof=1) / np.sqrt(len(x))


def gap_rows(label, adj, fd, h, nominal):
    """The two ensembles have disjoint seed IDs. Resample whole seeds within each."""
    rng = np.random.default_rng(3249 + len(adj))
    p = nominal[:, None] + fd[:, 1:] * [h, -h]
    ia = rng.integers(len(adj), size=(5000, len(adj)))
    jf = rng.integers(len(fd), size=(5000, len(fd)))

    def ratio(a, b):
        return (h * a.mean(1) - (b[:, :, 0] - b[:, :, 1]).mean(1) / 2) / np.sqrt(
            b.var(axis=1, ddof=1).mean(1)
        )

    point = ratio(adj[None], p[None])
    boot = ratio(adj[ia], p[jf])
    delta = adj.mean() - fd[:, 0].mean()
    err = np.hypot(se(adj), se(fd[:, 0]))
    return [
        *label,
        len(adj),
        len(fd),
        h,
        adj.mean(),
        se(adj),
        fd[:, 0].mean(),
        se(fd[:, 0]),
        delta,
        err,
        delta / err,
        point[0],
        *fd[:, 1:].mean(0),
        se(fd[:, 1] - fd[:, 2]),
    ], np.r_[point, boot]


def practical(groups):
    """Pair reused labels across cases, keeping FD and adjoint labels disjoint."""
    draws = bootstrap(groups, 5000)
    central, sided = [], []
    for _ in range(len(groups) // 2):
        a = next(draws).mean(axis=1)
        endpoints = next(draws)
        sigma = np.sqrt(endpoints[:, :, :, :2].var(axis=1, ddof=1).mean(-1))
        p, m, j = endpoints.mean(axis=1).transpose(2, 0, 1)
        central.append((0.05 * a - 0.5 * (p - m)) / sigma)
        sided.extend([(0.05 * a - (p - j)) / sigma, (-0.05 * a - (m - j)) / sigma])
    for label, ratios in (("central", central), ("one-sided", sided)):
        print(label, "combined observed and 95% upper", bound(np.column_stack(ratios)))


def contrasts(gate, a, f, rec):
    from reference_report import totals

    ref = f[:, :, 1, 0]
    for k, v in a.items():
        err = v[:, :2] - ref.mean(0)
        den = np.linalg.norm(ref.mean(0))
        print(
            gate,
            k,
            "relative mean, single seed RMS %",
            100 * np.linalg.norm(err.mean(0)) / den,
            100 * np.sqrt((err**2).sum(1).mean()) / den,
        )
    for k in (fit, "wf_weight_along_wall", "wf_weight_v", "wf_weight"):
        t = np.array([[totals(r, c)[k] for c in FULL] for r in rec]) + a["direct1"] - a["raw"]
        print(
            gate,
            k,
            "gaps vs .05",
            t[:, :2].mean(0) - ref.mean(0),
            "nose",
            t[:, 3].mean(),
            se(t[:, 3]),
        )
    for v in ([1, 1], [1, -1]):
        x = a["direct1"][:, :2] @ v
        z = f[:, :, :, 0].transpose(0, 2, 1) @ v
        print(gate, v, "gap", x.mean() - z.mean(0), "SE", np.hypot(se(x), se(z)))


def diffuse():
    import matplotlib.pyplot as plt

    groups = []
    panels, extra, table = [], [], []
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    for i, (name, (gate, n)) in enumerate(CASES.items()):
        f = recover(name)
        fresh = i < 3
        ids, a = study_replay(gate, [])
        if fresh:
            assert min(ids) >= 512
        controls = [
            (LABELS[j], [0.1, 0.05], f[:, j], {k: v[:, j] for k, v in a.items() if k != "kinetic2"})
            for j in range(2)
        ]
        if not fresh:
            extra.append((GATES[gate] + "   ·   pilot adjoints", controls))
            continue
        data = list(rows(root / "focus", f"focus_{gate}_s[0-9]*.jsonl", False))
        flank = np.array(
            [
                [
                    signed(r["objective"], [r["values"][f"flank_{s}"] for s in (w, -w)], w)
                    for w in (0.025, 0.0125)
                ]
                for r in data
            ]
        )
        controls.append(
            (
                "Flank",
                [0.025, 0.0125],
                flank,
                {k: v[:, 0] - v[:, 1] for k, v in a.items() if k != "kinetic2"},
            )
        )
        panels.append((f"{GATES[gate]}   ·   {len(ids)} fresh adjoints", controls))
        nominal = np.array(
            [r["objective"] for r in load("matched", f"reffd_{gate}_shape_s*.jsonl", n)]
        )
        ratios = []
        for k, v in a.items():
            for j, c in enumerate(FULL[:2]):
                for b, h in enumerate((0.1, 0.05)):
                    line, r = gap_rows([gate, k, c], v[:, j], f[:, j, b], h, nominal)
                    table.append(line)
                    if k == "direct1" and b == 1:
                        ratios.append(r)
            for b, h in enumerate((0.025, 0.0125)):
                line, _ = gap_rows(
                    [gate, k, "flank"],
                    v[:, 0] - v[:, 1],
                    flank[:, b],
                    h,
                    np.array([r["objective"] for r in data]),
                )
                table.append(line)
        print(gate, "two-control central noise screen", bound(np.column_stack(ratios)))
        rec = sorted(
            rows(
                root / "signed_adj" / "matched_plane",
                f"reference_{gate}_slopes_*_mapped_flight_s*.jsonl",
                False,
            ),
            key=lambda r: r["seed"],
        )
        assert [r["seed"] for r in rec] == ids
        contrasts(gate, a, f, rec)
        pairs = nominal[:, None, None] + f[:, :, 1, 1:] * [0.05, -0.05]
        endpoints = np.concatenate(
            [pairs, np.broadcast_to(nominal[:, None, None], pairs[:, :, :1].shape)], axis=-1
        )
        groups.extend(
            [dict(zip(ids, a["direct1"][:, :2], strict=True)), dict(enumerate(endpoints))]
        )
        t = [r["controls"]["radius"]["terms"][fit] for r in rec]
        order = np.array([r["order_alt"] for r in t])
        position = np.array([r["pathwise_x"] for r in t])
        other = a["raw"][:, 0] - order
        print("radius SD position, excluding order", position.std(ddof=1), other.std(ddof=1))
        for col, (ax, (title, x)) in enumerate(
            zip(
                axes[i],
                [
                    ("Order term", order),
                    ("Position term", position),
                    ("Total radius derivative", a["raw"][:, 0]),
                ],
                strict=True,
            )
        ):
            if col == 2:
                ax.axhspan(
                    f[:, 0, 1, 0].mean() - se(f[:, 0, 1, 0]),
                    f[:, 0, 1, 0].mean() + se(f[:, 0, 1, 0]),
                    color="#da9510",
                    alpha=0.23,
                )
                ax.axhline(f[:, 0, 1, 0].mean(), color="#ab7300", lw=1)
            for j, ((k, v), color) in enumerate(
                zip(a.items(), ["#42586b", "#b6315a", "#027767"], strict=True)
            ):
                z = x + (v[:, 0] - a["raw"][:, 0] if col != 1 else 0)
                if col == 1 and j != 0:
                    continue
                off = 1 if col == 1 else j
                ax.scatter(
                    off + np.random.default_rng(77).uniform(-0.19, 0.19, len(z)),
                    z,
                    s=11,
                    color=color,
                    alpha=0.48,
                )
                ax.errorbar(
                    off, z.mean(), yerr=se(z), marker="D", color="black", capsize=6, ms=4, lw=1.4
                )
            ax.spines[:].set_visible(False)
            ax.set_xlim(-0.5, 2.5)
            ax.set_xticks(
                [0, 1, 2] if col != 1 else [1],
                ["Raw", "Direct 1", "Kinetic 2"] if col != 1 else ["Shared across guards"],
            )
            ax.tick_params(labelsize=9, length=0)
            ax.grid(axis="y", alpha=0.22)
            if i == 0:
                ax.set_title(title, loc="left", fontweight="bold")
            if col == 0:
                ax.set_ylabel(GATES[gate] + f"\nn = {len(ids)}", fontweight="bold")
    practical(groups)
    plot(panels, "Archived diffuse FDs and fresh adjoints", OUT / "diffuse")
    plot(extra, "Archived diffuse FDs and pilot adjoints", OUT / "other_diffuse")
    fig.suptitle("Diffuse radius response by seed", x=0.05, ha="left", fontsize=16, weight="bold")
    fig.text(
        0.05,
        0.022,
        "Dots show individual seeds. Diamonds show means ±1 SE. Gold shows the archived central FD at h = 0.05 m ±1 SE. Scales vary by panel.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.96), h_pad=2, w_pad=2)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"guards.{ext}", dpi=160)
    plt.close(fig)
    with (OUT / "comparisons.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            "gate variant direction adj_n fd_n h adj adj_se central central_se gap gap_se z ratio forward backward split_se".split()
        )
        writer.writerows(table)


def scales():
    panels = []
    for name, case in SCALE.items():
        if case.archived:
            continue
        a, f = read_case(root, name)
        controls = []
        for i, c in enumerate(FULL[:2]):
            h = [0.1, 0.05]
            keys = sorted(set(f[c, 0.1]) & set(f[c, 0.05]))
            x = np.array(
                [[signed(f[c, w][key][2], f[c, w][key][:2], w) for w in h] for key in keys]
            )
            controls.append((LABELS[i], h, x, {"raw": np.array(list(a.values()))[:, i]}))
        panels.append((name, controls))
    for i in range(0, len(panels), 3):
        plot(
            panels[i : i + 3], "Archived M10 specular resolution study", OUT / f"scale_{i // 3 + 1}"
        )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    diffuse()
    specular_archive(OUT)
    scales()
    import pymupdf

    with pymupdf.open() as book:
        for page in (
            "diffuse",
            "guards",
            "other_diffuse",
            "specular_steps",
            "scale_1",
            "scale_2",
            "scale_3",
        ):
            with pymupdf.open(OUT / f"{page}.pdf") as src:
                book.insert_pdf(src)
        book.save(OUT / "all_plots.pdf")
