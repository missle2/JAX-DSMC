"""Reproduce signed FD comparisons and model checks using actual seed overlap."""

import csv
from pathlib import Path
import numpy as np
from scipy.stats import f as fisher
from fd_study import GATES, LABELS, richardson, ladder, plot
from wallnext_checks import adj as history, fit, totals
from wallscale_report import bootstrap
from wallscale_report import read_case, ROOT
from diffuse_signed import recover
from reference_report import gap as paired_gap
import pymupdf
import matplotlib.pyplot as plt
from signed_order import study_replay
from diffuse_signed import FULL, signed
from wallnext_checks import root, rows

OUT = Path("scratch/fitgate/figures")
H = np.array([0.1, 0.05, 0.025, 0.0125])


COUNTS = {
    "c10_diff_M3_kn02": (128, 64),
    "c10_hot_m2": (64, 32),
    "c25_diff_m2": (32, 32),
    "c10_spec_M3_kn02": (64, 8),
    "c10_spec": (64, 16),
    "c10_spec_h1000": (64, 16),
    "c25_spec_m2": (32, 8),
}


def se(x):
    return x.std(0, ddof=1) / np.sqrt(len(x))


def gap(a, b):
    # First len(a) FD rows share the key labels. Allow partial pairing.
    return paired_gap(dict(enumerate(a)), dict(enumerate(b)))


def model(y, power):
    x = H / H[0]
    design = np.column_stack([x, x ** (1 + power)])
    return (y * x) @ np.linalg.pinv(design).T[:, 0]


def test(y, design):
    # Hotelling test of the restrictions on the mean after projecting out nuisance terms
    r = y @ np.linalg.qr(design, mode="complete")[0][:, design.shape[1] :]
    n, p = r.shape
    v = n * r.mean(0) @ np.linalg.solve(np.cov(r.T), r.mean(0))
    return fisher.sf(v * (n - p) / (p * (n - 1)), p, n - p)


def data(gate):
    fd = sorted(
        rows(root / "matched", f"reffd_{gate}_shape_ladder_s*.jsonl", False),
        key=lambda r: r["seed"],
    )
    if not fd:
        if gate in COUNTS:
            raise ValueError(f"missing FD data for {gate}")
        return
    ids, a = study_replay(gate, fd)
    n, k = COUNTS[gate]
    assert [r["seed"] for r in fd] == list(range(512, 512 + n))
    assert len(ids) == k and all(r["seed_start"] == 32 for r in fd)
    assert ids == [r["seed"] for r in fd[: len(ids)]]
    print(gate, len(fd), ids[0], fd[-1]["seed"])
    f = np.array(
        [
            [[signed(r["objective"], r["endpoints"][f"{c}_{h}"], h) for h in H] for c in FULL]
            for r in fd
        ]
    )
    return a.get("direct1", a["raw"]), f


def audit():
    table = []
    full = {}
    for gate in GATES:
        result = data(gate)
        if not result:
            continue
        adj, fd = result
        full[gate] = result
        av = adj.mean(0)
        fv = fd[:, :, 1, 0].mean(0)
        print(
            "five controls",
            gate,
            "cosine",
            av @ fv / (np.linalg.norm(av) * np.linalg.norm(fv)),
            "relative error",
            np.linalg.norm(av - fv) / np.linalg.norm(fv),
        )
        for sign in [1, -1]:
            combined = adj[:, 0] + sign * adj[:, 1]
            response = fd[:, 0, :, 0] + sign * fd[:, 1, :, 0]
            print(
                "combined",
                sign,
                [
                    gap(combined, z)
                    for z in (response[:, 1], model(response, 2), model(response, 1))
                ],
            )
        archive_check(gate, adj, fd)
        for i, label in enumerate(LABELS):
            a = adj[:, i]
            c, fw, bw = fd[:, i].transpose(2, 0, 1)
            split = fw - bw
            p = test(c, np.column_stack([np.ones(4), H**2]))
            q = test(split, H[:, None])
            r = richardson(c)
            smooth = model(c, 2)
            linear = model(c, 1)
            print(
                label.split()[0],
                f"{a.mean():+.5f}({se(a):.4f})",
                " ".join(f"{x.mean():+.5f}({se(x):.4f})" for x in c.T),
                "z",
                *[round(float(np.divide(*gap(a, x))), 1) for x in [*c.T, smooth, linear]],
                "p",
                round(p, 4),
                round(q, 4),
            )
            for j, h in enumerate(H):
                row = dict(
                    gate=gate,
                    control=FULL[i],
                    adj_n=len(a),
                    fd_n=len(c),
                    h=h,
                    p_central=p,
                    p_split=q,
                )
                for key, x in dict(
                    adj=a,
                    central=c[:, j],
                    forward=fw[:, j],
                    backward=bw[:, j],
                    split=split[:, j],
                    split_limit=model(split, 1),
                    smooth=smooth,
                    linear=linear,
                ).items():
                    row[key] = x.mean()
                    row[key + "_se"] = se(x)
                    if key in ["central", "smooth", "linear"]:
                        row[key + "_gap"], row[key + "_gap_se"] = gap(a, x)
                        row[key + "_independent_se"] = np.hypot(se(a), se(x))
                if j:
                    for key, x in [
                        ("five", r[:, j - 1]),
                        ("change", c[:, j] - c[:, j - 1]),
                        ("split_change", split[:, j] - 0.5 * split[:, j - 1]),
                    ]:
                        row[key] = x.mean()
                        row[key + "_se"] = se(x)
                table.append(row)
    with (OUT / "signed_comparisons.csv").open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=list(table[-1]))
        w.writeheader()
        w.writerows(table)
    assert set(full) == set(COUNTS)
    return table, full


def archive_check(gate, adj, fd):
    """Same controls at .05 in disjoint earlier ensembles. Report separately and pooled."""
    diffuse = {"c10_diff_M3_kn02": "dense", "c10_hot_m2": "hot", "c25_diff_m2": "fast"}
    if gate in diffuse:
        older = recover(diffuse[gate])[:, :, 1, 0]
    elif gate in ("c10_spec", "c10_spec_h1000"):
        _, old = read_case(ROOT, "s_base" if gate == "c10_spec" else "l_base")
        older = np.column_stack(
            [[(p - m) / 0.1 for p, m in old[c, 0.05].values()] for c in FULL[:2]]
        )
    else:
        return
    for i in range(2):
        combined = np.r_[fd[:, i, 1, 0], older[:, i]]
        print(
            "archive .05",
            gate,
            FULL[i],
            len(combined),
            combined.mean(),
            se(combined),
            gap(adj[:, i], combined),
        )


def pulse():
    g = "c10_spec_M032"
    rec = sorted(
        rows(root / "focus", f"focus_{g}_factorial_s*.jsonl", False), key=lambda r: r["seed"]
    )
    assert [r["seed"] for r in rec] == list(range(128))
    assert all(r["first_tally_difference"] is None and not any(r["nominal_covered"]) for r in rec)
    np.testing.assert_allclose(
        [r["objective"] for r in rec], [r["unsegmented"] for r in rec], atol=1e-12
    )
    short, long = [
        np.array([totals(r, "radius")[fit] for r in history(k)]) for k in (g, g + "_h1000")
    ]
    responses = []
    for label in ("early", "late", "both"):
        f = np.array(
            [
                [
                    signed(r["objective"], [r["values"][f"{label}_{v}"] for v in (h, -h)], h)
                    for h in H[1:]
                ]
                for r in rec
            ]
        )
        np.testing.assert_allclose(
            f[..., 0], [[r["fd"][f"{label}_{h}"] for h in H[1:]] for r in rec]
        )
        responses.append(f)
    responses.append(responses[2] - responses[0] - responses[1])
    panels = []
    with (OUT / "subsonic.csv").open("w") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "control",
                "h",
                "adj",
                "adj_se",
                "central",
                "central_se",
                "forward",
                "forward_se",
                "backward",
                "backward_se",
                "split",
                "split_se",
                "gap",
                "gap_se",
            ]
        )
        for name, f, a in zip(
            ["Early 700", "Late 300", "Both intervals", "Interaction"],
            responses,
            [long - short, short, long, np.zeros_like(short)],
            strict=True,
        ):
            panels.append((name, H[1:], f, {"raw": a} if name != "Interaction" else {}))
            for h, b in zip(H[1:], f.transpose(1, 0, 2), strict=True):
                w.writerow(
                    [
                        name,
                        h,
                        a.mean(),
                        se(a),
                        *[v for y in (*b.T, b[:, 1] - b[:, 2]) for v in (y.mean(), se(y))],
                        *(
                            gap(a, b[:, 0])
                            if name != "Interaction"
                            else (-b[:, 0].mean(), se(b[:, 0]))
                        ),
                    ]
                )
    plot(
        [("M0.32 specular   ·   Radius   ·   Interaction = both − early − late", panels)],
        "Common restart and segment boundaries",
        OUT / "subsonic",
    )
    for h in H[1:]:
        print("covered", h, *[np.mean([r["covered"][str(v)] for r in rec], 0) for v in (h, -h)])


def overview(table):
    base = [r for r in table if r["h"] == 0.05]
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.6))
    fig.subplots_adjust(left=0.155, right=0.978, top=0.78, bottom=0.17, wspace=0.11)
    fig.text(
        0.023,
        0.917,
        "How sensitive is the verdict to the FD reference?",
        fontsize=20,
        weight="bold",
        color="#182e49",
    )
    fig.text(
        0.024,
        0.855,
        "Adjoint minus FD in standard errors of the gap     •     Negative values indicate a lower adjoint     •     Direct cap 1 for diffuse walls",
        color="#374b60",
        fontsize=11,
    )
    for i, (ax, name, title) in enumerate(
        zip(
            axes,
            ["central", "smooth", "linear"],
            [
                "Central at h = .05 m",
                "Limit assuming quadratic error",
                "Limit allowing linear error",
            ],
            strict=True,
        )
    ):
        z = np.array([r[name + "_gap"] / r[name + "_gap_se"] for r in base]).reshape(-1, 5)
        ax.imshow(z, vmin=-4, vmax=4, cmap="RdBu_r", aspect="auto")
        ax.set_title(title, loc="left", fontsize=13, pad=15, weight="bold", color="#182e49")
        ax.set_xticks(range(5), ["Radius", "Cosine", "Sine", "Nose", "Side"])
        ax.set_yticks(
            range(7),
            [GATES[r["gate"]].replace(" steps", "") for r in base[::5]] if not i else [""] * 7,
        )
        ax.tick_params(length=0, labelsize=10, pad=7)
        for (j, k), v in np.ndenumerate(z):
            ax.text(
                k,
                j,
                f"{v:+.1f}",
                ha="center",
                va="center",
                color="white" if abs(v) > 2.35 else "#182e49",
                weight="bold" if abs(v) >= 2 else "normal",
            )
        ax.spines[:].set_visible(False)
    fig.text(
        0.023,
        0.045,
        "All four widths enter each fitted limit. Bold cells have |gap| ≥ 2 SE individually. The five controls share seeds and are correlated.",
        fontsize=10,
        color="#374b60",
    )
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"signed_summary.{ext}", dpi=160)
    plt.close(fig)


def family(full):
    # Joint bootstrap preserves each shared random key across conditions.
    groups = []
    for a, f in full.values():
        groups.extend([dict(enumerate(a)), dict(enumerate(f[:, :, 1, 0]))])
    draws = bootstrap(groups, 10000)
    gaps = []
    for _ in full:
        a = next(draws).mean(1)
        f = next(draws).mean(1)
        gaps.append(a - f)
    values = np.column_stack(gaps)
    sd = values[1:].std(0, ddof=1)
    threshold = np.quantile(np.max(abs((values[1:] - values[0]) / sd), axis=1), 0.95)
    print("simultaneous 95% standardized bootstrap threshold", threshold)
    for (g, i), z in zip([(g, i) for g in full for i in LABELS], values[0] / sd, strict=True):
        if abs(z) > threshold:
            print("exceeds joint threshold", g, i, z)


def variants(full):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9))
    fig.subplots_adjust(top=0.84, bottom=0.1, hspace=0.67, left=0.092, right=0.97)
    fig.text(
        0.03,
        0.95,
        "Diffuse wall estimates across all five controls",
        fontsize=18,
        weight="bold",
        color="#182e49",
    )
    fig.text(
        0.03,
        0.912,
        "Adjoint minus central FD at h = .05 m    •    Pointwise 95% normal intervals including both ensembles",
        fontsize=11,
        color="#374b60",
    )
    table = []
    for ax, gate in zip(axes, ("c10_diff_M3_kn02", "c10_hot_m2", "c25_diff_m2"), strict=True):
        a, f = full[gate]
        rec = sorted(
            rows(
                root / "signed_adj" / "matched_plane",
                f"reference_{gate}_slopes_*_mapped_flight_s*.jsonl",
                False,
            ),
            key=lambda r: r["seed"],
        )

        def term(key, field):
            return np.array([[r["controls"][c]["terms"][key][field] for c in FULL] for r in rec])

        pos = term(fit + "_wall", "pathwise_x") - term(fit, "pathwise_x")
        wall = (
            np.array([[totals(r, c)[fit] for c in FULL] for r in rec])
            + term(fit, "order")
            - term(fit, "order_alt")
        )
        for j, (label, v, color) in enumerate(
            [
                ("Guarded", a, "#ab285f"),
                ("Position change", a + pos, "#00796b"),
                ("Order change", wall, "#bf600f"),
                ("Both changes", wall + pos, "#51419c"),
            ]
        ):
            y, e = np.array([gap(x, b) for x, b in zip(v.T, f[:, :, 1, 0].T, strict=True)]).T
            ax.errorbar(
                np.arange(5) + (j - 1.5) * 0.15,
                y,
                yerr=1.96 * e,
                fmt="o",
                label=label,
                ms=5,
                color=color,
                capsize=3,
            )
            for c, d, err in zip(FULL, y, e, strict=True):
                table.append((gate, label, c, d, err))
        ax.set_xticks(range(5), LABELS)
        ax.set_title(GATES[gate], loc="left", weight="bold", color="#182e49")
        ax.axhline(0, color="#374b60", lw=1)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
        ax.set_ylabel("Gap per metre")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.022, 0.9),
        ncol=4,
        frameon=False,
    )
    fig.text(
        0.03,
        0.035,
        "Position changes the outgoing source in the along-flight equation. Order replaces the guarded jump with the virtual wall jump.",
        color="#374b60",
    )
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"wall_sources.{ext}", dpi=145)
    plt.close(fig)
    with (OUT / "wall_sources.csv").open("w") as stream:
        w = csv.writer(stream)
        w.writerow(["gate", "variant", "control", "gap", "se"])
        w.writerows(table)


def book(full):
    a, f = full["c10_spec"]
    b, g = full["c10_spec_h1000"]
    diff = g - f
    plot(
        [
            (
                "M10 specular   ·   1,000 minus 300 steps   ·   Matched seeds",
                [(label, H, diff[:, i], {"raw": (b - a)[:, i]}) for i, label in enumerate(LABELS)],
            )
        ],
        "Delayed drag response",
        OUT / "delayed",
    )
    with pymupdf.open() as pdf:
        for stem in ["signed_summary", *full, "wall_sources", "delayed", "subsonic"]:
            with pymupdf.open(OUT / f"{stem}.pdf") as page:
                pdf.insert_pdf(page)
        pdf.save(OUT / "signed_study.pdf", garbage=4, deflate=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    ladder(OUT)
    table, full = audit()
    with (OUT / "sensitivity_table.md").open("w") as stream:
        print("# Signed wall sensitivity estimates\n", file=stream)
        print(
            "All entries are means ± one standard error in drag per metre. The two limits assume different leading errors. Neither includes model uncertainty. The last column uses shared seed labels.\n",
            file=stream,
        )
        print(
            "| Flow | Control | Adjoint | Central .05 | Quadratic limit | Linear limit | Adjoint − central .05 |",
            file=stream,
        )
        print("|---|---|---:|---:|---:|---:|---:|", file=stream)
        for r in table:
            if r["h"] != 0.05:
                continue
            cells = [GATES[r["gate"]], LABELS[FULL.index(r["control"])]]
            for key in ["adj", "central", "smooth", "linear", "central_gap"]:
                cells.append(f"{r[key]:+.5f} ± {r[key + '_se']:.5f}")
            print("| " + " | ".join(cells) + " |", file=stream)
    pulse()
    overview(table)
    family(full)
    variants(full)
    book(full)
