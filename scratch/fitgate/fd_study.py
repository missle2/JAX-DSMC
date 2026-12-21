"""Paired step-size diagnostics and plots for archive and new switched wall FDs."""

import argparse
from pathlib import Path
import numpy as np
from diffuse_signed import CASES, FULL, recover, replay, signed, stat
from reference_report import rows
from wallnext_checks import root
from wallscale_report import bootstrap
from signed_order import study_replay

LABELS = ["Radius", "Cosine", "Sine", "Nose bump", "Side bump"]
GATES = dict(
    zip(
        [v[0] for v in CASES.values()],
        [
            "M3  Kn 0.2 diffuse",
            "M10 hot diffuse",
            "M25 diffuse",
            "M10  Kn 2 diffuse",
            "M0.32 diffuse",
        ],
        strict=True,
    )
)
GATES.update(
    c10_spec="M10 specular · 300 steps",
    c10_spec_h1000="M10 specular · 1,000 steps",
    c10_spec_M3_kn02="M3  Kn 0.2 specular",
    c25_spec_m2="M25 specular",
)


def richardson(central):
    """Five-point derivative indexed at the finer of two nested widths."""
    return (4 * central[..., 1:] - central[..., :-1]) / 3


def compare(f, estimates, ids, adj_ids=None):
    # Reuse exactly the same bootstrap draw in every guard comparison.
    base = estimates["raw"][:, :2]
    if adj_ids is None:
        adj_ids = range(len(base))
    d = dict(zip(ids, f[:, :2, :, 0], strict=True))
    for name, v in estimates.items():
        a, b, c = bootstrap(
            [dict(zip(adj_ids, v[:, :2], strict=True)), dict(zip(adj_ids, base, strict=True)), d],
            3000,
        )
        ref = c.mean(1)

        def err(t):
            return (
                100
                * np.linalg.norm(t.mean(1)[:, :, None] - ref, axis=1)
                / np.linalg.norm(ref, axis=1)
            )

        y = err(a)
        delta = y - err(b)
        e = v[:, :2, None] - ref[0]
        rms = np.sqrt(np.mean(np.sum(e**2, axis=1), axis=0))
        loo = np.linalg.norm((e.sum(0) - e) / (len(v) - 1), axis=1)
        scale = 100 / np.linalg.norm(ref[0], axis=0)
        print(
            name,
            "single seed RMS %",
            (rms * scale).round(2),
            "leave-one-out mean error range %",
            (np.stack([loo.min(0), loo.max(0)]).T * scale[:, None]).round(2),
        )
        print(
            name,
            "relative vector error %",
            y[0].round(2),
            "paired change pp, descriptive p2.5/p97.5",
            np.quantile(delta[1:], [0.025, 0.975], axis=0).round(2).T,
        )


def diagnostics(f):
    c = f[..., 0]
    r = richardson(c)
    for i in range(c.shape[1]):
        print(
            LABELS[i],
            "five-point",
            [stat(v) for v in r[:, i].T],
            "SE ratios",
            np.round(r[:, i].std(0) / c[:, i, 1:].std(0), 2),
        )
        if c.shape[-1] >= 3:
            # Smooth h^2 truncation predicts C(h/2)-C(h) = 4 [C(h/4)-C(h/2)].
            print("adjacent five-point differences", [stat(v) for v in np.diff(r[:, i], axis=1).T])


def plot(panels, title, path):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    colors = ["#182e49", "#04796b", "#c65a16", "#7545aa"]
    nr = len(panels)
    nc = len(panels[0][1])
    fig, axes = plt.subplots(nr, nc, squeeze=False, figsize=(max(9.6, 4.35 * nc), 3.2 * nr + 1.55))
    for row, (label, controls) in enumerate(panels):
        for ax, (control, h, f, a) in zip(axes[row], controls, strict=True):
            x = np.arange(len(h))
            for k, v in enumerate([*f.transpose(2, 0, 1), richardson(f[..., 0])]):
                t = x[-v.shape[1] :] + [0, -0.055, 0.055, 0.105][k]
                ax.errorbar(
                    t,
                    v.mean(0),
                    yerr=v.std(0, ddof=1) / np.sqrt(len(v)),
                    color=colors[k],
                    marker=["o", "^", "v", "D"][k],
                    lw=1.7 if not k else 1,
                    ms=5,
                    capsize=3,
                    ls="-" if k == 0 else "--" if k < 3 else ":",
                    zorder=4 - k * 0.5,
                )
            for name, values in a.items():
                y = values.mean()
                col = "#ba3265" if name == "direct1" else "#666c76"
                ax.axhline(y, color=col, lw=1.55, ls="-" if name == "direct1" else "--")
                if name == "direct1" or len(a) == 1:
                    se = values.std(ddof=1) / np.sqrt(len(values))
                    ax.axhspan(y - se, y + se, color=col, alpha=0.1)
            ax.set_xticks(x, [str(v) for v in h])
            ax.set_xlim(-0.24, len(h) - 0.76)
            ax.set_title(f"{control}   ·   n = {len(f)}", loc="left", fontsize=10, color="#354759")
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.tick_params(labelsize=9, length=0, pad=5)
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color="#dee4ea", lw=0.7)
        axes[row, 0].text(
            0,
            1.24,
            label,
            transform=axes[row, 0].transAxes,
            weight="bold",
            color=colors[0],
            fontsize=12,
        )
    fig.text(0.025, 0.96, title, fontsize=16, weight="bold", color=colors[0], va="top")
    entries = [
        Line2D([], [], color=c, marker=m, ms=5, ls=ls, label=t)
        for c, m, ls, t in zip(
            colors + ["#666c76", "#ba3265"],
            ["o", "^", "v", "D", None, None],
            ["-", "--", "--", ":", "--", "-"],
            ["Central", "Forward", "Backward", "Five-point", "Raw adjoint", "Direct cap 1"],
            strict=True,
        )
    ]
    guarded = any("direct1" in a for _, group in panels for _, _, _, a in group)
    fig.legend(
        handles=entries if guarded else entries[:-1],
        loc="upper left",
        bbox_to_anchor=(0.017, 1 - 0.68 / fig.get_figheight()),
        ncol=6,
        fontsize=9,
        frameon=False,
    )
    fig.subplots_adjust(
        left=0.085 if nc < 4 else 0.05,
        right=0.98,
        top=1 - 1.85 / fig.get_figheight(),
        bottom=0.64 / fig.get_figheight(),
        hspace=0.75,
        wspace=0.32,
    )
    fig.text(
        0.025,
        0.18 / fig.get_figheight(),
        "Drag derivative per metre   •   Step h (m) decreases to the right   •   Bars and shading show ±1 seed SE   •   Five-point uses h and 2h",
        fontsize=9,
        color="#354759",
    )
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix("." + ext), dpi=170)
    plt.close(fig)


def specular_archive(out):
    """Use paired bootstrap with partial overlap across both horizons and widths."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    widths = [0.1, 0.05, 0.025]
    groups = []
    for h, suffix in zip(widths, ("", "_h0.05", "_h0.025"), strict=True):
        data = list(rows(root, f"splitsw_c10_spec{suffix}_s[0-9]*.jsonl", False))
        assert all(r["parameter"] == "radius" and r["h"] == h for r in data)
        groups.append({r["seed"]: [r["fd_L300"], r["fd_L1000"]] for r in data})
        assert len(groups[-1]) == len(data)
    c = np.stack([b.mean(1) for b in bootstrap(groups, 5000)], axis=-1)
    for i, (ax, gate) in enumerate(zip(axes, ["c10_spec", "c10_spec_h1000"], strict=True)):
        a = replay(gate)["raw"][:, 0]
        se = a.std(ddof=1) / np.sqrt(len(a))
        ax.axhspan(a.mean() - se, a.mean() + se, color="#ac305b", alpha=0.1)
        ax.axhline(a.mean(), color="#ac305b", label="Adjoint")
        print(gate, "radius adjoint", stat(a))
        for k, (v, col, name) in enumerate(
            [(c[:, i], "#183654", "Central"), (richardson(c[:, i]), "#7143a4", "Five-point")]
        ):
            err = v[1:].std(0)
            print(name, v[0], err, "last change", np.diff(v[0])[-1], np.diff(v[1:])[:, -1].std())
            ax.errorbar(
                np.arange(k, 3) + 0.065 * k,
                v[0],
                yerr=err,
                lw=1.6,
                marker="D" if k else "o",
                color=col,
                capsize=4,
                label=name,
            )
        ax.set_xticks(
            range(3), [f"{h:g} m\nn = {len(g)}" for h, g in zip(widths, groups, strict=True)]
        )
        ax.set_xlim(-0.25, 2.3)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce3eb")
        ax.set_title(["300 steps", "1,000 steps"][i], loc="left", weight="bold", color="#183654")
    axes[0].set_ylabel("Drag derivative per metre")
    fig.subplots_adjust(top=0.73, bottom=0.23, wspace=0.23)
    fig.text(
        0.05,
        0.92,
        "M10 specular    /    Radius derivative",
        fontsize=15,
        color="#183654",
        weight="bold",
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.96, 0.985),
        frameon=False,
        ncol=3,
    )
    fig.text(
        0.05,
        0.035,
        "Bars and shading show ±1 SE. Five-point uses h and 2h. Bootstrap resampling preserves shared seeds.",
        fontsize=9,
    )
    for ext in ("pdf", "png"):
        fig.savefig(out / f"specular_steps.{ext}", dpi=170)
    plt.close(fig)


def archive(out):
    panels = []
    for name, (gate, n) in CASES.items():
        f = recover(name)
        a = replay(gate)
        print(gate)
        compare(f, a, range(n))
        diagnostics(f)
        if "direct1" not in a:
            continue
        controls = [
            (LABELS[i], [0.1, 0.05], f[:, i], {k: v[:, i] for k, v in a.items() if k != "kinetic2"})
            for i in range(2)
        ]
        data = list(rows(root / "focus", f"focus_{gate}_s[0-9]*.jsonl", False))
        assert len({r["seed"] for r in data}) == len(data)
        h = [0.025, 0.0125]
        flank = np.array(
            [
                [signed(r["objective"], [r["values"][f"flank_{s}"] for s in (w, -w)], w) for w in h]
                for r in data
            ]
        )
        np.testing.assert_allclose(
            flank[:, :, 0], [[r["fd"][f"flank_{w}"] for w in h] for r in data]
        )
        controls.append(
            ("Flank", h, flank, {k: v[:, 0] - v[:, 1] for k, v in a.items() if k != "kinetic2"})
        )
        print(
            "flank central",
            flank[:, :, 0].mean(0),
            "five-point",
            stat(richardson(flank[:, :, 0])[:, 0]),
        )
        panels.append((GATES[gate], controls))
    plot(panels, "Diffuse drag derivatives across two step sizes", out / "diffuse_steps")

    specular_archive(out)


def delayed_response(short, long):
    """Subtract *within* seed, then resample matched and unmatched keys together."""
    adj0, fd0 = short
    adj1, fd1 = long
    ak = sorted(adj0.keys() & adj1.keys())
    fk = sorted(fd0.keys() & fd1.keys())
    if min(len(ak), len(fk)) < 2:
        return
    print("M10 specular 1000 minus 300, paired adjoint and FD counts", len(ak), len(fk))
    a, f = bootstrap([{k: adj1[k] - adj0[k] for k in ak}, {k: fd1[k] - fd0[k] for k in fk}], 2000)
    gap = a.mean(1)[:, :, None] - f.mean(1)
    for i, label in enumerate(LABELS):
        print(
            label,
            "delayed adjoint",
            stat(a[0, :, i]),
            "central FD gaps .10 to .0125",
            gap[0, i],
            "SE",
            gap[1:, i].std(0),
        )


def ladder(out):
    paired = {}
    plotted = 0
    for gate, title in GATES.items():
        data = list(rows(root / "matched", f"reffd_{gate}_shape_ladder_s*.jsonl", False))
        if len(data) < 2:
            continue
        plotted += 1
        ids = [r["seed"] for r in data]
        assert len(set(ids)) == len(ids) and all(r["gate"] == gate for r in data)
        h = [0.1, 0.05, 0.025, 0.0125]
        f = np.array(
            [
                [[signed(r["objective"], r["endpoints"][f"{c}_{w}"], w) for w in h] for c in FULL]
                for r in data
            ]
        )
        np.testing.assert_allclose(
            f[:, :, :, 0], [[[r["fd"][f"{c}_{w}"] for w in h] for c in FULL] for r in data]
        )
        adj_ids, a = study_replay(gate, data)
        print(gate, len(data))
        compare(f, a, ids, adj_ids)
        if gate in ("c10_spec", "c10_spec_h1000"):
            paired[gate] = (
                dict(zip(adj_ids, a["raw"], strict=True)),
                dict(zip(ids, f[..., 0], strict=True)),
            )
        diagnostics(f)
        plot(
            [
                (
                    title,
                    [
                        (
                            LABELS[i],
                            h,
                            f[:, i],
                            {k: v[:, i] for k, v in a.items() if k != "kinetic2"},
                        )
                        for i in range(5)
                    ],
                )
            ],
            "Signed shape derivatives",
            out / gate,
        )

    if not plotted:
        raise SystemExit(
            "No signed FD gate has two usable rows in fitgate/matched. Check wallsignedfd (distinct from wallscalefd) and the result pull. Use --archive for pilot plots."
        )
    if len(paired) == 2:
        delayed_response(paired["c10_spec"], paired["c10_spec_h1000"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("scratch/fitgate/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (archive if args.archive else ladder)(args.out)
