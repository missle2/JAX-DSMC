"""Plot the existing subsonic factorial experiment and two controlled examples."""

import matplotlib.pyplot as plt
import numpy as np
import switch_layer
from switch_report import study, overlap

rows = study()
fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
a, b, c = axes
for ax in axes:
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", color="#dae0e9")
    ax.axhline(0, color="#596a7f", lw=1)
blue, orange, green = "#195a91", "#b24d25", "#0e7861"
for j, (h, color) in enumerate([(0.05, blue), (0.025, green), (0.0125, orange)]):
    rs = [
        next(r for r in rows if r["h"] == h and r["metric"] == m)
        for m in ("early", "late", "both", "contrast", "interaction")
    ]
    a.errorbar(
        np.arange(5) + 0.2 * (j - 1),
        [-1e6 * r["gap"] for r in rs],
        yerr=[1e6 * r["independent_se"] for r in rs],
        fmt="o",
        ms=4,
        capsize=2,
        color=color,
        label=str(h),
    )
a.set_xticks(range(5), ["E", "L", "B", "L−E", "B−E−L"])
a.set_title("M0.32   •   FD minus adjoint")
a.set_ylabel("Radius sensitivity × 10⁶")
a.legend(ncol=3, loc="lower center", fontsize=8, handletextpad=0.3, columnspacing=0.7)
a.set_ylim(-1750, 1750)
a.set_xlabel("Early, late, both and contrasts  (±1 SE)")
x = np.linspace(0.00001, 0.05, 100)
b.plot(x, overlap(x, 0, 0.025) / x, label="Either pulse", color=orange)
b.plot(x, overlap(x, x, 0.025) / x, label="Both", color=blue)
b.axhline(0.5, ls="--", color=green, label="Corner estimate / exact pulse")
b.set_title("Toy   •   displaced layers")
b.set_ylabel("Central derivative")
b.legend(fontsize=8)
for d, color in [(0.014, orange), (0.25, blue)]:
    for mirror in (False, True):
        c.plot(
            x,
            [switch_layer.evaluate(h, first=d, mirror=mirror)[3] for h in x],
            ls="--" if mirror else "-",
            color=color,
            label=f"d = {d} m, " + ("mirror" if mirror else "clamp"),
        )
c.set_title("Toy   •   specular flight and pairs")
c.set_ylabel("B − E − L, pair statistic")
c.legend(fontsize=8)
for ax in [b, c]:
    ax.set_xlabel("Radius step h (m)")
fig.savefig("scratch/fitgate/figures/switch_prior.png", dpi=170)
