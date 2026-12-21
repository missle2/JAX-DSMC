"""Within-seed covariance of source changes and the guarded order term."""

from wallnext_checks import root, rows, fit
import numpy as np
from signed_order import estimates


def study(gate):
    rec = sorted(
        rows(
            root / "signed_adj" / "matched_plane",
            f"reference_{gate}_slopes_*_mapped_flight_s*.jsonl",
            False,
        ),
        key=lambda r: r["seed"],
    )
    shifts = {}
    for c in ["radius", "mode2", "bump_nose", "bump_side", "mode2s"]:
        values = []
        for r in rec:
            parts = r["controls"][c]["terms"]
            a = parts[fit]
            b = parts[fit + "_wall"]
            guard = a["order_alt"] + r["order_summary"]["shifts"]["direct1"][c]
            shift = b["pathwise_x"] - a["pathwise_x"]
            order = a["order"] - guard
            values.append([shift, order, shift + order, a["pathwise_x"], guard, a["order"]])
        v = np.array(values)
        shifts[c] = v[:, :3]
        print(gate, c, len(v))
        print("mean", v.mean(0).round(5), "SD", v.std(0, ddof=1).round(5))
        print(
            "correlation of shifts, position with guarded order, position with wall order",
            np.corrcoef(v.T)[[0, 3, 3], [1, 4, 5]].round(3),
        )
        print("positive counts", (v[:, :3] > 0).sum(0))

    a = estimates(rec)["direct1"]
    delta = shifts["radius"] - shifts["mode2"]
    variants = (a[:, 0] - a[:, 1])[:, None] + np.column_stack([np.zeros(len(a)), delta])
    fd = list(rows(root / "focus", f"focus_{gate}_s[0-9]*.jsonl", False))
    for h in [0.025, 0.0125]:
        f = np.array(
            [(r["values"][f"flank_{h}"] - r["values"][f"flank_{-h}"]) / (2 * h) for r in fd]
        )
        gaps = variants.mean(0) - f.mean()
        se = np.sqrt(variants.var(0, ddof=1) / len(rec) + f.var(ddof=1) / len(f))
        print(gate, "flank", h, gaps.round(6), se.round(6))


if __name__ == "__main__":
    for case in ("c10_diff_M3_kn02", "c10_hot_m2", "c25_diff_m2"):
        study(case)
