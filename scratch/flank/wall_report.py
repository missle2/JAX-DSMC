"""Compare the wall-law control variate with the baseline and strip estimator."""

from pathlib import Path
import csv, sys
import numpy as np
from return_gate import ROOT, NAMES, stats
from regime_report import load, adjoint, gap


def report(gate, stride, w):
    rows = []
    count = 4 if gate == "c10_spec_kn10" else 8
    for seed in range(count):
        with np.load(f"/tmp/returnlaw_{gate}_{stride}_{seed}.npz") as z:
            a = z["slope"].sum(0)
            with np.load(f"/tmp/spec_return_{gate}_{stride}_{seed}.npz") as old:
                np.testing.assert_array_equal(z["steps"], old["steps"])
                b = old["slope"].sum(0)
                np.testing.assert_allclose(a[:, 0], b[:, 0], atol=1e-11)
        for name, row, strip in zip(NAMES, a, b[:, 2]):
            w.writerow([gate, stride, seed, name, *row, strip])
        rows.append(np.column_stack((a[:, 1:], b[:, 2])) - a[:, :1])
    m, e = stats(rows)
    print(
        gate, stride, "delta", m[:, 2].round(5), "se", e[:, 2].round(5), "strip", m[:, 3].round(4)
    )
    if gate == "c03_spec_m2":
        return
    adj = load(
        ROOT / "signed_adj/matched_plane", f"reference_{gate}_slopes*_mapped_flight_s*.jsonl", gate
    )
    fd = load(ROOT / "matched", f"reffd_{gate}_shape_ladder_s*.jsonl", gate)
    factor = 3 / np.mean([r["objective"] for r in fd.values()])
    for h in ("0.1", "0.05", "0.025", "0.0125"):
        vals = []
        for c in NAMES:
            a = {i: adjoint(r, c, False) for i, r in adj.items()}
            f = {i: r["fd"][c + "_" + h] for i, r in fd.items()}
            vals.append([np.mean(list(f.values())), *gap(a, f)])
        f, g, err = np.array(vals).T * factor
        print(
            h,
            "z base",
            (g / err).round(2),
            "law",
            ((g + m[:, 2]) / err).round(2),
            "relative %",
            (100 * m[:, 2] / f).round(2),
        )


if __name__ == "__main__":
    with Path(sys.argv[1]).open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            [
                "gate",
                "stride",
                "seed",
                "control",
                "baseline",
                "immediate",
                "current_scatter",
                "wall_law",
                "matched_strip",
            ]
        )
        for g in ("c10_spec_M3_kn02", "c10_spec", "c25_spec_m2", "c10_spec_kn10", "c03_spec_m2"):
            report(g, 25, w)
            if "--dense" in sys.argv and g != "c03_spec_m2":
                report(g, 10, w)
