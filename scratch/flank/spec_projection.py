"""Compare counterfactual corrections with matched specular FD bands."""

import csv, sys
from pathlib import Path
import numpy as np
from regime_report import load, adjoint, gap
from return_gate import ROOT, NAMES, stats


def report(gate, w, stride):
    flights = np.load(f"/tmp/flight_spec_{gate}.npy")[:, ::2, :]
    # Fast rays may leave the archive before the last lag. Require support in every seed.
    valid = np.all(flights[:, :, 0] > 0, 0)
    if not valid.any():
        raise ValueError("No common same-cell support")
    means = flights[:, valid, 4:].mean(0)
    loss = np.sqrt(np.mean((means[:, 1:] - means[:, :1]) ** 2, axis=0))
    k = int(loss.argmin())
    data = []
    for seed in range(len(flights)):
        with np.load(f"/tmp/spec_return_{gate}_{stride}_{seed}.npz") as z:
            a = z["slope"].sum(0)
            data.append(a[:, 1:] - a[:, :1])
        for control, row in zip(NAMES, a):
            w.writerow([gate, stride, seed, control, *row, k + 1])
    m, se = stats(data)
    print(gate, loss.round(4), k + 1, valid)
    print("delta", m[:, k].round(4), se[:, k].round(4), "other", m[:, 1 - k].round(4))
    print("restricted source/exit", m[:, 2].round(5), (m[:, 1] - m[:, 2]).round(5))
    if gate == "c03_spec_m2":
        return
    adj = load(
        ROOT / "signed_adj/matched_plane", f"reference_{gate}_slopes*_mapped_flight_s*.jsonl", gate
    )
    fd = load(ROOT / "matched", f"reffd_{gate}_shape_ladder_s*.jsonl", gate)
    factor = 3 / np.mean([r["objective"] for r in fd.values()])
    for h in ["0.05", "0.1"]:
        vals = []
        for c in NAMES:
            a = {i: adjoint(r, c, False) for i, r in adj.items()}
            f = {i: r["fd"][c + "_" + h] for i, r in fd.items()}
            vals.append([np.mean(list(f.values())), *gap(a, f)])
        f, g, e = np.array(vals).T * factor
        print(
            h,
            "FD",
            f.round(3),
            "z",
            (g / e).round(2),
            "shifted",
            ((g + m[:, k]) / e).round(2),
            "change/FD %",
            (100 * m[:, k] / f).round(2),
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
                "both_lengths",
                "long_only",
                "long_source_only",
                "selected_column",
            ]
        )
        for g in sys.argv[2:]:
            report(g, w, 25)
            if g != "c03_spec_m2":
                report(g, w, 10)
