"""Reproduce held-out projections for both phases and the cell-selected model."""

from pathlib import Path
import csv
import sys
import numpy as np
from nose_gate import GATES, choose_source
from return_gate import target, NAMES, stats


def load(gate, prefix):
    stride = 25 if gate == "c10_hot_m2" else 75
    count = 4 if gate == "c10_diff_kn10_m2" else 8
    rows = []
    for seed in range(count):
        with np.load(f"/tmp/{prefix}0.4_0.58_{gate}_{stride}_{seed}.npz") as z:
            assert len(z["steps"]) * stride == 300
            g = z["slope"].sum(0)
            rows.append(g[:, -1] - g[:, 0])
    return np.stack(rows)


def report(gate, w):
    original = load(gate, "retmirror")
    refit = load(gate, "noserefit")
    shifted = load(gate, "noseoffset")
    if gate == "c10_diff_kn10_m2":
        # Check closure of the old source decomposition on every history.
        for seed in range(4):
            with np.load(f"/tmp/nose_radial_{gate}_75_{seed}.npz") as z:
                g = z["slope"].sum(0)
            with np.load(f"/tmp/retmirror0.4_0.58_{gate}_75_{seed}.npz") as z:
                base = z["slope"].sum(0)
            np.testing.assert_allclose(
                (g[:, 1:] - g[:, :1]).sum(1), base[:, 2] - base[:, 0], atol=1e-8
            )
    selected = choose_source(gate)
    for seed in range(len(refit)):
        for k, c in enumerate(NAMES):
            w.writerow(
                [gate, seed, c, original[seed, k], refit[seed, k], shifted[seed, k], selected]
            )
    for name, values in [
        ("original", original),
        ("restricted", refit),
        ("second phase", shifted),
        ("phase average", (refit + shifted) / 2),
    ]:
        delta, se = stats(values)
        print(name, delta.round(5), se.round(5))
        for h, gap, err in target(gate):
            print(h, ((gap + delta) / err).round(2))


if __name__ == "__main__":
    with Path(sys.argv[1]).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "gate",
                "seed",
                "control",
                "original",
                "restricted",
                "restricted_offset",
                "pilot_source",
            ]
        )
        for gate in GATES:
            report(gate, w)
