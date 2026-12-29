"""Screen paired changes using the pre-existing uncertainty of each FD gap."""

import csv
from pathlib import Path
import sys
import numpy as np
from return_gate import NAMES, stats, target


def report(gate, stride, writer, prefix="retfullv2"):
    data = []
    for seed, _ in enumerate(sorted(Path("/mnt/c/fitlab_incoming").glob(gate + "_s*.npz"))):
        with np.load(f"/tmp/{prefix}0.4_0.58_{gate}_{stride}_{seed}.npz") as z:
            g = z["slope"].sum(0)
            assert len(z["steps"]) * stride == 300
            data.append(g)
            for control, row in zip(NAMES, g):
                writer.writerow([gate, prefix, stride, seed, control, *row])
    g = np.array(data)
    delta = g[:, :, 1:] - g[:, :, :1]
    m, e = stats(delta)
    print(gate, prefix, len(g), *NAMES)
    for name, a, b in zip(
        ("12", "source", "matched", "exit"),
        [*m.T, stats(g[:, :, 3] - g[:, :, 2])[0]],
        [*e.T, stats(g[:, :, 3] - g[:, :, 2])[1]],
    ):
        print(name, a.round(5), b.round(5))
    for h, gap, err in target(gate):
        print(h, np.vstack((gap / err, ((gap[:, None] + m) / err[:, None]).T)).round(2))


if __name__ == "__main__":
    with Path(sys.argv[1]).open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            [
                "gate",
                "model",
                "stride",
                "seed",
                "control",
                "baseline",
                "first12",
                "source",
                "matched",
            ]
        )
        for gate, stride in [("c10_hot_m2", 25), ("c10_diff_kn10_m2", 75), ("c25_diff_m2", 75)]:
            report(gate, stride, w)
            if "--mirror" in sys.argv and gate != "c25_diff_m2":
                report(gate, stride, w, "retmirror")
