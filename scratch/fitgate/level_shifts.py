"""Knot-interpolated translations and the level-set scale check."""

import csv
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import correlate1d, spline_filter1d
from reference_report import gap


def shifts(coef, h):
    # At each interior knot the derivative of the cubic is a centered
    # difference along that axis and a cubic average on the other two.
    # Invert the axial average to get coefficient perturbations.
    return {
        name: spline_filter1d(correlate1d(coef, [0.5 / h, 0.0, -0.5 / h], axis=i), axis=i)
        for i, name in enumerate(("shift_x", "shift_y"))
    }


def compare(path, case):
    with np.load(Path(__file__).with_name("level_bodies.npz")) as z:
        coef = z[case]
    fd = {
        r["seed"]: r for r in (json.loads(p.read_text()) for p in path.glob(f"{case}_shift_*.json"))
    }
    if fd:
        assert set(fd) == set(range(2560, 2576)) and not any(any(r["stuck"]) for r in fd.values())
    for m in ["plane", "surface", "flight", "legacy", "tight"]:
        if not (path / f"{case}_{m}_2560.npy").exists():
            continue
        a = {i: np.load(path / f"{case}_{m}_{i}.npy") for i in range(2560, 2564)}
        for name, w in {**shifts(coef, 0.1), "scale": coef}.items():
            x = {i: np.sum(g * w) for i, g in a.items()}
            for h in [0.02, 0.01] if fd and name != "scale" else [None]:
                y = {i: r["values"][f"{name}_{h}"] for i, r in fd.items()} if h else {}
                d, se = gap(x, y)
                yield dict(
                    case=case,
                    mode=m,
                    direction=name,
                    adj=np.mean(list(x.values())),
                    adj_se=np.std(list(x.values()), ddof=1) / 2,
                    h=h,
                    fd=np.mean(list(y.values())) if y else None,
                    gap=d if y else None,
                    se=se if y else None,
                )


if __name__ == "__main__":
    table = [
        r
        for case in ("sphere", "drag", "ldfl")
        for r in compare(Path("examples/mesh/results/fitgate/level/study"), case)
    ]
    with Path("scratch/fitgate/figures/level_shifts.csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=table[0])
        w.writeheader()
        w.writerows(table)
