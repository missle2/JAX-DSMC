"""Paired coefficient and signed directional checks for walllevel and walllevelfd."""

import csv
import json
from pathlib import Path
import numpy as np
from reference_report import gap


def read(folder, label, mode, n):
    data = {}
    for f in folder.glob(f"{label}_{mode}_*.json"):
        r = json.loads(f.read_text())
        assert r["case"] == label and r["mode"] == mode
        assert r["steps"] == 300 and r["fnum_scale"] == 2.0
        i = r["seed"]
        assert i not in data
        if mode != "fd":
            assert r["stuck"] == 0
            r["gradient"] = np.load(f.with_suffix(".npy")).ravel()
        data[i] = r
    if set(data) != set(range(2560, 2560 + n)):
        raise ValueError(f"expected {n} {label} {mode} rows, got {len(data)}")
    return data


def compare(folder, label):
    f = read(folder, label, "fd", 24)
    counts = np.asarray([r["split_cells"] for r in f.values()])
    assert counts.shape == (24, 13)
    print(label, "nominal, then ± by direction and width, split cells", np.unique(counts, axis=0))
    base = read(folder, label, "plane", 4)
    for mode in ("plane", "surface", "flight"):
        a = base if mode == "plane" else read(folder, label, mode, 4)
        for i in a:
            np.testing.assert_allclose(
                a[i]["objective"], base[i]["objective"], rtol=1e-10, atol=1e-12
            )
        u, v = [np.mean([r["gradient"] for r in data.values()], axis=0) for data in (base, a)]
        warm = [r for i, r in a.items() if i % 2]
        print(
            label,
            mode,
            "cosine vs plane",
            u @ v / np.linalg.norm(u) / np.linalg.norm(v),
            "relative change",
            np.linalg.norm(u - v) / np.linalg.norm(u),
            "matched FD nominal",
            sum(
                np.isclose(r["objective"], f[i]["objective"], atol=1e-12, rtol=1e-10)
                for i, r in a.items()
            ),
            "second-seed backward, shape seconds",
            np.median([[r["seconds_backward"], r["seconds_shape"]] for r in warm], axis=0),
            "peak GiB",
            max((r["peak_bytes"] or 0) for r in a.values()) / 2**30,
        )
        for name in ("expand", "stretch", "bend"):
            x = {i: r["values"][name] for i, r in a.items()}
            change, change_se = gap(x, {i: r["values"][name] for i, r in base.items()})
            for h in (0.02, 0.01):
                field = f"{name}_{h}"
                y = {i: r["values"][field] for i, r in f.items()}
                ends = np.array([r["endpoints"][field] for r in f.values()])
                np.testing.assert_allclose((ends[:, 0] - ends[:, 1]) / (2 * h), list(y.values()))
                diff, se = gap(x, y)
                z = np.array([r["objective"] for r in f.values()])
                yield dict(
                    case=label,
                    mode=mode,
                    direction=name,
                    h=h,
                    adj=np.mean(list(x.values())),
                    fd=np.mean(list(y.values())),
                    gap=diff,
                    se=se,
                    shift=change,
                    shift_se=change_se,
                    plus=(ends[:, 0] - z).mean() / h,
                    minus=(z - ends[:, 1]).mean() / h,
                )


if __name__ == "__main__":
    path = Path("examples/mesh/results/fitgate/level/study")
    table = [r for case in ("sphere", "drag", "ldfl") for r in compare(path, case)]
    with (path / "comparison.csv").open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
