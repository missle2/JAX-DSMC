"""Check hit reconstructions against the mesh VJP and compare source placements."""

from pathlib import Path
import json
import sys

import numpy as np
from reference_report import totals


def records(path):
    return {r["seed"]: r for r in map(json.loads, path.read_text().splitlines())}


def summarize(path):
    data = records(path)
    fd_path = path.with_name("fd_" + path.name)
    fd = records(fd_path) if fd_path.exists() else {}
    print(
        path.stem,
        len(data),
        "adjoints",
        len(fd),
        "FDs",
        "matching nominal",
        sum(
            np.isclose(r["objective"], fd[k]["objective"], rtol=1e-10, atol=1e-12)
            for k, r in data.items()
            if k in fd
        ),
    )
    assert all(r["stuck"] == 0 for r in data.values())
    for c in ["radius", "mode2"]:
        vals = []
        sides = []
        for r in data.values():
            terms = r["controls"][c]["terms"]
            a = terms["wf_weight_along"]
            base = totals(r, c)["wf_weight_along"]
            if not r["diffuse"]:
                b = terms["directional"]
                vals.append(
                    [base, b["pathwise_x"] - a["pathwise_x"], b["pathwise_v"] - a["pathwise_v"]]
                )
                continue
            phase = r["phase"][c]
            pos = terms["wf_weight_along_wall"]["pathwise_x"] - a["pathwise_x"]
            np.testing.assert_allclose(
                [pos, a["order"]], [phase["shift"], phase["jump"]], atol=1e-5
            )
            guard = r["order_summary"]["shifts"]["direct1"][c]
            order = a["order"] - a["order_alt"] - guard
            if "incoming" in phase:
                np.testing.assert_allclose(phase["incoming"] + phase["outgoing"], order, atol=1e-5)
                sides.append([phase[key] for key in ("incoming", "outgoing", "direct_shift")])
            vals.append(
                [
                    base + guard,
                    pos,
                    phase["intercept"],
                    phase["crossing"],
                    order,
                    pos + order,
                    phase["fraction"],
                ]
            )
        labels = (
            "base, position, phase intercept, crossing, order, both, crossing fraction"
            if len(vals[0]) == 7
            else "base, position, velocity"
        )
        print(c, labels, np.round(vals, 5))
        if sides:
            print("incoming, outgoing, direct1 position", np.round(sides, 6))
        print(
            "mean",
            np.round(np.mean(vals, axis=0), 5),
            "fd",
            np.round([r["fd"][c] for r in fd.values()], 5),
        )


if __name__ == "__main__":
    for file in sorted(Path(sys.argv[1]).glob("c*.jsonl")):
        summarize(file)
