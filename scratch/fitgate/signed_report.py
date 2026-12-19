"""Read one set of full signed-ladder or segmented factorial shards."""

import argparse
import json
from pathlib import Path
import numpy as np
from diffuse_signed import FULL, signed, stat, spread
from signed_order import study_replay


def interaction(r, h):
    f = r["fd"]
    return f[f"both_{h}"] - f[f"late_{h}"] - f[f"early_{h}"]


def report(data):
    assert len({r["seed"] for r in data}) == len(data)
    (g,) = {r["gate"] for r in data}
    print(g, len(data), "seeds")
    if "covered" in data[0]:
        differences = np.array([r["objective"] - r["unsegmented"] for r in data])
        print(
            "nominal tally mismatches",
            sum(r["first_tally_difference"] is not None for r in data),
            "segmented minus original",
            stat(differences),
            "total nominal covered",
            np.sum([r["nominal_covered"] for r in data], axis=0),
        )
        for h in (0.05, 0.025, 0.0125):
            print(
                h,
                "early late both interaction",
                *[
                    stat(np.array([r["fd"][f"{k}_{h}"] for r in data]))
                    for k in ("early", "late", "both")
                ],
                stat(np.array([interaction(r, h) for r in data])),
            )
        return
    adj_ids, a = study_replay(g, data)
    fine = []
    for i, c in enumerate(FULL):
        print(c, "adjoint", *[(name, stat(v[:, i])) for name, v in a.items()])
        last = None
        for h in (0.1, 0.05, 0.025, 0.0125):
            f = np.array([signed(r["objective"], r["endpoints"][f"{c}_{h}"], h) for r in data])
            np.testing.assert_allclose(f[:, 0], [r["fd"][f"{c}_{h}"] for r in data], atol=1e-12)
            print(
                h,
                "central forward backward split",
                *[stat(x) for x in f.T],
                stat(f[:, 1] - f[:, 2]),
            )
            if last is not None:
                print("change from twice h", *[stat(x) for x in (f - last).T])
            if h == 0.0125:
                fine.append(np.stack([last, f], axis=1))
            last = f
    ids = [r["seed"] for r in data]
    for k, v in a.items():
        print(
            k,
            "finest two widths max spread and bootstrap upper",
            spread(v, np.stack(fine, axis=1), ids, adj_ids=adj_ids),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("shards", type=Path, nargs="+")
    args = p.parse_args()
    if any("_smoke_" in path.name for path in args.shards):
        p.error("use production-size runs for comparison")
    records = [json.loads(line) for path in args.shards for line in path.read_text().splitlines()]
    if len(records) < 2:
        p.error("need at least two seeds")
    report(records)
