"""Estimate arrival correction with a common baseline over repeated ensembles."""

import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from departure_report import root, rows, indexed, CONTROLS, CASES, totals, fit


def balanced(g, confirm=False):
    cohorts = [root, root / "departure", root / "trace_source"]
    if confirm:
        cohorts.append(root / "confirm/trace_source")
    groups = [
        indexed(
            rows(
                p / "signed_adj/matched_plane",
                f"reference_{g}_slopes*_mapped_flight_s*.jsonl",
                False,
            )
        )
        for p in cohorts
    ]
    n, m, old_n = CASES[g]
    for j, a in enumerate(groups):
        start = 512 if j == 0 else 1024 + (j - 1) * n
        assert set(a) == set(range(start, start + n))
    base = {i: r for d in groups for i, r in d.items()}
    traces = {i: r for d in groups[2:] for i, r in d.items()}
    fd = {
        i: r
        for p in cohorts[:2]
        for i, r in indexed(rows(p / "matched", f"reffd_{g}*shape_ladder_s*.jsonl", False)).items()
    }
    assert len(fd) == old_n + m
    for c in CONTROLS:
        b = {
            i: totals(r, c)[fit] + r["order_summary"]["shifts"]["direct1"][c]
            for i, r in base.items()
        }
        delta = {i: totals(r, c)["trace_arrival"] - totals(r, c)[fit] for i, r in traces.items()}
        for h in (0.05, 0.025):
            k = f"{c}_{h}"
            f = {i: r["fd"][k] for i, r in fd.items() if k in r["fd"]}
            # Shared seed contributions belong to the same stratum. Use fixed weights.
            strata = defaultdict(list)
            for i in b.keys() | f.keys():
                key = (i in b, i in delta, i in f, i < 1024)
                strata[key].append(
                    b.get(i, 0) / len(b) + delta.get(i, 0) / len(delta) - f.get(i, 0) / len(f)
                )
            se = np.sqrt(sum(len(x) * np.var(x, ddof=1) for x in strata.values()))
            avg = lambda z: np.mean(list(z.values()))
            gap = avg(b) + avg(delta) - avg(f)
            yield dict(
                gate=g,
                control=c,
                h=h,
                baseline=avg(b),
                shift=avg(delta),
                adjusted=avg(b) + avg(delta),
                fd=avg(f),
                gap=gap,
                se=se,
                z=gap / se,
            )


if __name__ == "__main__":
    table = [r for g in CASES for r in balanced(g)]
    with Path("scratch/fitgate/figures/trace_balanced.csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=table[0])
        w.writeheader()
        w.writerows(table)
    for r in table:
        print(
            r["gate"],
            r["control"],
            r["h"],
            *(round(r[k], 5) for k in ("adjusted", "gap", "se", "z")),
        )
