"""Switched body FD sensitivity, including covariance from partially shared seeds."""

from pathlib import Path
import numpy as np
import json

ROOT = Path("examples/mesh/results/fitgate")


def read(pattern):
    rows = {}
    for path in sorted(ROOT.glob(pattern)):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            assert r["seed"] not in rows
            rows[r["seed"]] = r
    return rows


def summarize(x):
    return f"{x.mean():+.5f} ± {x.std(ddof=1) / np.sqrt(len(x)):.5f}"


MODES = ("cell_along_pool_plane", "cellwf_split_pool_plane", "cellwf_split_wall_pool_plane")
TERMS = ("pathwise_x", "pathwise_v", "pathwise_tally", "score", "timing", "silhouette", "order_alt")


def totals(row):
    return np.array([row["volume"] + sum(row["terms"][name][q] for q in TERMS) for name in MODES])


def compare(case):
    a, b, c = [
        read(pattern)
        for pattern in (
            f"splitsw_{case}_s*.jsonl",
            f"splitsw_{case}_h0.05_s*.jsonl",
            f"{case}_wf_base_s*.jsonl",
        )
    ]
    print(case, len(a), len(b), len(c))
    assert a.keys() <= b.keys() and c.keys() <= b.keys()

    def values(rows, fn):
        return np.array([fn(rows[i]) for i in sorted(rows)])

    coarse, fine = [values(rows, lambda r: r["fd_L300"]) for rows in (a, b)]
    print("coarse", summarize(coarse), "fine", summarize(fine))
    for name, v in zip(MODES, values(c, totals).T, strict=True):
        print(name, summarize(v))
    # Disjoint strata with different seed coverage. Evaluate each contrast as a
    # sum of stratum means so overlaps between all three estimates are paired.
    groups = {}
    for i in b:
        groups.setdefault((i in a, i in c), []).append(i)
    for p in (1, 2):
        d = 1 / (2**p - 1)

        def contrast(i):
            fd = (1 + d) * b[i]["fd_L300"] / len(b)
            if i in a:
                fd -= d * a[i]["fd_L300"] / len(a)
            adj = totals(c[i]) / len(c) if i in c else np.zeros(len(MODES))
            return np.r_[fd, adj - fd]

        m = [np.stack([contrast(i) for i in g]) for g in groups.values()]
        print(
            "p",
            p,
            "FD0 and adjoint minus FD0",
            sum(y.sum(0) for y in m),
            "SE",
            np.sqrt(sum(len(y) * y.var(0, ddof=1) for y in m)),
        )


if __name__ == "__main__":
    for case in ("c10_diff", "c10_diff_m2"):
        compare(case)
