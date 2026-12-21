"""Paired, held-out and pooled signed comparisons of diffuse departure sources."""

import argparse
import csv
from pathlib import Path

import numpy as np
from reference_report import totals, gap, rows
from signed_order import CONTROLS
from wallnext_checks import root, fit

NAMES = (fit, "departure", "departure_replace", "departure_full")
CASES = {"c10_diff_M3_kn02": (64, 192, 128), "c10_hot_m2": (32, 128, 64)}


def indexed(records):
    result = {}
    for r in records:
        assert r["seed"] not in result and r["seed_start"] == 32
        result[r["seed"]] = r
    return result


def estimates(adj, c, names=NAMES):
    result = {k: {} for k in names}
    for seed, r in adj.items():
        base = r["controls"][c]["terms"][fit]
        t = totals(r, c)
        for k in names:
            z = r["controls"][c]["terms"][k]
            for key in base:
                if key != "pathwise_x":
                    np.testing.assert_allclose(z[key], base[key], atol=1e-11, rtol=1e-9)
            result[k][seed] = t[k] + r["order_summary"]["shifts"]["direct1"][c]
            assert np.isfinite(result[k][seed])
    return result


def read(folder, g, smoke, trace=False, confirm=False):
    names = (fit, "trace_stay", "trace_local", "trace_arrival") if trace else NAMES
    data = (folder / "confirm" if confirm else folder) / ("trace_source" if trace else "departure")
    path = folder / "departure"
    a = indexed(
        rows(data / "signed_adj" / "matched_plane", f"reference_{g}*_mapped_flight_s*.jsonl", smoke)
    )
    f = indexed(rows(path / "matched", f"reffd_{g}*ladder_s*.jsonl", smoke))
    assert all(r["gate"] == g and r["stuck"] == 0 for r in a.values())
    assert all(r["gate"] == g for r in f.values())
    if smoke:
        if not a:
            raise ValueError(f"missing smoke data for {g}")
        for c in CONTROLS:
            v = estimates(a, c, names)
            for i in a:
                print(
                    g,
                    c,
                    i,
                    "baseline",
                    v[fit][i],
                    "changes",
                    [v[k][i] - v[fit][i] for k in names[1:]],
                )
                if g == "c25_diff_m2":
                    assert all(v[k][i] == v[fit][i] for k in names[1:] if k != "departure_full")
        return
    n, m, old_count = CASES[g]
    old = indexed(rows(folder / "matched", f"reffd_{g}_shape_ladder_s*.jsonl", False))
    for records, start, size in [
        (a, 1024 + (2 * n if confirm else n if trace else 0), n),
        (f, 1024, m),
        (old, 512, old_count),
    ]:
        if set(records) != set(range(start, start + size)):
            raise ValueError(f"{g} expected {size} seeds from {start}, found {len(records)}")
    for c in CONTROLS:
        v = estimates(a, c, names)
        if trace:
            for label, left, right in [
                ("stayers", "trace_stay", fit),
                ("crossings", "trace_local", "trace_stay"),
                ("arrival minus impact", "trace_arrival", "trace_local"),
            ]:
                delta, se = gap(v[left], v[right])
                print(g, c, label, "shift, paired SE", round(delta, 6), round(se, 6))
        for h in (0.05, 0.025):
            field = f"{c}_{h}"
            targeted = c in ("radius", "mode2", "bump_nose")
            selections = [("new", f), ("pooled", {**old, **f})] if targeted else [("old", old)]
            for source, fd in selections:
                y = {i: r["fd"][field] for i, r in fd.items()}
                for i, r in fd.items():
                    plus, minus = r["endpoints"][field]
                    np.testing.assert_allclose(y[i], (plus - minus) / (2 * h), atol=1e-12)
                for name, vals in v.items():
                    diff, err = gap(vals, y)
                    shift, shift_se = gap(vals, v[fit])
                    yield dict(
                        gate=g,
                        control=c,
                        h=h,
                        source=source,
                        variant=name,
                        adj_n=n,
                        fd_n=len(fd),
                        adj=np.mean(list(vals.values())),
                        fd=np.mean(list(y.values())),
                        gap=diff,
                        se=err,
                        z=diff / err,
                        adj_sd=np.std(list(vals.values()), ddof=1),
                        max_abs_shift=max(abs(vals[i] - v[fit][i]) for i in vals),
                        shift=shift,
                        shift_se=shift_se,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--trace-source", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    args.trace_source |= args.confirm
    cases = [*CASES, "c25_diff_m2"] if args.smoke else CASES
    table = [
        r for g in cases for r in read(args.root, g, args.smoke, args.trace_source, args.confirm)
    ]
    if table:
        folder = "trace_source" if args.trace_source else "departure"
        if args.confirm:
            folder = "confirm/" + folder
        with (args.root / folder / "comparison.csv").open("w") as fp:
            writer = csv.DictWriter(fp, fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)
        for r in table:
            if (
                r["variant"] == ("trace_arrival" if args.trace_source else "departure_replace")
                and r["source"] != "pooled"
            ):
                print(
                    r["gate"],
                    r["control"],
                    r["h"],
                    r["source"],
                    "gap, SE, shift, paired SE",
                    *[round(r[k], 6) for k in ("gap", "se", "shift", "shift_se")],
                )
