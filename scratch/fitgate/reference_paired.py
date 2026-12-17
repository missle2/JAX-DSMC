"""Matched M25 component changes from the local wall-reference run."""

import argparse
from pathlib import Path
import numpy as np
from reference_report import FITS, MIXED, rows, totals


def components(r):
    out = {k: r[k] for k in ("cut_rate", "lambda_absmax", "lambda_p9999", "stuck")}
    for c, t in r["controls"].items():
        out[c + " volume"] = t["volume"]
        values = totals(r, c)
        for name, fit in zip(("production", "own", "wall", "mixed"), (*FITS, MIXED), strict=True):
            if fit not in values:
                continue
            label = c + " " + name
            out[label] = values[fit]
            out[label + " excluding volume"] = values[fit] - t["volume"]
            out[label + " position"] = t["terms"][fit]["pathwise_x"]
        out[c + " wall minus own"] = values[FITS[2]] - values[FITS[1]]
    return out


def stats(x):
    se = np.std(x, ddof=1) / len(x) ** 0.5 if len(x) > 1 else np.nan
    return f"{np.mean(x):+.5f} ± {se:.5f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("scratch/fitgate/local_run/local80"))
    p.add_argument("--mode", default="flight")
    args = p.parse_args()
    runs = {}
    for r in rows(args.out, "reference_c25_spec_m2_*", False):
        runs.setdefault(r["mode"], {})[r["seed"]] = r
    base, alt = runs["base"], runs[args.mode]
    seeds = sorted(base.keys() & alt.keys())
    fd = {r["seed"]: r for r in rows(args.out, "reffd_c25_spec_m2_*", False)}
    for i in seeds:
        np.testing.assert_allclose(base[i]["objective"], alt[i]["objective"], rtol=1e-12)
        if i in fd:
            np.testing.assert_allclose(base[i]["objective"], fd[i]["objective"], rtol=1e-12)
    print("FD seeds", sorted(fd))
    for k in next(iter(fd.values()))["fd"]:
        print(k, stats([r["fd"][k] for r in fd.values()]))
    print("Matched adjoint seeds", seeds)
    print("component | base |", args.mode, "| paired change")
    a, b = ([components(runs[m][i]) for i in seeds] for m in ("base", args.mode))
    for k in a[0]:
        x, y = (np.array([r[k] for r in data]) for data in (a, b))
        print(k, stats(x), stats(y), stats(y - x), sep=" | ")


if __name__ == "__main__":
    main()
