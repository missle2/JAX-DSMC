"""Compare matched wall fits with the old recursive adjoints and fixed-wall FDs."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import numpy as np
from reference_paired import components, stats
from reference_report import FITS, rows


def compare(old, new, control):
    """Require that the comparison changes neither the recursion nor the real tally."""
    for k in ("objective", "cut_rate", "lambda_p9999", "lambda_absmax", "stuck"):
        np.testing.assert_allclose(old[k], new[k], atol=1e-12, rtol=1e-10)
    x, y = (r["controls"][control] for r in (old, new))
    np.testing.assert_allclose(x["volume"], y["volume"], atol=1e-12, rtol=1e-10)
    for name in FITS:
        for k, v in x["terms"][name].items():
            if k == "order" or (k == "pathwise_x" and name == FITS[2]):
                continue
            np.testing.assert_allclose(v, y["terms"][name][k], atol=1e-10, rtol=1e-9)


def main():
    p = ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("scratch/fitgate/local_run/local80"))
    p.add_argument("--gate", default="c25_spec_m2")
    args = p.parse_args()
    data = defaultdict(dict)
    for folder in (args.out, args.out / "matched"):
        for r in rows(folder, "reference_*_s*-*.jsonl", False):
            if r["gate"] != args.gate:
                continue
            if folder == args.out:
                data[r["mode"]][r["seed"]] = r
            elif r["mode"] == "flight":
                data["matched"][r["seed"]] = r
                for label in ("same_step", "plain"):
                    if label in r:
                        data[label][r["seed"]] = {**r, "controls": r[label]}
    fd = defaultdict(dict)
    for folder in (args.out, args.out / "matched"):
        for r in rows(folder, "reffd_*_s*-*.jsonl", False):
            if r["gate"] != args.gate:
                continue
            for name, vals in data.items():
                if r["seed"] in vals:
                    np.testing.assert_allclose(
                        r["objective"], vals[r["seed"]]["objective"], rtol=1e-12
                    )
            for name, value in r["fd"].items():
                fd[name][r["seed"]] = value
            for key, pieces in r.get("parts", {}).items():
                control, _ = key.rsplit("_", 1)
                for name, part in pieces.items():
                    fd[f"{control}_{name}_{part['h']}"][r["seed"]] = part["derivative"]
    for key, vals in list(fd.items()):
        if key.startswith("radius_volume"):
            mode = fd.get(key.replace("radius", "mode2"), {})
            fd[key.replace("radius", "radius-minus-mode2")] = {
                i: vals[i] - mode[i] for i in vals.keys() & mode.keys()
            }
    for name, values in sorted(fd.items()):
        print("FD", name, sorted(values), stats(list(values.values())))
        if "volume" in name:
            print("  per seed", *(f"{values[i]:+.5f}" for i in sorted(values)))
    for label in ("base", "flight"):
        ids = sorted(data["flight"].keys() & data["base"].keys())
        if ids:
            print(
                label,
                "volume radius-minus-mode2",
                ids,
                stats(
                    [
                        data[label][i]["controls"]["radius"]["volume"]
                        - data[label][i]["controls"]["mode2"]["volume"]
                        for i in ids
                    ]
                ),
            )
    seeds = sorted(data["matched"].keys() & data["flight"].keys() & data["base"].keys())
    if not seeds:
        return
    print("Adjoint seeds", seeds)
    order = ["base", "flight"]
    if data["same_step"].keys() >= set(seeds):
        order.append("same_step")
    order.append("matched")
    for i in seeds:
        for label in order[2:] + (["plain"] if i in data["plain"] else []):
            for c in data["matched"][i]["controls"]:
                compare(data["flight"][i], data[label][i], c)
    print("component |", " | ".join(order), "|", " | ".join(f"delta {k}" for k in order[1:]))
    table = [[components(data[k][i]) for i in seeds] for k in order]
    for key in table[0][0]:
        if "excluding volume" in key or any(key not in x[0] for x in table):
            continue
        values = np.array([[r[key] for r in group] for group in table])
        print(key, *map(stats, values), *map(stats, np.diff(values, axis=0)), sep=" | ")
    for i in seeds:
        diag = data["matched"][i].get("diagnostics", {})
        for label, record in diag.items():
            print(
                "seed",
                i,
                label,
                "bin | production | own | wall | wall T | wall tangent contribution",
            )
            series = record["bins"]
            for j, b in enumerate(record["rows"]):
                prod, own, wall = (series[k][j][1] for k in FITS)
                t = series[FITS[2]][j][2]
                print(b, *[f"{x:+.6f}" for x in (prod, own, wall, t, wall - t)], sep=" | ")


if __name__ == "__main__":
    main()
