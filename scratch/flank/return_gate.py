"""Screen changes on held-out histories against the original fixed two-SE bands.
The dumps and the realised histories are different ensembles. No paired FD claim.
"""

from pathlib import Path
import json
import csv
import argparse
import numpy as np
from band_report import read, ROOT, FD_NAME

NAMES = ("radius", "mode2", "bump_nose", "bump_side")


def stats(x):
    return np.mean(x, axis=0), np.std(x, axis=0, ddof=1) / np.sqrt(len(x))


def target(gate, widths=("0.05", "0.1")):
    adj = read("disk_band/f2", gate + "_2*.json")
    name = FD_NAME.get(gate, gate)
    fd = {}
    for path in sorted((ROOT / "matched").glob("reffd_" + name + "_shape_ladder*.jsonl")):
        for r in map(json.loads, path.read_text().splitlines()):
            if r["gate"] == name and "radius_0.05" in r["fd"]:
                fd[r["seed_start"], r["seed"]] = r
    unit = 3 / np.mean([r["objective"] for r in fd.values()])
    a, e = stats([[row["controls"][k]["total"]["wf_band"] for k in NAMES] for row in adj])
    for h in widths:
        f, s = stats([[row["fd"][k + "_" + h] for k in NAMES] for row in fd.values()])
        yield h, unit * (a - f), unit * np.hypot(e, s)


def report(gate, writer=None):
    print(gate, *NAMES)
    for kind, stride in [
        ("retwin", 25),
        ("retexact", 25),
        ("retmark", 25 if gate == "c10_hot_m2" else 75),
        ("retsource", 25 if gate == "c10_hot_m2" else 75),
    ]:
        files = sorted(Path("/tmp").glob(f"{kind}_{gate}_{stride}_*.npz"))
        if len(files) < 2:
            continue
        a = np.stack([np.load(p)["slope"].sum(0) for p in files])
        y = np.stack([np.load(p)["values"].mean(0) for p in files])
        changes = a[:, :, 1:] - a[:, :, :1]
        if writer is not None:
            for file, values in zip(files, a):
                seed = int(file.stem.split("_")[-1])
                for control, row in zip(NAMES, values):
                    writer.writerow([gate, kind, stride, seed, control, *row])
        m, e = stats(changes)
        print(kind, len(a), "hit value", y.mean(0).round(3))
        print("mean slope", a.mean(0)[:, 0].round(4))
        for j, n in enumerate(
            ["first", "current", "chain"]
            if kind in ("retwin", "retexact")
            else ["1" if kind == "retsource" else "0", "4", "12"]
        ):
            print(n, m[:, j].round(4), e[:, j].round(4))
        for h, gap, err in target(gate):
            print(
                h,
                "existing",
                gap.round(4),
                err.round(4),
                "projected z (rows = existing, three variants)",
            )
            print(np.vstack([gap / err, ((gap[:, None] + m) / err[:, None]).T]).round(2))
            print(
                "last variant with independent delta SE",
                ((gap + m[:, 2]) / np.hypot(err, e[:, 2])).round(2),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    gates = ["c10_hot_m2", "c25_diff_m2", "c10_diff_kn10_m2"]
    if args.csv:
        with args.csv.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(
                [
                    "gate",
                    "model",
                    "stride",
                    "seed",
                    "control",
                    "baseline",
                    "variant1",
                    "variant2",
                    "variant3",
                ]
            )
            for g in gates:
                report(g, writer)
    else:
        for g in gates:
            report(g)
