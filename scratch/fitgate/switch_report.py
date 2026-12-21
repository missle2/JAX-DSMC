"""Subsonic radius switch diagnostics. No adjustment to the measured gradients."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from wallnext_checks import adj, fit, root, totals

CASE = "c10_spec_M032"


def strip(delta, length, mirror=False):
    """Change in integral of exp(-distance/length) after moving a plane.

    Initially unit density on x>=0. The new wall is x=delta. Only covered
    particles move. Clamp at the wall or mirror into the new gas.
    """
    if delta < 0:
        return length * np.expm1(delta / length)
    return -length * np.expm1(-delta / length) if mirror else delta


def overlap(a, b, length):
    """First moment of two displaced Gaussian layers divided by their nominal overlap."""
    return 0.5 * (a + b) * np.exp(-0.25 * ((a - b) / length) ** 2)


def pair_loss(a, b, depth):
    """Expected negative pair tally immediately after changing a planar cut volume.

    Poisson occupancy of mean depth-a, retained at the switch. Unit collision
    factor per ordered pair divided by the new volume. Unit transverse area.
    """
    if max(a, b) >= depth:
        raise ValueError("cell must remain open")
    return -((depth - a) ** 2) / (depth - b)


def derive(e, l, b, o=None, me=None, ml=None):
    i = b - e - l
    z = dict(
        early=e,
        late=l,
        both=b,
        contrast=l - e,
        interaction=i,
        shared_early=(b + e - l) / 2,
        shared_late=(b + l - e) / 2,
    )
    if o is not None:
        z.update(
            opposite=o,
            corner_early=(b + o) / 2,
            corner_late=(b - o) / 2,
            contrast_check=l - e + o,
            mirror_shift_early=me - e,
            mirror_shift_late=ml - l,
            mirror_interaction=b - me - ml,
            mirror_shift_interaction=e + l - me - ml,
            extended_early=2 * e - me,
            extended_late=2 * l - ml,
        )
    return z


def toys():
    for h in [0.05, 0.025, 0.0125, 0.001]:
        for name, fn in [
            ("clamp", lambda a, b: strip(b - a, 0.025)),
            ("mirror", lambda a, b: strip(b - a, 0.025, True)),
            ("overlap", lambda a, b: overlap(a, b, 0.025)),
            ("pairs", lambda a, b: pair_loss(a, b, 0.06)),
        ]:

            def d(i, j):
                return (fn(i * h, j * h) - fn(-i * h, -j * h)) / (2 * h)

            e, l, b, o = d(1, 0), d(0, 1), d(1, 1), d(1, -1)
            print(
                name,
                h,
                "early late full interaction corner_late",
                np.round([e, l, b, b - e - l, (b - o) / 2], 6),
            )


def estimates(r, h, block=None):
    def get(k, s):
        if "blocks" not in r:
            return r["values"][f"{k}_{s}"]
        v = r["blocks"][f"{k}_{s}"]
        return sum(v[1:]) if block is None else 2 * v[block]

    def d(k):
        return (get(k, h) - get(k, -h)) / (2 * h)

    e, l, b = map(d, ["early", "late", "both"])
    extra = [d(k) for k in ("opposite", "mirror_early", "mirror_late")] if "blocks" in r else []
    z = derive(e, l, b, *extra)
    nom = r["objective"] if block is None else 2 * r["nominal"][block]
    for k in ["early", "late", "both"]:
        z[k + "_plus"] = (get(k, h) - nom) / h
        z[k + "_minus"] = (nom - get(k, -h)) / h
    for suffix in ["_plus", "_minus"]:
        z["interaction" + suffix] = z["both" + suffix] - z["early" + suffix] - z["late" + suffix]
    return z


def read(path, pattern, n, start):
    data = sorted(
        [json.loads(line) for f in path.glob(pattern) for line in f.read_text().splitlines()],
        key=lambda r: r["seed"],
    )
    if [r["seed"] for r in data] != list(range(start, start + n)):
        raise ValueError(f"expected {n} rows starting at {start} for {pattern}, got {len(data)}")
    return data


def reference(early, late):
    zero = np.zeros_like(early)
    z = derive(early, late, early + late, early - late, early, late)
    for k in ("early", "late", "both", "interaction"):
        for suffix in ("_plus", "_minus"):
            z[k + suffix] = z[k]
    z["interaction"] = zero
    return z


def analyse(records, ref, widths, blocks=(None,), paired=False):
    out = []
    for block in blocks:
        samples = [[estimates(r, h, block) for h in widths] for r in records]
        for k in samples[0][0]:
            vals = np.array([[s[k] for s in rs] for rs in samples])
            # Inverse-noise proxy when variance of the objective difference is flat.
            # A descriptive summary across widths, not an extrapolation.
            w = np.square(widths)
            series = dict(zip(widths, vals.T, strict=True))
            series["weighted"] = vals @ (w / w.sum())
            if len(widths) == 2:
                assert widths[0] == 2 * widths[1]
                series["quadratic"] = (4 * vals[:, 1] - vals[:, 0]) / 3
                if k == "contrast_check":
                    series["equal_jump"] = np.array(
                        [s[0]["contrast"] + s[1]["opposite"] for s in samples]
                    )
            for h, x in series.items():
                y = ref[k] if block is None else None
                se = lambda v: v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
                row = dict(
                    block="window" if block is None else block,
                    h=h,
                    metric=k,
                    fd=x.mean(),
                    fd_se=se(x),
                )
                if y is not None:
                    row.update(
                        adj=y.mean(),
                        adj_se=se(y),
                        gap=y.mean() - x.mean(),
                        independent_se=np.hypot(se(x), se(y)),
                    )
                    if paired and len(y) > 1:
                        # The first m FD labels overlap with the m adjoints.
                        m = len(y)
                        fraction = m / len(x)
                        row["overlap_se"] = np.hypot(
                            se(y - fraction * x[:m]),
                            (1 - fraction) * se(x[m:]) if m < len(x) else 0.0,
                        )
                out.append(row)
    return out


def study(folder=None, smoke=False):
    if folder is None:
        rs = read(root / "focus", f"focus_{CASE}_factorial_s*.jsonl", 128, 0)
        a, b = [
            np.array([totals(r, "radius")[fit] for r in adj(g)]) for g in (CASE, CASE + "_h1000")
        ]
        widths = [0.05, 0.025, 0.0125]
        interaction = np.array([[estimates(r, h)["interaction"] for h in widths] for r in rs])
        x = 1e6 * np.average(interaction, axis=1, weights=np.square(widths))
        ix = np.random.default_rng(2051).integers(len(x), size=(20000, len(x)))
        print(
            "interaction in 1e-6, halves",
            x[:64].mean(),
            x[64:].mean(),
            "bootstrap 95%",
            np.percentile(x[ix].mean(1), [2.5, 97.5]),
            "leave-one-out range",
            (x.sum() - np.array([x.max(), x.min()])) / (len(x) - 1),
        )
        return analyse(rs, reference(b - a, a), widths)
    tag = "_smoke" if smoke else ""
    f = read(folder, f"fd{tag}_s*.jsonl", 1 if smoke else 384, 2048)
    a = read(folder, f"adj{tag}_s*.jsonl", 1 if smoke else 32, 2048)
    assert all(
        r["seed_start"] == 32
        and (r["steps"], r["tail"], r["window"]) == ((30, 15, 10) if smoke else (1000, 300, 200))
        for r in f + a
    )
    assert all(r["stuck"] == 0 and r["terms"] == a[0]["terms"] for r in a)
    x = np.array([r["bins"] for r in a])
    print("term order", a[0]["terms"], "mean by interval", x.mean(0))
    print(
        "nominal matches",
        sum(
            np.isclose(i["objective"], j["objective"], rtol=1e-10, atol=1e-12) for i, j in zip(f, a)
        ),
        len(a),
    )
    delta = np.array([j["objective"] - i["objective"] for i, j in zip(f, a)])
    print(
        "matched-label capture minus forward objective, mean and SE",
        delta.mean(),
        delta.std(ddof=1) / np.sqrt(len(delta)) if len(delta) > 1 else None,
    )
    return analyse(
        f,
        reference(x[:, 0].sum(1), x[:, 1:].sum((1, 2))),
        [0.05, 0.025],
        (None, 0, 1, 2),
        paired=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--old", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--root", type=Path, default=root / "slow")
    args = p.parse_args()
    if args.old:
        toys()
    table = study(None if args.old else args.root, args.smoke)
    dest = (
        Path("scratch/fitgate/figures/switch_prior.csv")
        if args.old
        else args.root / ("smoke.csv" if args.smoke else "switch.csv")
    )
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=table[0])
        w.writeheader()
        w.writerows(table)
    for r in table:
        if r["block"] == "window" and r["h"] == "weighted":
            print(
                r["metric"],
                "FD SE adj SE gap independent_SE (1e-6)",
                np.round(
                    1e6
                    * np.array(
                        [r[k] for k in ["fd", "fd_se", "adj", "adj_se", "gap", "independent_se"]]
                    ),
                    1,
                ),
            )
