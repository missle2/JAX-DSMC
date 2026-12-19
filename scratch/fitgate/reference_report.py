"""Summarize paired changes, stability and switched FD gaps in physical units."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from itertools import chain
import sys
import numpy as np

FITS = ("cell_along_pool_plane", "cellwf_split_pool_plane", "cellwf_split_wall_pool_plane")
MIXED = "cellwf_split_mixed"
SLOPE_BATCHES = (
    ("wf_endpoint", "wf_cubic", "wf_guarded"),
    ("wf_endpoint_cubic", "wf_endpoint_guarded", "wf_endpoint_guarded_wall"),
)
AUDIT_BATCH = ("wf_weight", "wf_weight_v", "wf_weight_along")
DIFFUSE_BATCH = ("wf_guarded", "wf_weight_wall", "wf_weight_along_wall")
PLANAR_BATCH = ("wf_even_v", "wf_even_shear", "wf_even_full")
PLANAR_CONTROLS = ("wf_transport", "wf_endpoint_weight")
SLOPE_PAIRS = {
    "along_source_effect": ("wf_weight_along_wall", "wf_weight_along"),
    "normal_source_effect": ("wf_weight_wall", "wf_weight"),
    "parity_effect": ("wf_even_full", "wf_endpoint_weight"),
    "curvature_effect": ("wf_even_full", "wf_even_shear"),
    "shear_effect": ("wf_even_shear", "wf_even_v"),
    "ridge_effect": ("wf_weight", "wf_guarded"),
    "ridge_v_effect": ("wf_weight_v", FITS[1]),
    "projection_effect": ("wf_weight_along", "wf_weight"),
    "guard_effect": ("wf_guarded", "wf_cubic"),
    "endpoint_guard_effect": ("wf_endpoint_guarded", "wf_endpoint_cubic"),
    "guarded_endpoint_effect": ("wf_endpoint_guarded", "wf_guarded"),
    "guarded_wall_effect": ("wf_endpoint_guarded_wall", "wf_endpoint_guarded"),
}
REFERENCES = ("legacy", "flight", "edges", "archive")
# Prior fitgate variants used by the December tables (membership excluded).
ARCHIVED = {
    "c10_spec": {
        "radius": "c10_spec_hm",
        "mode2": "c10_spec_m2_hm",
        "mode2s": "c10_spec_m2s_hm",
        "bump_nose": "c10_spec_bn_hm",
        "bump_side": "c10_spec_bs_hm",
    },
    "c10_spec_M032": {"radius": "c10_spec_M032_hm"},
    "c10_spec_M3_kn02": {"radius": "c10_spec_M3_kn02_hm"},
    "c10_spec_h1000": {"radius": "c10_spec_h1000_hm"},
    "c10_spec_dt2": {"radius": "c10_spec_dt2_hw"},
    "c25_spec_m2": {"mode2": "c25_spec_m2_hw"},
    "c10_diff": {"radius": "c10_diff_wf", "mode2": "c10_diff_m2_wf"},
}


def totals(row, control):
    t = row["controls"][control]
    return {
        name: t["volume"]
        + sum(
            value
            for k, value in parts.items()
            if k
            not in ("membership", "order" if row["diffuse"] or name == FITS[0] else "order_alt")
        )
        for name, parts in t["terms"].items()
    }


def gap(a, b):
    """Difference of means and SE. Treat shared IDs as paired, other seeds independently."""
    if not a or not b:
        return np.nan, np.nan
    shared = a.keys() & b.keys()
    groups = (
        [a[i] / len(a) - b[i] / len(b) for i in shared],
        [a[i] / len(a) for i in a.keys() - shared],
        [-b[i] / len(b) for i in b.keys() - shared],
    )
    se = np.sqrt(sum(len(x) * np.var(x, ddof=1) if len(x) > 1 else np.nan for x in groups if x))
    return sum(map(sum, groups)), se


def rows(folder, pattern, smoke):
    for path in sorted(folder.glob(pattern)):
        if ("_smoke_" in path.name) == smoke:
            for line in path.read_text().splitlines():
                yield json.loads(line)


def archived_totals(folder, objectives, smoke):
    """Group only compatible prior runs by seed. Never pool different horizons."""
    result = defaultdict(dict)

    def collect(g, control, r, t):
        i = r["seed"]
        if (g, i) not in objectives:
            return
        if not np.isclose(objectives[g, i], r["objective"], atol=1e-12, rtol=1e-10):
            print(f"Skipping archived {g} {control} seed {i}: objective mismatch", file=sys.stderr)
            return
        vals = totals({"controls": {control: t}, "diffuse": g == "c10_diff"}, control)
        vals["wall_minus_own"] = vals[FITS[2]] - vals[FITS[1]]
        for name, v in vals.items():
            result[g, control, name][i] = v
        result[g, control + "_volume", "collision"][i] = t["volume"]

    if smoke:
        for r in rows(folder, "reference_*_s*-*.jsonl", True):
            if r["mode"] == "map":
                for c, t in r["controls"].items():
                    collect(r["gate"], c, r, t)
    else:
        for g, controls in ARCHIVED.items():
            for c, tag in controls.items():
                for r in rows(folder, f"{tag}_base_s*-*.jsonl", False):
                    collect(g, c, r, r)
    return result


def horizon_changes(adj, fd, objectives):
    """Pair the two horizons within each seed before comparing ensemble means."""
    for (gate, c, fit, mode), long in list(adj.items()):
        if not gate.endswith("_h1000") or fit not in AUDIT_BATCH or c not in ("radius", "mode2"):
            continue
        base = gate.removesuffix("_h1000")
        short = adj.get((base, c, fit, mode), {})
        for i in short.keys() & long.keys():
            np.testing.assert_allclose(objectives[gate, i], objectives[base, i], rtol=1e-12)
            a, b = long[i], short[i]
            adj[gate, c + "_lag", fit, mode][i] = (
                a[0] - b[0],
                max(a[1], b[1]),
                max(a[2], b[2]),
                a[3] + b[3],
                a[4] - b[4],
            )
    for (gate, c, h), long in list(fd.items()):
        if gate.endswith("_h1000") and c in ("radius", "mode2"):
            short = fd.get((gate.removesuffix("_h1000"), c, h), {})
            for i in short.keys() & long.keys():
                fd[gate, c + "_lag", h][i] = long[i] - short[i]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("examples/mesh/results/fitgate"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--ensemble",
        action="store_true",
        help="Report unmatched nominal objectives and use independent adjoint/FD SEs throughout",
    )
    args = p.parse_args()

    def check_nominal(gate, seed, value):
        if (gate, seed) in obj and not np.isclose(obj[gate, seed], value, rtol=1e-10, atol=1e-12):
            message = f"Nominal mismatch on {gate} seed {seed}"
            if not args.ensemble:
                raise ValueError(message)
            print(message, file=sys.stderr)

    # Keep new adjoints separate from the old fits, but share FD targets
    # within one density and capture horizon.
    archive = (
        args.out.parent
        if args.out.name in ("matched", "matched_plane", "planar", "joint")
        else args.out
    )
    folders = [archive, args.out] if archive != args.out else [args.out]
    if args.out.name in ("matched_plane", "planar", "joint"):
        folders.append(archive / "matched")
    adj = defaultdict(dict)
    fd = defaultdict(dict)
    obj = {}
    for r in rows(args.out, "reference_*_s*-*.jsonl", args.smoke):
        g, s = r["gate"], r["seed"]
        np.testing.assert_allclose(
            obj.setdefault((g, s), r["objective"]), r["objective"], rtol=1e-12
        )
        if "cut_rate" in r:
            adj[g, "cut_rate", "collision", r["mode"]][s] = (
                r["cut_rate"],
                r["lambda_p9999"],
                r["lambda_absmax"],
                r["stuck"],
                np.nan,
            )
        for control in r["controls"]:
            if control in ("radius", "mode2"):
                volume = r["controls"][control]["volume"]
                adj[g, control + "_paired_rate", "collision", r["mode"]][s] = (
                    volume,
                    r["lambda_p9999"],
                    r["lambda_absmax"],
                    r["stuck"],
                    volume,
                )
                adj[g, control + "_volume", "collision", r["mode"]][s] = (
                    volume,
                    r["lambda_p9999"],
                    r["lambda_absmax"],
                    r["stuck"],
                    volume,
                )
            for name, part in r.get("volume_parts", {}).get(control, {}).items():
                adj[g, control + "_volume_" + name, "collision", r["mode"]][s] = (
                    part,
                    r["lambda_p9999"],
                    r["lambda_absmax"],
                    r["stuck"],
                    part,
                )
            values = totals(r, control)
            transport = values.pop("wf_transport", None)
            if control in ("radius", "mode2"):
                for name, total in values.items():
                    adj[g, control + "_frozen", name, r["mode"]][s] = (
                        total - volume,
                        r["lambda_p9999"],
                        r["lambda_absmax"],
                        r["stuck"],
                        0.0,
                    )
            if control == "radius" and transport is not None:
                for name in (*PLANAR_BATCH, "wf_endpoint_weight", "wf_endpoint", *AUDIT_BATCH):
                    if name in values:
                        adj[g, "joint", name, r["mode"]][s] = (
                            values[name] - transport,
                            r["lambda_p9999"],
                            r["lambda_absmax"],
                            r["stuck"],
                            0.0,
                        )
            for label, (new, old) in SLOPE_PAIRS.items():
                if new in values and old in values:
                    values[label] = values[new] - values[old]
            for batch in (
                *SLOPE_BATCHES,
                AUDIT_BATCH,
                DIFFUSE_BATCH[1:],
                PLANAR_BATCH,
                PLANAR_CONTROLS,
            ):
                for fit in batch:
                    if fit not in values:
                        continue
                    values[fit + ".minus_own"] = values[fit] - values[FITS[1]]
                    parts = r["controls"][control]["terms"][fit]
                    for term in ("pathwise_x", "pathwise_v"):
                        values[f"{fit}.{term}"] = parts[term]
            if r["diffuse"] and "wf_weight_along" in values:
                # Diagnostic only. Keep separate incoming and outgoing order fits in totals.
                parts = r["controls"][control]["terms"]["wf_weight_along"]
                values["diffuse_order_effect"] = parts["order"] - parts["order_alt"]
            for fit in FITS:
                parts = r["controls"][control]["terms"][fit]
                for term in (
                    "pathwise_x",
                    "pathwise_v",
                    "order",
                    "order_alt",
                    "timing",
                    "score",
                    "silhouette",
                ):
                    if term in parts:
                        values[f"{fit}.{term}"] = parts[term]
            values["wall_minus_own"] = values[FITS[2]] - values[FITS[1]]
            if "plain" in r:
                old = totals({**r, "controls": r["plain"]}, control)
                old_gap = old[FITS[2]] - old[FITS[1]]
                values["old_wall"] = old[FITS[2]]
                values["old_wall_minus_own"] = old_gap
                values["wall_change"] = values[FITS[2]] - old[FITS[2]]
                values["absolute_gap_change"] = abs(values["wall_minus_own"]) - abs(old_gap)
            for fit, value in values.items():
                group = adj[g, control, fit, r["mode"]]
                sample = (
                    value,
                    r["lambda_p9999"],
                    r["lambda_absmax"],
                    r["stuck"],
                    r["controls"][control]["volume"],
                )
                np.testing.assert_allclose(group.setdefault(s, sample), sample, rtol=1e-10)
    for r in chain.from_iterable(rows(d, "reffd_*_s*-*.jsonl", args.smoke) for d in folders):
        g, s = r["gate"], r["seed"]
        check_nominal(g, s, r["objective"])
        for k, v in r["fd"].items():
            control, h = k.rsplit("_", 1)
            np.testing.assert_allclose(fd[g, control, float(h)].setdefault(s, v), v, rtol=1e-10)
            if control.endswith("_frozen"):
                param = control.removesuffix("_frozen")
                # Difference on each seed retains covariance. This is a shape
                # secant minus a frozen-volume secant, not a fixed-wall rate FD.
                diff = r["fd"][f"{param}_{h}"] - v
                fd[g, param + "_paired_rate", float(h)][s] = diff
        for k, parts in r.get("parts", {}).items():
            control, _ = k.rsplit("_", 1)
            for name, part in parts.items():
                fd[g, control + "_" + name, part["h"]][s] = part["derivative"]
    if not args.smoke:
        for g in ("c10_spec", "c10_diff", "c10_spec_M032", "c10_spec_M3_kn02"):
            for r in rows(archive, f"joint_{g}_s[0-9]*.jsonl", False):
                if args.out.name == "joint" and (g, r["seed"]) in obj:
                    check_nominal(g, r["seed"], r["objective"])
                for h in (0.0125, 0.00625):
                    v = (r[f"j_joint_{h}"] - r[f"j_joint_{-h}"]) / (2 * h)
                    np.testing.assert_allclose(fd[g, "joint", h].setdefault(r["seed"], v), v)
            for suffix in ("_h0.05", "_h0.025", "_m2_h0.05", "_m2", "_bn", "_bs", ""):
                for r in rows(archive, f"splitsw_{g}{suffix}_s[0-9]*.jsonl", False):
                    fd[g, r["parameter"], r["h"]][r["seed"]] = r["fd_L300"]
                    if g != "c10_diff" and "fd_L1000" in r:
                        fd[g + "_h1000", r["parameter"], r["h"]][r["seed"]] = r["fd_L1000"]
    horizon_changes(adj, fd, obj)
    prior = archived_totals(archive, obj, args.smoke)
    writer = csv.writer(sys.stdout)
    writer.writerow(
        "gate control fit mode n adj paired_n delta delta_se h nfd fd gap gap_se p9999_max peak stuck volume".split()
        + [f"{ref}_{stat}" for ref in REFERENCES for stat in ("n", "delta", "se")]
    )
    for (g, c, f, m), sample in sorted(adj.items()):
        base = adj.get((g, c, f, "base"), {})
        a = {i: x[0] for i, x in sample.items()}
        shared = a.keys() & base.keys()
        delta = gap({i: a[i] for i in shared}, {i: base[i][0] for i in shared})
        comparisons = []
        for ref in REFERENCES:
            other = (
                prior.get((g, c, f), {})
                if ref == "archive"
                else {i: item[0] for i, item in adj.get((g, c, f, ref), {}).items()}
            )
            overlap = sorted(a.keys() & other.keys())
            changes = {i: a[i] - other[i] for i in overlap}
            comparisons.extend([len(overlap), *gap(changes, dict.fromkeys(overlap, 0.0))])
        _, tail, peak, stuck, vol = zip(*sample.values(), strict=True)
        # Paired differences use zero as their target. Their gap_se is the
        # seed standard error of the within-seed contrast.
        contrast = (
            f.endswith(".minus_own")
            or f in SLOPE_PAIRS
            or f
            in {
                "diffuse_order_effect",
                "wall_minus_own",
                "old_wall_minus_own",
                "wall_change",
                "absolute_gap_change",
            }
        )
        targets = [(h, b) for (gate, control, h), b in fd.items() if (g, c) == (gate, control)]
        if c.endswith(("_frozen", "_paired_rate")) and not targets:
            continue
        component = "." in f
        if contrast or component:
            targets = []
        for h, b in targets or [("", {})]:
            if args.ensemble and b:
                b = {("fd", i): v for i, v in b.items()}
            diff = gap(
                a, dict.fromkeys(a, 0.0) if contrast or (c == "mode2s" and not component) else b
            )
            writer.writerow(
                [
                    g,
                    c,
                    f,
                    m,
                    len(a),
                    np.mean(list(a.values())),
                    len(shared),
                    *delta,
                    h,
                    len(b),
                    np.mean(list(b.values()))
                    if b
                    else (0 if c == "mode2s" and not component else ""),
                    *diff,
                    max(tail),
                    max(peak),
                    sum(stuck),
                    np.mean(vol),
                    *comparisons,
                ]
            )


if __name__ == "__main__":
    main()
