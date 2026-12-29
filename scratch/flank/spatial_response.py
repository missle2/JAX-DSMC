"""Spatial moments of the saved directional derivatives, one vector per seed.
PYTHONPATH=scratch/fitgate python scratch/flank/spatial_response.py
"""

import json
import numpy as np
from band_report import read, ROOT, FD_NAME


def report(name, values, fd=None):
    x = np.array(values)
    m = x.mean(0)
    var = x.var(0, ddof=1) / len(x)
    if fd is not None:
        m -= fd.mean(0)
        var += fd.var(0, ddof=1) / len(fd)
    print(f"{name:20} {len(x):3d}", *(f"{v:+.4f}({e:.4f})" for v, e in zip(m, np.sqrt(var))))
    return m


def sphere():
    a = [
        r
        for r in read("level/density_f0.4", "sphere_flight_diffuse_2*.json")
        if r["variant"] == "wf_band"
    ]
    f = read("level/density_f0.33", "sphere_fd_diffuse_2*.json")
    print("sphere: polar, transverse, stretch, expansion")

    def collect(rows, get):
        out = []
        for r in rows:
            e, t = [get(r, c) for c in ("expand", "stretch")]
            out.append([(e + 2 * t) / 3, 2 * (e - t) / 3, t, e])
        return np.array(out)

    v = collect(a, lambda r, c: r["values"][c])
    band = collect(a, lambda r, c: r["changes"][c]["band"])
    plain = collect(a, lambda r, c: -r["changes"][c]["guard"])
    for h in ["0.02", "0.01"]:
        fd = collect(f, lambda r, c: r["values"][c + "_" + h])
        report("FD " + h, fd)
        report("fitted gap", v - band, fd)
        report("realised gap", v, fd)
        report("unguarded gap", v + plain, fd)
    shift = read("level/density_f0.33", "sphere_shift_diffuse_2*.json")
    for h in ["0.02", "0.01"]:
        report(
            "shift gap " + h,
            [[r["values"]["shift_x"]] for r in a],
            np.array([[r["values"]["shift_x_" + h]] for r in shift]),
        )
    report("paired band", band)
    print("term columns now include shift x last")
    for k in a[0]["parts"]["expand"]:
        report(
            k,
            np.column_stack(
                (collect(a, lambda r, c: r["parts"][c][k]), [r["parts"]["shift_x"][k] for r in a])
            ),
        )


def disk(g):
    a = read("disk_band/f2", g + "_2*.json")
    old = read("disk_level/f2", g + "_2*.json")
    gate = FD_NAME.get(g, g)
    fd = {}
    for path in (ROOT / "matched").glob("reffd_" + gate + "_shape_ladder*.jsonl"):
        for r in map(json.loads, path.read_text().splitlines()):
            if r["gate"] == gate and "radius_0.05" in r["fd"]:
                fd[r["seed_start"], r["seed"]] = r
    s = 3 / np.mean([r["objective"] for r in fd.values()])
    print(g, "polar, transverse, nose4, side4, oblique, rear4")

    def collect(rows, get):
        out = []
        for r in rows:
            radius, mode, nose, side = [
                get(r, c) for c in ("radius", "mode2", "bump_nose", "bump_side")
            ]
            polar, trans = (radius + mode) / 2, (radius - mode) / 2
            cross = trans - side
            out.append([polar, trans, nose, side, 4 * cross, polar - cross - nose])
        return s * np.array(out)

    v = collect(a, lambda r, c: r["controls"][c]["total"]["wf_band"])
    band = v - collect(a, lambda r, c: r["controls"][c]["total"]["wf_arrival"])
    for h in ["0.05", "0.1", "0.025"]:
        f = collect(fd.values(), lambda r, c: r["fd"][c + "_" + h])
        report("gap " + h, v, f)
        if old:
            o = collect(old, lambda r, c: r["controls"][c]["total"]["wf_arrival"])
            report("older fit gap " + h, o, f)
    report("paired band", band)
    report(
        "remove guard",
        collect(
            a,
            lambda r, c: (
                r["controls"][c]["terms"]["wf_band"]["order_alt"]
                - r["controls"][c]["terms"]["wf_band"]["order"]
            ),
        ),
    )
    # Paired interventions on older histories with a common circle reference.
    rows = {}
    for d in (
        "signed_adj/matched_plane",
        "departure/signed_adj/matched_plane",
        "trace_source/signed_adj/matched_plane",
    ):
        for path in sorted(
            (ROOT / d).glob("reference_" + gate + "_slopes*_mapped_flight_s*.jsonl")
        ):
            for r in map(json.loads, path.read_text().splitlines()):
                if r["gate"] == gate:
                    rows[r["seed_start"], r["seed"]] = r

    def term(r, c, k, field="pathwise_x"):
        return r["controls"][c]["terms"][k][field]

    def change(r, c):
        return (
            term(r, c, "wf_weight_along", "order")
            - term(r, c, "wf_weight_along", "order_alt")
            - r["order_summary"]["shifts"]["direct1"][c]
        )

    for k in [
        "wf_weight_along",
        "wf_weight_along_wall",
        "wf_weight_wall",
        "trace_arrival",
        "trace_local",
        "trace_stay",
        "departure_replace",
    ]:
        chosen = [
            r
            for r in rows.values()
            if k in r["controls"]["radius"]["terms"]
            and "order_summary" in r
            and "order_alt" in r["controls"]["radius"]["terms"]["wf_weight_along"]
        ]
        if len(chosen) < 2:
            continue
        delta = collect(chosen, change)
        slope = collect(chosen, lambda r, c: term(r, c, k) - term(r, c, "wf_weight_along"))
        report("wall order + " + k.replace("wf_weight_", ""), delta + slope)
        if k != "wf_weight_along":
            report("slope " + k.replace("wf_weight_", ""), slope)


if __name__ == "__main__":
    sphere()
    for name in ["c10_hot_m2", "c25_diff_m2", "c10_diff_M3_kn02", "c10_diff_kn10_m2"]:
        disk(name)
