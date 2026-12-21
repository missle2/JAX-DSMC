"""Freeze the disk settings and quantify the limits of dropping flight from the fit."""

from pathlib import Path
import json
import numpy as np
from reference_gate import em, gates, slope_variants, shape, CONTROLS
from reference_report import totals

ROOT = Path("examples/mesh/results/fitgate")
GATES = (
    "c10_spec_M032",
    "c10_spec_M3_kn02",
    "c10_spec",
    "c25_spec_m2",
    "c10_diff_M3_kn02",
    "c10_hot_m2",
    "c25_diff_m2",
)


def manifest():
    assert slope_variants()["wf_weight_along"] == shape.WEIGHTED_ALONG
    runs = {}
    for gate in GATES:
        c = gates.reference_config(gate)[0]
        if gate == "c10_spec_M032":
            c.update(warmup=c["warmup"] + c["steps"] - 1000, steps=1000)
        assert c["case"] == "circle_long" and c["objective"] == "drag" and c["backward_normals"]
        assert c["acc"] in (0.0, 1.0)
        diffuse = bool(c["acc"])
        c.update(
            hit_map=True,
            circle_hit_map=diffuse,
            map_wall_partners=True,
            legacy_map_timing=False,
            order_form="wall",
            membership_band=0.0,
        )
        runs[gate] = {
            k: c[k]
            for k in (
                "case",
                "body",
                "boundary",
                "record",
                "grid_scale",
                "levelset_h",
                "levelset_samples",
                "a_max",
                "slots",
                "fnum_scale",
                "objective",
                "mach",
                "knudsen",
                "acc",
                "t_wall",
                "dt",
                "warmup",
                "steps",
                "window",
                "grazing",
                "timing_band",
                "silhouette_band",
                "backward_normals",
                "hit_map",
                "circle_hit_map",
                "map_wall_partners",
                "legacy_map_timing",
                "order_form",
                "membership_band",
                "value_class",
                "shape_batch",
            )
        }
        runs[gate]["reported_order"] = (
            "order_alt + order_summary.shifts.direct1" if diffuse else "order"
        )
    disk = em.F.CASES["circle_long"]
    assert disk["radius"] == 3.0 and list(disk["centre"]) == [5.0, 5.0]  # circle_reference
    return dict(
        scope="2D circle_long switched drag validation, not optimizer defaults",
        geometry={k: disk[k] for k in ("centre", "radius", "lo", "hi", "n")},
        nominal_controls_m={key: em.nominal(c, key) for key in CONTROLS},
        candidate=dict(
            variant="trace_arrival",
            gates=["c10_diff_M3_kn02", "c10_hot_m2"],
            status="confirmation pending",
            reported_order="order_alt + order_summary.shifts.direct1",
        ),
        mode="mapped_flight",
        reference="circle_reference.build(flight)",
        pullback="virtual",
        substeps=4,
        partners=8,
        nodes="staged",
        basis=gates.BASES["base"],
        neighbors=32,
        variant="wf_weight_along",
        estimator=shape.WEIGHTED_ALONG,
        diffuse_position="post_move_slot",
        diffuse_status="Confirm trace_arrival on M3 and hot M10. See docs/WALLTRACE_LEVEL_RESULTS.md",
        wall_partners=shape.ORDER_PARTNERS,
        order_fit=shape.ORDER_FIT,
        gates=runs,
    )


def compare():
    for gate in GATES:
        pairs = []
        for f in sorted(
            (ROOT / "matched").glob(f"reference_{gate}_*edges-flight-mapped_flight_s*.jsonl")
        ):
            data = {}
            for line in f.read_text().splitlines():
                r = json.loads(line)
                if r["gate"] == gate:
                    data[r["seed"], r["mode"]] = r
            for seed in sorted({k[0] for k in data})[1:]:
                a, b = [data[seed, m] for m in ("edges", "mapped_flight")]
                assert a["objective"] == b["objective"]
                diff = [
                    totals(b, c)["wf_guarded"] - totals(a, c)["wf_guarded"]
                    for c in ("radius", "mode2")
                ]
                pairs.append([*diff, a["seconds_backward"], b["seconds_backward"]])
        if pairs:
            z = np.asarray(pairs)
            print(
                gate,
                len(z),
                "flight minus edges (radius, cosine)",
                z[:, :2].mean(0),
                "SE",
                z[:, :2].std(0, ddof=1) / np.sqrt(len(z)),
                "median backward s",
                np.median(z[:, 2:], 0),
            )


if __name__ == "__main__":
    Path("scratch/fitgate/adjoint_profile.json").write_text(json.dumps(manifest(), indent=2) + "\n")
    compare()
