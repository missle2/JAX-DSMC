"""One captured forward per seed with matched-recursion wall and collision variants."""

import argparse
from contextlib import nullcontext
import functools
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

# env.sh pins CUDA alone. Ordered probe callbacks need a local CPU backend too.
# Do this before JAX import, keeping the accelerator first. A comma in the job
# command itself would split Slurm's --export=ALL,CMD=... argument.
if {"--order-probe", "--own-order"} & set(sys.argv) and os.environ.get("JAX_PLATFORMS"):
    if "cpu" not in os.environ["JAX_PLATFORMS"].split(","):
        os.environ["JAX_PLATFORMS"] += ",cpu"

import jax
import numpy as np
import variant_gate as gates
from examples.mesh.cluster import scale_cases
from circle_reference import build, cut_rate_mask
from rate_patterns import directions
from split_fd import volume_pattern
from reference_report import (
    FITS,
    DIFFUSE_BATCH,
    MIXED,
    SLOPE_BATCHES,
    AUDIT_BATCH,
    PLANAR_BATCH,
    PLANAR_CONTROLS,
    totals,
)
from examples import ensemble_mesh as em
from jax_dsmc import ensemble_backward, shape

MODES = (
    "base",
    "project",
    "flight",
    "damped",
    "combined",
    "map",
    "edges",
    "legacy",
    "mapped_flight",
)
CONTROLS = ("radius", "mode2", "mode2s", "bump_nose", "bump_side")


def slope_variants():
    """Change only the framed slopes. Keep the original silhouette value fit."""
    own, wall = (shape.VARIANTS[k] for k in FITS[1:])
    full = own[4].replace("cubicv", "cubic")
    guarded = full + ":slope32"
    variants = (
        (*own, True, None),
        (*own, False, full),
        (*own, False, guarded),
        (*own, True, full),
        (*own, True, guarded),
        (*wall, True, guarded),
    )
    extra = (
        (*own, False, guarded + ":weight_ridge"),
        (*own, False, own[4] + ":weight_ridge"),
        (*own[:2], True, *own[3:], False, guarded + ":weight_ridge"),
    )
    # For diffuse reflection the sampled velocity is frozen and scored. There
    # is no specular joint-rotation cancellation to preserve at the endpoint.
    # Compare the two sources on the same framed basis and projection instead.
    sources = (
        (*wall, False, guarded + ":weight_ridge"),
        (*own[:2], "wall", *own[3:], False, guarded + ":weight_ridge"),
    )
    return dict(
        zip(
            sum(SLOPE_BATCHES, ()) + AUDIT_BATCH + DIFFUSE_BATCH[1:],
            variants + extra + sources,
            strict=True,
        )
    )


def planar_variants():
    """Keep the same endpoint projection, source and value fit in each contrast."""
    own = shape.VARIANTS[FITS[1]]
    basis = own[4] + ":slope32:weight_ridge"
    return {
        **{name: (*own, True, basis.replace("cubicv", name[3:])) for name in PLANAR_BATCH},
        "wf_transport": (*own, True, "cell:mean:pool1"),
        "wf_endpoint_weight": (*own, True, basis.replace("cubicv", "cubic")),
    }


# name: (config changes, (substeps, partners), leverage bound).  Production: band 0.03 m,
# grazing floor 0.01, 4 x 8, 32.  The forward does not read any of them.
SETTINGS = {
    "production": ({}, (4, 8), 32),
    "band_half": ({"silhouette_band": 0.015}, (4, 8), 32),
    "band_double": ({"silhouette_band": 0.06}, (4, 8), 32),
    "grazing_half": ({"grazing": 0.005}, (4, 8), 32),
    "grazing_double": ({"grazing": 0.02}, (4, 8), 32),
    "samples_half": ({}, (2, 8), 32),
    "samples_double": ({}, (8, 8), 32),
    "partners_half": ({}, (4, 4), 32),
    "partners_double": ({}, (4, 16), 32),
    "leverage_half": ({}, (4, 8), 16),
    "leverage_double": ({}, (4, 8), 64),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--gate",
        required=True,
        choices=(
            "c10_spec",
            "c10_diff",
            "c25_spec_m2",
            "c10_spec_M3_kn02",
            "c10_spec_M032",
            "c10_spec_M032_h1000",
            "c10_spec_kn10",
            "c10_spec_h1000",
            "c10_spec_dt2",
            *gates.DIFFUSE_TRANSFERS,
        ),
    )
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES[:5]))
    p.add_argument("--seeds", type=int, nargs=2, required=True)
    p.add_argument("--smoke", action="store_true", default=os.getenv("SMOKE") == "1")
    p.add_argument(
        "--audit-slopes",
        action="store_true",
        help="paired weight-scaled ridge and framed along-flight on mapped flight",
    )
    p.add_argument(
        "--long", action="store_true", help="1000-step low Mach capture with the same end step"
    )
    p.add_argument(
        "--planar", action="store_true", help="specular joint rotation and even v_z fits"
    )
    p.add_argument(
        "--joint", action="store_true", help="joint rotation without symmetry constraints"
    )
    p.add_argument(
        "--transfer", action="store_true", help="diffuse comparison of framed projections"
    )
    p.add_argument("--mixed", action="store_true")
    p.add_argument(
        "--wall-slopes",
        action="store_true",
        help="paired projection and slope guards on current and baseline backwards",
    )
    p.add_argument("--out", type=Path, default=gates.OUT_DIR)
    p.add_argument(
        "--local",
        action="store_true",
        help="Intermediate density, 80 steps, separate result directory",
    )
    p.add_argument(
        "--compare-edges",
        action="store_true",
        help="repeat just the shape VJP with legacy virtual hit weights",
    )
    p.add_argument(
        "--only-seeds",
        type=int,
        nargs="+",
        help="Restrict the requested range to selected archived seeds",
    )
    p.add_argument("--wall-bins", action="store_true", help="collect hitsel angular slope bins")
    p.add_argument(
        "--compare-plain",
        action="store_true",
        help="also replay the old wall fit and same-step weights for reference modes",
    )
    p.add_argument(
        "--order-probe", action="store_true", help="save compact per-hit diffuse order diagnostics"
    )
    p.add_argument(
        "--signed-study",
        action="store_true",
        help="Fresh signed study adjoints with compact order summaries",
    )
    p.add_argument("--trace-source", action="store_true", help="Separate stayers and crossings")
    p.add_argument("--departure", action="store_true", help="Paired outgoing source probes")
    p.add_argument(
        "--own-order",
        action="store_true",
        help="also record the order term from the slots' own increments (own_order.py)",
    )
    p.add_argument("--scale-case", choices=scale_cases.CASES)
    p.add_argument(
        "--setting",
        choices=SETTINGS,
        help="one numerical setting halved or doubled on the signed study's trajectories",
    )
    args = p.parse_args()
    if args.trace_source:
        if args.departure:
            p.error("use one source experiment")
        args.departure = True
    if args.departure:
        if (
            not (args.signed_study and args.order_probe and args.transfer)
            or args.mixed
            or args.wall_bins
        ):
            p.error("--departure requires --signed-study --order-probe --transfer")
        allowed = ("c10_diff_M3_kn02", "c10_hot_m2")
        if args.trace_source:
            allowed += ("c10_diff_M032_h1000", "c10_diff_kn10")
        if args.gate not in allowed and not (
            args.smoke and args.gate == "c25_diff_m2"
        ):
            p.error(f"departure is limited to {allowed} and the M25 smoke control")
        args.out = args.out / ("trace_source" if args.trace_source else "departure")
    if args.own_order:
        if not args.signed_study or args.departure or args.wall_bins or args.mixed:
            p.error("--own-order requires --signed-study without other diagnostics")
        import own_order  # noqa: PLC0415

        args.out = args.out / "own_order"
    if args.order_probe:
        if not args.transfer:
            p.error("--order-probe requires --transfer")
        import order_probe  # noqa: PLC0415

        if not args.signed_study:
            args.out = args.out / "focus"
    if args.signed_study:
        if args.scale_case or args.modes != ["mapped_flight"] or args.local or args.long:
            p.error("signed study requires the original gate and mapped_flight")
        args.out = args.out / "signed_adj"

    if args.setting:
        if not args.signed_study or args.own_order or args.wall_bins or args.mixed:
            p.error("--setting varies a plain signed study")
        args.out = args.out / "settings" / args.setting

    if args.wall_slopes and "mapped_flight" not in args.modes:
        p.error("--wall-slopes requires mapped_flight")
    bins = None
    if args.wall_bins:
        import hitbins_adj as bins  # noqa: PLC0415

    if args.local and args.smoke:
        p.error("choose one reduced size")
    cfg, parameter, _, start, _ = gates.reference_config(args.gate)
    if args.signed_study:
        if cfg["acc"] and not args.order_probe:
            p.error("signed diffuse study needs --transfer --order-probe")
        if not cfg["acc"] and not args.audit_slopes:
            p.error("signed specular study needs --audit-slopes")
    if args.scale_case:
        if (
            args.gate != "c10_spec"
            or args.modes != ["mapped_flight"]
            or any(
                (
                    args.local,
                    args.long,
                    args.joint,
                    args.transfer,
                    args.planar,
                    args.mixed,
                    args.audit_slopes,
                    args.wall_slopes,
                    args.wall_bins,
                    args.compare_plain,
                    args.compare_edges,
                )
            )
        ):
            p.error("--scale-case requires only c10_spec --modes mapped_flight")
        start = scale_cases.configure(cfg, args.scale_case, False)
        args.out = args.out / "scale" / args.scale_case
    if args.joint or args.transfer:
        if (
            args.joint == args.transfer
            or args.planar
            or args.audit_slopes
            or args.long
            or args.modes != ["mapped_flight"]
        ):
            p.error("select one comparison on mapped_flight")
        if args.joint and cfg["acc"]:
            p.error("joint rotation requires a specular disk")
        if args.transfer and args.gate not in gates.DIFFUSE_TRANSFERS:
            p.error("--transfer requires a diffuse transfer gate")
        if args.transfer and not (
            cfg["acc"] == 1
            and cfg["backward_normals"]
            and cfg["silhouette_band"] > 0
            and cfg["t_wall"] > 0
        ):
            p.error(
                "diffuse transfer requires full accommodation, wall temperature, sided fits and silhouette"
            )
        args.wall_slopes = True
        if args.joint:
            shape.VARIANTS.update({k: planar_variants()[k] for k in PLANAR_CONTROLS})
    if args.planar:
        if cfg["acc"] or args.modes != ["mapped_flight"] or args.audit_slopes or args.long:
            p.error("--planar requires a short specular mapped_flight run without --audit-slopes")
        args.wall_slopes = True
        shape.VARIANTS.update(planar_variants())
    if args.long:
        if args.gate not in ("c10_spec_M032", "c10_spec_M3_kn02") or args.local or args.smoke:
            p.error("--long requires a full-size low Mach transfer")
        cfg.update(warmup=cfg["warmup"] + cfg["steps"] - 1000, steps=1000)
        args.gate += "_h1000"
    if args.audit_slopes:
        if "mapped_flight" not in args.modes:
            p.error("--audit-slopes needs mapped_flight")
        args.wall_slopes = True
    cfg.update(order_form="wall", membership_band=0.0)
    changes, sampling, guard = SETTINGS.get(args.setting, ({}, (4, 8), 32))
    if "silhouette_band" in changes and not cfg["silhouette_band"]:
        p.error("this wall has no silhouette band")
    cfg.update(changes)
    if args.local:
        cfg.update(fnum_scale=8.0, warmup=360, steps=80, window=50, a_max=96)
        args.out = args.out / "local80"
    if args.smoke:
        cfg.update(fnum_scale=32.0, warmup=190 if cfg["mach"] >= 10 else 600, steps=40, window=20)
        if cfg["slots"]:
            cfg["slots"] = 40_000  # an explicit full-density allocation
        if args.departure and args.gate == "c25_diff_m2":
            # Scale the full-density slot and collision allocations down for the local GPU.
            cfg.update(a_max=256, slots=40_000)
        args.seeds = [args.seeds[0], args.seeds[0] + 1]
    if cfg["acc"] and set(args.modes) & {"map", "legacy"}:
        p.error("legacy planar map lacks diffuse silhouette support")
    # The lab-plane fix changes existing framed estimators. Never append to
    # a partial pre-fix file or treat its seeds as already completed.
    folder = "joint" if args.joint else "matched_plane"
    args.out = args.out / ("planar" if args.planar else folder)
    args.out.mkdir(exist_ok=True, parents=True)
    tag = args.gate + ("_smoke" if args.smoke else "") + ("_mixed" if args.mixed else "")
    if args.compare_edges:
        tag += "_ablate"
    if args.compare_plain:
        tag += "_plain"
    if args.wall_bins:
        tag += "_bins"
    if args.wall_slopes:
        tag += "_slopes"
        shape.VARIANTS.update(slope_variants())
    if args.transfer:
        tag += "_transfer"
    if args.order_probe:
        tag += "_order"
    if args.audit_slopes:
        tag += "_audit"
    if args.only_seeds:
        tag += "_ids" + "-".join(map(str, args.only_seeds))
    path = (
        args.out / f"reference_{tag}_{'-'.join(args.modes)}_s{args.seeds[0]}-{args.seeds[1]}.jsonl"
    )
    fits = FITS
    if args.departure:
        base = "wf_weight_along"
        own = shape.VARIANTS[base]
        probes = shape.TRACE_SOURCES if args.trace_source else ("departure", "departure_full", "departure_replace")
        for name in probes:
            shape.VARIANTS[name] = (*own[:2], name, *own[3:])
        fits = (base, *probes)
        cfg["shape_batch"] = 1
    if args.own_order:
        fits = ("wf_weight_along",)
        cfg["shape_batch"] = 1
    if args.scale_case:
        # Run only the same final batch as wallnext, with matched next-move weights.
        shape.VARIANTS.update(slope_variants())
        fits = AUDIT_BATCH
    if args.mixed:
        spec = list(shape.VARIANTS[FITS[1]])
        spec[4] = spec[4].replace("cubicv", "cubic")
        shape.VARIANTS[MIXED] = tuple(spec)
        fits = (*fits, MIXED)
    if bins:
        bins.STATE["fits"] = tuple(k for k in shape.VARIANTS if k in fits)
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            done[row["seed"], row["mode"]] = row["objective"]
    basis = gates.BASES["base"]
    if guard != 32:
        basis = basis.replace("guard32", f"guard{guard}")
        for name, spec in shape.VARIANTS.items():
            shape.VARIANTS[name] = tuple(
                v.replace("guard32", f"guard{guard}") if isinstance(v, str) else v for v in spec
            )
    ensemble_backward.configure("virtual", *sampling, "staged", basis)
    em.forward = functools.partial(gates.cached_forward, em.forward)
    weights = {}
    for seed in range(*args.seeds):
        if args.only_seeds and seed not in args.only_seeds:
            continue
        key = jax.random.key(start + seed)
        gates._CACHE.clear()
        objective = None
        for mode in args.modes:
            if (seed, mode) in done:
                if objective is None:
                    objective = done[seed, mode]
                np.testing.assert_allclose(done[seed, mode], objective, rtol=1e-12)
                continue
            t0 = time.monotonic()
            cfg["hit_map"] = mode in ("map", "edges", "legacy", "mapped_flight")
            cfg["circle_hit_map"] = bool(cfg["acc"] and cfg["hit_map"])
            dt = cfg["dt"]
            fnum = (
                em.F.CASES[cfg["case"]]["fnum"]
                * cfg["fnum_scale"]
                * em.knudsen_density(cfg)
                / cfg["grid_scale"] ** 2
            )
            cfg["map_wall_partners"] = mode in ("edges", "mapped_flight")
            ref_mode = "base" if cfg["hit_map"] else mode
            ref = build(cfg, "flight" if mode == "mapped_flight" else ref_mode, dt, fnum)
            cfg["legacy_map_timing"] = mode in ("map", "legacy")
            rate = {}
            original_volume = em._volume_term
            original_gradient = shape.gradient_variants
            previous = {}
            diagnostics = {}

            def compare(*a, **kw):
                def evaluate(label, **overrides):
                    if bins:
                        bins.ACC.clear()
                        names = overrides.get("names", fits)
                        bins.STATE.update(
                            calls=0,
                            stash=None,
                            inside=False,
                            fits=tuple(k for k in shape.VARIANTS if k in names),
                        )
                    if args.departure:
                        overrides["chunk"] = 128 if args.smoke else 1024
                    parts = original_gradient(*a, **{**kw, **overrides})
                    if bins:
                        jax.effects_barrier()
                        if set(bins.ACC) != set(parts):
                            raise RuntimeError("missing wall diagnostics")
                        diagnostics[label] = {
                            "rows": bins.HB.ROWS,
                            "cols": bins.HB.COLS,
                            "tan_rows": bins.HB.TAN_ROWS,
                            "tan_cols": bins.HB.TAN_COLS,
                            "bins": {k: v[0].tolist() for k, v in bins.ACC.items()},
                            "tan": {k: v[1].tolist() for k, v in bins.ACC.items()},
                        }
                    return parts

                weight = kw["tally_weight"]
                if mode != "legacy":
                    weight = shape.next_move_weights(weight)
                label = "legacy" if mode == "legacy" else "matched"
                if args.own_order:
                    inner = order_probe.observe if args.order_probe else None
                    if args.order_probe:
                        order_probe.RECORDS.clear()
                        order_probe.CLIP["eps"] = own_order.EPS.get(args.gate, own_order.DEFAULT_EPS)
                    own_order.begin(cfg, args.gate, inner)
                    with patch.multiple(
                        shape,
                        order_jump=own_order.order_jump,
                        order_jump_wall=own_order.order_jump_wall,
                    ):
                        corrected = evaluate(label, wall_tally_weight=weight)
                elif args.order_probe:
                    order_probe.RECORDS.clear()
                    with patch.object(shape, "order_jump", order_probe.observe):
                        corrected = evaluate(label, wall_tally_weight=weight)
                else:
                    corrected = evaluate(label, wall_tally_weight=weight)
                if args.wall_slopes and not args.departure and not args.own_order:
                    # Repeat the first batch on the previous best backward
                    # and on edges to measure basis-by-backward interactions.
                    baseline = "base" if cfg["acc"] else "legacy"
                    batches = {
                        baseline: SLOPE_BATCHES[:1],
                        "edges": SLOPE_BATCHES[:1],
                        "mapped_flight": SLOPE_BATCHES,
                    }.get(mode, ())
                    # Bound concurrent fit workspaces. Reuse the same forward,
                    # collision adjoint, wall quadrature keys and timing column.
                    if args.audit_slopes and mode == "mapped_flight":
                        batches = (*batches, AUDIT_BATCH)
                    if args.planar:
                        batches = (("wf_endpoint", *PLANAR_CONTROLS), PLANAR_BATCH)
                    if args.joint:
                        batches = (("wf_endpoint", *PLANAR_CONTROLS), AUDIT_BATCH)
                    if args.transfer:
                        batches = (DIFFUSE_BATCH, AUDIT_BATCH)
                    for i, batch in enumerate(batches):
                        extra = evaluate(
                            f"slopes_{i}",
                            names=batch,
                            wall_tally_weight=weight,
                        )
                        jax.block_until_ready(extra)
                        corrected.update(extra)
                if mode == "legacy":
                    return corrected
                if args.compare_edges:
                    previous["same_step"] = evaluate(
                        "same_step", wall_tally_weight=kw["tally_weight"]
                    )
                if args.compare_plain and ref is not None and not cfg["hit_map"]:
                    previous["plain"] = evaluate(
                        "plain", wall_tally_weight=kw["tally_weight"], wall_reference=None
                    )
                return corrected

            def measure(dev, rec, grid, mesh):
                collision = dev.cell_collision.sum(0)
                if args.own_order:
                    # every collision cell's increment, for cell_rate.py's forward test
                    cells = args.out / "cells"
                    cells.mkdir(exist_ok=True)
                    np.savez(cells / f"{tag}_s{seed}.npz", collision=np.asarray(collision),
                             volume=np.asarray(grid.volume), steps=cfg["steps"])  # fmt: skip
                rate["cut_rate"] = float((collision * cut_rate_mask(grid)).sum())
                rate["volume_parts"] = {}
                for control in ("radius", "mode2"):
                    if control not in weights:
                        _, r = volume_pattern(
                            cfg, control, em.nominal(cfg, control), geometry=(grid, mesh)
                        )
                        weights[control] = directions(r)
                    rate["volume_parts"][control] = {
                        name: float(np.asarray(collision) @ w)
                        for name, w in weights[control].items()
                    }
                return original_volume(dev, rec, grid, mesh)

            with (
                patch.object(em, "_volume_term", measure),
                patch.object(shape, "gradient_variants", compare),
                patch.multiple(shape, **{k: getattr(bins, k) for k in bins.ORIGINAL})
                if bins
                else nullcontext(),
            ):
                terms, info, setup = em.shape_terms(
                    cfg, key, None, parameter, 32, cfg["timing_band"], fits, reference=ref
                )
            np.testing.assert_allclose(
                [setup["params"].dt, setup["params"].fnum[0]], [dt, fnum], rtol=1e-12
            )
            if objective is None:
                objective = info["objective"]
            np.testing.assert_allclose(info["objective"], objective, rtol=1e-12)
            controls = {}
            for control in CONTROLS:
                parts, volume = gates.terms_row(cfg, control, terms, setup)
                controls[control] = dict(terms=parts, volume=volume)
                if control in weights:
                    np.testing.assert_allclose(
                        sum(rate["volume_parts"][control].values()), volume, atol=1e-10, rtol=1e-9
                    )
            if args.order_probe:
                truth = [
                    controls[c]["terms"][fits[0]]["order_alt"]
                    for c in ("radius", "mode2", "mode2s")
                ]
                if args.signed_study:
                    truth = [controls[c]["terms"]["wf_weight_along"]["order_alt"] for c in CONTROLS]
                    order_summary = order_probe.finish(None, cfg, truth)
                else:
                    trace = args.out / tag
                    trace.mkdir(exist_ok=True)
                    order_probe.finish(trace / f"s{seed}.npz", cfg, truth)
            if args.own_order:
                stored = [controls[c]["terms"][fits[0]]["order_alt"] for c in CONTROLS]
                own = own_order.finish(cfg["steps"], stored)
                if args.order_probe:
                    own["side_clip"]["direct1"] = order_summary["side_clip"]["direct1"]
            row = dict(
                gate=args.gate,
                seed=seed,
                mode=mode,
                diffuse=bool(cfg["acc"]),
                controls=controls,
                seconds=time.monotonic() - t0,
                **info,
                **rate,
            )
            if args.signed_study:
                row.update(seed_start=start, steps=cfg["steps"], warmup=cfg["warmup"])
                if args.order_probe:
                    row["order_summary"] = order_summary
            if args.own_order:
                row["own_order"] = own
            if args.scale_case:
                row.update(
                    scale_case=args.scale_case,
                    seed_start=start,
                    settings={k: cfg[k] for k in scale_cases.CASES[args.scale_case].overrides()},
                    fnum=fnum,
                    slots=int(setup["static"].N),
                    ncell=list(map(int, setup["grid"].n)),
                )
            if diagnostics:
                row["diagnostics"] = diagnostics
            for label, other in previous.items():
                if any(float(t.replay_error) > em.REPLAY_TOL for t in other.values()):
                    raise RuntimeError("comparison replay mismatch")
                row[label] = {
                    control: dict(
                        terms=gates.terms_row(cfg, control, other, setup)[0],
                        volume=controls[control]["volume"],
                    )
                    for control in CONTROLS
                }
            line = json.dumps(row, allow_nan=False)
            with path.open("a") as f:
                f.write(line + "\n")
            print(
                tag,
                seed,
                mode,
                round(row["seconds"], 1),
                objective,
                totals(row, parameter),
                flush=True,
            )
            del terms, setup


if __name__ == "__main__":
    main()
