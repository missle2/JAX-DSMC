"""Matched switched FDs. Share the nominal warmup across controls and step sizes."""

import argparse
import dataclasses
import json
import os
from pathlib import Path
from unittest.mock import patch
import jax
import numpy as np
import jax.numpy as jnp
from rate_patterns import weighted_fd
import split_fd as fd
import variant_gate as gates
from examples.mesh.cluster import scale_cases
from examples import ensemble_mesh as em
from circle_reference import cut_rate_mask


def fixed_volumes(moved, nominal):
    """Keep moved faces and geometry. Require the same occupied-cell support."""
    grid, *rest = moved
    v0 = np.asarray(nominal.volume)
    if (
        grid.n != nominal.n
        or grid.n_sub
        or nominal.n_sub
        or not np.array_equal(np.asarray(grid.volume) > 0, v0 > 0)
    ):
        raise ValueError("fixed-volume probe requires unchanged flow support and unsplit cells")
    return dataclasses.replace(grid, volume=nominal.volume), *rest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs=2, type=int, required=True)
    p.add_argument("--out", type=Path, default=gates.OUT_DIR)
    p.add_argument("--smoke", action="store_true", default=os.getenv("SMOKE") == "1")
    p.add_argument(
        "--local",
        action="store_true",
        help="Intermediate density, 80 steps, separate result directory",
    )
    probes = p.add_mutually_exclusive_group()
    probes.add_argument(
        "--shape-only", action="store_true", help="radius and mode2, no rate probes"
    )
    probes.add_argument(
        "--frozen",
        action="store_true",
        help="small-step shape FD with and without changing collision volumes",
    )
    probes.add_argument(
        "--validation",
        action="store_true",
        help="Share one warmup for shape and weighted rate FDs, omit uniform rates",
    )
    probes.add_argument(
        "--weighted",
        action="store_true",
        help="Only fixed-wall rate FDs in the radius and mode2 volume directions",
    )
    p.add_argument(
        "--gate",
        choices=(
            "c25_spec_m2",
            "c03_diff_m2",
            "c03_spec_m2",
            "c10_spec",
            "c10_spec_h1000",
            "c10_diff",
            "c10_spec_M3_kn02",
            "c10_spec_M032",
            "c10_spec_M032_h1000",
            "c10_spec_kn10",
            *gates.DIFFUSE_TRANSFERS,
        ),
        default="c25_spec_m2",
    )
    p.add_argument("--scale-case", choices=scale_cases.CASES)
    p.add_argument(
        "--signed-ladder",
        action="store_true",
        help="Five full shape controls with signed endpoints at four widths",
    )
    p.add_argument("--departure", action="store_true", help="Targeted two-width signed holdout")
    args = p.parse_args()
    if args.departure:
        if not args.signed_ladder or args.gate not in ("c10_diff_M3_kn02", "c10_hot_m2"):
            p.error("--departure requires the M3 or hot M10 diffuse signed ladder")
        args.out = args.out / "departure"
    if args.signed_ladder and (args.scale_case or args.frozen or args.weighted or args.validation):
        p.error("--signed-ladder is a standalone shape check")
    if args.signed_ladder:
        args.shape_only = True
    if args.local and args.smoke:
        p.error("choose one reduced size")
    gate = args.gate
    cfg, nominal, _, start, _ = gates.reference_config(gate)
    tag = gate
    if args.scale_case:
        if gate != "c10_spec" or not args.shape_only or args.local:
            p.error("--scale-case requires c10_spec --shape-only")
        start = scale_cases.configure(cfg, args.scale_case, True)
        args.out = args.out / "scale" / args.scale_case
    if args.local:
        cfg.update(fnum_scale=8.0, warmup=360, steps=80, window=50, a_max=96)
        args.out = args.out / "local80"
    if args.smoke:
        cfg.update(fnum_scale=32.0, warmup=190, steps=40, window=20)
        if cfg["slots"]:
            cfg["slots"] = 40_000  # an explicit full-density allocation
        if args.departure and cfg["mach"] < 10:
            cfg["warmup"] = 600
        tag += "_smoke"
        args.seeds = [args.seeds[0], args.seeds[0] + 1]
    if args.shape_only:
        tag += "_shape"
    if args.signed_ladder:
        tag += "_ladder"
    rates = args.weighted or args.validation
    if args.frozen:
        tag += "_frozen"
    if args.validation:
        tag += "_validation"
    elif args.weighted:
        tag += "_weighted"
    args.out = args.out / "matched"
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"reffd_{tag}_s{args.seeds[0]}-{args.seeds[1]}.jsonl"
    done = (
        {json.loads(line)["seed"] for line in path.read_text().splitlines()}
        if path.exists()
        else set()
    )
    cfg["restart_steps"] = 0
    frozen = {}
    if args.frozen and any(i not in done for i in range(*args.seeds)):
        base = em.build(cfg, nominal, em.nominal(cfg, nominal), cfg["steps"])[0]
        for control in ("radius", "mode2"):
            for offset in (0.025, -0.025, 0.0125, -0.0125):
                moved = em.build(cfg, control, em.nominal(cfg, control) + offset, cfg["steps"])
                frozen[control, offset] = fixed_volumes(moved, base)
    patterns = {}
    if rates and any(i not in done for i in range(*args.seeds)):
        # Only V changes. Hold the geometry, collision cells, particles and
        # majorants fixed, sharing a single nominal build across all probes.
        objects = em.build(cfg, nominal, em.nominal(cfg, nominal), cfg["steps"])
        for control in ("radius", "mode2"):
            v, r = fd.volume_pattern(cfg, control, em.nominal(cfg, control))
            np.testing.assert_allclose(v, objects[0].volume, atol=1e-14, rtol=1e-12)
            patterns[control] = r
    for seed in range(*args.seeds):
        if seed in done:
            continue
        key = jax.random.key(start + seed)
        saved = []
        warm_up = em._warm_up

        def remember(*a, **kw):
            result = warm_up(*a, **kw)
            saved.append(result[0])
            return result

        def unchanged(state, cstate, *_):
            return state, cstate

        def run(control, offset, restart=None):
            carried = fd._pushed if offset else unchanged
            with patch.object(em, "_carried", carried):
                _, _, diag, _, tallies, setup = em.forward(
                    cfg, control, em.nominal(cfg, control) + offset, key, False, restart=restart
                )
            em._check(diag)
            params = setup["params"]
            scale = float(params.fnum[0]) / (cfg["window"] * float(params.dt))
            return em.objective_value(cfg, tallies, setup["static"].D, scale)

        with patch.object(em, "_warm_up", remember):
            objective = run(nominal, 0.0)
        (restart,) = saved
        replay = run(nominal, 0.0, restart)
        np.testing.assert_allclose(replay, objective, rtol=1e-12)
        print("Matched restart", seed, objective, flush=True)
        row = dict(seed=seed, gate=gate, steps=cfg["steps"], objective=objective, fd={})
        if rates:

            def rate_run(factor):
                grid, *rest = objects
                adjusted = dataclasses.replace(grid, volume=grid.volume / jnp.asarray(factor))
                with patch.object(em, "build", return_value=(adjusted, *rest)):
                    return run(nominal, 0.0, restart)

            row["fd"], row["parts"] = weighted_fd(rate_run, patterns)
        if not args.weighted:
            steps = dict.fromkeys(
                ("radius", "mode2"), (0.025, 0.0125) if args.frozen else (0.05, 0.1)
            )
            if args.scale_case:
                steps = scale_cases.CASES[args.scale_case].fd_steps
                row.update(
                    scale_case=args.scale_case,
                    seed_start=start,
                    settings={k: cfg[k] for k in scale_cases.CASES[args.scale_case].overrides()},
                    endpoints={},
                )
            if args.signed_ladder:
                steps = dict.fromkeys(
                    ("radius", "mode2", "mode2s", "bump_nose", "bump_side"),
                    (0.1, 0.05, 0.025, 0.0125),
                )
                if args.departure:
                    steps = dict.fromkeys(("radius", "mode2", "bump_nose"), (0.05, 0.025))
                row.update(endpoints={}, seed_start=start)
            for control, widths in steps.items():
                for h in widths:
                    if args.frozen:
                        results = []
                        for off in (h, -h):
                            with patch.object(em, "build", return_value=frozen[control, off]):
                                results.append(run(control, off, restart))
                        row["fd"][f"{control}_frozen_{h}"] = (results[0] - results[1]) / (2 * h)
                    plus, minus = run(control, h, restart), run(control, -h, restart)
                    row["fd"][f"{control}_{h}"] = (plus - minus) / (2 * h)
                    if args.scale_case or args.signed_ladder:
                        row["endpoints"][f"{control}_{h}"] = [float(plus), float(minus)]
                    print(control, h, plus, minus, flush=True)
        if not rates and not args.frozen and not args.shape_only:
            original = em.build

            def rate_objective(eps):
                def adjusted(*a, **kw):
                    grid, *rest = original(*a, **kw)
                    volume = grid.volume / (1 + eps * cut_rate_mask(grid))
                    return (dataclasses.replace(grid, volume=volume), *rest)

                with patch.object(em, "build", adjusted):
                    return run(nominal, 0.0, restart)

            for h in (0.1, 0.2):
                row["fd"][f"cut_rate_{h}"] = (rate_objective(h) - rate_objective(-h)) / (2 * h)
        assert np.isfinite(list(row["fd"].values())).all()
        with path.open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        print(row, flush=True)


if __name__ == "__main__":
    main()
