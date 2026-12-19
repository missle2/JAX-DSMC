"""Forward-only early specular pulses and direct diffuse flank differences."""

import argparse
import dataclasses
import json
from contextlib import nullcontext
from unittest.mock import patch
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pulse_fd as pulse
import variant_gate as gates
from split_fd import volume_pattern
from rate_patterns import multiplier, directions
from velocity_route import rotate, turn_angle
from examples import ensemble_mesh as em
from jax_dsmc import boundary

APPLY = boundary.apply_faces
RUN = em._run.__wrapped__
MODE = em._mode_shape


def flank(x, centre, parameter):
    assert parameter == "mode2"
    return -1.0 - MODE(x, centre, parameter)


def rotation(v, b, hit, h, control):
    # theta' = -g w/(Ru) - g'/R. The outgoing velocity turns through 2 theta'.
    angle = turn_angle(v, b, hit, h)
    if control == "mode2":
        d = b[:, :2] - v[:, :2]
        norm = jnp.linalg.norm(d, axis=1)
        x, y = (d / jnp.where(norm > 0, norm, 1.0)[:, None]).T
        angle = angle * (x * x - y * y) + jnp.where(hit, 8 * h * x * y / 3, 0.0)
    return angle


def turned(v, b, hit, h, control):
    return b.at[:, :2].set(rotate(b[:, :2], rotation(v, b, hit, h, control)))


def shifted(end, v, b, hit, dt, h, control):
    """Endpoint JVP integrated at fixed outgoing velocity. Enforce disk feasibility."""
    impulse = b[:, :2] - v[:, :2]
    norm = jnp.linalg.norm(impulse, axis=1)
    n = impulse / jnp.where(norm > 0, norm, 1.0)[:, None]
    g = n[:, 0] ** 2 - n[:, 1] ** 2 if control == "mode2" else jnp.ones_like(norm)
    u = jnp.maximum(norm / 2, 0.01 * jnp.linalg.norm(v[:, :2], axis=1))
    # dt_hit'=-g/u. The second part is the flight after the reflection.
    speed2 = (b[:, :2] ** 2).sum(1)
    remaining = ((end - 5.0 - 3.0 * n) * b[:, :2]).sum(1) / jnp.maximum(speed2, 1e-20)
    db = rotation(v, b, hit, h, control)[:, None] * jnp.stack([-b[:, 1], b[:, 0]], 1)
    delta = (
        impulse * (h * g / jnp.maximum(u, 1e-20))[:, None]
        + jnp.clip(remaining, 0.0, dt)[:, None] * db
    )
    # A one-sided clip loses half the response on the first layer of hits.
    # Lift BOTH endpoints by the same amount, only if one would enter the disk.
    # The lift is even in h, so the pair separation is exactly 2 h dx.
    radius = jnp.linalg.norm(end - 5.0, axis=1)
    radial = (end - 5.0) / jnp.maximum(radius, 1e-20)[:, None]
    lift = jnp.maximum(0.0, abs((delta * radial).sum(1)) - (radius - 3.0 - 1e-7))
    moved = end + delta + lift[:, None] * radial
    return jnp.where((hit & (h != 0))[:, None], moved, end)


def velocity_run(control):
    # Give this trace its own cache and make the perturbation a dynamic argument.
    def trial(
        hx,
        h,
        state,
        cstate,
        grid,
        sp,
        params,
        key,
        faces,
        wall,
        res,
        mesh,
        static,
        capacity,
        step0,
        capture,
    ):
        def apply(x, v, alive, grid, faces, wall, mass, dt, key, **kw):
            out = APPLY(x, v, alive, grid, faces, wall, mass, dt, key, **kw)
            end, b, live = out[:3]
            dist = jnp.linalg.norm(end - 5.0, axis=1) - 3.0
            hit = (
                live
                & jnp.any(v != b, axis=1)
                & (abs(dist) <= 1.05 * dt * jnp.linalg.norm(b[:, :2], axis=1) + 1e-7)
            )
            return (
                shifted(end, v, b, hit, dt, hx, control),
                turned(v, b, hit, h, control),
                *out[2:],
            )

        with patch.object(boundary, "apply_faces", apply):
            return RUN(
                state,
                cstate,
                grid,
                sp,
                params,
                key,
                faces,
                wall,
                res,
                mesh,
                static,
                capacity,
                step0,
                capture,
            )

    return jax.jit(trial, static_argnames=("faces", "static", "capacity", "capture"))


def setup(gate, smoke, factorial=False):
    cfg, _, _, start, _ = gates.reference_config(gate)
    early = not cfg["acc"]
    if early:
        cfg.update(warmup=cfg["warmup"] + cfg["steps"] - 1000, steps=1000)
    if smoke:
        cfg.update(
            warmup=190 if cfg["mach"] >= 3 else 400,
            steps=13 if early else 8,
            window=5,
            levelset_h=0.125,
            fnum_scale=64.0,
            a_max=96,
            slots=0,
        )
    control = "radius" if gate == "c10_spec_M032" else "mode2"
    p0 = em.nominal(cfg, control)
    base = pulse.objects(cfg, control, p0)
    variants = {}
    if factorial:
        for h in (0.05, -0.05, 0.025, -0.025, 0.0125, -0.0125):
            variants["whole", h] = pulse.objects(cfg, control, p0 + h)
    elif early:
        for h in (0.05, -0.05, 0.025, -0.025):
            moved = pulse.objects(cfg, control, p0 + h)
            variants["whole", h] = moved
        # A displaced wall can eliminate a flow cell. Test the two signed
        # rate directions of the actual adjoint instead of transplanting V(h).
        grid = base[0][0]
        v0, r = volume_pattern(cfg, control, p0, geometry=(grid, base[0][-1]))
        for label, w in directions(r).items():
            step = 0.05 if label == "bulk" else 0.01
            for h in (step, -step):
                grid_h = dataclasses.replace(grid, volume=jnp.asarray(v0 / multiplier(w, h)))
                variants[label, h] = [[grid_h, *base[0][1:]], *base[1:]]
        for h in (0.0125, -0.0125, 0.00625, -0.00625):
            variants["velocity", h] = base
            variants["position", h] = base
    else:
        with patch.object(em, "_mode_shape", flank):
            for h in (0.025, -0.025, 0.0125, -0.0125):
                variants["flank", h] = pulse.objects(cfg, control, p0 + h)
    return cfg, start, control, p0, base, variants


def run(args):
    g = args.gate
    factorial = getattr(args, "factorial", False)
    cfg, start, control, p0, base, variants = setup(g, args.smoke, factorial)
    early = not cfg["acc"]
    tail = (8 if args.smoke else 300) if early else 0
    switch = cfg["warmup"]
    duration = cfg["steps"] - tail
    scale = float(base[0][2].fnum[0]) / (cfg["window"] * float(base[0][2].dt))
    velocity = velocity_run(control)
    args.out.mkdir(exist_ok=True, parents=True)
    tag = g + ("_offset" if args.offset else "") + ("_smoke" if args.smoke else "")
    if factorial:
        tag += "_factorial"
    path = args.out / f"focus_{tag}_s{args.seeds[0]}-{args.seeds[1]}.jsonl"
    done = (
        {json.loads(line)["seed"] for line in path.read_text().splitlines()}
        if path.exists()
        else set()
    )
    for seed in range(*args.seeds):
        if seed in done:
            continue
        key = jax.random.key(start + seed)
        saved = []
        warm = em._warm_up

        def remember(*a, **kw):
            result = warm(*a, **kw)
            saved.append(result[0])
            return result

        with patch.object(em, "_warm_up", remember):
            _, _, diag, _, tallies, model = em.forward(cfg, control, p0, key, False)
        em._check(diag)
        objective = float(em.objective_value(cfg, tallies, model["static"].D, scale))
        (state,) = saved

        def evaluate(route, h, obj):
            with (
                patch.object(
                    em,
                    "_run",
                    lambda *a: velocity(
                        h if route == "position" else 0.0, h if route == "velocity" else 0.0, *a
                    ),
                )
                if route in ("position", "velocity")
                else nullcontext()
            ):
                mid, tally = pulse.segment(state, obj, key, switch, duration)
            if tail:
                _, tally = pulse.segment(mid, base, key, switch + duration, tail)
            return float(tally[-cfg["window"] :].sum() * scale)

        replay = evaluate("base", 0.0, base)
        if not factorial:
            np.testing.assert_allclose(replay, objective, rtol=1e-10, atol=1e-12)
        if early and not factorial and seed == args.seeds[0]:
            np.testing.assert_allclose(
                evaluate("velocity", 0.0, base), replay, rtol=1e-10, atol=1e-12
            )
        row = dict(seed=seed, gate=g, objective=objective, offset=args.offset, fd={}, values={})
        if factorial:
            # All four branches have identical segment boundaries, absolute keys and pushes.
            def first(obj):
                return pulse.segment(state, obj, key, switch, duration)[0]

            def finish(mid, obj):
                _, tally = pulse.segment(mid, obj, key, switch + duration, tail)
                return float(tally[-cfg["window"] :].sum() * scale)

            # Reproduce the segmented nominal independently. Record the
            # unsegmented path as a separate control, never as J0 for signed FDs.
            nominal_mid, t1 = pulse.segment(state, base, key, switch, duration)
            _, t2 = pulse.segment(nominal_mid, base, key, switch + duration, tail)
            nominal = np.concatenate([t1, t2])
            original = np.asarray(tallies.momentum[:, 2 * model["static"].D :, 0].sum(axis=1))
            mismatch = np.flatnonzero(~np.isclose(original, nominal, rtol=1e-10, atol=0))
            row["first_tally_difference"] = int(mismatch[0]) if len(mismatch) else None
            row["unsegmented"] = objective
            row["objective"] = float(t2[-cfg["window"] :].sum() * scale)
            print(
                "segmented diagnostic",
                seed,
                row["first_tally_difference"],
                objective,
                row["objective"],
                flush=True,
            )
            np.testing.assert_allclose(row["objective"], replay, rtol=1e-10, atol=1e-12)
            row["covered"] = {}

            def covered(mid, obj):
                return int(
                    jnp.sum(mid[0].alive & pulse.levelset_mod.inside(obj[0][7].body, mid[0].x))
                )

            row["nominal_covered"] = [covered(state, base), covered(nominal_mid, base)]
        for (route, h), obj in variants.items():
            if factorial:
                moved_mid = first(obj)
                row["covered"][str(h)] = [
                    covered(state, obj),
                    covered(moved_mid, base),
                    covered(nominal_mid, obj),
                ]
                for label, mid, last in (
                    ("early", moved_mid, base),
                    ("late", nominal_mid, obj),
                    ("both", moved_mid, obj),
                ):
                    row["values"][f"{label}_{h}"] = finish(mid, last)
                    if h < 0:
                        row["fd"][f"{label}_{-h}"] = (
                            row["values"][f"{label}_{-h}"] - row["values"][f"{label}_{h}"]
                        ) / (-2 * h)
                continue
            j = evaluate(route, h, obj)
            row["values"][f"{route}_{h}"] = j
            if h < 0:
                row["fd"][f"{route}_{-h}"] = (row["values"][f"{route}_{-h}"] - j) / (-2 * h)
        with path.open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)
        print(tag, seed, row["fd"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--gate",
        required=True,
        choices=(
            "c10_spec",
            "c10_spec_M032",
            "c10_diff_M3_kn02",
            "c10_hot_m2",
            "c10_diff_kn2",
            "c25_diff_m2",
            "c10_diff",
        ),
    )
    p.add_argument("--offset", action="store_true")
    p.add_argument("--seeds", type=int, nargs=2, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path, default=gates.OUT_DIR / "focus")
    p.add_argument(
        "--factorial", action="store_true", help="Common-segment early, late and both pulses"
    )
    args = p.parse_args()
    if args.factorial and args.gate not in ("c10_spec_M032", "c10_spec"):
        p.error("--factorial requires a specular early case")
    if args.smoke:
        args.seeds[1] = args.seeds[0] + 1
    if args.offset:
        if "spec" in args.gate:
            p.error("offset is a diffuse control")
        case = gates.reference_config(args.gate)[0]["case"]
        with patch.dict(em.F.CASES[case], centre=(5.125, 5.125)):
            run(args)
    else:
        run(args)
