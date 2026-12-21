"""Independent M0.32 switch tests, one shared launch state per seed."""

import argparse
import dataclasses
import json
import os
from pathlib import Path
from unittest.mock import patch

if os.getenv("JAX_PLATFORMS") == "cuda":
    os.environ["JAX_PLATFORMS"] = "cuda,cpu"

import jax
import jax.numpy as jnp
import numpy as np
import pulse_fd as pulse
from reference_gate import gates, em, shape, build, slope_variants, ensemble_backward
from split_fd import volume_pattern

GATE = "c10_spec_M032"
FIT = "wf_weight_along"
WIDTHS = (0.05, 0.025)
TERMS = ("x", "v", "tally", "score", "timing", "silhouette", "order", "volume")


def mirrored(state, body):
    """Mirror covered distances across the new zero set without changing velocities."""
    level = pulse.levelset_mod
    phi, g = level.value_and_grad(body, state.x)
    x = (
        state.x
        + jnp.where(phi < 0, (1.0e-9 - 2 * phi) / jnp.maximum((g * g).sum(1), 1.0e-30), 0.0)[
            :, None
        ]
        * g
    )
    return pulse.pushed(dataclasses.replace(state, x=x), body)


def configure(smoke):
    cfg, _, _, start, _ = gates.reference_config(GATE)
    cfg.update(warmup=cfg["warmup"] + cfg["steps"] - 1000, steps=1000)
    if smoke:
        cfg.update(
            warmup=400, steps=30, window=10, levelset_h=0.125, fnum_scale=64.0, a_max=96, slots=0
        )
    return cfg, start, 15 if smoke else 300


def runs_fd(cfg, start, tail, seeds):
    first = cfg["warmup"]
    cut = cfg["steps"] - tail
    r = em.nominal(cfg, "radius")
    objects = {d: pulse.objects(cfg, "radius", r + d) for d in (0.0, 0.05, -0.05, 0.025, -0.025)}
    scale = float(objects[0][0][2].fnum[0]) / (cfg["window"] * cfg["dt"])
    for seed in seeds:
        key = jax.random.key(start + seed)
        initial = []
        original = em._warm_up

        def remember(*a, **kw):
            result = original(*a, **kw)
            initial.append(result[0])
            return result

        with patch.object(em, "_warm_up", remember):
            _, _, diag, _, tallies, model = em.forward(cfg, "radius", r, key, False)
        em._check(diag)
        (state,) = initial
        dim = model["static"].D
        truth = np.asarray(tallies.momentum[:, 2 * dim :, 0].sum(1))
        counts = {}

        def segment(carry, d, early, method, label):
            obj = objects[d]

            def remap(s, body):
                mask = s.alive & pulse.levelset_mod.inside(body, s.x)
                moved = method(s, body)
                lost = int(jnp.sum(s.alive & ~moved.alive))
                if lost:
                    raise RuntimeError(f"lost {lost} slots at {label}")
                counts[label] = int(mask.sum())
                return moved

            return pulse.segment(
                carry,
                obj,
                key,
                first if early else first + cut,
                cut if early else tail,
                remap=remap,
            )

        nominal, t1 = segment(state, 0, True, pulse.pushed, "start")
        _, t2 = segment(nominal, 0, False, pulse.pushed, "mid")
        np.testing.assert_allclose(np.r_[t1, t2], truth, rtol=1.0e-10, atol=1.0e-12)
        assert not counts["start"] and not counts["mid"]

        def blocks(t):
            return [float(x.sum() * scale) for x in np.split(t, 3)]

        out = {}
        for h in WIDTHS:
            for d in (h, -h):
                mid, _ = segment(state, d, True, pulse.pushed, f"initial_{d}")
                for name, carry, target in (
                    ("both", mid, d),
                    ("early", mid, 0),
                    ("late", nominal, d),
                    ("opposite", mid, -d),
                ):
                    label = f"{name}_{d}"
                    _, t = segment(carry, target, False, pulse.pushed, label)
                    out[label] = blocks(t)
                    # Only the middle switch changes. Contracting switches move no particles.
                    if (name == "late" and d > 0) or (name == "early" and d < 0):
                        _, t = segment(carry, target, False, mirrored, "mirror_" + label)
                        out["mirror_" + label] = blocks(t)
                    elif name in ("early", "late"):
                        assert counts[label] == 0
                        out["mirror_" + label] = out[label]
                    if name == "both":
                        assert counts[label] == 0
        yield dict(
            seed=seed,
            seed_start=start,
            objective=sum(blocks(t2)[1:]),
            nominal=blocks(t2),
            blocks=out,
            covered=counts,
        )


def runs_adj(cfg, start, tail, seeds):
    """Read cumulative radius VJPs on the same forward, backward and tally keys."""
    cfg.update(
        order_form="wall",
        membership_band=0.0,
        hit_map=True,
        map_wall_partners=True,
        legacy_map_timing=False,
        shape_batch=1,
    )
    shape.VARIANTS.update(slope_variants())
    ensemble_backward.configure("virtual", 4, 8, "staged", gates.BASES["base"])
    fnum = (
        em.F.CASES[cfg["case"]]["fnum"]
        * cfg["fnum_scale"]
        * em.knudsen_density(cfg)
        / cfg["grid_scale"] ** 2
    )
    ref = build(cfg, "flight", cfg["dt"], fnum)
    cut = cfg["steps"] - tail
    ends = np.array([cut, cut + tail // 3, cut + 2 * tail // 3, cfg["steps"]])
    trace = []
    step = shape._gradient_step

    def watched(carry, xs, **kw):
        new, hits = step(carry, xs, **kw)
        index = xs[2] - cfg["warmup"] + 1

        def record():
            parts = (new[3][0], new[4][0], new[5], new[6], new[7], new[8][0], new[9][0])
            jax.debug.callback(
                lambda i, z: trace.append((int(i), np.array(z))),
                index,
                jnp.stack([-jnp.sum(p) for p in parts]),
                ordered=True,
            )

        jax.lax.cond(jnp.any(index == jnp.asarray(ends)), record, lambda: None)
        return new, hits

    rate = []
    original = em._volume_term

    def measured(dev, rec, grid, mesh):
        _, dv = volume_pattern(cfg, "radius", em.nominal(cfg, "radius"), geometry=(grid, mesh))
        rate.append(-np.asarray(dev.cell_collision) @ dv)
        return original(dev, rec, grid, mesh)

    with patch.object(shape, "_gradient_step", watched), patch.object(em, "_volume_term", measured):
        for seed in seeds:
            trace.clear()
            rate.clear()
            terms, info, model = em.shape_terms(
                cfg,
                jax.random.key(start + seed),
                None,
                "radius",
                32,
                cfg["timing_band"],
                (FIT,),
                reference=ref,
            )
            jax.effects_barrier()
            assert [i for i, _ in trace] == ends.tolist()
            data = np.column_stack([[z for _, z in trace], np.cumsum(rate[0])[ends - 1]])
            pieces, volume = gates.terms_row(cfg, "radius", terms, model)
            p = pieces[FIT]
            truth = [
                p[n]
                for n in (
                    "pathwise_x",
                    "pathwise_v",
                    "pathwise_tally",
                    "score",
                    "timing",
                    "silhouette",
                    "order",
                )
            ] + [volume]
            np.testing.assert_allclose(data[-1], truth, atol=1.0e-10, rtol=1.0e-8)
            bins = np.diff(data, axis=0, prepend=np.zeros((1, len(TERMS))))
            yield dict(seed=seed, seed_start=start, terms=TERMS, bins=bins.tolist(), **info)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["fd", "adj"])
    p.add_argument("--seeds", type=int, nargs=2, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", type=Path, default=gates.OUT_DIR / "slow")
    args = p.parse_args()
    cfg, start, tail = configure(args.smoke)
    args.out.mkdir(parents=True, exist_ok=True)
    a, b = args.seeds
    path = args.out / f"{args.kind}{'_smoke' if args.smoke else ''}_s{a}-{b}.jsonl"
    done = (
        {json.loads(line)["seed"] for line in path.read_text().splitlines()}
        if path.exists()
        else set()
    )
    seeds = [i for i in range(a, b) if i not in done]
    if not seeds:
        return
    run = runs_fd if args.kind == "fd" else runs_adj
    for row in run(cfg, start, tail, seeds):
        with path.open("a") as fp:
            print(
                json.dumps(
                    dict(row, steps=cfg["steps"], tail=tail, window=cfg["window"]), allow_nan=False
                ),
                file=fp,
            )
        print(args.kind, row["seed"], row["objective"], flush=True)


if __name__ == "__main__":
    main()
