"""Frozen 3D geometry checks with matched nominal captures and switched FDs."""

import argparse
import dataclasses
import json
from pathlib import Path
import time
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from examples import ensemble_mesh as em
from examples.mesh import optimize
from jax_dsmc import ensemble_backward
from jax_dsmc.mesh import levelset as ls
from pulse_fd import pushed
from level_shifts import shifts

OUT = Path("examples/mesh/results/fitgate/level")
FILES = Path(__file__).with_name("level_bodies.npz")
MODES = ("plane", "surface", "flight")
CASES = ("sphere", "drag", "ldfl")
RUNS = Path("examples/mesh/results/optimize")


DIFFUSE = {"acc": 1.0, "t_wall": 273.15, "silhouette_band": 0.03, "order_form": "guard"}
"""Fully diffuse walls as in the 2-D gates (variant_gate.DIFFUSE), with the corrections that
act on every coefficient: bounded order fit and the thin-layer source, and (2026-12-26)
the silhouette's values from the realised outcomes (``wf_band``)."""


def final_coef(tag):
    """The level set after the last iterate of the finished optimisation ``tag``."""
    history = json.loads((RUNS / tag / "history.json").read_text())
    n = len(history["rows"])
    if n < history["config"]["iterations"]:
        raise SystemExit(f"{tag} has {n} of {history['config']['iterations']} iterates")
    return np.load(RUNS / tag / f"coef_{n}.npy")


def configure(label, mode, smoke, diffuse=False):
    with np.load(FILES) as data:
        coef = data[label]
        cfg = {**em.default_config(), **json.loads(str(data["config"]))}
    cfg.update(
        objective="lift_drag" if label == "ldfl" else "drag",
        fnum_scale=2.0,
        restart_steps=0,
        hit_map=True,
        map_wall_partners=True,
        order_form="wall",
        compact_frame=True,
        level_map=mode != "plane",
        level_flight=mode == "flight",
        shape_batch=1,
    )
    if mode == "legacy":
        cfg.update(
            hit_map=False,
            map_wall_partners=False,
            order_form="fit",
            compact_frame=False,
            level_map=False,
            level_flight=False,
        )
    elif mode == "tight":
        cfg.update(level_flight=True, grazing=0.001)
    if diffuse:
        if mode in ("plane", "legacy"):
            raise ValueError("diffuse walls need the level-set hit map")
        cfg.update(DIFFUSE)
    origin, shape = ls.grid_for_box([-5.0, -2.0, -2.0], [5.0, 2.0, 2.0], 0.1)
    assert coef.shape == shape
    body = ls.LevelSet(jnp.asarray(coef), jnp.asarray(origin), 0.1, n_sample=16)
    if smoke:
        em.F.CASES[cfg["case"]] = {**em.F.CASES[cfg["case"]], "n": (20, 8, 8)}
        cfg.update(warmup=185, steps=8, window=5, timing_band=2.0, fnum_scale=32.0, a_max=64)
    return cfg, body


def directions(body):
    x = ls.knots(body).reshape((*body.coef.shape, 3))
    return {
        "expand": -jnp.ones_like(body.coef),
        "stretch": (x[..., 1] ** 2 + x[..., 2] ** 2 - 2 * x[..., 0] ** 2) / (1 + (x * x).sum(-1)),
        "bend": jnp.tanh(x[..., 1] * 2) * jnp.tanh(x[..., 0] * 2),
    }


def adj(cfg, body, key, final=False):
    variant = "wf_weight_along" if cfg["hit_map"] else "along_pool_plane"
    names = (variant,)
    if cfg["acc"]:
        variant = "wf_band"
        names = ("wf_arrival", variant)
    elif cfg.get("next_hit"):
        variant = "wf_flight"
        names = ("wf_weight_along", variant)
    if final:  # the paper's adjoint alone
        variant = names[0]
        names = (variant,)
    terms, info, setup = em.shape_terms(cfg, key, body, "radius", 32, cfg["timing_band"], names)
    t = terms[variant]
    grad = optimize.seed_gradient(t, setup["volume"])
    bad = {k: int((~np.isfinite(np.asarray(v.pathwise_x))).sum()) for k, v in terms.items()}
    if info["stuck"] or not np.isfinite(grad).all():
        raise RuntimeError(f"rejected: {info['stuck']} stuck particles, non-finite slopes {bad}")
    weights = {**directions(body), **shifts(np.asarray(body.coef), body.h)}
    values = {k: float(jnp.sum(grad * w)) for k, w in weights.items()}
    parts = {
        k: {
            n: float(jnp.sum(w * a))
            for n, a in (
                ("x", t.pathwise_x),
                ("v", t.pathwise_v),
                ("order", t.order),
                ("tally", t.pathwise_tally),
                ("timing", t.timing),
                ("score", t.score),
                ("silhouette", t.silhouette),
                ("volume", setup["volume"]),
            )
        }
        for k, w in weights.items()
    }
    for name, v in values.items():
        np.testing.assert_allclose(v, sum(parts[name].values()), atol=1e-9, rtol=1e-8)
    # paired alternatives: the change each correction makes on the same trajectories
    changes = {}
    if variant == "wf_flight":
        plain = terms["wf_weight_along"]
        for k, w in weights.items():
            changes[k] = {
                "next_hit": float(jnp.sum(w * (t.pathwise_x - plain.pathwise_x)))
                + float(jnp.sum(w * (t.pathwise_v - plain.pathwise_v)))
            }
    if cfg["acc"]:
        plain = terms["wf_arrival"]  # the fitted silhouette, on the same trajectories
        for k, w in weights.items():
            changes[k] = {
                "band": float(jnp.sum(w * (t.silhouette - plain.silhouette))),
                "guard": float(jnp.sum(w * (t.order - t.order_alt))),
            }
    return dict(
        **info, values=values, parts=parts, changes=changes, variant=variant,
        grazing=cfg["grazing"],
    ), np.asarray(grad)  # fmt: skip


def remap_majorants(old, new, state):
    """Transfer NTC bounds by Cartesian parent when split regions change."""
    assert tuple(old.n) == tuple(new.n)
    if not old.n_sub and not new.n_sub:
        return state
    if np.array_equal(old.split_of, new.split_of) and np.array_equal(
        old.split_table, new.split_table
    ):
        return state
    if np.any(np.asarray(state.remainder)):
        raise ValueError("split-cell transfer requires stochastic rounding")
    n = int(np.prod(old.n))
    parent = state.vremax[:n]
    if old.n_sub:
        extra = jnp.where(old.volume[n:, None, None] > 0, state.vremax[n:], 0)
        parent = parent.at[old.sub_parent].max(extra)
    bound = jnp.concatenate((parent, parent[new.sub_parent])) if new.n_sub else parent
    return dataclasses.replace(state, vremax=bound, remainder=jnp.zeros_like(bound))


def fd(cfg, body, key, shift=False):
    # A single nominal warmup. Preserve the Cartesian collision state and push
    # newly covered particles onto the perturbed surface at the capture boundary.
    initial = []
    original = em._warm_up
    layouts = []
    stuck = []

    def save(*args):
        out = original(*args)
        initial.append(out[0])
        layouts.append(args[3][0])
        return out

    def objective(b):
        _, _, diag, _, t, setup = em.forward(cfg, "radius", 1.0, key, False, b)
        em._check(diag)
        stuck.append(int(diag.surface_stuck.sum()))
        scale = float(setup["params"].fnum[0]) / (cfg["window"] * cfg["dt"])
        return em.objective_value(cfg, t, 3, scale)

    with patch.object(em, "_warm_up", save):
        nominal = objective(body)
    ((state, cstate),) = initial

    def restart(cfg, fresh, collision, common, static, *args):
        mesh = common[-1]
        new = pushed(state, mesh.body)
        # Continue Newton only if the first two steps left particles covered.
        for _ in range(2):
            if int(new.alive.sum()) == int(state.alive.sum()):
                break
            new = pushed(dataclasses.replace(new, alive=state.alive), mesh.body)
        assert int(new.alive.sum()) == int(state.alive.sum())
        assert bool((~new.alive | jnp.isfinite(new.x).all(axis=1)).all())
        layouts.append(common[0])
        adapted = remap_majorants(layouts[0], common[0], cstate)
        assert adapted.vremax.shape == collision.vremax.shape
        return (new, adapted), static, []

    values = {}
    endpoints = {}
    with patch.object(em, "_warm_up", restart):
        weights = shifts(np.asarray(body.coef), body.h) if shift else directions(body)
        for name, w in weights.items():
            for h in (0.02, 0.01):
                pair = [
                    objective(dataclasses.replace(body, coef=body.coef + d * w)) for d in (h, -h)
                ]
                values[f"{name}_{h}"] = (pair[0] - pair[1]) / (2 * h)
                endpoints[f"{name}_{h}"] = pair
                print(name, h, pair, flush=True)
    return dict(
        objective=nominal,
        values=values,
        endpoints=endpoints,
        stuck=stuck,
        bounce_limit=em.F.K_BOUNCE,
        split_cells=[int(grid.split_table.shape[0]) for grid in layouts],
    )


def run(args):
    cfg, body = configure(args.case, args.mode, args.smoke, args.diffuse)
    if args.run:  # the final body of an optimisation instead of the frozen one
        coef = final_coef(args.run)
        assert coef.shape == body.coef.shape
        body = dataclasses.replace(body, coef=jnp.asarray(coef))
    if args.final:
        cfg["flight_weight"] = "distance"
    basis = ensemble_backward.CELL_BASIS + (":pool1" if args.pooled else "")
    if args.next_hit:
        if args.mode != "flight" or args.diffuse:
            raise SystemExit("--next-hit is for the specular flight adjoint")
        # the body's length: a shorter reach loses part of the nose's rebounds (nose_reach.py)
        cfg.update(next_hit=True, slope_reach=3.2)
    ensemble_backward.configure("virtual", 4, 8, "staged", basis)
    prefix = f"{args.run or args.case}_{args.mode}" + ("_diffuse" if args.diffuse else "")
    if args.fnum and not args.smoke:
        cfg["fnum_scale"] = args.fnum
    folder = f"density_f{args.fnum:g}" if args.fnum else "study"
    folder = ("smoke" if args.smoke else folder) + ("_pool1" if args.pooled else "")
    folder += "_next" if args.next_hit else ""
    dest = args.out / folder
    dest.mkdir(parents=True, exist_ok=True)
    failed = []
    for seed in range(*args.seeds):
        path = dest / f"{prefix}_{seed}.json"
        if path.exists():
            continue
        key = jax.random.key(seed + 32)
        start = time.perf_counter()
        if args.mode in ("fd", "shift"):
            with patch.object(em.F, "K_BOUNCE", args.bounces):
                row = fd(cfg, body, key, args.mode == "shift")
            if any(row["stuck"]):
                print("REJECTED stuck particles", seed, row["stuck"], flush=True)
                failed.append(seed)
                path = dest / "rejected" / path.name
                path.parent.mkdir(exist_ok=True)
        else:
            row, g = adj(cfg, body, key, args.final)
            np.save(path.with_suffix(".npy"), g)
        stats = jax.devices()[0].memory_stats() or {}
        row.update(
            seed=seed,
            case=args.case,
            mode=args.mode,
            seconds=time.perf_counter() - start,
            peak_bytes=stats.get("peak_bytes_in_use"),
            steps=cfg["steps"],
            fnum_scale=cfg["fnum_scale"],
            backward_basis=basis,
        )
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, allow_nan=False, indent=2))
        tmp.replace(path)
        print(prefix, seed, row["objective"], row["values"], row["seconds"], flush=True)

    if failed:
        raise RuntimeError(f"Rejected FD histories {failed}, see rejected/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=CASES)
    parser.add_argument("mode", choices=(*MODES, "fd", "shift", "legacy", "tight"))
    parser.add_argument("--seeds", type=int, nargs=2, required=True)
    parser.add_argument("--bounces", type=int, default=em.F.K_BOUNCE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--fnum", type=float, help="fnum_scale instead of 2 (~16 / fnum particles per free cell)"
    )
    parser.add_argument(
        "--pooled",
        action="store_true",
        help="collision backward fitted over the 27-cell block instead of the cell alone",
    )
    parser.add_argument(
        "--next-hit",
        action="store_true",
        help="wall slope with the next ballistic hit exact, beside the plain one",
    )
    parser.add_argument("--diffuse", action="store_true", help="fully diffuse 273 K wall")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--final", action="store_true", help="the paper's adjoint alone")
    parser.add_argument("--run", help="tag of a finished optimisation: its last body, not CASE's")
    run(parser.parse_args())
