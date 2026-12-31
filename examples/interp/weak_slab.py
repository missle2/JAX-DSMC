"""Collision-increment methods on small flows between two plates and in a 0-D gas.

    python3 -m examples.interp.weak_slab --case couette --methods main exact ... --seeds 64

The forward is main's (``examples/gradient_convergence.couette_run``: unit gap, unit mass and
``k_B``, diffuse plates with accommodation 0.8 moving at -+ speed).  Two objectives are carried at
once, each a mean over the last ``window`` steps: the energy ``<v_y^2>`` and the momentum
given to the right plate.  Four derivatives per objective, all from one backward: plate speed,
left plate temperature, accommodation (scores of the re-emission times the carried value) and
``log(diameter)`` (cell sums of the collision increments, as in the shape gradient's volume term).
Reference: central differences of the forward over many seeds (``--fd``).
"""

import argparse
import functools
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from examples import ensemble_couette, gradient_convergence
from examples.interp import weak_backward
from jax_dsmc import ensemble_device, shape
from jax_dsmc.boundary import BC, Faces
from jax_dsmc.simulate import post_collision_v

BASIS = "cell:cubicv:adapt1.5:guard32:align0.9:both"
CONTROLS = ("speed", "temperature_left", "accommodation", "diameter")
OBJECTIVES = ("energy", "shear")
M = weak_backward.Method
# name: (method or None for main, substeps, partners, basis)
METHODS = {
    "main": (None, 4, 8, BASIS),
    "main_s8k32": (None, 8, 32, BASIS),
    "main_s1": (None, 1, 8, BASIS),
    "main_s2": (None, 2, 8, BASIS),
    "shared": (M(pairs="sampled"), 4, 8, BASIS),
    "shared_k4": (M(pairs="sampled"), 4, 4, BASIS),
    "shared_strang2": (M(pairs="sampled", steps="strang"), 2, 8, BASIS),
    "ens": (M(pairs="sampled", shared=False, ensemble="runs"), 4, 8, BASIS),
    "ens_field": (M(pairs="sampled", shared=False, ensemble="runs"), 4, 8, BASIS),
    "main_field": (None, 4, 8, BASIS),
    "ens_exact": (M(ensemble="runs"), 4, 8, BASIS),
    "exact_g1": (M(guard=1.0), 4, 8, BASIS),
    "near_g1": (M(guard=1.0, near="sampled"), 4, 8, BASIS),
    "near_strang1": (M(steps="strang", near="sampled"), 1, 8, BASIS),
    "near_strang2": (M(steps="strang", near="sampled"), 2, 8, BASIS),
    "main_k2": (None, 4, 2, BASIS),
    "main_a4": (None, 4, 8, BASIS.replace("adapt1.5", "adapt4")),
    "main_g4": (None, 4, 8, BASIS.replace("guard32", "guard4")),
    "main_quad": (None, 4, 8, BASIS.replace("cubicv", "quad")),
    "ens_near1": (M(ensemble="runs", near="sampled", steps="strang"), 1, 8, BASIS),
    "ens_near2": (M(ensemble="runs", near="sampled", steps="strang"), 2, 8, BASIS),
    "main_reset": (M(pairs="sampled", shared=False, reset=True), 4, 8, BASIS),
    "near_strang2_reset": (M(steps="strang", near="sampled", reset=True), 2, 8, BASIS),
    "main_rb": (None, 4, 8, BASIS + ":rb"),
    "exact": (M(), 4, 8, BASIS),
    "exact_noguard": (M(guard=0.0), 4, 8, BASIS),
    "exact_near": (M(near="sampled"), 4, 8, BASIS),
    "exact_reset": (M(reset=True), 4, 8, BASIS),
    "strang1": (M(steps="strang"), 1, 8, BASIS),
    "strang2": (M(steps="strang"), 2, 8, BASIS),
    "strang2_reset": (M(steps="strang", reset=True), 2, 8, BASIS),
}


def controls(d):
    base = {**gradient_convergence.COUETTE_CONTROLS, "diameter": d["diameter"], "speed": d["speed"]}
    return {k: jnp.float64(v) for k, v in base.items()}


def forward(t, key, d, capture):
    return gradient_convergence.couette_run(
        t, key, d["particles"], d["cells"], d["steps"], d["attempts"], d["dt"], 0.0, "certified",
        "paper", capture=capture, emit_surface=True,
    )  # fmt: skip


def rewards(state0, rec, d):
    """``(phi_step f64[M, N, 2], hit f64[M, K, N, 2], v_post)``."""
    v_post = post_collision_v(rec)
    on = (jnp.arange(d["steps"]) >= d["steps"] - d["window"])[:, None]
    scale = 1.0 / (d["particles"] * d["window"])
    energy = jnp.where(on, v_post[..., 1] ** 2, 0.0) * scale
    phi = jnp.stack((energy, jnp.zeros_like(energy)), axis=-1)
    v_in = jnp.concatenate((state0.v[None], v_post[:-1]))
    hits = []
    for b in range(rec.walls.face.shape[1]):
        at = rec.walls.face[:, b] >= 0
        v_out = jnp.where(at[..., None], rec.walls.v_out[:, b], v_in)
        gave = jnp.where((rec.walls.face[:, b] == 1) & on, v_in[..., 1] - v_out[..., 1], 0.0)
        hits.append(jnp.stack((jnp.zeros_like(gave), gave * scale), axis=-1))
        v_in = v_out
    return phi, jnp.stack(hits, axis=1), v_post


def _log_kernel(c, name, v_out, diffuse, face, t):
    t = {**t, name: t[name] * c}
    wall = gradient_convergence.couette_walls(t)
    return ensemble_couette.log_wall_kernel(v_out, diffuse, face, wall, ensemble_couette.MASS)


def wall_scores(name, rec, t):
    """``d log(re-emission density) / d log(control)`` ``f64[M, K, N]``."""
    one = functools.partial(jax.grad(_log_kernel), 1.0, name, t=t)
    at = rec.walls.face >= 0
    v_out = jnp.where(at[..., None], rec.walls.v_out, jnp.ones(3))
    v_out = jnp.where((rec.walls.face == 1)[..., None], v_out, v_out)
    face = jnp.maximum(rec.walls.face, 0)
    flat = jax.vmap(one)(v_out.reshape(-1, 3), rec.walls.diffuse.ravel(), face.ravel())
    return jnp.where(at, flat.reshape(at.shape), 0.0)


def smooth(lam, rec, normals, grid, scale, basis, d, axis):
    """Every slot's fitted value after each move instead of its carried one."""
    one = functools.partial(_smooth_step, grid=grid, scale=scale, basis=basis, d=d, axis=axis)
    return jax.lax.map(one, (lam, rec.x, rec.v, normals))


def _smooth_step(xs, grid, scale, basis, d, axis):
    lam, x, v, normals = xs
    alive = jnp.ones(d["particles"], bool)
    ids, valid, cell, rank, _ = ensemble_device.cell_nodes(x, alive, grid, d["npc_max"])
    split = ensemble_device._split_context(normals, ids, valid, basis)
    common = {
        "x": x, "ids": ids, "valid": valid, "cell": cell, "rank": rank, "alive": alive,
        "scale": scale, "k": 32, "basis": basis, "chunk": 4096, "normals": normals.astype(float),
        "grid": grid, "split": split, "fallback": 0, "dist": None, "hit": None, "reference": None,
    }  # fmt: skip
    field, _ = weak_backward._fit(lam, v, common, M(ensemble=axis))
    return weak_backward._ask(field, None, v, common)


def capture(key, d):
    """One forward with everything the backward reads."""
    state0, out, diag, rec, grid, _ = forward(controls(d), key, d, True)
    phi, hit, _ = rewards(state0, rec, d)
    normals = shape.local_normals(rec, grid, None, Faces.uniform(BC.DIFFUSE, 1))
    return state0, out, diag, rec, grid, phi, hit, normals


def gradient(run, back_key, d, substeps, partners, basis, field_scores=None):
    """One seed: ``(J[2], gradient[4, 2], largest |lam| ratio, counts)`` of a :func:`capture`."""
    state0, out, diag, rec, grid, phi, hit, normals = run
    t = controls(d)
    scale = jnp.array([1.0 / d["cells"], 1.0, 1.0, 1.0])
    dev = ensemble_device.backward_virtual(
        rec, state0.alive, out, jnp.zeros((d["particles"], 2)), grid, scale,
        ensemble_couette._species_of(t), back_key, d["npc_max"], 32, basis, 4096, substeps,
        partners, "staged", phi_step=phi, hit_reward=hit, normals=normals, collision_out=2,
    )  # fmt: skip
    # a hit's score is weighted by the value after the move plus this and later hits' rewards
    later = jnp.flip(jnp.cumsum(jnp.flip(hit, 1), axis=1), 1)
    lam = dev.lam
    if field_scores is not None:
        lam = smooth(lam, rec, normals, grid, scale, basis, d, field_scores)
    to_go = lam[:, None] + later
    grads = [jnp.einsum("mkn,mknr->r", wall_scores(name, rec, t), to_go) for name in CONTROLS[:3]]
    grads.append(2.0 * jnp.sum(dev.cell_collision, axis=(0, 1)))
    value = jnp.sum(phi, axis=(0, 1)) + jnp.sum(hit, axis=(0, 1, 2))
    growth = jnp.max(jnp.abs(dev.lam)) * d["particles"]
    occupancy = jnp.max(jax.vmap(functools.partial(_fullest, cells=d["cells"]))(rec.x))
    bad = diag.attempts_clipped.sum() + (occupancy > d["npc_max"])
    return value, jnp.stack(grads), growth, bad


def _fullest(x, cells):
    c = jnp.clip((x[:, 0] * cells).astype(jnp.int32), 0, cells - 1)
    return jnp.max(jnp.zeros(cells, jnp.int32).at[c].add(1))


def objective(key, factors, d):
    """``J[2]`` of a forward with the controls :data:`CONTROLS` times ``factors``."""
    t = controls(d)
    t = {**t, **{name: t[name] * factors[i] for i, name in enumerate(CONTROLS)}}
    state0, _, _, rec, _, _ = forward(t, key, d, True)
    phi, hit, _ = rewards(state0, rec, d)
    return jnp.sum(phi, axis=(0, 1)) + jnp.sum(hit, axis=(0, 1, 2))


CASES = {
    # Kn = 0.225 / diameter^2; collisions per particle and step ~ 7 dt diameter^2
    "couette": {
        "particles": 320,
        "cells": 8,
        "steps": 80,
        "window": 30,
        "attempts": 64,
        "dt": 0.04,
        "npc_max": 80,
        "diameter": 0.7,
        "speed": 1.0,
    },
    "couette_fast": {
        "particles": 320,
        "cells": 8,
        "steps": 80,
        "window": 30,
        "attempts": 192,
        "dt": 0.02,
        "npc_max": 128,
        "diameter": 0.9,
        "speed": 3.0,
    },
    "couette_sparse": {
        "particles": 120,
        "cells": 8,
        "steps": 80,
        "window": 30,
        "attempts": 64,
        "dt": 0.04,
        "npc_max": 48,
        "diameter": 0.7,
        "speed": 1.0,
    },
    "couette_dense": {
        "particles": 1600,
        "cells": 8,
        "steps": 80,
        "window": 30,
        "attempts": 256,
        "dt": 0.04,
        "npc_max": 300,
        "diameter": 0.7,
        "speed": 1.0,
    },
}


def run_method(name, d, runs, back_keys):
    """``runs``: batches of :func:`capture`; ``back_keys`` one key per seed."""
    method, substeps, partners, basis = METHODS[name]
    scores = {"ens_field": "runs", "main_field": ""}.get(name)
    batch, out, times = len(back_keys) // len(runs), [], [time.time()]
    with weak_backward.use(method):
        f = jax.jit(jax.vmap(functools.partial(
            gradient, d=d, substeps=substeps, partners=partners, basis=basis,
            field_scores=scores), axis_name="runs"))  # fmt: skip
        for i, run in enumerate(runs):
            out.append(jax.device_get(f(run, back_keys[i * batch : (i + 1) * batch])))
            times.append(time.time())
    value, grad, growth, bad = (np.concatenate(a) for a in zip(*out, strict=True))
    step = np.diff(times)
    per_seed = np.min(step) / batch
    return {"value": value, "grad": grad, "growth": growth, "bad": int(bad.sum()),
            "compile": step[0] - per_seed * batch, "per_seed": per_seed}  # fmt: skip


def finite_differences(d, seeds, h, batch, path, start=100000):
    """Paired central differences of ``d J / d log(control)``; the rows ``[seeds, 4, 2]`` go to
    ``path`` as they come, so a run that is stopped keeps what it has."""
    shift = jnp.concatenate((jnp.eye(4), -jnp.eye(4))) * h
    one = jax.vmap(functools.partial(objective, d=d), in_axes=(None, 0))
    f = jax.jit(jax.vmap(one, in_axes=(0, None)))
    rows = []
    for i in range(0, seeds, batch):
        keys = jax.vmap(jax.random.key)(jnp.arange(start + i, start + i + batch))
        j = np.asarray(f(keys, 1.0 + shift))
        rows.append((j[:, :4] - j[:, 4:]) / (2 * h))
        if len(rows) % 8 == 0 or i + batch >= seeds:
            np.save(path, np.concatenate(rows))
    rows = np.concatenate(rows)
    return rows.mean(0), rows.std(0, ddof=1) / len(rows) ** 0.5


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", default="couette", choices=list(CASES))
    p.add_argument("--methods", nargs="*", default=["main", "exact"], choices=list(METHODS))
    p.add_argument("--seeds", type=int, default=64)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--repeat", action="store_true", help="also a second backward key per seed")
    p.add_argument("--fd", type=int, default=0, help="seeds of the finite differences")
    p.add_argument("--fd-step", type=float, default=0.05)
    p.add_argument("--set", nargs="*", default=[], help="name=value overrides of the case")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    d = dict(CASES[a.case])
    for s in a.set:
        k, v = s.split("=")
        d[k] = type(d[k])(float(v))
    a.out.mkdir(parents=True, exist_ok=True)
    tag = "_".join([a.case, *a.set])
    if a.fd:
        t0 = time.time()
        mean, se = finite_differences(
            d, a.fd, a.fd_step, max(a.batch // 4, 1), a.out / f"{tag}_fd{a.fd_step:g}.npy"
        )
        print("fd", time.time() - t0, "s\n", mean, "\n", se, flush=True)
    seeds = jnp.arange(a.seed_start, a.seed_start + a.seeds)
    keys = jax.vmap(jax.random.key)(seeds)
    if a.methods:
        f = jax.jit(jax.vmap(functools.partial(capture, d=d)))
        runs = [f(keys[i : i + a.batch]) for i in range(0, a.seeds, a.batch)]
    for name in a.methods:
        for rep in range(2 if a.repeat else 1):
            back = jax.vmap(jax.random.key)(seeds + 10**6 * (rep + 1))
            r = run_method(name, d, runs, back)
            np.savez(a.out / f"{tag}_{name}_b{rep}_s{a.seed_start}.npz", **r, d=json.dumps(d))
            g = r["grad"]
            print(name, rep, f"compile {r['compile']:.0f}s per seed {r['per_seed']:.3f}s bad "
                  f"{r['bad']} growth {np.median(r['growth']):.3g} {r['growth'].max():.3g}")  # fmt: skip
            print("  mean", np.array2string(g.mean(0), precision=4).replace("\n", ""))
            print("  sd  ", np.array2string(g.std(0, ddof=1), precision=4).replace("\n", ""),
                  flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
