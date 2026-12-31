"""Prepare the disk cases of the interpolant test from the particle dumps (once; laptop).

    cd /tmp/chem/main_snap && PYTHONPATH=.:scratch/fitgate python3 -m examples.interp.prepare_disk \\
        cut --gate c03_diff_m2 --seeds 0 8        # numpy: a few steps of each dump, and the grid
    ... prepare_disk train --gate c03_diff_m2     # GPU: the known value

Writes ``CACHE/<gate>_s<seed>.npz``, ``CACHE/<gate>_grid.npz`` and ``CACHE/<gate>_net.npz``.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from examples.interp import bench, disk

jax.config.update("jax_enable_x64", True)
DUMPS = Path(os.environ.get("FITLAB_DUMPS", "/mnt/c/fitlab_incoming"))
FIRST, LAST = 138, 163  # captured steps kept: mid-window, 137 and more steps before its end


def cut(gate, seeds):
    for s in seeds:
        out = disk.CACHE / f"{gate}_s{s}.npz"
        if out.exists():
            continue
        kept = {}
        with np.load(DUMPS / f"{gate}_s{s}.npz") as z:
            for kind, names in (("node", ("step", "slot", "x", "v", "lam", "coll")),
                                ("hit", ("step", "slot", "v_pre", "normal"))):  # fmt: skip
                step = z[f"{kind}_step"]
                m = (step >= FIRST) & (step < LAST)
                for k in names:
                    kept[f"{kind}_{k}"] = z[f"{kind}_{k}"][m]
        disk.CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(out, **kept)
        print(out, {k: (v.shape, v.dtype) for k, v in kept.items()}, flush=True)


def grid_file(gate, objective):
    """Gas volumes, particle weight and main's own volume patterns of the case."""
    import cell_rate  # noqa: PLC0415 (scratch/fitgate, only needed here)
    import variant_gate  # noqa: PLC0415

    from examples import ensemble_mesh as EM  # noqa: PLC0415

    cfg = variant_gate.reference_config(gate)[0]
    grid, mesh, _, params, *_ = EM.build(cfg, "radius", float(EM.nominal(cfg, "radius")), 1)
    patterns, _ = cell_rate.patterns(grid, mesh)
    if objective is None:
        objective = json.loads((DUMPS / f"{gate}_s0.json").read_text())["objective"]
    np.savez(
        disk.CACHE / f"{gate}_grid.npz", volume=np.asarray(grid.volume), fnum=float(params.fnum[0]),
        dt=float(params.dt), t_wall=cfg["t_wall"], stream=float(EM.stream_speed(cfg)),
        window=cfg["window"], objective=objective,
        **{f"pattern_{k}": v for k, v in patterns.items()},
    )  # fmt: skip
    print(gate, "grid", float(params.fnum[0]), objective, flush=True)


def make(gate, dump, seeds, warmup, coarse, steps=16):
    """A case without a dump: a short forward of our own (GPU).  Its known value is the network of
    ``dump`` (same wall, another Mach number) in units of its own impulse; the noise of the carried
    values has the relative size of ``dump``'s.  ``coarse``: that many times fewer particles."""
    import variant_gate  # noqa: PLC0415

    from examples import ensemble_mesh as EM  # noqa: PLC0415
    from jax_dsmc.ensemble_device import step_v_post  # noqa: PLC0415

    cfg = variant_gate.reference_config(gate)[0]
    run = {**cfg, "warmup": warmup, "steps": steps, "window": 1, "timing_band": 1.0}
    run["fnum_scale"] *= coarse
    data = dict(disk.grid_data(gate))
    if "coarse" not in data:
        np.savez(
            disk.CACHE / f"{gate}_grid.npz",
            **data | {"fnum": data["fnum"] * coarse, "coarse": coarse},
        )
        disk.grid_data.cache_clear()
    p0 = float(EM.nominal(cfg, "radius"))
    for s in seeds:
        if (disk.CACHE / f"{gate}_s{s}.npz").exists():
            continue
        rec = EM.forward(run, "radius", p0, jax.random.key(9000 + s), True)[3]
        kept = {k: [] for k in ("node_step", "node_slot", "node_x", "node_v", "hit_step",
                                "hit_slot", "hit_v_pre", "hit_normal")}  # fmt: skip
        for k in range(1, steps):
            now, last = (jax.tree.map(functools.partial(_take, k=i), rec) for i in (k, k - 1))
            _keep_step(kept, k, now, np.asarray(last.x), np.asarray(step_v_post(last)), last.alive,
                       float(disk.grid_data(gate)["dt"]))  # fmt: skip
        np.savez(disk.CACHE / f"{gate}_s{s}.npz", **{k: np.concatenate(v) for k, v in kept.items()})
        print(gate, s, {k: len(v[-1]) for k, v in kept.items()}, flush=True)
    here, there = disk.context(gate), disk.context(dump)
    ratio = (
        float(here.push[0, 0, 0, 0] / there.push[0, 0, 0, 0])
        * disk.stream(gate)
        / disk.stream(dump)
    )
    with np.load(disk.CACHE / f"{dump}_net.npz") as z:
        parts = {k: z[k] for k in z.files}
    parts["scale"] = parts["scale"] * ratio
    np.savez(disk.CACHE / f"{gate}_net.npz", **parts)


def _take(a, k):
    return a[k]


def _keep_step(kept, k, now, x0, v0, alive0, dt):
    x, v, alive = np.asarray(now.x), np.asarray(now.v), np.asarray(now.alive)
    near = np.flatnonzero(alive & (np.linalg.norm(x - disk.CENTRE, axis=1) < disk.RADIUS + 0.61))
    t, n = bench.Disk(jnp.asarray(disk.CENTRE), jnp.asarray(disk.RADIUS)).hit(
        jnp.asarray(x0), jnp.asarray(v0)
    )
    old = np.asarray(alive0) & (np.asarray(now.born_face) < 0) & alive
    hit = np.flatnonzero((np.asarray(t) < dt) & old)
    for name, val in (("node_step", np.full(len(near), k)), ("node_slot", near), ("node_x", x[near]),
                      ("node_v", v[near]), ("hit_step", np.full(len(hit), k)), ("hit_slot", hit),
                      ("hit_v_pre", v0[hit]), ("hit_normal", np.asarray(n)[hit])):  # fmt: skip
        kept[name].append(val)


# ---- the known value ----------------------------------------------------------------------------
def fresh(key, sizes):
    out = []
    for i, k in enumerate(jax.random.split(key, len(sizes) - 1)):
        w = jax.random.normal(k, (sizes[i], sizes[i + 1]), jnp.float32) / sizes[i] ** 0.5
        out.append((w, jnp.zeros(sizes[i + 1], jnp.float32)))
    return out


def loss(params, x, v, y, c, m, inputs, noise):
    """Misfit of the values and, for states that miss the disk, of their change along the flight,
    ``v . dF/dx = -C / dt`` (main's known_wall.py: values alone leave the slope at the wall several
    times too steep), each over its own scatter."""
    q, dq = jax.jvp(functools.partial(_missing, params[1], v=v, inputs=inputs), (x,), (v[:, :2],))
    hit = disk.net(params[0], inputs(x, v))
    miss = jnp.where(m, 0.0, ((dq + c) / noise) ** 2)
    return jnp.mean((jnp.where(m, hit, q) - y) ** 2) + jnp.mean(miss)


def _missing(params, x, v, inputs):
    return disk.net(params, inputs(x, v))


def _adam(carry, i, data, inputs, noise, key, steps, size):
    params, a, b = carry
    q = jax.random.randint(jax.random.fold_in(key, i), (size,), 0, len(data[0]))
    batch = [d[q] for d in data]
    val, g = jax.value_and_grad(loss)(params, *batch, inputs, noise)
    a = jax.tree.map(functools.partial(_mix, rate=0.1, power=1), a, g)
    b = jax.tree.map(functools.partial(_mix, rate=0.001, power=2), b, g)
    t, lr = i + 1.0, 2e-3 * 0.5 * (1 + jnp.cos(jnp.pi * i / steps))
    step = functools.partial(_update, lr=lr, t=t)
    return (jax.tree.map(step, params, a, b), a, b), val


def _mix(old, new, rate, power):
    return (1 - rate) * old + rate * new**power


def _update(p, a, b, lr, t):
    change = lr * a / (1 - 0.9**t) / (jnp.sqrt(b / (1 - 0.999**t)) + 1e-8)
    return p - change.astype(p.dtype)


@functools.partial(jax.jit, static_argnames=("steps", "size", "inputs"))
def train(params, data, inputs, noise, key, steps, size):
    zero = jax.tree.map(jnp.zeros_like, params)
    body = functools.partial(_adam, data=data, inputs=inputs, noise=noise, key=key, steps=steps,
                             size=size)  # fmt: skip
    (params, _, _), vals = jax.lax.scan(body, (params, zero, zero), jnp.arange(steps))
    return params, vals


def learn(gate, seeds, steps):
    """The dumps' values minus the reward of the next free-flight hit (without main's cut-off),
    fitted by one network for states whose ray meets the disk and one for the others."""
    ctx = disk.context(gate)
    parts = []
    for s in seeds:
        with np.load(disk.CACHE / f"{gate}_s{s}.npz") as z:
            keep = np.random.default_rng(s).random(len(z["node_lam"])) < 3e5 / len(z["node_lam"])
            parts.append([z[f"node_{k}"][keep] for k in ("x", "v", "lam", "coll")])
    x, v, y, c = (jnp.asarray(np.concatenate(q), jnp.float64) for q in zip(*parts, strict=True))
    y = y - disk.ballistic(ctx, x, v)
    scale = float(jnp.std(y))
    inputs = functools.partial(
        disk.features, thermal=float(ctx.law.thermal), speed=disk.stream(gate)
    )
    c = (c / (scale * float(ctx.dt))).astype(jnp.float32)
    noise = float(jnp.std(c)) / 0.8  # the values' own scatter is about 0.8 in these units
    meets = jnp.isfinite(ctx.wall.hit(x, v)[0])
    k = jax.random.split(jax.random.key(0), 3)
    sizes = (inputs(x[:2], v[:2]).shape[1], 96, 96, 96, 1)
    data = (x, v, (y / scale).astype(jnp.float32), c, meets)
    params, vals = train([fresh(k[0], sizes), fresh(k[1], sizes)], data, inputs, noise, k[2], steps,
                         4096)  # fmt: skip
    flat = {f"p{i}_{j}_{n}": np.asarray(w) for i, part in enumerate(params)
            for j, layer in enumerate(part) for n, w in zip("wb", layer, strict=True)}  # fmt: skip
    np.savez(disk.CACHE / f"{gate}_net.npz", scale=scale, **flat)
    first, last = float(vals[:50].mean()), float(vals[-500:].mean())
    print(f"{gate}: {len(y)} values, sd {scale:.3g}, misfit {first:.3f} -> {last:.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=("cut", "grid", "train", "make"))
    ap.add_argument("--gate", required=True)
    ap.add_argument("--seeds", type=int, nargs=2, default=(0, 8))
    ap.add_argument("--dump", help="make: the dump whose network is used")
    ap.add_argument("--objective", type=float, help="grid: drag, if there is no dump")
    ap.add_argument("--steps", type=int, default=12000, help="training steps, or make's warm-up")
    ap.add_argument("--coarse", type=float, default=1.0, help="make: thinner forward")
    a = ap.parse_args()
    disk.CACHE.mkdir(parents=True, exist_ok=True)
    if a.what == "cut":
        cut(a.gate, range(*a.seeds))
    elif a.what == "make":
        make(a.gate, a.dump, range(*a.seeds), a.steps, a.coarse)
    elif a.what == "grid":
        grid_file(a.gate, a.objective)
    else:
        learn(a.gate, range(*a.seeds), a.steps)


if __name__ == "__main__":
    main()
