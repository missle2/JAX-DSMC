"""Small paired mapped-flight diagnostics on the disk. Isolated process only."""

import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

import jax
import jax.numpy as j
import numpy as np
from reference_gate import em, gates, build, slope_variants, shape, ensemble_backward
from jax_dsmc import ensemble_device as dev, cell_fit
from reference_report import totals
import order_probe
from signed_order import CONTROLS

BASE = "wf_weight_along"
MARK = ":slope32.0:"
CHUNK = dev._chunk_query


def chunk(args, **kw):
    if MARK not in kw["basis"]:
        return CHUNK(args, **kw)
    # Rotate the framed query velocity back using the two versions of the
    # same direction passed into the plane and velocity filters.
    _, x, v, rotated, _, normal = args
    lab = shape.min_rotate(rotated, normal, v)
    d = j.stack([-lab[:, 1], lab[:, 0]], 1) / j.maximum(
        j.linalg.norm(lab[:, :2], axis=1, keepdims=True), 1e-12
    )
    r = x - 5.0
    turn = (d[:, 1] * r[:, 0] - d[:, 0] * r[:, 1]) / j.maximum((r * r).sum(1), 1e-12)
    direction = j.column_stack([d, v[:, 1] * turn, -v[:, 0] * turn, 0 * turn])
    scale = kw["scale"]
    direction *= scale[0] / scale
    guard = cell_fit._guard_level

    def contracted(*a, jac, **k):
        return guard(*a, jac=(jac * direction[:, None, :]).sum(-1, keepdims=True), **k)

    with patch.object(cell_fit, "_guard_level", contracted):
        return CHUNK(args, **kw)


WALL = shape.order_jump_wall
WALL_DATA = []
SLOT_DATA = []


def wall(events, survivors, *a, **kw):
    jump, co, hits = WALL(events, survivors, *a, **kw)
    split = shape.as_split(events)
    ids, _ = shape.lane_slots((split.head.face[0] >= 4) & survivors, split.slot.shape[0])
    jax.debug.callback(
        lambda i, y: WALL_DATA.append(np.asarray(y)[np.asarray(i) >= 0].copy()),
        ids,
        j.column_stack([co[ids], co[ids] + jump[ids]]),
        ordered=True,
    )
    return jump, co, hits


def observe(events, survivors, rec, coll, *a):
    split = shape.as_split(events)
    h = split.head
    ids, _ = shape.lane_slots((h.face[0] >= 4) & survivors, split.slot.shape[0])
    cross = j.any(j.floor(2 * rec.x[ids]) != j.floor(2 * h.x_hit[0][ids]), axis=1)
    data = j.column_stack([coll[ids], h.time[0][ids], h.v_out[0][ids, :2], cross])
    jax.debug.callback(
        lambda i, y: SLOT_DATA.append(np.asarray(y)[np.asarray(i) >= 0].copy()),
        ids,
        data,
        ordered=True,
    )
    return order_probe.observe(events, survivors, rec, coll, *a)


def direct(obs):
    """Recompute the same bounded order interpolant for one side."""
    d = obs[:, 2:].reshape(len(obs), 32, 7)
    live = np.arange(32) < obs[:, 1:2]
    a = order_probe.fit(d[:, :, :5], live)
    return np.sum(order_probe.limit(a[:, 0], a[:, 2], 1) * d[:, :, 5], axis=1)


def phase(cfg):
    jax.effects_barrier()
    out = []
    for w, s, r in zip(WALL_DATA, SLOT_DATA, order_probe.RECORDS, strict=True):
        n, x, vi, ci, co = r
        if not len(n):
            continue
        v = s[:, 2:4]
        u = np.maximum(-(n * vi).sum(1), cfg["grazing"] * np.linalg.norm(vi[:, :2], axis=1))
        b = (v - vi[:, :2]) / u[:, None]
        coeff = -(b * v).sum(1) / (v * v).sum(1) / cfg["dt"]
        inc, leave = direct(ci), direct(co)
        out.append(
            np.column_stack(
                [
                    n[:, 0],
                    1 - s[:, 1] / cfg["dt"],
                    s[:, 4],
                    coeff * s[:, 0],
                    coeff * w[:, 0],
                    (w[:, 0] - w[:, 1]) / u / cfg["dt"],
                    (w[:, 0] - leave) / u / cfg["dt"],
                    (inc - w[:, 1]) / u / cfg["dt"],
                    (leave - s[:, 0]) * coeff,
                ]
            )
        )
    WALL_DATA.clear()
    SLOT_DATA.clear()
    x, rho, cross, pos, wal, jump, out_change, in_change, direct_pos = np.concatenate(out).T
    assert np.all((rho >= -1e-6) & (rho <= 1 + 1e-6))
    result = {}
    for name, basis in [("radius", 1.0), ("mode2", 2 * x * x - 1)]:
        diff = basis * (wal - pos)
        result[name] = dict(
            shift=diff.sum(),
            crossing=diff @ cross,
            intercept=-(pos * basis) @ (rho - rho.mean()) * rho.mean() / rho.var(),
            jump=(basis * jump).sum(),
            outgoing=(basis * out_change).sum(),
            incoming=(basis * in_change).sum(),
            direct_shift=(basis * direct_pos).sum(),
            fraction=cross.mean(),
            mean=rho.mean(),
            hits=len(x),
        )
    return result


def config(gate, factor, density, steps):
    cfg, parameter, _, start, _ = gates.reference_config(gate)
    diffuse = bool(cfg["acc"])
    cfg.update(
        timing_band=cfg["timing_band"] / factor,
        dt=cfg["dt"] * factor,
        warmup=int((1100 if cfg["mach"] < 10 else 400) / factor),
        steps=int(steps / factor),
        window=int(steps * 0.5 / factor),
        fnum_scale=density,
        a_max=191 if cfg["mach"] == 3 and factor == 1 else 128,
        order_form="wall",
        membership_band=0.0,
        hit_map=True,
        circle_hit_map=diffuse,
        map_wall_partners=True,
        legacy_map_timing=False,
        shape_batch=1,
    )
    return cfg, parameter, start


def run(gate, factor, count, dest, density=8.0, steps=80):
    print("device", jax.devices()[0], gate, factor, flush=True)
    cfg, parameter, start = config(gate, factor, density, steps)
    diffuse = bool(cfg["acc"])
    fnum = (
        em.F.CASES[cfg["case"]]["fnum"] * density * em.knudsen_density(cfg) / cfg["grid_scale"] ** 2
    )
    ref = build(cfg, "flight", cfg["dt"], fnum)
    ensemble_backward.configure("virtual", 4, 8, "staged", gates.BASES["base"])
    shape.VARIANTS.update(slope_variants())
    var = shape.VARIANTS[BASE]
    shape.VARIANTS["directional"] = (*var[:-1], var[-1].replace(":slope32:", MARK))
    assert MARK in shape.VARIANTS["directional"][-1]
    names = (BASE, BASE + "_wall") if diffuse else (BASE, "directional")
    original = shape.gradient_variants

    def compare(*a, **kw):
        return original(
            *a, **kw, chunk=128, wall_tally_weight=shape.next_move_weights(kw["tally_weight"])
        )

    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{gate}_{factor}_{density}_{steps}.jsonl"
    done = (
        {json.loads(s)["seed"] for s in path.read_text().splitlines()} if path.exists() else set()
    )
    for seed in range(count):
        if seed in done:
            continue
        t = time.monotonic()
        key = jax.random.key(start + seed)
        order_probe.RECORDS.clear()
        with (
            patch.object(shape, "gradient_variants", compare),
            patch.object(dev, "_chunk_query", chunk),
            patch.object(shape, "order_jump_wall", wall if diffuse else WALL),
            patch.object(shape, "order_jump", observe if diffuse else shape.order_jump),
        ):
            terms, info, setup = em.shape_terms(
                cfg, key, None, parameter, 32, cfg["timing_band"], names, reference=ref
            )
        controls = {}
        for c in CONTROLS:
            parts, volume = gates.terms_row(cfg, c, terms, setup)
            controls[c] = dict(terms=parts, volume=volume)
        row = dict(seed=seed, gate=gate, dt=cfg["dt"], diffuse=diffuse, controls=controls, **info)
        if diffuse:
            row["phase"] = phase(cfg)
            row["order_summary"] = order_probe.finish(
                None, cfg, [controls[c]["terms"][BASE]["order_alt"] for c in CONTROLS]
            )
        row["seconds"] = time.monotonic() - t
        print(gate, factor, seed, round(row["seconds"], 1), totals(row, "mode2"), flush=True)
        with path.open("a") as stream:
            print(json.dumps(row), file=stream)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("gate")
    p.add_argument("factor", type=float)
    p.add_argument("count", type=int)
    p.add_argument("--dest", type=Path, default=Path("/tmp/flight_local"))
    p.add_argument("--density", type=float, default=8.0)
    p.add_argument("--steps", type=int, default=80)
    run(**vars(p.parse_args()))
