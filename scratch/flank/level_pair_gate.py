"""Compare the live two-particle reference and unchanged wall fit on one history."""

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch
import jax
import numpy as np
import disk_gate
import level_gate
from nose_gate import corrected
from level_return import LevelReturn, Gas
from return_surface import Surface
from level_pair_cases import OUTPUT, SPHERES, DISKS
from jax_dsmc import shape, ensemble_backward
from examples import ensemble_mesh as em

BASE = Path(OUTPUT)


def make_model(cfg, rec, setup, smoke):
    g = setup["grid"]
    dx = (np.asarray(g.hi) - np.asarray(g.lo)) / np.asarray(g.n)
    mass = float(setup["sp"].mass[0])
    fnum = float(setup["params"].fnum[0])
    dt = float(setup["params"].dt)
    sig = np.sqrt(em.K_BOLTZ * em.F.TEMP / mass)
    tw = np.sqrt(em.K_BOLTZ * (cfg["t_wall"] or em.F.T_SURF) / mass)
    dim = len(dx)
    surface = Surface(setup["mesh"].body, 16 if dim == 2 else 24 if smoke else 64)
    opts = (
        dict(order=5, points=12, quadrature=3)
        if smoke
        else (dict(order=7, points=32) if dim == 3 else {})
    )
    m = LevelReturn(
        surface, min(dx), dt, cfg["mach"] * sig * np.sqrt(5 / 3), sig, tw, cfg["acc"], **opts
    )
    estimator = Gas(m)
    gas = []
    for a in range(0, cfg["steps"], 10):
        b = min(cfg["steps"], a + 10)
        alive = np.asarray(rec.alive[a:b])
        x = np.asarray(rec.x[a:b])[alive]
        v = np.asarray(rec.v[a:b])[alive]
        gas.append(estimator.block(x, v, fnum, b - a))
    hist = m.solve(gas, cfg["steps"], cfg["window"], range(cfg["steps"]))
    scale = fnum * mass / (dt * cfg["window"])
    peak = max(np.max(abs(f)) for f in hist.values())
    print("Reference", m.shape, "max speed-equivalent", peak, flush=True)
    return m, hist, scale, dx, peak


def callback(model, step, x, v, alive, queries):
    m, hist, scale, dx, _ = model
    x, v, alive, q = map(np.asarray, (x, v, alive, queries))
    value = np.zeros(len(x))
    grad = np.zeros_like(x, dtype=float)
    q = q[(q >= 0) & (q < len(x))]
    q = q[alive[q]]
    if not len(q) or int(step) == len(hist) - 1:
        return value, grad
    field = hist[int(step)]
    # Restrict to cells in the pooled fit around active hits.
    from scipy.spatial import cKDTree

    near = cKDTree(x[q] / dx).query(x[alive] / dx, p=np.inf, distance_upper_bound=2.01)[0]
    i = np.flatnonzero(alive)[np.isfinite(near)]
    _, j = m.surface.tree.query(x[i])
    i = i[(m.surface.normals[j] * v[i, : m.dim]).sum(1) > 0]
    value[i] = scale * m.sample(field, x[i], v[i])[:, 0]
    eps = 2.0e-5 * m.h
    for k, h in enumerate(np.eye(m.dim) * eps):
        grad[q, k] = (
            scale
            * (m.sample(field, x[q] + h, v[q])[:, 0] - m.sample(field, x[q] - h, v[q])[:, 0])
            / (2 * eps)
        )
    return value, grad


def run(gate, seed, smoke, out):
    sphere = gate in SPHERES
    if sphere:
        cfg, body = level_gate.configure("sphere", "flight", smoke, gate.endswith("diffuse"))
        param, start = "radius", 32
        if not smoke:
            cfg["fnum_scale"] = 0.4 if cfg["acc"] else 2.0
    else:
        cfg, param, _, start, _ = disk_gate.gates.reference_config(gate)
        cfg.update(
            fnum_scale=2.0,
            hit_map=True,
            map_wall_partners=True,
            compact_frame=True,
            level_map=True,
            level_flight=True,
            shape_batch=1,
            membership_band=0.0,
            order_form="guard" if cfg["acc"] else "wall",
        )
        body = None
        if smoke:
            cfg.update(fnum_scale=32.0, warmup=190, steps=12, window=8, timing_band=2.0, a_max=128)
    ensemble_backward.configure("virtual", 4, 8, "staged", ensemble_backward.CELL_BASIS)
    path = out / ("smoke" if smoke else "study") / f"{gate}_{seed}.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        prior = json.loads(path.read_text())
        if prior["gate"] != gate or prior["seed"] != seed or prior["steps"] != cfg["steps"]:
            raise ValueError(f"Incompatible saved run {path}")
        print("Already complete", path, flush=True)
        return
    # Check the GPU -> host path and compiled kernel before the expensive warmup.
    from pair_window import matrices

    matrices([0.0, 1.0], 1.0, np.zeros((1, 1, 4)), 3 if sphere else 2)
    probe = jax.jit(
        lambda x: jax.pure_callback(
            lambda a: np.asarray(a) + 1, jax.ShapeDtypeStruct(x.shape, x.dtype), x
        )
    )
    np.testing.assert_array_equal(probe(np.array([1.0], dtype=float)), [2.0])
    base = "wf_band" if cfg["acc"] else "wf_weight_along"
    new = "wf_surface_pair"
    variant = (*shape.WALL_VARIANTS[base][:8], True, bool(cfg["acc"]))
    original = em.forward
    data = []

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        print("Capture", result[3].x.shape, flush=True)
        data.append(make_model(cfg, result[3], result[5], smoke))
        return result

    def fit(*args, **kwargs):
        return corrected(data[0], callback)(*args, **kwargs)

    tic = time.time()
    print(gate, seed, jax.default_backend(), flush=True)
    with (
        patch.dict(shape.WALL_VARIANTS, {new: variant}),
        patch.object(shape, "flight_frame_gradients", fit),
        patch.object(em, "forward", capture),
    ):
        terms, info, setup = em.shape_terms(
            cfg, jax.random.key(start + seed), body, param, 32, cfg["timing_band"], (base, new)
        )
    if info["stuck"] or not info["hits"]:
        raise RuntimeError("stuck particles or empty hit sample")
    for part in disk_gate.PARTS[1:]:
        np.testing.assert_allclose(
            getattr(terms[base], part), getattr(terms[new], part), rtol=1e-9, atol=1e-13
        )
    if sphere:
        weights = {
            **level_gate.directions(body),
            **level_gate.shifts(np.asarray(body.coef), body.h),
        }
        totals = {}
        for name in (base, new):
            grad = level_gate.optimize.seed_gradient(terms[name], setup["volume"])
            totals[name] = {k: float((grad * w).sum()) for k, w in weights.items()}
            totals[name]["axial"] = totals[name]["expand"] + 2 * totals[name]["stretch"]
    else:
        totals = {base: {}, new: {}}
        for c in disk_gate.CONTROLS:
            parts, volume = disk_gate.gates.terms_row(cfg, c, terms, setup)
            for name in totals:
                totals[name][c] = float(volume + sum(parts[name][k] for k in disk_gate.PARTS))
    change = float(np.linalg.norm(np.asarray(terms[base].pathwise_x - terms[new].pathwise_x)))
    if not np.isfinite(change) or not change:
        raise RuntimeError("No finite nonzero change in wall slope")
    row = dict(
        gate=gate,
        seed=seed,
        seed_start=start,
        seconds=time.time() - tic,
        peak_bytes=(jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use"),
        objective=info["objective"],
        hits=info["hits"],
        stuck=info["stuck"],
        reference_shape=data[0][0].shape,
        steps=cfg["steps"],
        alive=info["alive_final"],
        fnum=cfg["fnum_scale"],
        values=totals,
        change=change,
        peak=float(data[0][-1]),
    )
    print(row, flush=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, allow_nan=False))
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("gate", choices=SPHERES + DISKS)
    parser.add_argument("seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, default=BASE)
    args = parser.parse_args()
    run(args.gate, args.seed, args.smoke, args.out)
