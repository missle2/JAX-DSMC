"""The collision-volume term at a diffuse wall, from the forward alone (no adjoint).

A wall moved out takes volume from its cut cells and so raises their collision rates (NTC's
1 / V_c).  Here nothing moves: from one warm state every cell's rate is multiplied by
1 -+ h r_c for the whole capture, and

  (J+ - J-) / 2h  =  - sum_c C_c r_c,      C_c = the backward's collision increments of cell c

(reference_gate.py --own-order saves C_c).  Four patterns r_c:

  radius, side   d ln V_c of the wall moving out by 1 and by sin^4 theta (the shape's own volume
                 term), limited to |r| <= RMAX in the slivers, on both sides of the comparison
  near_side, near_nose
                 minus sin^4 theta, max(-cos theta, 0)^4 in every cell within NEAR of the wall:
                 the same increments the wall slope and the order term read, bigger than the
                 volume term's.  The increments themselves, not the shape's response.

    PYTHONPATH=. python3 scratch/fitgate/cell_rate.py --gate c10_hot_m2 --seeds 0 8
    PYTHONPATH=. python3 scratch/fitgate/cell_rate.py --report
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
import pulse_fd as P  # noqa: E402
import variant_gate as V  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc import shape  # noqa: E402
from jax_dsmc.grid import num_cells  # noqa: E402
from jax_dsmc.mesh import levelset as ls  # noqa: E402

jax.config.update("jax_enable_x64", True)
OUT = V.OUT_DIR / "cell_rate"
CENTRE, RADIUS = np.array([5.0, 5.0]), 3.0
GATES = ("c10_hot_m2", "c25_diff_m2", "c10_diff_M3_kn02")
PATTERNS = ("radius", "side", "near_side", "near_nose")
# the largest relative change of a cell's rate: slivers only (radius, side) | every near cell
AMP = {"radius": 0.8, "side": 0.8, "near_side": 0.4, "near_nose": 0.4}
RMAX = 8.0  # 1 / m; a flat wall across a full 0.5 m cell gives 2
NEAR = 0.3  # m from the cell's gas to the wall


def patterns(grid, mesh):
    """``{name: r f64[C]}`` over the collision cells, and the share of each wall pattern's
    volume change that the limit RMAX removes."""
    body = mesh.body
    width = body.h / 4.0
    cells = np.arange(int(np.prod(grid.n)))
    x, cell, area = shape._cell_samples(jnp.asarray(cells), grid, 32)
    phi = np.asarray(ls.value(body, x))
    x, cell = np.asarray(x) - CENTRE, np.asarray(cell)
    n = num_cells(grid)
    v0 = np.asarray(grid.volume)
    inverse = np.where(v0 > 0, 1.0 / np.where(v0 > 0, v0, 1.0), 0.0)
    r = np.linalg.norm(x, axis=1)
    cos, sin = x[:, 0] / np.maximum(r, 1e-9), x[:, 1] / np.maximum(r, 1e-9)
    edge = area * 0.5 / width * (1 - np.tanh(phi / width) ** 2)  # the smoothed flow volume's slope
    out, lost = {}, {}
    for name, w in (("radius", np.ones_like(r)), ("side", sin**4)):
        full = -np.bincount(cell, edge * w, n) * inverse
        out[name] = np.clip(full, -RMAX, RMAX)
        lost[name] = float(1 - (out[name] * v0).sum() / (full * v0).sum())
    flow = phi > 0
    gas = np.bincount(cell[flow], minlength=n)
    near = np.bincount(cell[flow], (phi < NEAR)[flow], n) > 0.5 * gas
    for name, w in (("near_side", sin**4), ("near_nose", np.maximum(-cos, 0.0) ** 4)):
        mean = np.bincount(cell[flow], w[flow], n) / np.maximum(gas, 1)
        out[name] = -np.where(near & (v0 > 0), mean, 0.0)
    return out, lost


def scaled(grid, r, h):
    """The grid whose cells collide at ``1 - h r`` times their rate."""
    return dataclasses.replace(grid, volume=grid.volume / jnp.asarray(1.0 - h * r))


def run(gate, seeds, reps, out, smoke, names=PATTERNS):
    cfg, _, _, start, _ = V.reference_config(gate)
    if smoke:
        cfg = {**cfg, "fnum_scale": 32.0, "warmup": 200, "steps": 40, "window": 20,
               "slots": 40_000 if cfg["slots"] else 0, "a_max": 256}  # fmt: skip
    p0 = float(EM.nominal(cfg, "radius"))
    done = set()
    if out.exists():
        done = {json.loads(line)["seed"] for line in out.read_text().splitlines()}
    obj = P.objects(cfg, "radius", p0)
    grid, mesh = obj[0][0], obj[0][7]
    scale = float(obj[0][2].fnum[0]) / (cfg["window"] * float(obj[0][2].dt))
    r, lost = patterns(grid, mesh)
    step = {k: AMP[k] / float(np.abs(v).max()) for k, v in r.items()}
    print({k: (int((r[k] != 0).sum()), round(step[k], 4)) for k in r}, "clipped", lost, flush=True)
    for seed in seeds:
        if seed in done:
            continue
        t0 = time.time()
        key = jax.random.key(start + seed)
        state = P.initial(cfg, "radius", p0, key, cfg["warmup"])
        row = {"gate": gate, "seed": seed, "smoke": smoke, "step": step, "rmax": RMAX, "fd": {}}
        keys = [jax.random.fold_in(key, 2000 + i) for i in range(reps)]
        row["nominal"] = P.capture_objective(state, obj, keys[0], cfg, scale)
        for name in names:
            row["fd"][name] = []
            for k in keys:
                j = {}
                for s in (1, -1):
                    common = [scaled(grid, r[name], s * step[name]), *obj[0][1:]]
                    moved = [common, obj[1], obj[2]]
                    j[s] = P.capture_objective(state, moved, k, cfg, scale)
                    obj[1] = moved[1]
                row["fd"][name].append((j[1] - j[-1]) / (2 * step[name]))
                print(f"  pair {seed} {name} {RADIUS / row['nominal'] * row['fd'][name][-1]:+.4f} "
                      f"{time.time() - t0:.0f}s", flush=True)  # fmt: skip
        row["seconds"] = time.time() - t0
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(seed, {k: round(float(np.mean(v)), 4) for k, v in row["fd"].items()},
              f"{row['seconds']:.0f}s", flush=True)  # fmt: skip


def predicted(gate):
    """``{pattern: f64[seeds]}``: the adjoint's ``-sum_c C_c r_c`` over its objective."""
    folder = V.OUT_DIR / "own_order" / "signed_adj" / "matched_plane"
    size = {}
    for p in folder.glob(f"reference_{gate}_slopes*.jsonl"):
        size |= {r["seed"]: r["objective"] for r in map(json.loads, p.read_text().splitlines())}
    cfg, *_ = V.reference_config(gate)
    grid, mesh = EM.build(cfg, "radius", float(EM.nominal(cfg, "radius")), 1)[:2]
    r, _ = patterns(grid, mesh)
    out = {k: [] for k in PATTERNS}
    for p in sorted((folder / "cells").glob(f"{gate}_slopes*.npz")):
        seed = int(p.stem.rsplit("_s", 1)[1])
        with np.load(p) as z:
            np.testing.assert_allclose(z["volume"], np.asarray(grid.volume), rtol=1e-9)
            for k in PATTERNS:
                out[k].append(-float(z["collision"] @ r[k]) / size[seed])
    return {k: RADIUS * np.array(v) for k, v in out.items()}


def report():
    print("collision-rate patterns, R / J units: forward test, adjoint, difference")
    for gate in GATES:
        fd = {}
        for p in OUT.glob(f"cells_{gate}_s*.jsonl"):
            fd |= {q["seed"]: q for q in map(json.loads, p.read_text().splitlines())}
        if len(fd) < 2:
            print(f"{gate}: {len(fd)} forward seeds")
            continue
        s = RADIUS / np.mean([q["nominal"] for q in fd.values()])
        adj = predicted(gate)
        print(f"{gate}: {len(fd)} forward seeds, {len(adj['side'])} adjoints")
        for k in next(iter(fd.values()))["fd"]:
            x = s * np.array([np.mean(q["fd"][k]) for q in fd.values()])
            e = x.std(ddof=1) / len(x) ** 0.5
            line = f"   {k:10s} forward {x.mean():+.4f}+-{e:.4f}"
            if len(adj[k]) > 1:
                d = np.hypot(e, adj[k].std(ddof=1) / len(adj[k]) ** 0.5)
                gap = adj[k].mean() - x.mean()
                line += f" | adjoint {adj[k].mean():+.4f} | minus forward {gap:+.4f} ({gap / d:+.1f} SE)"
            print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", choices=GATES)
    ap.add_argument("--seeds", type=int, nargs=2, help="first, end (exclusive)")
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--patterns", nargs="+", choices=PATTERNS, default=PATTERNS)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        return report()
    if not args.gate or not args.seeds:
        ap.error("--gate and --seeds (or --report)")
    OUT.mkdir(exist_ok=True, parents=True)
    tag = "smoke_" if args.smoke else ""
    path = OUT / f"{tag}cells_{args.gate}_s{args.seeds[0]}-{args.seeds[1]}.jsonl"
    run(args.gate, range(*args.seeds), args.reps, path, args.smoke, args.patterns)


if __name__ == "__main__":
    main()
