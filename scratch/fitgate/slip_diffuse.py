"""The collision-order term at a diffuse wall, from the forward alone (no adjoint).

A wall moved out makes a hit slip across a step boundary: the step's collisions then see the
re-emitted velocity instead of the incoming one.  Here a bounded fraction of the particles next to
the wall is flipped that way at EVERY step, everything else nominal:

  sign +1  about to hit (straight flight meets the disk in the next move): collide as re-emitted
  sign -1  just hit (this move): collide as they came in

each with probability g = min(1, EPS w / (|v_n| dt)), w = sin^4 theta (``bump_side``).  A flipped
particle that does not collide keeps its own velocity; one that does moves its wall impulse to the
other side of the collision, so momentum is conserved.  Then

  (J+ - J-) / (2 EPS) = sum g (c_out - c_in) / EPS,

the adjoint's order term with the same clipped weights (own_order.py, ``side_clip``): comparable at
any EPS.  ``--reps`` pairs per seed branch off one warm state with fresh keys.

    PYTHONPATH=. python3 scratch/fitgate/slip_diffuse.py --gate c10_hot_m2 --seeds 0 8
    PYTHONPATH=. python3 scratch/fitgate/slip_diffuse.py --report
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
import pulse_fd as P  # noqa: E402
import variant_gate as V  # noqa: E402
from own_order import CENTRE, EPS, RADIUS, clipped  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc import boundary, ensemble_device, simulate  # noqa: E402
from jax_dsmc.surface import SurfaceTallies  # noqa: E402

jax.config.update("jax_enable_x64", True)
OUT = V.OUT_DIR / "slip_diffuse"
MODE = {"sign": 0, "eps": 0.0, "grazing": 0.01}  # read at trace time: clear the jit caches after
_MOVE, _IMPULSE = [], []  # one step's trace: the move's in/out states, the flips' impulse
_APPLY, _COLLIDE, _STEP = boundary.apply_faces, simulate.collide, simulate._step


def apply_faces(x, v, alive, grid, faces, wall, mass, dt, key, **kw):
    """``boundary.apply_faces``, its first call of the step (the residents') remembered."""
    out = _APPLY(x, v, alive, grid, faces, wall, mass, dt, key, **kw)
    if MODE["sign"] and not _MOVE:
        _MOVE.append((x, v, out[1], out[2], wall, mass))
    return out


def first_hit(x, v, dt):
    """``(hit, normal f64[N, 2])``: the flights that meet the disk within one step."""
    p, d = x - jnp.asarray(CENTRE), v[:, :2]
    a, b = jnp.sum(d * d, axis=1), jnp.sum(p * d, axis=1)
    disc = b * b - a * (jnp.sum(p * p, axis=1) - RADIUS**2)
    ok = (disc > 0.0) & (b < 0.0)
    t = (-b - jnp.sqrt(jnp.where(ok, disc, 0.0))) / jnp.where(ok, a, 1.0)
    n = p + t[:, None] * d
    n = n / jnp.linalg.norm(n, axis=1, keepdims=True)
    return ok & (t >= 0.0) & (t < dt), n


def flips(state, dt, key):
    """``(flipped bool[N], v_alt f64[N, 3])`` of the step's collisions."""
    x_old, v_in, v_moved, alive, wall, mass = _MOVE[0]
    k_draw, k_pick = jax.random.split(key)
    if MODE["sign"] > 0:
        hit, n = first_hit(state.x, state.v, dt)
        v_alt = ensemble_device.virtual_hit(state.x, n, state.v, k_draw, wall, mass, 2)
        incoming = state.v
    else:
        hit, n = first_hit(x_old, v_in, dt)
        # met the wall in this move, and the slot still holds that particle
        hit = hit & alive & jnp.any(v_moved != v_in, axis=1) & jnp.all(state.v == v_moved, axis=1)
        v_alt = incoming = v_in
    speed = jnp.linalg.norm(incoming[:, :2], axis=1)
    vn = jnp.maximum(-jnp.sum(incoming[:, :2] * n, axis=1), MODE["grazing"] * speed)
    g = clipped(n[:, 1], 1.0 / (jnp.maximum(vn, 1e-300) * dt), MODE["eps"])
    pick = jax.random.uniform(k_pick, g.shape, dtype=jnp.float64) < g
    return state.alive & hit & pick, v_alt


def collide(state, table, cstate, grid, sp, params, static, cell_temp, step, base_key, **kw):
    """``ntc.collide`` with the flipped particles colliding as ``v_alt``."""
    if not MODE["sign"]:
        return _COLLIDE(state, table, cstate, grid, sp, params, static, cell_temp, step,
                        base_key, **kw)  # fmt: skip
    key = jax.random.fold_in(jax.random.fold_in(base_key, step), 9177)
    flip, v_alt = flips(state, params.dt, key)
    v_seen = jnp.where(flip[:, None], v_alt, state.v)
    out = _COLLIDE(dataclasses.replace(state, v=v_seen), table, cstate, grid, sp, params, static,
                   cell_temp, step, base_key, **kw)  # fmt: skip
    met = jnp.any(out[0].v != v_seen, axis=1)
    v = jnp.where((flip & ~met)[:, None], state.v, out[0].v)
    moved = jnp.where((flip & met)[:, None], state.v - v_alt, 0.0)
    _IMPULSE.append(sp.mass[0] * jnp.sum(moved, axis=0))
    return (dataclasses.replace(out[0], v=v), *out[1:])


def step(carry, k, *args, **kw):
    """``simulate._step`` with the flips' wall impulse on the step's body tally."""
    _MOVE.clear()
    _IMPULSE.clear()
    carry, out = _STEP(carry, k, *args, **kw)
    if _IMPULSE and isinstance(out[-1], SurfaceTallies):
        t = out[-1]
        out = (*out[:-1], t._replace(momentum=t.momentum.at[4].add(_IMPULSE[0])))
    _MOVE.clear()
    _IMPULSE.clear()
    return carry, out


boundary.apply_faces, simulate.collide, simulate._step = apply_faces, collide, step


def run(gate, seeds, reps, out, smoke):
    cfg, _, _, start, _ = V.reference_config(gate)
    if smoke:
        cfg = {**cfg, "fnum_scale": 32.0, "warmup": 200, "steps": 40, "window": 20,
               "slots": 40_000 if cfg["slots"] else 0, "a_max": 256}  # fmt: skip
    p0 = float(EM.nominal(cfg, "radius"))
    done = set()
    if out.exists():
        done = {json.loads(line)["seed"] for line in out.read_text().splitlines()}
    todo = [s for s in seeds if s not in done]
    if not todo:
        return
    t0 = time.time()
    MODE.update(sign=0, eps=EPS[gate], grazing=cfg["grazing"])
    states = {s: P.initial(cfg, "radius", p0, jax.random.key(start + s), cfg["warmup"])
              for s in todo}  # fmt: skip
    print(f"{len(todo)} warm states ({time.time() - t0:.0f}s)", flush=True)
    j = {}
    # sign 0 once per seed: the size of the drag, and a check of the even part
    for sign, n in ((0, 1), (1, reps), (-1, reps)):
        MODE["sign"] = sign
        jax.clear_caches()
        obj = P.objects(cfg, "radius", p0)
        scale = float(obj[0][2].fnum[0]) / (cfg["window"] * float(obj[0][2].dt))
        for s in todo:
            key = jax.random.key(start + s)
            j[s, sign] = [P.capture_objective(states[s], obj, jax.random.fold_in(key, 1000 + r),
                                              cfg, scale) for r in range(n)]  # fmt: skip
        print(f"sign {sign:+d} ({time.time() - t0:.0f}s)", flush=True)
    MODE["sign"] = 0
    with out.open("a") as fh:
        for s in todo:
            fh.write(json.dumps({"gate": gate, "seed": s, "eps": EPS[gate], "nominal": j[s, 0][0],
                                 "plus": j[s, 1], "minus": j[s, -1], "smoke": smoke,
                                 "seconds": time.time() - t0}) + "\n")  # fmt: skip


def rows(folder, pattern):
    found = {}
    for p in sorted(folder.glob(pattern)):
        for r in map(json.loads, p.read_text().splitlines()):
            found[r["gate"], r["seed"]] = r
    return list(found.values())


def report():
    fd = rows(OUT, "slip_*.jsonl")
    adj = rows(V.OUT_DIR / "own_order" / "signed_adj" / "matched_plane", "reference_*.jsonl")
    print("side order term, clipped weights, R / J units: forward test, then each adjoint estimate "
          "(standard errors of the difference from the forward)")  # fmt: skip
    for gate, eps in EPS.items():
        f = [r for r in fd if r["gate"] == gate and not r["smoke"]]
        a = [r for r in adj if r["gate"] == gate]
        if len(f) < 2:
            print(f"{gate}: {len(f)} forward seeds")
            continue
        s = RADIUS / np.mean([r["nominal"] for r in f])
        x = s * np.array([np.mean(r["plus"]) - np.mean(r["minus"]) for r in f]) / (2 * eps)
        m, e = x.mean(), x.std(ddof=1) / len(x) ** 0.5
        line = f"{gate} eps {eps}: forward {m:+.3f}+-{e:.3f} ({len(f)} seeds)"
        if len(a) > 1:
            s = RADIUS / np.mean([r["objective"] for r in a])
            for name in a[0]["own_order"]["side_clip"]:
                y = s * np.array([r["own_order"]["side_clip"][name] for r in a])
                d = np.hypot(e, y.std(ddof=1) / len(y) ** 0.5)
                line += f" | {name} {y.mean():+.3f} ({(y.mean() - m) / d:+.1f})"
        print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", choices=tuple(EPS))
    ap.add_argument("--seeds", type=int, nargs=2, help="first, end (exclusive)")
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        return report()
    if not args.gate or not args.seeds:
        ap.error("--gate and --seeds (or --report)")
    OUT.mkdir(exist_ok=True, parents=True)
    tag = "_smoke" if args.smoke else ""
    path = OUT / f"slip_{args.gate}{tag}_s{args.seeds[0]}-{args.seeds[1]}.jsonl"
    run(args.gate, range(*args.seeds), args.reps, Path(path), args.smoke)


if __name__ == "__main__":
    main()
