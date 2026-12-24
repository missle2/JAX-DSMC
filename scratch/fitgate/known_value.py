"""Fit error of the backward's collision increments at a diffuse disk, against a KNOWN value.

The value of a state is set to a known function shaped like the real one: the exact next-hit
impulse production subtracts (circle_reference.Flight) plus a network trained on the values the
dumps' particles carried (the same step of 8 seeds).  One real captured step then goes through
production's own collision pull-back (``ensemble_device._step_pullback_virtual``) twice, with the
same partners, scattering and re-emission draws:

  fit    the slots carry the known values, every other state is read from production's fits
  exact  every state is read from the known function

Reported in R / J units per captured window: the own-slot order term (just left minus about to
hit) and the volume and near-wall rate patterns of cell_rate.py.  fit - exact is what the fits
get wrong; the exact value itself only has to be realistic.

The states are made first on the GPU and cached; the operator needs ~6 GB, so it runs on the CPU:

    bash ../run_locked.sh gpu env PYTHONPATH=. python3 scratch/fitgate/known_value.py --make
    bash ../run_locked.sh cpu env JAX_PLATFORMS=cpu PYTHONPATH=. python3 scratch/fitgate/known_value.py
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import glob
import itertools
import json
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
import cell_rate  # noqa: E402
import circle_reference  # noqa: E402
import pulse_fd as P  # noqa: E402
import variant_gate as V  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc import ensemble_backward, ensemble_device, shape  # noqa: E402
from jax_dsmc.constants import K_BOLTZ  # noqa: E402
from jax_dsmc.mesh.types import AnalyticBody  # noqa: E402

jax.config.update("jax_enable_x64", True)
ROOT = "/mnt/c/fitlab_incoming"
C, R = np.array([5.0, 5.0]), 3.0
STEP = 150  # captured step under test: inside the window, 150 steps before the end
WARM = 1200
SPAN = 8  # dump steps on either side used for training
ORIGINAL = ensemble_device.mapped_query


def meets(x, v):
    """``bool``: the ray meets the disk."""
    p, u = x - C, v[:, :2]
    a, b = (u * u).sum(1), (p * u).sum(1)
    return (b < 0) & (b * b - a * ((p * p).sum(1) - R * R) > 0)


def features(x, v, thermal, stream):
    """Wall-frame inputs, bounded in the distance so the function continues smoothly outwards."""
    p = x - C
    r = jnp.linalg.norm(p, axis=1)
    n = p / r[:, None]
    vn = (v[:, :2] * n).sum(1)
    vt = -v[:, 0] * n[:, 1] + v[:, 1] * n[:, 0]
    d = jnp.maximum(r - R, 0.0)
    w = jnp.stack([vn, vt, jnp.abs(v[:, 2])], 1)
    ray = vn / jnp.maximum(jnp.linalg.norm(v[:, :2], axis=1), 1.0)
    return jnp.concatenate([n, jnp.tanh(d / 0.3)[:, None], jnp.tanh(d / 0.08)[:, None], w / stream,
                            jnp.tanh(w / thermal / 2), ray[:, None],
                            jnp.linalg.norm(v, axis=1, keepdims=True) / stream], 1)  # fmt: skip


def net(params, f):
    f = f.astype(jnp.float32)
    for w, b in params[:-1]:
        f = jax.nn.silu(f @ w + b)
    w, b = params[-1]
    return (f @ w + b)[:, 0]


def fresh(key, sizes):
    out = []
    for i, k in enumerate(jax.random.split(key, len(sizes) - 1)):
        w = jax.random.normal(k, (sizes[i], sizes[i + 1]), jnp.float32) / sizes[i] ** 0.5
        out.append((w, jnp.zeros(sizes[i + 1], jnp.float32)))
    return out


def loss(params, f, y, m):
    q = jnp.where(m, net(params[0], f), net(params[1], f))
    return jnp.mean((q - y) ** 2)


@functools.partial(jax.jit, static_argnames=("steps", "size"))
def train(params, f, y, m, key, steps, size):
    """Adam with a cosine rate over random batches."""
    zero = jax.tree.map(jnp.zeros_like, params)

    def body(c, i):
        params, a, b = c
        q = jax.random.randint(jax.random.fold_in(key, i), (size,), 0, len(y))
        val, g = jax.value_and_grad(loss)(params, f[q], y[q], m[q])
        a = jax.tree.map(lambda u, h: 0.9 * u + 0.1 * h, a, g)
        b = jax.tree.map(lambda u, h: 0.999 * u + 0.001 * h * h, b, g)
        t, lr = i + 1.0, 2e-3 * 0.5 * (1 + jnp.cos(jnp.pi * i / steps))
        params = jax.tree.map(
            lambda p, u, h: p - (lr * u / (1 - 0.9**t) / (jnp.sqrt(h / (1 - 0.999**t)) + 1e-8))
            .astype(p.dtype), params, a, b)  # fmt: skip
        return (params, a, b), val

    (params, _, _), vals = jax.lax.scan(body, (params, zero, zero), jnp.arange(steps))
    return params, vals


class Known:
    """The value of a state at a move's end, ``after``, and before the move, ``before``."""

    def __init__(self, params, scale, flight, thermal, stream, hit, dt, key):
        self.params, self.scale, self.flight = params, scale, flight
        self.thermal, self.stream, self.hit, self.dt, self.key = thermal, stream, hit, dt, key

    def rest(self, x, v):
        f = features(x, v, self.thermal, self.stream)
        q = jnp.where(meets(x, v), net(self.params[0], f), net(self.params[1], f))
        return self.scale * q.astype(jnp.float64)

    def before(self, x, v, normal, key):
        """The next move is free flight, or a hit and a re-emission from ``key``'s draws."""
        region, tau, n = ensemble_device.mapped_crossing(x, v, normal, jnp.zeros(len(x)), self.dt,
                                                         self.hit.circle)  # fmt: skip
        xw = x + tau[:, None] * v[:, :2]
        out = ensemble_device.virtual_hit(xw, n[:, :2], v, key, self.hit.wall, self.hit.mass, 2)
        out = jnp.where(region[:, None], out, v)
        end = xw + (self.dt - tau)[:, None] * out[:, :2]
        reward = self.hit.mass * (v - out) @ self.hit.cot[:, 0]
        return reward + self.rest(end, out) + self.flight(end, out)[:, 0]


def learn(gate, flight, thermal, stream, seeds):
    xs, vs, ys = [], [], []
    for f in sorted(glob.glob(f"{ROOT}/{gate}_s*.npz"))[:seeds]:
        with np.load(f) as z:
            m = np.abs(z["node_step"] - STEP) <= SPAN
            xs.append(z["node_x"][m]), vs.append(z["node_v"][m]), ys.append(z["node_lam"][m])
    x, v, y = (jnp.asarray(np.concatenate(q)) for q in (xs, vs, ys))
    y = y - flight(x, v)[:, 0]
    scale = float(jnp.std(y))
    f = features(x, v, thermal, stream).astype(jnp.float32)
    y, m = (y / scale).astype(jnp.float32), meets(x, v)
    k = jax.random.split(jax.random.key(0), 3)
    sizes = (f.shape[1], 96, 96, 96, 1)
    params, vals = train([fresh(k[0], sizes), fresh(k[1], sizes)], f, y, m, k[2], 12000, 8192)
    print(f"known value: {len(y)} nodes, residual sd {scale:.3g}, unexplained variance "
          f"{float(vals[-500:].mean()):.3f}", flush=True)  # fmt: skip
    return params, scale


def exact_query(known):
    def query(field, cell, q_x, q_v, q_normal, scale, k, basis, chunk, layout, q_dist, hit, key):
        value = known.before(q_x, q_v, q_normal, key)
        return jnp.stack((value, jnp.zeros_like(value)), 1)

    return query


def about_and_left(rec, post_x, dt):
    """Slots about to hit after step k with their weights, slots that hit in it with theirs."""
    x, v = np.asarray(rec.x) - C, np.asarray(rec.v)[:, :2]
    a, b, g = (v * v).sum(1), (x * v).sum(1), (x * x).sum(1) - R * R
    disc = b * b - a * g
    del post_x
    ok = np.asarray(rec.alive) & (b < 0) & (disc > 0)
    t = np.where(ok, (-b - np.sqrt(np.maximum(disc, 0))) / np.maximum(a, 1e-30), np.inf)
    ok &= t < dt
    n = (x + np.where(ok, t, 0)[:, None] * v) / R
    vn = np.maximum(-(v * n).sum(1), 0.01 * np.sqrt(a))
    return ok, np.where(ok, 1 / (np.maximum(vn, 1e-9) * dt), 0.0), n


def cached(a, s):
    return Path(f"/tmp/own/states/{a.gate}_{a.steps}_{s}.pkl")


def make(a, cfg):
    """A few captured steps from independent warm states (three flow-throughs)."""
    p0 = float(EM.nominal(cfg, "radius"))
    run = {**cfg, "warmup": WARM, "steps": a.steps, "window": 1, "timing_band": 1.0}
    for s in range(a.first, a.states):
        path = cached(a, s)
        if path.exists():
            continue
        path.parent.mkdir(exist_ok=True, parents=True)
        t0 = time.time()
        rec = EM.forward(run, "radius", p0, jax.random.key(9000 + s), True)[3]
        with path.open("wb") as fh:
            pickle.dump(jax.tree.map(np.asarray, rec), fh)
        print(f"{path} {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", default="c10_hot_m2")
    ap.add_argument("--dump", help="dump name if not the gate's")
    ap.add_argument("--train-seeds", type=int, default=8)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--states", type=int, default=3)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=2, help="partner and re-emission draws")
    ap.add_argument("--thin", type=int, default=1, help="keep one slot in this many")
    ap.add_argument("--partners", type=int, default=16)
    ap.add_argument("--make", action="store_true", help="only make and cache the states")
    a = ap.parse_args()
    cfg, _, _, start, _ = V.reference_config(a.gate)
    if a.make:
        return make(a, cfg)
    t0 = time.time()
    p0 = float(EM.nominal(cfg, "radius"))
    grid, mesh, sp, params, static, faces, res, wall, _ = EM.build(cfg, "radius", p0, 1)
    dt, mass = float(params.dt), float(sp.mass[0])
    fnum = float(params.fnum[0])
    ref = circle_reference.build({**cfg, "hit_map": True, "circle_hit_map": True}, "flight", dt, fnum)
    at = jax.tree.map(lambda q: q[STEP], ref)
    after = jax.tree.map(lambda q: q[STEP + 1], ref).flight
    thermal = float(np.sqrt(K_BOLTZ * cfg["t_wall"] / mass))
    stream = float(EM.stream_speed(cfg))
    net_params, scale = learn(a.dump or a.gate, at.flight, thermal, stream, a.train_seeds)
    factor = fnum / (dt * cfg["window"])
    hit = ensemble_device.HitMap(None, jnp.zeros((3, 2)).at[0, 0].set(factor), dt, wall, mass, 0.0,
                                 AnalyticBody(jnp.asarray(C), jnp.float64(R)))  # fmt: skip
    known = Known(net_params, scale, after, thermal, stream, hit, dt, None)
    patterns, _ = cell_rate.patterns(grid, mesh)
    dx = (np.asarray(grid.hi) - np.asarray(grid.lo)) / np.asarray(grid.n)
    fit_scale = jnp.concatenate((jnp.asarray(dx), jnp.full(3, np.sqrt(K_BOLTZ * 273.15 / mass))))
    basis, rows = V.BASES["base"], []
    step_of = {}
    for s in range(a.first, a.states):
        with cached(a, s).open("rb") as fh:
            rec = jax.tree.map(jnp.asarray, pickle.load(fh))
        if a.thin > 1:
            # a random share of the slots: attempts per slot rise as the count falls, so sums stay
            keep = jax.random.uniform(jax.random.key(s), rec.alive.shape[1:]) * a.thin < 1
            rec = rec._replace(alive=rec.alive & keep) if hasattr(rec, "_replace") else (
                dataclasses.replace(rec, alive=rec.alive & keep))  # fmt: skip
        normals = shape.local_normals(rec, grid, mesh, faces).astype(jnp.float32)
        npc = -(-(int(ensemble_backward.max_occupancy(rec, grid)) + 8) // 256) * 256
        spare = ensemble_device.fallback_capacity(rec, normals, grid, npc, basis)
        spare = -(-spare // 2048) * 2048  # one compilation for every state
        for i, again in itertools.product(range(a.steps), range(a.repeats)):
            rk = jax.tree.map(lambda q, i=i: q[i], rec)
            v_post = ensemble_device.step_v_post(rk)
            mu = known.before(rk.x, v_post, normals[i].astype(jnp.float64), jax.random.key(50 + i + 100 * again))
            mu = jnp.where(rk.alive, mu, 0.0)
            xs = (rk, None, None, normals[i], (jnp.zeros(len(mu), jnp.float32), hit.cot), at)
            coll = {}
            for name in ("fit", "exact"):
                if (name, npc, spare) not in step_of:
                    f = functools.partial(
                        ensemble_device._step_pullback_virtual, grid=grid, npc_max=npc,
                        scale=fit_scale, k=32, basis=basis, chunk=4096, sp=sp, substeps=1,
                        partners=a.partners, nodes="post", pair_score=None, collision_out=True,
                        columns_out=True, fallback_capacity=spare,
                        hit_map=hit._replace(cot=None))  # fmt: skip
                    step_of[name, npc, spare] = jax.jit(f)
                ensemble_device.mapped_query = ORIGINAL if name == "fit" else exact_query(known)
                carry = (jnp.stack((mu, jnp.zeros_like(mu)), 1), jax.random.key(777 + i + 100 * again))
                coll[name] = jax.tree.map(np.asarray, step_of[name, npc, spare](carry, xs)[1][2])
            ensemble_device.mapped_query = ORIGINAL
            ok, w, n = about_and_left(rk, None, dt)
            # the slots that hit during this step's move, from the pre-move state of the record
            prev = jax.tree.map(lambda q, i=i: q[i - 1], rec) if i else None
            row = {}
            for name, (c, cells) in coll.items():
                q = {k: -float(cells @ r) for k, r in patterns.items()}
                q["in_side"] = float((w * n[:, 1] ** 4 * c)[ok].sum())
                q["in_all"] = float((w * c)[ok].sum())
                if prev is not None:
                    was = dataclass_with(prev, np.asarray(ensemble_device.step_v_post(prev)))
                    ok1, w1, n1 = about_and_left(was, None, dt)
                    ok1 &= np.asarray(rk.alive)
                    q["out_side"] = float((w1 * n1[:, 1] ** 4 * c)[ok1].sum())
                    q["out_all"] = float((w1 * c)[ok1].sum())
                    q["order_side"] = q["out_side"] - q["in_side"]
                    q["order_all"] = q["out_all"] - q["in_all"]
                row[name] = q
            rows.append(row | {"state": s})
        print(f"state {s} ({time.time() - t0:.0f}s)", flush=True)
        np.save(f"/tmp/own/states/rows_{a.gate}_{s}.npy", rows, allow_pickle=True)
    meta = json.load(open(f"{ROOT}/{a.dump or a.gate}_s0.json"))
    # a value at mid-window over the whole capture's steps: the size of the gate's term
    s = R / meta["objective"] * cfg["window"]
    print(f"{a.gate}: {len(rows)} steps; R / J units x {cfg['window']} steps")
    for k in rows[-1]["fit"]:
        x = np.array([[r["fit"][k], r["exact"][k]] for r in rows if k in r["fit"]]) * s
        # steps of one state share particles: errors over (state, step) means of the repeats
        x = x.reshape(-1, a.repeats, 2).mean(1)
        d = x[:, 0] - x[:, 1]
        e = np.sqrt(len(d))
        print(f"  {k:10s} exact {x[:, 1].mean():+.4f}+-{x[:, 1].std(ddof=1) / e:.4f}  fit "
              f"{x[:, 0].mean():+.4f}  fit - exact {d.mean():+.4f}+-{d.std(ddof=1) / e:.4f}")  # fmt: skip


class dataclass_with:  # noqa: N801
    """A record's step with other velocities (what about_and_left reads)."""

    def __init__(self, rec, v):
        self.x, self.v, self.alive = rec.x, v, rec.alive


if __name__ == "__main__":
    main()
