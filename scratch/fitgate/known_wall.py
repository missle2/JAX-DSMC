"""Production's diffuse wall slope and fitted order term against a KNOWN value (see known_value.py).

Every slot of a real captured step carries a known, differentiable value F(x, v).  The hits of the
step get fresh re-emissions (``--repeats``), and three things are compared with their exact values:

  slope   sum over hits of g . (v_in - v_out) dt_hit with dt_hit = -d(theta) / |v_n|: the shift of
          the post-move state at a fixed re-emission.  g = production's ``frame_gradients`` with the
          component along the flight replaced by the exact one, as ``along_flight`` does.
          ``plain`` keeps the fitted component along the flight too; ``split`` replaces the
          normal component instead (``wall_split``: the slope of ``wf_weight_wall``), from the
          fitted tangential one and the exact change along the flight.
  jump    the value of the virtual miss of the silhouette is left out here (sil_fitfree.py)
  order   production's ``order_jump`` fit on the slots' own increments (``--order``: the exact
          collision step first), against the sum of the increments themselves

R / J units per captured window; ``slow`` is the part of hits with |v_n| dt < 0.02 m.

    bash ../run_locked.sh cpu env PYTHONPATH=. python3 scratch/fitgate/known_wall.py --gate c10_hot_m2
"""

from __future__ import annotations

import argparse
import functools
import json
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
import circle_reference  # noqa: E402
import known_value as K  # noqa: E402
import variant_gate as V  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc import ensemble_backward, ensemble_device, shape  # noqa: E402
from jax_dsmc.constants import K_BOLTZ  # noqa: E402
from jax_dsmc.mesh.types import AnalyticBody  # noqa: E402

CONTROLS = {
    "radius": lambda n: np.ones(len(n)),
    "mode2": lambda n: n[:, 0] ** 2 - n[:, 1] ** 2,
    "nose": lambda n: np.maximum(-n[:, 0], 0.0) ** 4,
    "side": lambda n: n[:, 1] ** 4,
}
SLOW = 0.02


def transport_loss(params, x, v, y, c, thermal, stream, noise):
    """Misfit of the value and of its change along the flight, d F = -C per step (each over its
    own scatter): the values alone leave the slope at the wall several times too steep."""
    values = functools.partial(K.features, thermal=thermal, stream=stream)
    q, dq = jax.jvp(lambda x: K.net(params, values(x, v)), (x,), (v[:, :2],))
    return jnp.mean((q - y) ** 2) + jnp.mean(((dq + c) / noise) ** 2)


@functools.partial(jax.jit, static_argnames=("steps", "size"))
def train_leaving(params, x, v, y, c, thermal, stream, noise, key, steps, size):
    zero = jax.tree.map(jnp.zeros_like, params)

    def body(carry, i):
        params, a, b = carry
        q = jax.random.randint(jax.random.fold_in(key, i), (size,), 0, len(y))
        val, g = jax.value_and_grad(transport_loss)(
            params, x[q], v[q], y[q], c[q], thermal, stream, noise)  # fmt: skip
        a = jax.tree.map(lambda u, h: 0.9 * u + 0.1 * h, a, g)
        b = jax.tree.map(lambda u, h: 0.999 * u + 0.001 * h * h, b, g)
        t, lr = i + 1.0, 2e-3 * 0.5 * (1 + jnp.cos(jnp.pi * i / steps))
        params = jax.tree.map(
            lambda p, u, h: p - (lr * u / (1 - 0.9**t) / (jnp.sqrt(h / (1 - 0.999**t)) + 1e-8))
            .astype(p.dtype), params, a, b)  # fmt: skip
        return (params, a, b), val

    (params, _, _), vals = jax.lax.scan(body, (params, zero, zero), jnp.arange(steps))
    return params, vals


def trained(a, flight, thermal, stream, dt):
    """The value-only network for states that will hit; for the others one that also obeys the
    transport along the flight."""
    root = Path("/tmp/own/states")
    path = root / f"net_{a.gate}_{a.train_seeds}.pkl"
    if path.exists():
        with path.open("rb") as fh:
            net, scale = pickle.load(fh)
    else:
        net, scale = K.learn(a.dump or a.gate, flight, thermal, stream, a.train_seeds)
        with path.open("wb") as fh:
            pickle.dump(jax.tree.map(np.asarray, (net, scale)), fh)
    path = root / f"leaving_{a.gate}.pkl"
    if path.exists():
        with path.open("rb") as fh:
            return [net[0], pickle.load(fh)], scale
    cols = []
    for f in sorted(K.glob.glob(f"{K.ROOT}/{a.dump or a.gate}_s*.npz"))[:5]:
        with np.load(f) as z:
            m = np.abs(z["node_step"] - K.STEP) <= 2 * K.SPAN
            q = [z[k][m] for k in ("node_x", "node_v", "node_lam", "node_coll")]
        keep = ~np.asarray(K.meets(q[0], q[1]))
        cols.append([u[keep] for u in q])
    x, v, y, c = (np.concatenate(u) for u in zip(*cols, strict=True))
    y, c = (y / scale).astype(np.float32), (c / (scale * dt)).astype(np.float32)
    # float32 throughout: positions relative to the disk centre keep their digits in features()
    x, v = jnp.asarray(x), jnp.asarray(v)
    noise = float(np.std(c)) / 0.8  # the value's own scatter is ~0.8 in these units
    params = K.fresh(jax.random.key(3), (K.features(x[:2], v[:2], thermal, stream).shape[1],
                                         96, 96, 96, 1))  # fmt: skip
    params, vals = train_leaving(params, x, v, jnp.asarray(y), jnp.asarray(c), thermal, stream,
                                 noise, jax.random.key(4), a.train_steps, 4096)  # fmt: skip
    print(f"leaving value: {len(y)} nodes, loss {float(vals[:50].mean()):.3f} -> "
          f"{float(vals[-500:].mean()):.3f}", flush=True)  # fmt: skip
    with path.open("wb") as fh:
        pickle.dump(jax.tree.map(np.asarray, params), fh)
    return [net[0], params], scale


def total(known, flight, x, v):
    """``F``: the value of a post-move state, as the backward's ``lam_k`` holds it."""
    return known.rest(x, v) + flight(x, v)[:, 0]


def slopes(x, v, alive, lam, queries, normal, grid, mesh, npc, scale):
    pool, _, _, half, _, _, _, basis = shape.WEIGHTED_ALONG
    return shape.frame_gradients(
        x, v, alive, lam, grid, mesh, npc, scale, 0, basis, 4096, normal, pool, None, queries,
        half, compact=True)[::2]  # fmt: skip


def order_fits(x, v, alive, c, queries, xw, v_in, v_out, normal, grid, npc, scale):
    fit = {"npc_max": npc, "scale": scale, "chunk": 4096, **shape.ORDER_FIT}
    del queries
    c_in = ensemble_device.value_query(x, v, alive, c, grid, xw, v_in, direction=-normal, **fit)
    c_out = ensemble_device.value_query(x, v, alive, c, grid, xw, v_out, direction=normal, **fit)
    return c_in, c_out


def summary(rows, s, title):
    print(title)
    for key in rows[0]:
        x = s * np.array([r[key] for r in rows])  # (steps, estimators): exact last
        e = len(x) ** 0.5
        line = f"  {key:12s} exact {x[:, -1].mean():+.4f}+-{x[:, -1].std(ddof=1) / e:.4f}"
        for i, name in enumerate(NAMES[title.split()[0]]):
            d = x[:, i] - x[:, -1]
            line += f" | {name} - exact {d.mean():+.4f}+-{d.std(ddof=1) / e:.4f}"
        print(line, flush=True)


NAMES = {"slope": ("production", "plain", "split"), "order": ("fit",)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", default="c10_hot_m2")
    ap.add_argument("--dump")
    ap.add_argument("--train-seeds", type=int, default=3)
    ap.add_argument("--train-steps", type=int, default=12000)
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--states", type=int, default=2)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=12)
    ap.add_argument("--partners", type=int, default=16)
    ap.add_argument("--order", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    cfg = V.reference_config(a.gate)[0]
    p0 = float(EM.nominal(cfg, "radius"))
    grid, mesh, sp, params, _, faces, _, wall, _ = EM.build(cfg, "radius", p0, 1)
    dt, mass, fnum = float(params.dt), float(sp.mass[0]), float(params.fnum[0])
    ref = circle_reference.build({**cfg, "hit_map": True, "circle_hit_map": True}, "flight", dt, fnum)
    at = jax.tree.map(lambda q: q[K.STEP], ref)
    after = jax.tree.map(lambda q: q[K.STEP + 1], ref).flight
    thermal = float(np.sqrt(K_BOLTZ * cfg["t_wall"] / mass))
    net, scale_f = trained(a, at.flight, thermal, float(EM.stream_speed(cfg)), dt)
    if a.train_only:
        return
    factor = fnum / (dt * cfg["window"])
    hit = ensemble_device.HitMap(None, jnp.zeros((3, 2)).at[0, 0].set(factor), dt, wall, mass, 0.0,
                                 AnalyticBody(jnp.asarray(K.C), jnp.float64(K.R)))  # fmt: skip
    known = K.Known(net, scale_f, after, thermal, float(EM.stream_speed(cfg)), hit, dt, None)
    dx = (np.asarray(grid.hi) - np.asarray(grid.lo)) / np.asarray(grid.n)
    scale = jnp.concatenate((jnp.asarray(dx), jnp.full(3, np.sqrt(K_BOLTZ * 273.15 / mass))))
    value = jax.jit(functools.partial(total, known, at.flight))
    grad = jax.jit(jax.grad(lambda x, v: total(known, at.flight, x, v).sum()))
    slope_rows, order_rows, jits = [], [], {}
    for s in range(a.first, a.states):
        with K.cached(a, s).open("rb") as fh:
            rec = jax.tree.map(jnp.asarray, pickle.load(fh))
        npc = -(-(int(ensemble_backward.max_occupancy(rec, grid)) + 8) // 256) * 256
        normals = shape.local_normals(rec, grid, mesh, faces).astype(jnp.float32)
        for i in range(1, a.steps):
            rk, prev = (jax.tree.map(lambda q, j=j: q[j], rec) for j in (i, i - 1))
            v0 = np.asarray(ensemble_device.step_v_post(prev))
            ok, w, n = K.about_and_left(K.dataclass_with(prev, v0), None, dt)
            ok &= np.asarray(rk.alive) & (np.asarray(rk.born_face) < 0)
            slot = np.flatnonzero(ok)
            v_in, n, w = v0[slot], n[slot], w[slot]
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            xw = K.C + K.R * n
            start = np.asarray(prev.x)[slot]
            t = ((xw - start) * v_in[:, :2]).sum(1) / (v_in[:, :2] ** 2).sum(1)
            slow = -(v_in[:, :2] * n).sum(1) * dt < SLOW
            size = -(-len(slot) // 256) * 256
            queries = jnp.full(size, -1).at[: len(slot)].set(slot)
            direction = np.zeros((len(ok), 3))
            direction[slot, :2] = n
            if "slope" not in jits:
                jits["slope"] = functools.partial(jax.jit, static_argnames=("npc",))(slopes)
            gains = []
            for again in range(a.repeats):
                key = jax.random.key(1000 * s + 100 * i + again)
                out = np.asarray(ensemble_device.virtual_hit(
                    jnp.asarray(xw), jnp.asarray(n), jnp.asarray(v_in), key, wall, mass, 2))  # fmt: skip
                end = xw + (dt - t)[:, None] * out[:, :2]
                x, v = rk.x.at[slot].set(end), rk.v.at[slot].set(out)
                lam = jnp.where(rk.alive, value(x, v), 0.0)
                gx, lost = jits["slope"](x, v, rk.alive, lam, queries, jnp.asarray(direction), grid,
                                         mesh, npc=npc, scale=scale)  # fmt: skip
                assert float(lost) == 0
                gx = np.asarray(gx)[slot]
                true = np.asarray(grad(jnp.asarray(end), jnp.asarray(out)))
                u = out[:, :2]
                along = (((true - gx) * u).sum(1) / (u * u).sum(1))[:, None] * u
                n3 = jnp.asarray(np.concatenate([n, np.zeros((len(n), 1))], 1))
                part = np.asarray(shape.wall_split(jnp.asarray(gx), jnp.asarray(out), n3,
                                                   -jnp.asarray((true * u).sum(1))))  # fmt: skip
                forms = (gx + along, gx, part, true)
                move = -(v_in - out)[:, :2] * (w * dt)[:, None]
                split = [(g * move).sum(1) for g in forms]
                lift = [(g * n).sum(1) * (move * n).sum(1) for g in forms]
                gains.append([split, lift])
            g, lift = np.mean(gains, 0)  # (estimators, hits)
            row = {}
            for name, f in CONTROLS.items():
                row[name] = g @ f(n)
                row[name + " slow"] = g @ (f(n) * slow)
                row[name + " lift"] = lift @ f(n)  # normal slope x normal shift
                row[name + " slide"] = (g - lift) @ f(n)  # tangential slope x tangential shift
            slope_rows.append(row)
            if a.order:
                order_rows.append(order_row(a, s, i, rk, known, at, normals[i], hit, grid, npc, scale,
                                            sp, slot, xw, v_in, n, w, dt, jits))  # fmt: skip
        print(f"state {s} ({time.time() - t0:.0f}s)", flush=True)
    meta = json.load(open(f"{K.ROOT}/{a.dump or a.gate}_s0.json"))
    unit = K.R / meta["objective"] * cfg["window"]
    print(f"{a.gate}: {len(slope_rows)} steps x {a.repeats} re-emissions, R / J units")
    summary(slope_rows, unit, "slope term")
    if a.order:
        summary(order_rows, unit, "order term")


def order_row(a, s, i, rk, known, at, normal, hit, grid, npc, scale, sp, slot, xw, v_in, n, w, dt,
              jits):  # fmt: skip
    """The exact collision step's increments, summed over the slots and through production's fit."""
    path = Path(f"/tmp/own/states/coll_{a.gate}_{s}_{i}_{a.partners}.npy")
    if path.exists():
        c = np.load(path)
    else:
        basis = V.BASES["base"]
        if "exact" not in jits:
            jits["exact"] = jax.jit(functools.partial(
                ensemble_device._step_pullback_virtual, grid=grid, npc_max=npc, scale=scale, k=32,
                basis=basis, chunk=4096, sp=sp, substeps=1, partners=a.partners, nodes="post",
                pair_score=None, collision_out=True, columns_out=True, fallback_capacity=8192,
                hit_map=hit._replace(cot=None)))  # fmt: skip
        v_post = ensemble_device.step_v_post(rk)
        mu = jnp.where(rk.alive, known.before(rk.x, v_post, normal.astype(jnp.float64),
                                              jax.random.key(50 + i)), 0.0)  # fmt: skip
        ensemble_device.mapped_query = K.exact_query(known)
        xs = (rk, None, None, normal, (jnp.zeros(len(mu), jnp.float32), hit.cot), at)
        c = jits["exact"]((jnp.stack((mu, jnp.zeros_like(mu)), 1), jax.random.key(777 + i)), xs)
        c = np.asarray(c[1][2][0])
        ensemble_device.mapped_query = K.ORIGINAL
        np.save(path, c)
    if "order" not in jits:
        jits["order"] = functools.partial(jax.jit, static_argnames=("npc",))(order_fits)
    n3 = np.concatenate([n, np.zeros((len(n), 1))], 1)
    c_in, c_out = jits["order"](
        rk.x, rk.v, rk.alive, jnp.asarray(c), None, jnp.asarray(xw), jnp.asarray(v_in), rk.v[slot],
        jnp.asarray(n3), grid, npc=npc, scale=scale)  # fmt: skip
    ok, w_in, n_in = K.about_and_left(rk, None, dt)
    slow = -(v_in[:, :2] * n).sum(1) * dt < SLOW
    slow_in = -(np.asarray(rk.v)[:, :2] * n_in).sum(1) * dt < SLOW
    row = {}
    for name, f in CONTROLS.items():
        q, q_in = w * f(n), np.where(ok, w_in * f(np.where(ok[:, None], n_in, 0.0)), 0.0)
        for tag, m, m_in in (("", 1, 1), (" slow", slow, slow_in)):
            row[name + tag] = np.array([(q * m) @ np.asarray(c_out - c_in),
                                        (q * m) @ c[slot] - (q_in * m_in) @ c])  # fmt: skip
        row[name + " in"] = np.array([-q @ np.asarray(c_in), -q_in @ c])
    return row


if __name__ == "__main__":
    main()
