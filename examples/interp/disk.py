"""The disk cases: real captured steps of main's inert flows with a known value.

``B`` and ``F`` (bench.py) are set to a known function: the exact reward of the next free-flight hit
plus a network trained on the values the dumps' particles carried (one for states whose ray meets
the disk, one for the others).  It has the size, the structure and the wall jump of the real value;
its small scales are smoother.  The clouds, the realised collisions and wall hits are the real
ones, over ``FRAMES`` consecutive captured steps.  The value is frozen in time (mid-window).
The dumps on the laptop hold the gas within 0.6 m of the wall: a cell is what is left of it.
Prepared by prepare_disk.py.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from examples.interp import bench, cases
from jax_dsmc.species_data import ARGON

jax.config.update("jax_enable_x64", True)
CACHE = Path("/tmp/chem/adj/bench/disk")
CENTRE, RADIUS, REACH = np.array([5.0, 5.0]), 3.0, 0.6
LOW, WIDTH, SHAPE = np.array([-10.0, 0.0]), 0.5, (60, 20)
FRAMES = 12
LEFT = 150  # moves to the end of the window (mid-window)
DRAWS = 48  # wall draws of the exact mean over a re-emission
EXACT_PARTNERS = 128
NOISE = 0.8  # of a carried value without a dump, in units of the network's scale (as in the dumps)
FD = {  # (R / J) dJ / dR by finite differences: docs/WALLNEXT_RESULTS.md, WALLTRACE_LEVEL_RESULTS.md
    "c03_diff_m2": 0.962, "c10_hot_m2": 0.927, "c25_diff_m2": 0.932, "c10_diff_m2": 0.90,
    "c10_diff_M3_kn02": 0.891,
}  # fmt: skip


@functools.cache
def grid_data(gate):
    with np.load(CACHE / f"{gate}_grid.npz") as z:
        return {k: z[k] for k in z.files}


def stream(gate):
    return float(grid_data(gate)["stream"])


@functools.cache
def kept_cells():
    """The grid cells of the case: ``(ids i64[C], gas volume within REACH, share of all gas)``."""
    k = (np.arange(64) + 0.5) / 64 * WIDTH
    ij = np.stack(np.meshgrid(*map(np.arange, SHAPE), indexing="ij"), -1).reshape(-1, 2)
    dx = np.stack(np.meshgrid(k, k, indexing="ij"), -1).reshape(-1, 2)
    r = np.linalg.norm(LOW + ij[:, None] * WIDTH + dx[None] - CENTRE, axis=-1) - RADIUS
    gas, near = (r > 0).mean(1), ((r > 0) & (r < REACH)).mean(1)
    ids = np.flatnonzero(near > 1e-3)
    return ids, near[ids] * WIDTH**2, near[ids] / gas[ids]


def cell_index(x):
    ij = np.floor((x - LOW) / WIDTH).astype(np.int64)
    return ij[:, 0] * SHAPE[1] + ij[:, 1]


@functools.cache
def context(gate):
    data = grid_data(gate)
    ids, volume, _ = kept_cells()
    total = len(ids)
    place = np.full(SHAPE[0] * SHAPE[1], total)
    place[ids] = np.arange(total)
    ij = np.stack([ids // SHAPE[1], ids % SHAPE[1]], 1)
    block = np.stack([place[(ij[:, 0] + a) * SHAPE[1] + ij[:, 1] + b]
                      for a in (-1, 0, 1) for b in (-1, 0, 1)], 1)  # fmt: skip
    law = bench.Law(cases.argon(), jnp.asarray(ARGON.mass), jnp.asarray(float(data["t_wall"])),
                    jnp.asarray(1.0), jnp.zeros((1, 1)), jnp.zeros((1, 1)), jnp.asarray(1.0))  # fmt: skip
    dt, fnum = float(data["dt"]), float(data["fnum"])
    push = np.zeros((LEFT + 1, 1, 3, 1))
    push[:LEFT, 0, 0, 0] = fnum / (dt * float(data["window"]))
    cold = float(law._replace(temp=jnp.asarray(273.15)).thermal)
    cells = bench.Cells(jnp.asarray(LOW + (ij + 0.5) * WIDTH), jnp.full(2, WIDTH),
                        jnp.asarray(volume), jnp.asarray(block, jnp.int32))  # fmt: skip
    return bench.Context(
        cells, bench.Disk(jnp.asarray(CENTRE), jnp.asarray(RADIUS)), law, jnp.asarray(dt),
        jnp.array([WIDTH, WIDTH, cold, cold, cold]), jnp.zeros(total), jnp.asarray(push),
        jnp.zeros((LEFT + 1, 1, 1)), jnp.asarray(LEFT), jax.random.key(0),
    )  # fmt: skip


# ---- the known value ----------------------------------------------------------------------------
def ballistic(ctx, x, v):
    """Mean reward of the next free-flight hit, however far."""
    t, n = ctx.wall.hit(x, v)
    out = jnp.sqrt(jnp.pi / 2) * ctx.law.thermal * n
    pay = ctx.law.mass * (v - out) @ ctx.push[0, 0, :, 0]
    return jnp.where(jnp.isfinite(t), pay, 0.0)


def features(x, v, thermal, speed):
    """Wall-frame inputs, bounded in the distance (main's known_value.py)."""
    p = x - jnp.asarray(CENTRE)
    r = jnp.linalg.norm(p, axis=1)
    n = p / r[:, None]
    vn = (v[:, :2] * n).sum(1)
    vt = -v[:, 0] * n[:, 1] + v[:, 1] * n[:, 0]
    d = jnp.maximum(r - RADIUS, 0.0)
    w = jnp.stack([vn, vt, jnp.abs(v[:, 2])], 1)
    ray = vn / jnp.maximum(jnp.linalg.norm(v[:, :2], axis=1), 1.0)
    size = jnp.linalg.norm(v, axis=1, keepdims=True) / speed
    near = jnp.stack([jnp.tanh(d / 0.3), jnp.tanh(d / 0.08)], 1)
    return jnp.concatenate([n, near, w / speed, jnp.tanh(w / thermal / 2), ray[:, None], size], 1)


def net(params, f):
    f = f.astype(jnp.float32)
    for w, b in params[:-1]:
        f = jax.nn.silu(f @ w + b)
    w, b = params[-1]
    return (f @ w + b)[:, 0]


class DiskValue(NamedTuple):
    params: object
    scale: jax.Array
    ctx: bench.Context
    speed: jax.Array

    def after(self, x, v):
        """``F`` of a state after a move, ``f64[Q]``."""
        f = features(x, v, self.ctx.law.thermal, self.speed)
        meets = jnp.isfinite(self.ctx.wall.hit(x, v)[0])
        q = jnp.where(meets, net(self.params[0], f), net(self.params[1], f))
        return ballistic(self.ctx, x, v) + self.scale * q.astype(jnp.float64)

    def landed(self, x, v, key):
        """One draw of the next move: reward plus ``F`` where it ends."""
        species = jnp.zeros(len(x), jnp.int32)
        zero = jnp.zeros(len(x))
        p = bench.Points(species, x, v, species, jnp.zeros((len(x), 3)), zero)
        hit = bench.next_hit(p, self.ctx, key)
        end = hit.after.x + self.ctx.dt * hit.after.v[:, :2]
        return hit.reward[:, 0] + self.after(end, hit.after.v)

    def before(self, x, v, key, draws=DRAWS):
        """``B``: the mean over the wall's draws (exact where the state misses)."""
        body = functools.partial(self._add, x=x, v=v)
        return jax.lax.scan(body, 0.0 * x[:, 0], jax.random.split(key, draws))[0] / draws

    def _add(self, total, key, x, v):
        return total + self.landed(x, v, key), None


@functools.cache
def value(gate):
    with np.load(CACHE / f"{gate}_net.npz") as z:
        params = [[(jnp.asarray(z[f"p{i}_{j}_w"]), jnp.asarray(z[f"p{i}_{j}_b"])) for j in range(4)]
                  for i in range(2)]  # fmt: skip
        return DiskValue(params, jnp.asarray(float(z["scale"])), context(gate),
                         jnp.asarray(stream(gate)))  # fmt: skip


# ---- frames -------------------------------------------------------------------------------------
class Raw(NamedTuple):
    """Consecutive captured steps in rows (host arrays, ``-1``/``C`` padded)."""

    cell: np.ndarray
    x: np.ndarray
    v: np.ndarray  # after the step's collisions
    v_before: np.ndarray
    slot: np.ndarray
    was_hit: np.ndarray
    v_in: np.ndarray
    normal: np.ndarray
    now: np.ndarray  # hits in the next move
    x_next: np.ndarray
    v_next: np.ndarray
    lam: np.ndarray


def raw_frames(gate, seed, thin):
    """``FRAMES`` steps from the dump, one row per particle, ``slot`` its row in the next step."""
    with np.load(CACHE / f"{gate}_s{seed}.npz") as file:
        z = {k: file[k] for k in file.files}
    z.setdefault("node_lam", np.full(len(z["node_step"]), np.nan))  # made here: no backward ran
    ids, _, _ = kept_cells()
    place = np.full(SHAPE[0] * SHAPE[1] + 1, len(ids))
    place[ids] = np.arange(len(ids))
    slots = int(max(z["node_slot"].max(), z["hit_slot"].max())) + 1
    keep = np.random.default_rng(seed + 77).random(slots) * thin < 1
    first = int(z["node_step"].min()) + 1
    rows, hits = [], []
    r = np.linalg.norm(z["node_x"] - CENTRE, axis=1) - RADIUS
    for k in range(first, first + FRAMES + 1):
        rows.append(np.flatnonzero((z["node_step"] == k) & keep[z["node_slot"]] & (r < REACH)))
        hits.append(np.flatnonzero((z["hit_step"] == k) & keep[z["hit_slot"]]))
    most = -(-max(map(len, rows)) // 256) * 256
    out = [_raw_step(z, rows[i], rows[i + 1], hits[i], hits[i + 1], slots, place, most)
           for i in range(FRAMES)]  # fmt: skip
    return Raw(*(np.stack(a) for a in zip(*out, strict=True)))


def _raw_step(z, own, later, hit, next_hit, slots, place, most):
    row_of = np.full(slots, -1)
    row_of[z["node_slot"][later]] = np.arange(len(later))
    slot = z["node_slot"][own]
    after = row_of[slot]
    ok = after >= 0
    j = later[np.maximum(after, 0)]
    v = np.where(ok[:, None], z["node_v"][j], z["node_v"][own])
    hit_of = np.full(slots, -1)
    hit_of[z["hit_slot"][next_hit]] = next_hit
    h = hit_of[slot]
    now = (h >= 0) & ok
    v = np.where(now[:, None], z["hit_v_pre"][h], v)  # velocity it hits with
    was_of = np.full(slots, -1)
    was_of[z["hit_slot"][hit]] = hit
    w = was_of[slot]
    was = w >= 0
    x = z["node_x"][own]
    fields = (
        place[cell_index(x)], x, v, z["node_v"][own], after, was,
        np.where(was[:, None], z["hit_v_pre"][w], 0.0), np.where(was[:, None], z["hit_normal"][w], 0.0),
        now, np.where(ok[:, None], z["node_x"][j], x), np.where(ok[:, None], z["node_v"][j], v),
        z["node_lam"][own],
    )  # fmt: skip
    fill = (len(np.unique(place)) - 1, 0.0, 0.0, 0.0, -1, False, 0.0, 0.0, False, 0.0, 0.0, 0.0)
    return tuple(_pad(np.asarray(a), most, f) for a, f in zip(fields, fill, strict=True))


def _pad(a, size, fill):
    out = np.full((size, *a.shape[1:]), fill, a.dtype)
    out[: len(a)] = a
    return out


def _finish(raw, key, known, thin, fnum, patterns, width):
    """The exact values and weights of one frame (:class:`cases.Frames`)."""
    ctx = known.ctx
    k_b, k_p, k_c = jax.random.split(key, 3)
    n = len(raw.cell)
    live = raw.cell < ctx.C
    # empty rows sit far from the disk at rest: no hits, finite values
    x = jnp.where(live[:, None], raw.x, jnp.array([9.0, 5.0]))
    count = jnp.bincount(raw.cell, length=ctx.C + 1)[:-1]
    rate = jnp.maximum(count - 1, 0) * thin * fnum * ctx.dt / ctx.cells.volume
    base = known.before(x, raw.v, k_b)
    before = known.before(x, raw.v_before, k_b)
    after = known.after(x, raw.v_before)
    dx, dv = raw.x_next, raw.v_next
    pay = ctx.law.mass * (raw.v - dv) @ ctx.push[0, 0, :, 0]
    luck = jnp.where(raw.now, pay + known.after(dx, dv) - base, 0.0)
    zero = jnp.zeros((n, 1))
    species = jnp.zeros(n, jnp.int32)
    p = bench.make_points(ctx, raw.cell, x, raw.v, species)
    nodes = bench.Nodes(*p, zero, species, raw.v_before, species)
    here = ctx._replace(rate=rate)
    body = functools.partial(
        _exact_part, nodes=nodes, ctx=here, known=known, base=base, width=width
    )
    exact = jax.lax.scan(body, jnp.zeros(n), jax.random.split(k_c, EXACT_PARTNERS))[0]
    exact = jnp.where(live, exact / EXACT_PARTNERS, 0.0)
    slope = jax.grad(functools.partial(_after_sum, known=known, v=raw.v_before))(x)
    w_out = jnp.where(raw.was_hit, cases.inverse_time(raw.v_in, raw.normal, ctx.dt), 0.0)
    t, normal = ctx.wall.hit(x, raw.v)
    now = live & (t < ctx.dt)
    w_in = jnp.where(now, cases.inverse_time(raw.v, normal, ctx.dt), 0.0)
    shift = -(raw.v_in - raw.v_before)[:, :2] * (w_out * ctx.dt)[:, None]
    # the radius moves the wall along the normal at the hit
    side = jnp.where(raw.was_hit, raw.normal[:, 1] ** 4, 0.0)
    pattern = jnp.append(patterns, jnp.zeros((2, 1)), axis=1)[:, raw.cell]
    weights = jnp.stack([-pattern[0], -pattern[1], -w_in, w_out, -w_in * normal[:, 1] ** 4,
                         w_out * side], 1)  # fmt: skip
    column = functools.partial(jnp.expand_dims, axis=1)
    guess = NOISE * known.scale * jax.random.normal(k_p, (n,))
    fresh = jnp.where(live, jnp.where(jnp.isnan(raw.lam), guess, raw.lam - after), 0.0)
    return cases.Frames(
        raw.cell, x, raw.v, species, raw.slot, raw.v_before, species, column(base), column(luck),
        column(exact), column(before - base), column(after), column(jnp.sum(slope * shift, 1)),
        column(jnp.sum(slope * raw.v_before[:, :2], 1)), shift, side, column(fresh), weights, rate,
    )  # fmt: skip


def _after_sum(x, known, v):
    return jnp.sum(known.after(x, v))


def _exact_part(total, key, nodes, ctx, known, base, width):
    k_p, k_i, k_j = jax.random.split(key, 3)
    pairs = jax.tree.map(_first, bench.draw_pairs(k_p, nodes, ctx, 1, width))
    own, other = bench.pair_points(nodes, pairs)
    far = nodes.cell[:, None] >= ctx.C
    v_i, v_j = jnp.where(far, 0.0, own.v), jnp.where(far, 0.0, other.v)
    four = known.landed(own.x, v_i, k_i) + known.landed(other.x, v_j, k_j) - base - base[pairs.j]
    return total + pairs.w * four, None


def _first(a):
    return a[0]


@functools.partial(jax.jit, static_argnames=("width",))
def finish(raw, key, known, thin, fnum, patterns, width):
    body = functools.partial(_finish_row, known=known, thin=thin, fnum=fnum, patterns=patterns,
                             width=width)  # fmt: skip
    return jax.lax.map(body, (raw, jax.random.split(key, len(raw.cell))))


def _finish_row(xs, **settings):
    return _finish(*xs, **settings)


def disk_case(gate, seed, thin=1):
    """Case ``gate`` with the noise draws ``seed``; ``thin``: keep one particle in this many (their
    weight grows, so the rates stay)."""
    data, known = grid_data(gate), value(gate)
    # dumps 0-3 to develop on, 4-7 (seeds from 100) for the final comparison
    raw = raw_frames(gate, seed % 4 if seed < 100 else 4 + seed % 4, thin)
    ids, _, part = kept_cells()
    most = max(int(np.bincount(c, minlength=len(ids) + 1)[:-1].max()) for c in raw.cell)
    width = -(-(most + 8) // 64) * 64
    # main's volume weights: 0.5 C d ln V / dR, scaled up for the gas of the cell beyond REACH
    patterns = 0.5 * np.stack([data["pattern_radius"][ids], data["pattern_near_side"][ids]])
    patterns = patterns / np.maximum(part, 0.2)
    frames = finish(jax.tree.map(jnp.asarray, raw), jax.random.key(seed), known, float(thin),
                    float(data["fnum"]), jnp.asarray(patterns), width)  # fmt: skip
    start = frames.fresh[-1] * jax.random.rademacher(
        jax.random.key(seed + 5), (len(raw.cell[0]), 1)
    )
    unit = RADIUS / float(data["objective"]) * float(data["window"]) / FRAMES * thin
    return cases.Case(context(gate), frames, jnp.asarray(unit), jnp.asarray(FD[gate]), width, start)
