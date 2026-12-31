"""Cases of the interpolant test: consecutive captured steps with everything the scorer needs.

A :class:`Case` holds ``M`` frames (one per collision step, in forward order) and the exact values at
their particles.  The scorer runs the backward over them and follows the ERROR of the carried
values, so a frame stores, for the particle in row ``i``:

    base        B_k at its state after the collisions (mean over the wall's draws)
    luck        value of its realised next move minus ``base`` (nonzero only if it hits)
    exact       C_k at the same state
    shifted     B_k at its state before the collisions, minus ``base``
    after       F_k at that state;  ``slope`` its x derivative times ``shift``

``weights`` turn the collision increments into gradient terms (columns :data:`TERMS`).
"""

from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from examples.interp import bench, known
from jax_dsmc.collide.vss import collision_rate, species_params
from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.species_data import ARGON

jax.config.update("jax_enable_x64", True)

TERMS = ("volume", "volume_near", "order_in", "order_out", "order_in_side", "order_out_side")
STORE = Path(os.environ.get("INTERP_STORE", "/tmp/chem/adj/bench/slab"))
VERSION = 2  # of the solver: raise it when the stored values change
GRAZING = 0.01  # main's floor of |v_n| / |v| in the hit-time derivative


class Frames(NamedTuple):
    cell: jax.Array  # i32[M, N]
    x: jax.Array
    v: jax.Array  # after the collisions of the step
    species: jax.Array
    slot: jax.Array  # row in frame k + 1, -1: gone
    v_before: jax.Array
    species_before: jax.Array
    base: jax.Array  # f64[M, N, 1]
    luck: jax.Array
    exact: jax.Array
    shifted: jax.Array
    after: jax.Array
    slope: jax.Array  # f64[M, N, 1], dF/dx . shift
    drift: jax.Array  # f64[M, N, 1], v . dF/dx
    shift: jax.Array  # f64[M, N, 2]: displacement of a particle that hit in move k per metre of
    #                   wall motion; 0 for the others
    side: jax.Array  # f64[M, N], sin^4 of the wall angle at that hit (1 on a plane)
    fresh: jax.Array  # f64[M, N, 1], size of the value's noise for a row with slot -1
    weights: jax.Array  # f64[M, N, len(TERMS)]
    rate: jax.Array  # f64[M, C]


class Case(NamedTuple):
    ctx: bench.Context  # of frame 0
    frames: Frames
    unit: jax.Array  # sums over the frames times this: (length / J) dJ / d(wall position)
    fd: jax.Array  # the finite-difference derivative in the same units (slab: 1)
    width: int  # nodes per cell of the tables
    start: jax.Array | None = None  # f64[N, 1]: noise the last frame's values start with


# ---- slab ---------------------------------------------------------------------------------------
class SlabSpec(NamedTuple):
    per_cell: int = 100
    diffuse: float = 1.0
    share: tuple = (1.0,)
    gas: tuple = ((0.0,),)
    wall: tuple = ((0.0,),)
    count: tuple = (0.0,)  # reward of a hit by species
    collisions: float = 0.04  # per particle and step
    steps: int = 60
    window: int = 40
    columns: int = 8  # cells along the wall


# with share (a, b): a P_ab = b P_ba keeps the composition uniform
SLABS = {
    "slab": SlabSpec(),
    "slab_spec": SlabSpec(diffuse=0.0),
    "slab_thin": SlabSpec(per_cell=25, columns=16),
    "slab_dense": SlabSpec(collisions=0.12, columns=6),
    "slab_scarce": SlabSpec(share=(0.95, 0.05), gas=((0.0, 0.0), (0.0, 0.0)),
                            wall=((0.0, 0.0), (0.0, 0.0)), count=(0.0, 3.0)),
    "slab_react": SlabSpec(share=(0.8, 0.2), gas=((0.0, 0.1), (0.4, 0.0)),
                           wall=((0.0, 0.05), (0.2, 0.0)), count=(0.0, 3.0)),
}  # fmt: skip
CELLS, WIDTH, DT, TEMP = 8, 0.5, 1e-4, 273.15


def argon():
    a = ARGON
    pair = (jnp.full((1, 1), q) for q in (a.diam, a.omega, a.tref, a.alpha))
    return species_params(jnp.array([a.mass]), *pair)


def slab_context(spec):
    """Frame 0's context of a slab (index 0: next to the wall), periodic along the wall."""
    sp, mass = argon(), ARGON.mass
    n = len(spec.share)
    law = bench.Law(sp, jnp.asarray(mass), jnp.asarray(TEMP), jnp.asarray(spec.diffuse),
                    jnp.asarray(spec.wall), jnp.asarray(spec.gas), jnp.asarray(K_BOLTZ * TEMP))  # fmt: skip
    c = float(law.thermal)
    w = c * jax.random.normal(jax.random.key(1), (2, 1 << 18, 3))
    rate = spec.collisions / float(jnp.mean(collision_rate(w[0], w[1], 0, 0, sp)))
    i, j = np.meshgrid(np.arange(CELLS), np.arange(spec.columns), indexing="ij")
    centre = (np.stack([i, j], -1).reshape(-1, 2) + 0.5) * WIDTH
    total = CELLS * spec.columns
    block = []
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):  # not across the periodic edge: positions are not wrapped
            ok = (i + a >= 0) & (i + a < CELLS) & (j + b >= 0) & (j + b < spec.columns)
            block.append(np.where(ok, (i + a) * spec.columns + j + b, total).ravel())
    cells = bench.Cells(jnp.asarray(centre), jnp.full(2, WIDTH), jnp.full(total, WIDTH**2),
                        jnp.asarray(np.stack(block, 1), jnp.int32))  # fmt: skip
    on = np.arange(1, spec.steps + 1) > spec.steps - spec.window
    on = np.append(on, False).astype(float)
    push = np.zeros((spec.steps + 1, n, 3, 1))
    push[:, :, 0, 0] = -on[:, None] / (mass * c)
    count = on[:, None, None] * np.asarray(spec.count)[None, :, None]
    scale = jnp.array([WIDTH, WIDTH, c, c, c])
    return bench.Context(cells, bench.Plane(), law, jnp.asarray(DT), scale, jnp.full(total, rate),
                         jnp.asarray(push), jnp.asarray(count), jnp.asarray(spec.steps),
                         jax.random.key(0))  # fmt: skip


def slab_cell(x, columns):
    a = jnp.clip((x / WIDTH).astype(jnp.int32), 0, jnp.array([CELLS, columns]) - 1)
    return a[:, 0] * columns + a[:, 1]


def slab_start(key, spec, ctx):
    n = spec.per_cell * ctx.C
    k = jax.random.split(key, 3)
    size = jnp.array([CELLS, spec.columns]) * WIDTH
    x = jax.random.uniform(k[0], (n, 2)) * size
    v = ctx.law.thermal * jax.random.normal(k[1], (n, 3))
    edge = jnp.cumsum(jnp.asarray(spec.share))[:-1]
    s = jnp.sum(jax.random.uniform(k[2], (n, 1)) > edge, axis=1).astype(jnp.int32)
    return x, v, s


def slab_collide(key, x, v, s, ctx, spec, width):
    """Realised collisions: random disjoint pairs in each cell, accepted at the kernel's rate."""
    del width
    k = jax.random.split(key, 5)
    n = len(s)
    cell = slab_cell(x, spec.columns)
    order = jnp.lexsort((jax.random.uniform(k[0], (n,)), cell))
    a, b = order[:-1], order[1:]
    start = jnp.searchsorted(cell[order], cell[order])
    first = ((jnp.arange(n) - start) % 2 == 0)[:-1] & (cell[a] == cell[b])
    va, vb, sa, sb, q = bench.collide(k[1:4], v[a], v[b], s[a], s[b], ctx)
    yes = first & (jax.random.uniform(k[4], (n - 1,)) < ctx.rate[0] * q)
    ia, ib = jnp.where(yes, a, n), jnp.where(yes, b, n)
    v = v.at[ia].set(va, mode="drop").at[ib].set(vb, mode="drop")
    return v, s.at[ia].set(sa, mode="drop").at[ib].set(sb, mode="drop")


def slab_move(key, x, v, s, ctx, spec):
    """``(x, v, species, hit, reward per move priced 1)`` after one move."""
    t, normal = ctx.wall.hit(x, v)
    hit = t < DT
    out, s_out = bench.re_emit(key, v, normal, s, ctx.law)
    new = jnp.where(hit[:, None], out, v)
    t = jnp.where(hit, t, 0.0)[:, None]
    end = x + t * v[:, :2] + (DT - t) * new[:, :2]
    far = end[:, 0] > CELLS * WIDTH
    end = end.at[:, 0].set(jnp.where(far, 2 * CELLS * WIDTH - end[:, 0], end[:, 0]))
    new = new.at[:, 0].set(jnp.where(far, -new[:, 0], new[:, 0]))
    end = end.at[:, 1].set(end[:, 1] % (spec.columns * WIDTH))
    return end, new, jnp.where(hit, s_out, s), hit


def inverse_time(v, normal, dt):
    """``1 / (|v_n| dt)`` with main's grazing floor."""
    vn = -jnp.sum(v[:, :2] * normal[:, :2], axis=1)
    return 1.0 / (jnp.maximum(vn, GRAZING * jnp.linalg.norm(v[:, :2], axis=1) + 1e-300) * dt)


def _slab_step(carry, k, key, ctx, spec, value, width):
    """Collision k and move k + 1, with the exact values of :class:`Frames`."""
    x, v_pre, s_pre, was_hit, v_in = carry
    k_c, k_m = jax.random.split(jax.random.fold_in(key, k))
    v, s = slab_collide(k_c, x, v_pre, s_pre, ctx, spec, width)
    x1, v1, s1, hit = slab_move(k_m, x, v, s, ctx, spec)
    at = x[:, 0]
    base = value.before(k, at, v, s)
    pay = bench.hit_reward(v - v1, s, ctx, jnp.full(len(s), k))[:, 0]
    luck = jnp.where(hit, pay + value.after(k + 1, x1[:, 0], v1, s1) - base, 0.0)
    after = value.after(k, at, v_pre, s_pre)
    along = functools.partial(value.after, k, v=v_pre, species=s_pre)
    slope = jax.jvp(along, (at,), (jnp.ones_like(at),))[1]
    normal = jnp.zeros((len(s), 3)).at[:, 0].set(1.0)
    w_out = jnp.where(was_hit, inverse_time(v_in, normal, DT), 0.0)
    w_in = jnp.where(hit, inverse_time(v, normal, DT), 0.0)
    shift = -(v_in - v_pre)[:, :2] * (w_out * DT)[:, None]
    first = (at < WIDTH) / WIDTH
    weights = jnp.stack([-0.5 * first, -0.5 * (at < WIDTH), -w_in, w_out, -w_in, w_out], 1)
    column = functools.partial(jnp.expand_dims, axis=1)
    frame = Frames(
        slab_cell(x, spec.columns), x, v, s, jnp.arange(len(s), dtype=jnp.int32), v_pre, s_pre,
        column(base), column(luck), column(value.increment(k, at, v, s)),
        column(value.before(k, at, v_pre, s_pre) - base), column(after),
        column(slope * shift[:, 0]), column(slope * v_pre[:, 0]), shift, jnp.ones(len(s)),
        jnp.zeros((len(s), 1)), weights, ctx.rate,
    )  # fmt: skip
    return (x1, v1, s1, hit, v), frame


@functools.partial(jax.jit, static_argnames=("spec", "width"))
def slab_frames(key, ctx, value, spec, width):
    x, v, s = slab_start(jax.random.fold_in(key, 9999), spec, ctx)
    start = (x, v, s, jnp.zeros(len(s), bool), v)
    body = functools.partial(_slab_step, key=key, ctx=ctx, spec=spec, value=value, width=width)
    return jax.lax.scan(body, start, jnp.arange(spec.steps))[1]


@functools.cache
def slab_value(name, fine=64):
    """``(context, exact values)`` of a slab, solved once and kept in :data:`STORE`."""
    spec = SLABS[name]
    ctx = slab_context(spec)
    tag = hashlib.sha1(repr((spec, fine, CELLS, WIDTH, DT, TEMP, VERSION)).encode()).hexdigest()[
        :10
    ]
    path = STORE / f"{name}_{tag}.npz"
    if path.exists():
        with np.load(path) as z:
            parts = [jnp.asarray(z[k]) for k in ("nu", "own", "other", "wall")]
        lat = known.lattice(CELLS * WIDTH, DT, float(ctx.law.thermal), fine)
        return ctx, known.SlabValue(lat, ctx, ctx.rate[0], *parts, CELLS * WIDTH, DT)
    value = known.solve_slab(ctx, ctx.rate[0], jnp.asarray(spec.share), CELLS * WIDTH, CELLS,
                             spec.steps, fine)  # fmt: skip
    STORE.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(f".{os.getpid()}.npz")
    np.savez(part, nu=value.nu, own=value.own, other=value.other, wall=value.wall)
    part.rename(path)
    return ctx, value


def slab_case(name, seed):
    spec = SLABS[name]
    ctx, value = slab_value(name)
    width = int(np.ceil((spec.per_cell + 7 * np.sqrt(spec.per_cell)) / 8) * 8)
    frames = slab_frames(jax.random.key(seed), ctx, value, spec, width)
    most = int(jax.vmap(functools.partial(jnp.bincount, length=ctx.C))(frames.cell).max())
    if most > width:
        raise RuntimeError(f"{name}: {most} nodes in a cell, tables hold {width}")
    c = float(ctx.law.thermal)
    line = spec.per_cell * ctx.C / (CELLS * WIDTH)  # particles per metre from the wall
    paid = np.dot(spec.share, spec.count) / np.sqrt(2 * np.pi)
    objective = spec.window * line * c * DT * (1 + paid)
    return Case(ctx, frames, jnp.asarray(3.0 / objective), jnp.asarray(1.0), width)


@functools.lru_cache(maxsize=4)
def load(name, seed):
    """The case ``name`` with the particle history ``seed``: a slab, or ``disk:<gate>[/thin]``."""
    if name in SLABS:
        return slab_case(name, seed)
    from examples.interp import disk  # noqa: PLC0415 (disk uses this module)

    gate, _, thin = name.removeprefix("disk:").partition("/")
    return disk.disk_case(gate, seed, int(thin or 1))
