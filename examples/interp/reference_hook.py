"""The integral-form reference (:mod:`reference_gain`) for main's ``reference=`` hook.

Main's backward gives a reference no memory.  None is needed: the reference depends on the flow and
the wall's rewards only, not on the carried values, so its tables are computed BEFORE the sweep by a
small backward of their own (:func:`presolve`): every ``block`` steps, at most ``per_cell``
particles of the captured step as sample points, virtual collisions with the cell's particles,
every value read from the tables of later blocks.  Then

    reference = Index(jnp.arange(steps)).bind(Data)        ->  .fit(tables, scale, split)(x, v)

takes the place of the first-hit impulse: main subtracts it at the fit's nodes and adds it back at
every query, so whatever it gets wrong inside the fit's polynomial space is removed, as today.
Next-move hits stay with main's hit map (``first_move = 1``).

Needed in main (``main_hook.patch``): a reference with the attributes ``scanned`` and ``shared`` is
scanned over the first only, and each step uses ``scanned.bind(shared)``; ``shape_terms`` calls
``reference.build(...)`` (:class:`Builder`) once the capture and the hit map exist.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from examples.interp import bench, reference_gain
from jax_dsmc import ensemble_device
from jax_dsmc.mesh import levelset


class LevelWall(NamedTuple):
    """A level-set body (``flight.Surface``) in the bench's wall interface, seen up to the
    surface's own reach."""

    surface: object

    def hit(self, x, v):
        speed = jnp.linalg.norm(v[:, : x.shape[1]], axis=1)
        t, n = self.surface.trace(x, v, self.surface.body.reach / jnp.maximum(speed, 1e-30))
        return t, n

    def near(self, x):
        d, g = levelset.value_and_grad(self.surface.body, x)
        return d, levelset.unit(g)


class Data(NamedTuple):
    """What a query needs and no step owns (loop invariant)."""

    ctx: bench.Context  # push f64[M + 1, 1, 3, R] of the whole window
    tables: reference_gain.Tables
    settings: object  # static


jax.tree_util.register_pytree_node(
    Data, lambda d: (d[:2], d.settings), lambda s, a: Data(*a, s)
)  # fmt: skip


class Index(NamedTuple):
    """The scanned part: the step number."""

    step: jax.Array

    def bind(self, data):
        return Reference(data, self.step)


class Reference(NamedTuple):
    data: Data
    step: jax.Array

    zero_after_hit = False  # after a next-move hit the gain on the way out is still wanted

    def fit(self, tables, scale, split):
        del scale, split
        return Value(self.field(), tables[-1].ndim == tables[2].ndim)

    def field(self):
        d = self.data
        ctx = shifted(d.ctx, self.step)
        r = ctx.push.shape[-1]
        return reference_gain.Field(ctx, d.tables, jnp.zeros((ctx.C, 1, r)), d.settings)


class Value(NamedTuple):
    field: reference_gain.Field
    scalar: bool  # only the first reward column

    def __call__(self, x, v):
        shape = x.shape[:-1]
        x, v = x.reshape(-1, x.shape[-1]), v.reshape(-1, 3)
        ctx = self.field.ctx
        cell = reference_gain.cell_of(self.field.tables, x, ctx.cells.width)
        zero = jnp.zeros(len(x), jnp.int32)
        points = bench.Points(cell, x, v, zero, jnp.zeros_like(v), jnp.zeros(len(x)))
        y = self.field.reference(points, None)
        return y[:, 0].reshape(shape) if self.scalar else y.reshape(*shape, -1)


def shifted(ctx, step):
    """The context of ``step`` from the window's: rewards by moves from now, moves left."""
    last = ctx.push.shape[0] - 1
    row = jnp.minimum(step + jnp.arange(last + 1), last)
    return ctx._replace(push=ctx.push[row], count=ctx.count[row], left=ctx.left - step)


def context(hit_map, grid, sp, scale, key):
    """The whole window's context (index: step 0) from main's hit map and grid."""
    m, dim = hit_map.cot.shape[0], len(grid.n)
    n = np.asarray(grid.n)
    width = (jnp.asarray(grid.hi) - jnp.asarray(grid.lo)) / n
    index = np.stack(np.meshgrid(*(np.arange(i) for i in n), indexing="ij"), -1).reshape(-1, dim)
    cells = bench.Cells(jnp.asarray(grid.lo) + (index + 0.5) * width, width,
                        jnp.ravel(grid.volume), jnp.zeros((len(index), 0), jnp.int32))  # fmt: skip
    body = hit_map.circle
    round_body = hasattr(body, "radius") and hasattr(body, "centre")
    wall = bench.Disk(body.centre, body.radius) if round_body else LevelWall(body)
    temp = hit_map.wall.temp
    temp = temp[2 * dim] if temp.ndim == 1 else temp[2 * dim, 0]
    none = jnp.zeros((1, 1))
    law = bench.Law(sp, jnp.asarray(hit_map.mass), temp, hit_map.wall.acc[2 * dim], none, none,
                    jnp.asarray(1.0))  # fmt: skip
    push = hit_map.cot if hit_map.cot.ndim == 3 else hit_map.cot[..., None]
    if hit_map.timing_after is not None:  # mean over the time of the hit within its move
        push = push.at[:, :, 1].multiply(1.0 - hit_map.timing_after / hit_map.dt)
    push = jnp.concatenate((push, jnp.zeros_like(push[:1])))[:, None]
    count = jnp.zeros((m + 1, 1, push.shape[-1]))
    return bench.Context(cells, wall, law, jnp.asarray(hit_map.dt), scale, jnp.ravel(grid.volume),
                         push, count, jnp.asarray(m - 1), key)  # fmt: skip


@functools.partial(jax.jit, static_argnames=("settings", "per_cell", "partners", "npc_max"))
def presolve(rec, grid, ctx, settings, npc_max, per_cell=48, partners=8):
    """The tables of a captured window; ``settings`` a :class:`reference_gain.Gain`."""
    m = rec.x.shape[0]
    settings = dataclasses.replace(
        settings, residual="", first_move=0, width=per_cell, blocks=blocks_of(settings, m)
    )
    body = functools.partial(_presolve_step, rec=rec, grid=grid, ctx=ctx, settings=settings,
                             partners=partners, npc_max=npc_max)  # fmt: skip
    return jax.lax.scan(body, settings.init_memory(ctx), jnp.arange(0, m, settings.block))[0]


def blocks_of(settings, steps):
    return -(-steps // settings.block) + 1


def _presolve_step(memory, left, rec, grid, ctx, settings, partners, npc_max):
    k = ctx.left - left
    rec_k = jax.tree.map(functools.partial(jnp.take, indices=k, axis=0), rec)
    nodes, count = thin(rec_k, grid, settings.width, npc_max, ctx.push.shape[-1])
    attempts = ensemble_device.attempts_per_cell(rec_k.pairs, rec_k.x.shape[0])
    rate = 2.0 * attempts / jnp.maximum(count, 1) / rec_k.sigma
    rate = jnp.where((count >= 2) & (rec_k.sigma > 0), rate, 0.0)
    here = shifted(ctx, k)
    here = here._replace(rate=rate, memory=memory, key=jax.random.fold_in(ctx.key, k))
    field = settings.fit(nodes, here)
    pairs = bench.draw_pairs(jax.random.fold_in(here.key, 1), nodes, here, partners, settings.width)
    inc = settings.increments(field, nodes, pairs, here)
    return settings.update(field, nodes, inc, here), None


def thin(rec_k, grid, per_cell, npc_max, columns):
    """The first ``per_cell`` particles of every cell as :class:`bench.Nodes` without values, and
    the cells' full counts."""
    ids, valid, _, _, count = ensemble_device.cell_nodes(rec_k.x, rec_k.alive, grid, npc_max)
    rows = ids[:, :per_cell].ravel()
    cells = jnp.arange(ids.shape[0])[:, None]
    cell = jnp.where(valid[:, :per_cell], cells, ids.shape[0]).ravel().astype(jnp.int32)
    x = rec_k.x[rows].astype(jnp.float64)
    v = ensemble_device.step_v_post(rec_k)[rows].astype(jnp.float64)
    zero, none = jnp.zeros(len(rows), jnp.int32), jnp.zeros((len(rows), columns))
    nodes = bench.Nodes(cell, x, v, zero, jnp.zeros_like(v), jnp.zeros(len(rows)), none, zero, v,
                        zero)  # fmt: skip
    return nodes, count


class Hook(NamedTuple):
    """What main's ``reference=`` receives: the scanned index and the shared arrays."""

    scanned: Index
    shared: Data


@dataclasses.dataclass(frozen=True)
class Builder:
    """Give this as ``reference=`` to ``ensemble_mesh.shape_terms`` (patched main): the tables are
    computed from the captured window just before the sweep."""

    settings: reference_gain.Gain = reference_gain.METHODS["gain"]
    per_cell: int = 48
    partners: int = 8

    def build(self, rec, hit_map, grid, sp, scale, npc_max, key):
        if hit_map is None or hit_map.circle is None:
            raise ValueError("the reference needs the exact hit map (circle or level set)")
        steps = rec.x.shape[0]
        shape = tuple(int(i) for i in grid.n)
        settings = dataclasses.replace(self.settings, grid=shape, open=True)
        ctx = context(hit_map, grid, sp, scale, jax.random.fold_in(key, 0x4EF))
        tables = presolve(rec, grid, ctx, settings, npc_max, self.per_cell, self.partners)
        settings = dataclasses.replace(
            settings, residual="", first_move=1, blocks=blocks_of(settings, steps)
        )
        return Hook(Index(jnp.arange(steps)), Data(ctx, tables, settings))
