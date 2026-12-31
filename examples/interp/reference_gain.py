"""An analytical reference for the carried value: the integral equation along the free flight.

With ``F_j = B_j + C_j`` the value before collision ``j`` and any loss probability ``l(x, v)``,

    F_j = (1 - l) B_j + l g_j,     g_j = B_j + C_j / l      (an identity, whatever ``l`` is)

and ``B_k(x, v) = F_(k+1)(x + v dt, v)`` unless the move hits the wall.  So, along the flight,

    B_k = sum_m  A_(m-1) l_m g_(k+m)(x + m v dt, v)  +  A_n [ impulse + w_(k+n+1)(x_w) ]

``A_m`` the probability of no collision in ``m`` steps, ``n`` the collision steps before the hit and
``w`` the mean value ``F`` of the re-emitted particle.  All that is discontinuous or steep in the
state (the hit, the shadow of the body, the grazing layer, the end of the window) is in the known
factors.  What is fitted is only the gain ``g``: an average over partners and scattering, smooth in
``v`` and in ``x``.  It is a polynomial with 5 to 13 columns per cell, learned from the
increments ``C`` of the later steps (which a backward sweep has already computed).

* ``g`` is exact for collision invariants, so they are reproduced exactly (the weights telescope).
* A scarce species needs no particles of its own: its gain is sampled with the bath's particles
  relabelled (``ghosts``).
* The sum over ``m`` is sampled at ``samples`` collision steps in strata of equal collision
  probability: a query costs that many table look-ups, not a walk through the cells.  Between cell
  centres the tables are interpolated by a random shift of half a cell (mean: linear).
* ``residual``: what is fitted to (carried value - reference), the only use of the carried values:
  ``"mean"`` the cell mean, ``""`` nothing, or a ``jax_dsmc.cell_fit`` basis such as main's.

The memory holds ``g`` and ``w`` averaged over blocks of ``block`` steps for the whole window.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from examples.interp import bench
from jax_dsmc.ensemble_backward import CELL_BASIS

COLUMNS = {"mean": 1, "invariant": 5, "quad": 10, "heat": 13}
POWER = 0.19  # 1 - omega of argon: the collision frequency goes as |v - u|^(2 POWER)


class Tables(NamedTuple):
    """What later steps left behind.  ``L`` blocks of time, by moves left; ``S`` species."""

    gain: jax.Array  # f64[L, C, S, p, R], sums over the block's steps
    wall: jax.Array  # f64[L, C, S, R]
    steps: jax.Array  # f64[L], steps in the block so far
    loss: jax.Array  # f64[C, S], sum over steps of the loss coefficient
    flow: jax.Array  # f64[C, 4], sum of mean velocity and temperature (thermal speed^2)
    seen: jax.Array  # f64[], steps so far
    lookup: jax.Array  # i32[GX, GY], cell of a grid square, the nearest where there is none
    lo: jax.Array  # f64[2]


def monomials(w, count):
    """``f64[..., count]``: 1, w, |w|^2, then the other quadratics, then w |w|^2."""
    e = jnp.sum(w * w, axis=-1)
    x, y, z = w[..., 0], w[..., 1], w[..., 2]
    cols = [jnp.ones_like(e), x, y, z, e, x * y, x * z, y * z, x * x, y * y, x * e, y * e, z * e]
    return jnp.stack(cols[:count], axis=-1)


def columns(v, x, cell, ctx, settings):
    """The gain's functions at states of ``cell``: :func:`monomials` and with ``tilt`` the offset
    from the cell's centre (then no random shift between cells is wanted: ``smooth = 0``)."""
    f = monomials(v / ctx.scale[-1], COLUMNS[settings.basis])
    if not settings.tilt:
        return f
    c = jnp.minimum(cell, ctx.C - 1)
    offset = jnp.clip((x - ctx.cells.centre[c]) / ctx.cells.width, -0.5, 0.5)
    return jnp.concatenate((f, offset), axis=1)


def loss_shape(v, flow):
    """Collision frequency of a VSS gas over its coefficient (within about 1 %)."""
    c2 = jnp.sum((v - flow[..., :3]) ** 2, axis=-1)
    t = jnp.maximum(flow[..., 3], 1e-300)
    return (c2 + t * (1.38 + 0.885 / (1.0 + c2 / t))) ** POWER


def cell_of(tables, x, width):
    i = jnp.floor((x - tables.lo) / width).astype(jnp.int32)
    top = jnp.array(tables.lookup.shape) - 1
    i = jnp.clip(i, 0, top)
    return tables.lookup[tuple(jnp.moveaxis(i, -1, 0))]


def draws(key, shape):
    """Uniforms ``f64[*shape, Q]`` one column per query; ``key`` None: a Weyl sequence in the row
    number (no generator, the same in every call, unrelated to the state)."""
    if key is not None:
        return jax.random.uniform(key, shape)
    row = jnp.arange(1, shape[-1] + 1)
    lead = jnp.arange(np.prod(shape[:-1], dtype=int)).reshape(*shape[:-1], 1)
    return (row * 0.6180339887498949 + (lead + 1) * 0.7548776662466927 * (1 + row % 7)) % 1.0


class Path(NamedTuple):
    """Flights of ``n`` collision steps from ``x``, the first after one move from ``left``."""

    x: jax.Array
    v: jax.Array
    species: jax.Array
    n: jax.Array  # i32[Q]
    left: jax.Array  # moves left at the start
    loss: jax.Array  # loss probability used to place the samples


class Field(NamedTuple):
    ctx: bench.Context
    tables: Tables
    offset: jax.Array  # f64[C, S, R], fitted remainder
    settings: object  # static
    rest: object = None  # polynomial remainder (bench.CellPolynomial)

    def loss_at(self, cell, species, v):
        t = self.tables
        flow = t.flow[cell] / jnp.maximum(t.seen, 1.0)
        coefficient = t.loss[cell, species] / jnp.maximum(t.seen, 1.0)
        return jnp.clip(coefficient * loss_shape(v, flow), 0.0, 0.9)

    def gas(self, path, key):
        """``(f64[Q, R], survivors f64[Q])``: the gain met on the way."""
        q = self.settings.samples
        total = -jnp.expm1(path.n * jnp.log1p(-path.loss))
        dim, rows = path.x.shape[1], len(path.n)
        u = draws(key, (q, 1 + dim, rows))
        body = functools.partial(self._stratum, path=path, total=total)
        zero = jnp.zeros((len(path.n), self.tables.wall.shape[-1]))
        init = (zero, jnp.ones(len(path.n)), jnp.zeros(len(path.n), jnp.int32))
        (out, alive, _), _ = jax.lax.scan(body, init, (jnp.arange(q), u))
        return out, alive

    def _stratum(self, carry, xs, path, total):
        out, alive, start = carry
        i, (u, *shift) = xs[0], xs[1]
        shift = jnp.stack(shift, axis=1) - 0.5
        q = self.settings.samples
        inner = jnp.log1p(-total * (i + 1) / q) / jnp.log1p(-jnp.maximum(path.loss, 1e-12))
        end = jnp.where(i + 1 == q, path.n, jnp.ceil(inner - 1e-9).astype(jnp.int32))
        end = jnp.clip(end, start, path.n)
        size = end - start
        m = start + 1 + jnp.minimum((u * size).astype(jnp.int32), jnp.maximum(size - 1, 0))
        width = self.ctx.cells.width
        x = path.x + (m * self.ctx.dt)[:, None] * path.v[:, : path.x.shape[1]]
        cell = cell_of(self.tables, x + shift * width * self.settings.smooth, width)
        lost = -jnp.expm1(size * jnp.log1p(-self.loss_at(cell, path.species, path.v)))
        g = self.gain_at(path.left - m, cell, path.species, path.v, x)
        met = size > 0
        if self.settings.open:
            top = self.tables.lo + jnp.array(self.tables.lookup.shape) * width
            met = met & jnp.all((x >= self.tables.lo) & (x <= top), axis=1)
        out = out + (alive * lost)[:, None] * jnp.where(met[:, None], g, 0.0)
        return (out, alive * (1.0 - lost), end), None

    def block(self, left):
        rows = self.tables.steps.shape[0]
        return jnp.clip(left // self.settings.block, 0, rows - 1)

    def gain_at(self, left, cell, species, v, x):
        b = self.block(left)
        steps = jnp.maximum(self.tables.steps[b], 1.0)
        coef = self.tables.gain[b, cell, species] / steps[:, None, None]
        f = columns(v, x, cell, self.ctx, self.settings)
        value = jnp.einsum("qp,qpr->qr", f, coef)
        return jnp.where((left > 0)[:, None], value, 0.0)  # no collision after the last move

    def reference(self, points, key):
        ctx = self.ctx
        t, normal = ctx.wall.hit(points.x, points.v)
        c = jnp.minimum(points.cell, ctx.C - 1)
        before = jnp.where(jnp.isfinite(t), t, 0.0) / ctx.dt
        move = jnp.floor(jnp.minimum(before, 1e6)).astype(jnp.int32)
        hits = jnp.isfinite(t) & (move < ctx.left) & (move >= self.settings.first_move)
        n = jnp.where(hits, move, ctx.left)
        loss = self.loss_at(c, points.species, points.v)
        left = jnp.broadcast_to(ctx.left, n.shape)
        keys = (None,) * 3 if key is None else jax.random.split(key, 3)
        path = Path(points.x, points.v, points.species, n.astype(jnp.int32), left, loss)
        value, alive = self.gas(path, keys[0])
        wall = self.wall_value(points, t, normal, move, keys[1:])
        return value + jnp.where(hits[:, None], alive[:, None] * wall, 0.0)

    def wall_value(self, points, t, normal, move, keys):
        """Mean reward of the hit plus the mean value of what leaves the wall."""
        ctx, law = self.ctx, self.ctx.law
        spec = points.v - 2.0 * jnp.sum(points.v * normal, axis=1, keepdims=True) * normal
        mean = law.diffuse * jnp.sqrt(jnp.pi / 2) * law.thermal * normal
        out = mean + (1.0 - law.diffuse) * spec
        m = jnp.clip(move, 0, ctx.push.shape[0] - 1)
        pay = bench.hit_reward(points.v - out, points.species, ctx, m)
        dim = points.x.shape[1]
        x = points.x + jnp.where(jnp.isfinite(t), t, 0.0)[:, None] * points.v[:, :dim]
        left = ctx.left - move - 1
        b = self.block(left)
        width = ctx.cells.width
        n = normal[:, :dim]
        shift = (draws(keys[0], (dim, len(move))).T - 0.5) * width
        shift = shift - jnp.sum(shift * n, axis=1, keepdims=True) * n  # along the wall
        near = cell_of(self.tables, x + shift + 1e-6 * n, width)
        steps = jnp.maximum(self.tables.steps[b], 1.0)
        later = law.diffuse * self.tables.wall[b, near, points.species] / steps[:, None]
        if self.settings.specular:
            n = jnp.maximum(left, 0).astype(jnp.int32)
            loss = self.loss_at(near, points.species, spec)
            path = Path(x, spec, points.species, n, left + 1, loss)
            later = later + (1.0 - law.diffuse) * self.gas(path, keys[1])[0]
        return pay + jnp.where((left >= 0)[:, None], later, 0.0)

    def before(self, points, key):
        """The reference of ``F_k``, the value before the collisions of this step."""
        c = jnp.minimum(points.cell, self.ctx.C - 1)
        loss = self.loss_at(c, points.species, points.v)[:, None]
        left = jnp.broadcast_to(self.ctx.left, c.shape)
        gain = self.gain_at(left, c, points.species, points.v, points.x)
        return (1.0 - loss) * self.reference(points, key) + loss * gain

    def query(self, points, key):
        c = jnp.minimum(points.cell, self.ctx.C - 1)
        value = self.reference(points, key) + self.offset[c, points.species]
        if self.rest is not None:
            value = value + self.rest.query(points, key)
        return jnp.where((points.cell < self.ctx.C)[:, None], value, 0.0)


jax.tree_util.register_pytree_node(
    Field, lambda f: ((*f[:3], f.rest), f.settings), lambda s, a: Field(*a[:3], s, a[3])
)


# ---- learning the gain ----------------------------------------------------------------------------
def cell_solve(cell, f, y, w, cells):
    """Weighted least squares per cell, ``f64[C, p, R]``; cells with fewer than 1.5 p nodes keep
    their mean only."""
    p = f.shape[1]
    fw = f * w[:, None]
    m = jnp.zeros((cells + 1, p, p)).at[cell].add(fw[:, :, None] * f[:, None])[:-1]
    b = jnp.zeros((cells + 1, p, y.shape[1])).at[cell].add(fw[:, :, None] * y[:, None])[:-1]
    count = jnp.zeros(cells + 1).at[cell].add(jnp.where(w > 0, 1.0, 0.0))[:-1]
    order = jnp.where(count[:, None] >= 1.5 * p, 1.0, jnp.arange(p) < 1)
    m = m * order[:, :, None] * order[:, None]
    size = jnp.maximum(jnp.trace(m, axis1=1, axis2=2) / p, 1e-300)
    ridge = jnp.where(order > 0, 1e-9 * size[:, None], size[:, None])
    m = m + jnp.eye(p) * ridge[:, :, None]
    return jnp.linalg.solve(m, b * order[:, :, None])


def ghost_pairs(key, nodes, ctx, species, width):
    """One virtual collision of every node taken as a particle of ``species`` with a real
    member of its cell."""
    k = jax.random.split(key, 5)
    ids, _, rank, count = bench.tables(nodes.cell, ctx.C, width)
    n, c = len(rank), jnp.minimum(nodes.cell, ctx.C - 1)
    step = jax.random.randint(k[0], (n,), 0, jnp.maximum(count[c] - 1, 1))
    j = ids[c, (rank + 1 + step) % jnp.maximum(count[c], 1)]
    own = jnp.full(n, species, nodes.species.dtype)
    vi, vj, si, sj, q = bench.collide(k[1:], nodes.v, nodes.v[j], own, nodes.species[j], ctx)
    live = (nodes.cell < ctx.C) & (count[c] >= 2)
    pairs = bench.Pairs(j, vi, vj, si, sj, jnp.where(live, ctx.rate[c] * q, 0.0))
    return nodes._replace(species=own), pairs


@dataclasses.dataclass(frozen=True)
class Gain(bench.Method):
    """The reference above as a method of the bench."""

    name: str = "gain"
    basis: str = "quad"
    residual: str = "mean"
    samples: int = 6
    block: int = 4
    blocks: int = 64
    smooth: float = 1.0
    ghosts: int = 4  # virtual collisions per relabelled node, for every species after the first
    emitted: int = 32
    specular: bool = False
    tilt: bool = False  # linear in x within a cell: cells wider than the mean free path
    slope_draws: int = 16
    slope_fit: bool = False
    open: bool = False  # a particle that leaves the grid is gone (else: the nearest cell goes on)
    first_move: int = 0  # 1: the next move's hits are somebody else's (main's hit map)
    grid: tuple = (64, 64)

    def init_memory(self, ctx):
        s, r = ctx.law.S, ctx.count.shape[-1]
        c, dim = ctx.C, ctx.cells.centre.shape[1]
        p = COLUMNS[self.basis] + (dim if self.tilt else 0)
        lo = jnp.min(ctx.cells.centre, axis=0) - 0.5 * ctx.cells.width
        i = jnp.stack(jnp.meshgrid(*(jnp.arange(n) for n in self.grid), indexing="ij"), -1)
        at = lo + (i.reshape(-1, 2) + 0.5) * ctx.cells.width
        gap = functools.partial(_nearest, centre=ctx.cells.centre, volume=ctx.cells.volume)
        lookup = jax.lax.map(gap, at, batch_size=256).reshape(self.grid).astype(jnp.int32)
        return Tables(
            jnp.zeros((self.blocks, c, s, p, r)), jnp.zeros((self.blocks, c, s, r)),
            jnp.zeros(self.blocks), jnp.zeros((c, s)), jnp.zeros((c, 4)), jnp.zeros(()), lookup, lo,
        )  # fmt: skip

    def fit(self, nodes, ctx):
        s, r = ctx.law.S, ctx.count.shape[-1]
        field = Field(ctx._replace(memory=()), ctx.memory, jnp.zeros((ctx.C, s, r)), self)
        if self.residual == "":
            return field
        rest = nodes.value - field.reference(nodes.points, jax.random.fold_in(ctx.key, 11))
        live = nodes.cell < ctx.C
        if self.residual != "mean":
            poly = bench.cell_polynomial(nodes, rest, live, ctx, self.residual, self.width)
            return field._replace(rest=poly)
        rest = jnp.where(live[:, None], rest, 0.0)
        total = jnp.zeros((ctx.C + 1, s, r)).at[nodes.cell, nodes.species].add(rest)[:-1]
        count = jnp.zeros((ctx.C + 1, s)).at[nodes.cell, nodes.species].add(1.0)[:-1]
        return field._replace(offset=total / (count + 1.0)[:, :, None])

    def increments(self, field, nodes, pairs, ctx):
        """Main's form; the first species' samples of the gain are kept for :meth:`update`."""
        return bench.query_increments(field, nodes, pairs, ctx.key)

    def update(self, field, nodes, inc, ctx):
        old = ctx.memory
        flow = _flow(nodes, ctx)
        scale = jnp.maximum(old.seen, 0.0)
        parts, losses = [], []
        for s in range(ctx.law.S):
            use, change, collisions = self._samples(field, nodes, inc, ctx, s)
            shape = loss_shape(use.v, flow[jnp.minimum(use.cell, ctx.C - 1)])
            sums = jnp.zeros((ctx.C + 1, 2)).at[use.cell].add(jnp.stack((collisions, shape), 1))
            losses.append(sums[:-1, 0] / jnp.maximum(sums[:-1, 1], 1e-300))
            new = old._replace(flow=old.flow + flow, seen=scale + 1.0,
                               loss=old.loss.at[:, s].add(losses[-1]))  # fmt: skip
            loss = field._replace(tables=new).loss_at(
                jnp.minimum(use.cell, ctx.C - 1), use.species, use.v)  # fmt: skip
            here = field.query(use.points, jax.random.fold_in(ctx.key, 12 + s))
            y = here + change / jnp.maximum(loss, 1e-12)[:, None]
            w = jnp.where((use.cell < ctx.C) & (use.species == s) & (loss > 0), loss, 0.0)
            f = columns(use.v, use.x, use.cell, ctx, self)
            parts.append(cell_solve(use.cell, f, y, w, ctx.C))
        new = old._replace(flow=old.flow + flow, seen=scale + 1.0,
                           loss=old.loss + jnp.stack(losses, 1))  # fmt: skip
        b = field.block(ctx.left)
        new = new._replace(gain=old.gain.at[b].add(jnp.stack(parts, 1)),
                           steps=old.steps.at[b].add(1.0))  # fmt: skip
        wall = self._wall(field, new, ctx)
        return new._replace(wall=old.wall.at[b].add(wall))

    def slopes(self, points, nodes, ctx):
        """``dF/dx`` of the reference itself: differences over a quarter cell with the same random
        numbers, mean over ``slope_draws`` of them; ``slope_fit`` adds main's fit of the rest."""
        s, r = ctx.law.S, ctx.count.shape[-1]
        field = Field(ctx._replace(memory=()), ctx.memory, jnp.zeros((ctx.C, s, r)), self)
        keys = jax.random.split(jax.random.fold_in(ctx.key, 14), self.slope_draws)
        slope = functools.partial(_difference, field=field, points=points)
        out = jnp.mean(jax.lax.map(slope, keys), axis=0)
        if self.slope_fit:
            known = field.before(nodes.points, jax.random.fold_in(ctx.key, 15))
            out = out + bench.main_slopes(
                points, nodes._replace(value=nodes.value - known), ctx, self.width
            )
        return jnp.where((points.cell < ctx.C)[:, None, None], out, 0.0)

    def _samples(self, field, nodes, inc, ctx, s):
        """``(states, their increments, their expected collisions)`` of species ``s``."""
        c = jnp.minimum(nodes.cell, ctx.C - 1)
        if s == 0:
            flow = _flow(nodes, ctx)[c]
            rate = jnp.where(nodes.cell < ctx.C, ctx.rate[c] * _mean_rate(nodes.v, flow, ctx), 0.0)
            return nodes, inc, rate
        total, rate, use = 0.0, 0.0, nodes
        for i in range(self.ghosts):
            key = jax.random.fold_in(ctx.key, 100 + 10 * s + i)
            use, pairs = ghost_pairs(key, nodes, ctx, s, self.width)
            total = total + _ghost_increment(field, use, nodes, pairs, key) / self.ghosts
            rate = rate + pairs.w / self.ghosts
        return use, total, rate

    def _wall(self, field, new, ctx):
        """Mean ``F`` of a particle re-emitted at the wall nearest to every cell's centre."""
        s, r, m = ctx.law.S, ctx.count.shape[-1], self.emitted
        centre = ctx.cells.centre
        d, n = ctx.wall.near(centre)
        foot = jnp.repeat(centre - d[:, None] * n, m, axis=0)
        dim = centre.shape[1]
        normal = jnp.repeat(jnp.pad(n, ((0, 0), (0, 3 - dim))), m, axis=0)
        k = jax.random.split(jax.random.fold_in(ctx.key, 13), 4)
        later = field._replace(tables=new)
        out = []
        for a in range(s):
            start = jnp.full(len(foot), a, jnp.int32)
            v, to = bench.re_emit(k[0], -normal, normal, start, ctx.law)
            part = jax.random.uniform(k[1], (len(foot), 1)) * ctx.dt
            x = foot + part * v[:, :dim]
            cell = cell_of(new, x, ctx.cells.width)
            points = bench.make_points(ctx, cell, x, v, to)
            before = field.query(points, k[2])
            loss = later.loss_at(cell, to, v)[:, None]
            gain = later.gain_at(jnp.broadcast_to(ctx.left, start.shape), cell, to, v, x)
            value = (1 - loss) * before + loss * gain
            out.append(value.reshape(ctx.C, m, r).mean(1))
        return jnp.stack(out, 1)


def _difference(key, field, points):
    """``f64[Q, D, R]``: central difference in x of :meth:`Field.before`, one set of draws."""
    out = []
    for d, h in enumerate(0.25 * field.ctx.cells.width):
        ends = [field.before(points._replace(x=points.x.at[:, d].add(e * h)), key) for e in (1, -1)]
        out.append((ends[0] - ends[1]) / (2.0 * h))
    return jnp.stack(out, axis=1)


def _ghost_increment(field, use, nodes, pairs, key):
    k = jax.random.split(key, 4)
    p, j = use.points, pairs.j
    own = p._replace(v=pairs.vi, species=pairs.si)
    partner = nodes.points
    partner = jax.tree.map(functools.partial(jnp.take, indices=j, axis=0), partner)
    partner = partner._replace(cell=p.cell)
    other = partner._replace(v=pairs.vj, species=pairs.sj)
    four = field.query(own, k[0]) + field.query(other, k[1])
    four = four - field.query(p, k[2]) - field.query(partner, k[3])
    return pairs.w[:, None] * four


def _mean_rate(v, flow, ctx):
    """``<sigma g>`` of a VSS particle in a Maxwellian: the shape times its coefficient."""
    ref = jnp.array([[1.0, 0.0, 0.0]])
    unit = bench.collision_rate(ref, 0 * ref, 0, 0, ctx.law.sp)[0]  # sigma g at g = 1
    return unit * loss_shape(v, flow)


def _flow(nodes, ctx):
    """Mean velocity and temperature ``f64[C, 4]``."""
    live = jnp.where(nodes.cell < ctx.C, 1.0, 0.0)
    count = jnp.maximum(jnp.zeros(ctx.C + 1).at[nodes.cell].add(live), 1.0)
    u = jnp.zeros((ctx.C + 1, 3)).at[nodes.cell].add(nodes.v * live[:, None]) / count[:, None]
    c2 = jnp.sum((nodes.v - u[nodes.cell]) ** 2, axis=1) * live
    t = jnp.zeros(ctx.C + 1).at[nodes.cell].add(c2) / (3.0 * count)
    return jnp.concatenate((u, t[:, None]), axis=1)[:-1]


def _nearest(x, centre, volume):
    gap = jnp.sum((centre - x) ** 2, axis=1)
    return jnp.argmin(jnp.where(volume > 0, gap, jnp.inf))


METHODS = {
    m.name: m
    for m in (
        Gain(),
        Gain(name="gain-only", residual=""),
        Gain(name="gain-inv", basis="invariant"),
        Gain(name="gain-heat", basis="heat"),
        Gain(name="gain-spec", specular=True),
        Gain(name="gain-tilt", tilt=True, smooth=0.0),
        Gain(name="gain-slope", slope_fit=True),
        Gain(name="gain-lin", residual="cell:lin:adapt1.5:guard32:both"),
        Gain(name="gain-main", residual=CELL_BASIS),
    )
}
