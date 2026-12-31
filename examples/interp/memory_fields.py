"""Value fields that remember later (already processed) steps: methods for examples/interp/bench.py.

:class:`Memory` keeps, for every cell, species and side of the wall, the sums of a least-squares
fit (normal matrix, right-hand side, weight).  Each backward step multiplies them by ``gamma`` and
adds the step's nodes, so a fit sees about ``1 / (1 - gamma)`` steps.  The field is

    one-hit reference + memory polynomial (cubic in v) + fit of the present nodes' residual,

the last with a low order (``now``): it carries what changes from step to step (level, slopes),
the memory what needs many nodes (curvature).  ``now="mean"`` corrects the level only,
``now=None`` nothing.  With ``gamma = 0`` and ``now=None`` this is main.

Memory: per species, cell and side (3) ``p (p + 1)`` doubles, p = 24 for cubicv in the plane.

    cd /tmp/chem/main_snap && python3 -m examples.interp.score --cases slab --module memory_fields \\
        --methods main mem.9+lin
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from examples.interp import bench
from jax_dsmc import cell_fit

SIDES = 3  # ahead (leaving the wall), behind, both


class Sums(NamedTuple):
    """Accumulated normal equations; leading axes (species, side, cell)."""

    a: jax.Array  # (S, 3, C, p, p)
    b: jax.Array  # (S, 3, C, p, R)
    count: jax.Array  # (S, 3, C), sum of the weights
    centre: jax.Array  # (C, 5) scaled coordinates about which the monomials are taken
    normal: jax.Array  # (C, 3) the cells' wall normal, 0 away from the wall
    known: jax.Array  # bool[C], the centre is set


def empty_sums(ctx, p):
    shape = (ctx.law.S, SIDES, ctx.C)
    columns = ctx.push.shape[-1]
    return Sums(jnp.zeros((*shape, p, p)), jnp.zeros((*shape, p, columns)), jnp.zeros(shape),
                jnp.zeros((ctx.C, 5)), jnp.zeros((ctx.C, 3)), jnp.zeros(ctx.C, bool))  # fmt: skip


def cell_frame(old, z, valid, normal):
    """The memory's centre and normal: fixed when a cell first holds nodes."""
    n = jnp.maximum(jnp.sum(valid, 1), 1)[:, None]
    centre = jnp.sum(jnp.where(valid[..., None], z, 0.0), 1) / n
    wall, _ = cell_fit.cell_normals(normal, valid, 0.0)
    has = jnp.any(valid, 1)
    keep = old.known[:, None]
    centre = jnp.where(keep, old.centre, centre)
    seen = jnp.any(old.normal != 0, 1, keepdims=True)
    return centre, jnp.where(seen, old.normal, wall), old.known | has


def add_nodes(old, nodes, value, use, ctx, poly, gamma, width):
    """``gamma * old`` plus this step's nodes ``use`` with targets ``value f64[N, R]``."""
    ids, valid, _, _ = bench.tables(nodes.cell, ctx.C, width)
    z = jnp.concatenate((nodes.x, nodes.v), 1) / ctx.scale
    centre, normal, known = cell_frame(old, z[ids], valid, nodes.normal[ids])
    design = cell_fit.features(z[ids] - centre[:, None], poly)
    ahead = jnp.einsum("cpk,ck->cp", nodes.v[ids], normal) > 0
    kind = nodes.species[ids]
    side = jnp.stack((ahead, ~ahead, jnp.ones_like(ahead)))
    own = jnp.arange(ctx.law.S)[:, None, None] == kind[None]
    weight = (own[:, None] & side[None] & (valid & use[ids])[None, None]).astype(float)
    a = jnp.einsum("cpi,sgcp,cpj->sgcij", design, weight, design)
    b = jnp.einsum("cpi,sgcp,cpr->sgcir", design, weight, value[ids])
    return Sums(gamma * old.a + a, gamma * old.b + b, gamma * old.count + weight.sum(-1),
                centre, normal, known)  # fmt: skip


def solve(a, b, count, centre, poly, spec):
    """:class:`cell_fit.CellField` of one species and side from the sums (as cell_fit._fit_guard)."""
    order = jnp.asarray(cell_fit.orders(poly, 2))
    sizes = cell_fit._prefix_sizes(poly, 2)
    p = a.shape[-1]
    scale = jnp.trace(a, axis1=1, axis2=2) / p
    ridge = jnp.full(p, spec.ridge).at[0].set(0.0)
    eye = jnp.eye(p)
    m = a + (scale[:, None] * ridge)[:, :, None] * eye
    m = jnp.where((count > 0)[:, None, None], m, eye)
    # a cell with too few nodes for order g never uses the rows of g; keep them factorisable
    m = m + 1e-12 * jnp.maximum(scale, 1e-300)[:, None, None] * eye
    allowed = jnp.sum(jnp.asarray(sizes)[None] * spec.adapt <= count[:, None], 1) - 1
    top = jnp.clip(allowed, 0, int(max(cell_fit.orders(poly, 2))))
    keep = order[None] <= top[:, None]
    m = jnp.where(keep[:, :, None] & keep[:, None], m, eye)
    whiten = jax.scipy.linalg.solve_triangular(
        jnp.linalg.cholesky(m), jnp.broadcast_to(eye, m.shape), lower=True
    )
    u = jnp.einsum("cij,cjr->cir", whiten, jnp.where(keep[..., None], b, 0.0))
    levels = []
    for size in sizes:
        beta = jnp.einsum("cji,cjr->cir", whiten[:, :size, :size], u[:, :size])
        levels.append(jnp.pad(beta, ((0, 0), (0, p - size), (0, 0))))
    levels = jnp.stack(levels, 1)
    return cell_fit.CellField(centre, levels[:, -1], levels, whiten, top)


def memory_polynomial(sums, ctx, basis):
    """The memory as :class:`bench.CellPolynomial` (main's evaluation: sides, guard)."""
    spec = cell_fit.parse(basis)
    fields = []
    for s in range(ctx.law.S):
        part = functools.partial(solve, centre=sums.centre, poly=spec.poly, spec=spec)
        ahead, behind, both = (
            part(sums.a[s, g], sums.b[s, g], sums.count[s, g]) for g in range(SIDES)
        )
        none = jnp.zeros(ctx.C, bool)
        split = cell_fit.SplitField(ahead, behind, both, sums.normal, none,
                                    sums.count[s, 0] <= 0, sums.count[s, 1] <= 0)  # fmt: skip
        fields.append(cell_fit.stack(split))
    return bench.CellPolynomial(jax.tree.map(bench._stack, *fields), ctx.scale, basis)


class Sum(NamedTuple):
    parts: tuple

    def query(self, points, key):
        return sum(p.query(points, key) for p in self.parts)


@dataclasses.dataclass(frozen=True)
class Memory(bench.Method):
    gamma: float = 0.9
    basis: str = "cell:cubicv:adapt1.5:guard32:both"
    now: str | None = "cell:lin:adapt1.5:guard32:align0.9:both"
    include: bool = True  # the present nodes are in the memory when it is used
    reference: bool = True

    @property
    def columns(self):
        return len(cell_fit.orders(cell_fit.parse(self.basis).poly, 2))

    def init_memory(self, ctx):
        empty = empty_sums(ctx, self.columns)
        return (empty, empty)  # with and without the present nodes

    def targets(self, nodes, ctx):
        """``(reference, value - reference, nodes that miss)``."""
        ref = bench.OneHit(ctx) if self.reference else None
        value = nodes.value - ref(nodes.points) if self.reference else nodes.value
        misses = ctx.wall.hit(nodes.x, nodes.v)[0] >= ctx.dt
        return ref, value, misses & (nodes.cell < ctx.C)

    def advance(self, nodes, ctx):
        ref, value, use = self.targets(nodes, ctx)
        poly = cell_fit.parse(self.basis).poly
        sums = add_nodes(ctx.memory[0], nodes, value, use, ctx, poly, self.gamma, self.width)
        return ref, value, use, sums

    def fit(self, nodes, ctx):
        ref, value, use, sums = self.advance(nodes, ctx)
        first = ~jnp.any(ctx.memory[0].count > 0)
        if not self.include:
            old = ctx.memory[0]
            sums = jax.tree.map(functools.partial(bench._where, first), sums, old)
        past = memory_polynomial(sums, ctx, self.basis)
        if self.now is None:
            return bench.Mapped(past, ctx, ref)
        rest = value - past.query(nodes.points, None)
        present = bench.cell_polynomial(nodes, rest, use, ctx, self.now, self.width)
        return bench.Mapped(Sum((past, present)), ctx, ref)

    def update(self, field, nodes, inc, ctx):
        del field, inc
        return (self.advance(nodes, ctx)[3], ctx.memory[0])


LIN = "cell:lin:adapt1.5:guard32:align0.9:both"
MEAN = "cell:mean:adapt1.5:guard32:align0.9:both"
QUAD = "cell:quad:adapt1.5:guard32:align0.9:both"
METHODS = {
    m.name: m
    for m in (
        Memory(name="mem.0", gamma=0.0, now=None),
        Memory(name="mem.8", gamma=0.8, now=None),
        Memory(name="mem.9", gamma=0.9, now=None),
        Memory(name="mem.9+mean", gamma=0.9, now=MEAN),
        Memory(name="mem.9+lin", gamma=0.9, now=LIN),
        Memory(name="mem.95+lin", gamma=0.95, now=LIN),
        Memory(name="mem.95+mean", gamma=0.95, now=MEAN),
        Memory(name="mem.9+quad", gamma=0.9, now=QUAD),
        Memory(name="past.9+lin", gamma=0.9, now=LIN, include=False),
        Memory(name="cub.95+lin", gamma=0.95, now=LIN,
               basis="cell:cubic:adapt1.5:guard32:both"),
    )
}  # fmt: skip
