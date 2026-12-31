"""Weak-form collision increments as methods of the common test (:mod:`bench`).

    cd /tmp/chem/main_snap && python3 -m examples.interp.score --module weak_methods \\
        --cases slab slab_react --methods main weak

The field is main's (:class:`bench.Main`: split cubic, hit map, one-hit reference).  Only the
increments change.  With ``Pi`` the unsplit cell polynomial of each species,

    C_i = [exact action on Pi: all partners, all angles, all species outcomes]
          + [sampled increments of (full field - Pi), in cells near the wall only].

The second line is main's estimator applied to the remainder, so the sum has the mean of
main's estimator with infinitely many partners, whatever ``Pi`` is.
"""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp

from examples.interp import bench, weak_ops
from jax_dsmc import cell_fit
from jax_dsmc.collide.vss import collision_rate


def plain_parts(poly_field):
    """``(centre f64[S, C, 5], beta f64[S, C, p, R])`` of the unsplit fits of a
    :class:`bench.CellPolynomial`, at the highest degree each cell allows."""
    parts = poly_field.fields.parts
    n = poly_field.fields.normal.shape[1]
    return parts.centre[:, 2 * n :], parts.levels[:, 2 * n :, -1]


def plain_value(centre, beta, points, scale, poly):
    """The unsplit polynomial of each point's species at the points, no guard."""
    c = jnp.minimum(points.cell, centre.shape[1] - 1)
    o = jnp.concatenate((points.x, points.v), axis=1) / scale - centre[points.species, c]
    out = jnp.einsum("qk,qkr->qr", cell_fit.features(o, poly), beta[points.species, c])
    return jnp.where((points.cell < centre.shape[1])[:, None], out, 0.0)


def _coefficients(beta, poly):
    """One column's ``(b0, b1, B, C)`` without the position terms."""
    return (beta[0], *weak_ops.tensors(beta, poly, 2))


def _cell_column(beta, centre, x, v, species, q, change, cosines, poly):
    """One cell, one column: ``f64[P]`` increments.  ``beta [S, p]``, ``q [P, P]`` the expected
    collisions, ``change [P, P, S, S]`` the outcome probabilities ``a -> b`` of a member."""
    mid, half = 0.5 * (v[:, None] + v[None]), 0.5 * (v[:, None] - v[None])
    gain, here = 0.0, 0.0
    for s in range(beta.shape[0]):
        coef = _coefficients(beta[s], poly)
        o = jnp.concatenate((x - centre[s, :2], jnp.zeros_like(v)), axis=1)
        place = cell_fit.features(o, poly) @ beta[s] - beta[s, 0]
        z = jnp.concatenate((x, v), axis=1) - centre[s]
        here = here + jnp.where(species == s, cell_fit.features(z, poly) @ beta[s], 0.0)
        own = weak_ops.scattered_mean(mid - centre[s, 2:], half, coef, cosines) + place[:, None]
        # the partner of pair (i, j) is the own particle of pair (j, i)
        gain = gain + change[:, :, s] * own + change[:, :, s].T * own.T
    return jnp.sum(q * (gain - here[:, None] - here), axis=1)


def _outcomes(species, energy_part, gas):
    """``f64[P, P, S]``: probability that member ``i`` of pair ``(i, j)`` leaves as species b."""
    s = gas.shape[0]
    off = gas * (1.0 - jnp.eye(s))
    leave = off[species][:, None] * energy_part[..., None]
    stay = 1.0 - jnp.sum(leave, axis=-1, keepdims=True)
    return leave + stay * jax.nn.one_hot(species, s)[:, None]


def _one_cell(args, law, scale, poly):
    x, v, species, valid, rate, centre, beta = args
    q = collision_rate(v[:, None], v[None], 0, 0, law.sp) * rate
    pair = valid[:, None] & valid[None] & ~jnp.eye(len(v), dtype=bool)
    q = jnp.where(pair, q, 0.0) / jnp.maximum(jnp.sum(valid) - 1, 1)
    energy = 0.25 * law.mass * jnp.sum((v[:, None] - v[None]) ** 2, axis=-1)
    change = _outcomes(species, energy / (energy + law.energy), law.gas)
    cosines = weak_ops.cosine_moments(law.sp.alpha[0, 0])
    column = functools.partial(
        _cell_column, centre=centre, x=x / scale[:2], v=v / scale[2:], species=species, q=q,
        change=change, cosines=cosines, poly=poly,
    )  # fmt: skip
    return jax.vmap(column, in_axes=2, out_axes=1)(beta)


def closed_increments(centre, beta, nodes, ctx, width, poly, batch=16):
    """The exact action of the cell's collisions on the unsplit polynomials, ``f64[N, R]``."""
    ids, valid, rank, _ = bench.tables(nodes.cell, ctx.C, width)
    args = (nodes.x[ids], nodes.v[ids], nodes.species[ids], valid, ctx.rate,
            jnp.swapaxes(centre, 0, 1), jnp.swapaxes(beta, 0, 1))  # fmt: skip
    body = functools.partial(_one_cell, law=ctx.law, scale=ctx.scale, poly=poly)
    table = jax.lax.map(body, args, batch_size=batch)
    c = jnp.minimum(nodes.cell, ctx.C - 1)
    out = table[c, jnp.minimum(rank, width - 1)]
    return jnp.where((nodes.cell < ctx.C)[:, None], out, 0.0)


@dataclasses.dataclass(frozen=True)
class Weak(bench.Main):
    """``remainder``: "sampled" near the wall (unbiased), or "none" (the polynomial alone)."""

    name: str = "weak"
    remainder: str = "sampled"

    def increments(self, field, nodes, pairs, ctx):
        poly = cell_fit.parse(self.basis).poly
        centre, beta = plain_parts(field.inner)
        out = closed_increments(centre, beta, nodes, ctx, self.width, poly)
        if self.remainder == "none":
            return out
        rest = Remainder(field, centre, beta, ctx.scale, poly)
        inc = bench.query_increments(rest, nodes, pairs, ctx.key)
        near = ctx.wall.near(ctx.cells.centre)[0] < 2.6 * ctx.cells.width[0]
        return out + jnp.where(near[jnp.minimum(nodes.cell, ctx.C - 1)][:, None], inc, 0.0)


@functools.partial(jax.tree_util.register_dataclass,
                   data_fields=["field", "centre", "beta", "scale"], meta_fields=["poly"])  # fmt: skip
@dataclasses.dataclass(frozen=True)
class Remainder:
    """The full field minus the unsplit polynomial."""

    field: object
    centre: jax.Array
    beta: jax.Array
    scale: jax.Array
    poly: str

    def query(self, points, key):
        plain = plain_value(self.centre, self.beta, points, self.scale, self.poly)
        return self.field.query(points, key) - plain


@dataclasses.dataclass(frozen=True)
class Truth(bench.Main):
    """Control (cheating): main's field for the boundary moves, exact values for what
    ``exact`` names: "increments" (no error in C at all, as if collisions were perfect)."""

    name: str = "true-inc"
    case: str = "slab"

    def increments(self, field, nodes, pairs, ctx):
        from examples.interp import cases  # noqa: PLC0415 -- a control on the slab cases only

        del field, pairs
        value = cases.slab_value(self.case)[1]
        k = value.own.shape[0] - ctx.left
        return value.increment(k, nodes.x[:, 0], nodes.v, nodes.species)[:, None]


METHODS = {m.name: m for m in (Weak(), Weak(name="weak-poly", remainder="none"), Truth())}
