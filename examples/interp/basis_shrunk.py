"""Main's cell polynomial with shrunk coefficients in place of its order rules and guards.

Same monomials, same evaluation, one solve per cell.  In a cell's own units (offsets from its mean over
the cell width and over its thermal speed) the value is

    f(x, v) + side(v) d(x, v) + e_species(x, v),      side = sign(v . n) in a cell at a wall, else 0,

``f`` main's cubic, ``d`` and ``e`` quadratics.  Each group of coefficients has a Gaussian prior about 0
whose variance (relative to the noise of one node) is common to all cells of a class (at a wall or not)
and is estimated from the values themselves by a few fixed-point steps of the marginal likelihood
(:func:`estimate`).  The constant, the linear terms and |v|^2 are fitted freely, so momentum and energy
stay exact.  This replaces ``adapt``, ``guard``, the three separate fits of a wall cell and the separate
fit of each species: a side or species with few particles borrows from the rest instead of losing orders.

:func:`fit_split` returns main's own :class:`cell_fit.SplitField` with ``d`` added or subtracted, so a query
is one plain polynomial (24 products in 2-D), without main's 24 x 24 leverage test.  :func:`install`
puts it into the production backward without a change to main's files:

    from examples.interp import basis_shrunk
    basis = basis_shrunk.install()      # before the backward is traced; pass it as the backward basis
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from examples.interp import bench
from jax_dsmc import cell_fit

jax.config.update("jax_enable_x64", True)
POLY = "cubicv"
BASIS = "cell:cubicv:align0.9:both"  # no adapt, no guard
GROUPS = ("free", "lin", "quad", "cubic", "side", "side_lin", "side_quad", "own", "own_lin",
          "own_quad")  # fmt: skip
START = (1e4, 1e3, 0.3, 0.01, 1.0, 0.3, 0.03, 1.0, 0.3, 0.03)
HELD = ("free", "lin")
LOW, HIGH = 1e-6, 1e3


class Layout(NamedTuple):
    """Columns of the cell solve (numpy, static)."""

    turn: np.ndarray  # f64[p, p]: rows of the column functions in monomials
    group: np.ndarray  # int[q], group of each column of the solve
    size: np.ndarray  # f64[q], prior variance of the column over its group's
    low: int  # the first ``low`` functions (orders 0 to 2) also occur in d and e


@functools.lru_cache
def layout(dim, species):
    terms = cell_fit.monomials(POLY, dim)
    p = len(terms)
    turn = np.eye(p)
    squares = [terms.index((dim + a, dim + a)) for a in range(3)]
    # the squares of the velocity as |v|^2 and two functions without trace
    turn[np.ix_(squares, squares)] = np.array([[1, 1, 1], [1, -1, 0], [1, 1, -2]]) / np.sqrt(
        [[3], [2], [6]]
    )
    group = np.array([min(len(t), 3) for t in terms])
    group[squares[0]] = 0
    # (v . v')^n written out: a mixed monomial's variance is its multinomial number
    many = [_orderings(t) for t in terms]
    low = sum(len(t) <= 2 for t in terms)
    part = group[:low].copy()
    part[0], part[squares[0]] = 0, 2
    groups = [group, np.where(part == 0, 4, part + 4)]
    if species > 1:
        groups += [np.where(part == 0, 7, part + 7)] * species
    size = np.concatenate([many] + [many[:low]] * (len(groups) - 1))
    return Layout(turn, np.concatenate(groups), size, low)


def _orderings(term):
    out = float(np.prod(np.arange(1, len(term) + 1)))
    for a in set(term):
        out /= float(np.prod(np.arange(1, term.count(a) + 1)))
    return out


class System(NamedTuple):
    """Normal equations of every cell: ``gram f64[C, q, q]``, ``rhs f64[C, q, R]``, sum of squares
    ``power f64[C, R]``, node numbers ``count``."""

    gram: jax.Array
    rhs: jax.Array
    power: jax.Array
    count: jax.Array


def solve(system, tau, lay):
    """Coefficients, diagonal of the inverse and residual power under the variances ``f64[C, G]``."""
    prior = tau[:, lay.group] * lay.size
    # solve in units of the prior's width: well conditioned for any variance
    root = jnp.sqrt(prior)
    a = system.gram * root[:, :, None] * root[:, None] + jnp.eye(prior.shape[1])
    chol = jnp.linalg.cholesky(a)
    beta = jax.scipy.linalg.cho_solve((chol, True), system.rhs * root[..., None])
    inverse = jax.scipy.linalg.cho_solve(
        (chol, True), jnp.broadcast_to(jnp.eye(prior.shape[1]), a.shape)
    )
    # the posterior variance of a coefficient over its prior variance
    share = jnp.diagonal(inverse, axis1=1, axis2=2)
    left = system.power - jnp.sum(system.rhs * root[..., None] * beta, 1)
    return beta, root, share, left


def estimate(system, group, rounds, lay, held):
    """Variances ``f64[2, G]`` by MacKay's fixed point: sum of squared coefficients (noise units) over
    the number of coefficients the data determine."""
    tau = jnp.broadcast_to(jnp.asarray(START), (2, len(GROUPS)))
    step = functools.partial(_round, system=system, cls=group, lay=lay, held=held)
    return jax.lax.fori_loop(0, rounds, step, tau)


def _round(i, tau, system, cls, lay, held):
    del i
    beta, _, share, left = solve(system, tau[cls], lay)
    n = system.count[:, None]
    use = (n > 4) & (left > 0.0)
    noise = jnp.where(use, left / jnp.maximum(n, 1), 1.0)
    # beta in prior widths: beta^2 tau is the squared coefficient over its multinomial number
    square = jnp.sum(jnp.where(use, 1.0 / noise, 0.0)[:, None] * beta**2, 2)
    known = jnp.sum(use, 1)[:, None] * (1.0 - share)
    columns = jnp.asarray(np.eye(len(GROUPS))[lay.group])
    member = jnp.eye(2)[cls]
    top = jnp.einsum("cq,qg,ck->kg", square, columns, member)
    low = jnp.einsum("cq,qg,ck->kg", known, columns, member)
    new = jnp.clip(tau * (top + 1e-3) / (low + 1e-3), LOW, HIGH)
    return jnp.where(held, tau, new)


def fit_nodes(x, v, valid, value, species, normal, scale, n_species, rounds):
    """Coefficients of main's monomials in main's scaled offsets, ``f64[C, S, 3, p, R]`` (ahead, behind,
    both), and the centre ``f64[C, D + 3]`` in main's scale."""
    dim = x.shape[-1]
    lay = layout(dim, n_species)
    raw = jnp.concatenate((x, v), -1)
    w = valid.astype(raw.dtype)
    n = jnp.maximum(w.sum(1), 1.0)
    centre = jnp.einsum("cp,cpk->ck", w, raw) / n[:, None]
    off = (raw - centre[:, None]) * w[..., None]
    speed = jnp.sqrt(jnp.sum(off[..., dim:] ** 2, (1, 2)) / (3.0 * n))
    speed = jnp.where(speed > 0.0, speed, 1.0)
    own = jnp.concatenate(
        (jnp.broadcast_to(scale[:dim], (len(n), dim)), jnp.repeat(speed[:, None], 3, 1)), 1
    )
    f = cell_fit.features(off / own[:, None], POLY) @ lay.turn.T
    side = jnp.sign(jnp.einsum("cpk,ck->cp", v, normal))
    blocks = [f, side[..., None] * f[..., : lay.low]]
    if n_species > 1:
        blocks += [(species == s)[..., None] * f[..., : lay.low] for s in range(n_species)]
    design = jnp.concatenate(blocks, -1) * w[..., None]
    y = jnp.where(valid[..., None], value, 0.0)
    y = (y - jnp.sum(y, 1, keepdims=True) / n[:, None, None]) * w[..., None]
    mean = jnp.sum(jnp.where(valid[..., None], value, 0.0), 1) / n[:, None]
    system = System(jnp.einsum("cpi,cpj->cij", design, design),
                    jnp.einsum("cpi,cpr->cir", design, y), jnp.sum(y * y, 1), w.sum(1))  # fmt: skip
    cls = jnp.any(normal != 0.0, 1).astype(int)
    tau = estimate(system, cls, rounds, lay, jnp.asarray([g in HELD for g in GROUPS]))
    beta, root, _, _ = solve(system, tau[cls], lay)
    beta = beta * root[..., None]
    p = f.shape[-1]
    parts = [_combine(beta, mean, lay, p, s, n_species) for s in range(n_species)]
    ratio = jnp.concatenate((scale / own, jnp.ones((len(n), 1))), 1)
    table = cell_fit._factor_table(POLY, dim)
    units = jnp.prod(ratio[:, table], -1)  # (C, p)
    out = jnp.einsum("csair,ij->csajr", jnp.stack(parts, 1), lay.turn)
    return out * units[:, None, None, :, None], centre / scale, tau


def _combine(beta, mean, lay, p, s, n_species):
    """``f64[C, 3, p, R]``: one species' ahead, behind and two-sided coefficients."""
    low = lay.low
    f = beta[:, :p].at[:, 0].add(mean)
    d = beta[:, p : p + low]
    if n_species > 1:
        start = p + low * (1 + s)
        f = f.at[:, :low].add(beta[:, start : start + low])
    return jnp.stack((f.at[:, :low].add(d), f.at[:, :low].add(-d), f), 1)


def fit_split(node_x, node_v, node_valid, node_val, node_normal, normal, complex_, scale, basis,
              own_x=None, own_valid=None, rounds=6):  # fmt: skip
    """Drop-in for :func:`cell_fit.fit_split` (one species)."""
    del node_normal, basis, own_x, own_valid
    val = node_val if node_val.ndim == 3 else node_val[..., None]
    flat = jnp.where(complex_[:, None], 0.0, normal)
    zero = jnp.zeros(node_valid.shape, jnp.int32)
    beta, centre, _ = fit_nodes(node_x, node_v, node_valid, val, zero, flat, scale, 1, rounds)
    beta = beta[:, 0] if node_val.ndim == 3 else beta[:, 0, :, :, 0]
    empty = jnp.zeros(centre.shape[0], bool)
    ahead, behind, both = (cell_fit.CellField(centre, beta[:, i]) for i in range(3))
    return cell_fit.SplitField(ahead, behind, both, normal, complex_, empty, empty)


ORIGINAL = cell_fit.fit_split


def _dispatch(*args, **kwargs):
    """Only fits of :data:`BASIS` are replaced; the silhouette's and slope's fits stay main's."""
    basis = args[8] if len(args) > 8 else kwargs["basis"]
    return (fit_split if basis == BASIS else ORIGINAL)(*args, **kwargs)


def install():
    """Replace the collision fit of the production backward; returns the basis to run it with."""
    cell_fit.fit_split = _dispatch
    return BASIS


class SpeciesField(NamedTuple):
    centre: jax.Array
    beta: jax.Array  # f64[C, S, 3, p, R]
    normal: jax.Array
    scale: jax.Array

    def query(self, points, key):
        del key
        last = self.centre.shape[0]
        c = jnp.minimum(points.cell, last - 1)
        return self.at(c, points.x, points.v, points.species, points.normal)

    def at(self, c, x, v, species, near):
        toward = jnp.sum(v * self.normal[c], 1)
        wall = jnp.any(near != 0.0, 1) & (toward != 0.0)
        part = jnp.where(wall, jnp.where(toward > 0.0, 0, 1), 2)
        f = cell_fit.features(jnp.concatenate((x, v), 1) / self.scale - self.centre[c], POLY)
        return jnp.einsum("qp,qpr->qr", f, self.beta[c, species, part])


@dataclasses.dataclass(frozen=True)
class Shrunk(bench.Method):
    name: str = "shrunk"
    rounds: int = 6

    def fit(self, nodes, ctx):
        ids, valid, _, _ = bench.tables(nodes.cell, ctx.C, self.width)
        ref = bench.OneHit(ctx)
        misses = ctx.wall.hit(nodes.x, nodes.v)[0] >= ctx.dt
        value = (nodes.value - ref(nodes.points))[ids]
        node_normal = jnp.where(valid[..., None], nodes.normal[ids], 0.0)
        normal, complex_ = cell_fit.cell_normals(node_normal, valid, 0.9)
        normal = jnp.where(complex_[:, None], 0.0, normal)
        beta, centre, _ = fit_nodes(
            nodes.x[ids], nodes.v[ids], valid & misses[ids], value, nodes.species[ids], normal,
            ctx.scale, ctx.law.S, self.rounds,
        )  # fmt: skip
        return bench.Mapped(SpeciesField(centre, beta, normal, ctx.scale), ctx, ref)


METHODS = {m.name: m for m in (Shrunk(), Shrunk("shrunk-fixed", rounds=0))}
