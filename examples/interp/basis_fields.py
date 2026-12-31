"""Representations of the carried value for :mod:`examples.interp.basis_slab`.

Each is a hashable object with ``start() -> state``, ``fit(tables, state) -> (field, state)`` and
``value(field, cell, species, y, v) -> f64[Q, R]``.

* ``Main``: production's fit (:mod:`jax_dsmc.cell_fit`), split at ``v . n = 0``, one per species.
* ``Covariance``: the value is a Gaussian process in each cell.  Its covariance is a sum of parts, each
  with its own variance relative to the noise of one node: constant, linear, quadratic and cubic products
  of the centred velocity (a polynomial with shrunk coefficients), a bounded kernel in velocity and
  position, and the same parts multiplied by the side ``sign(v . n)`` (the difference between the
  sides of a wall cell) or by the equality of species (the difference between species).  One solve of the
  cell's own nodes replaces the choice of order, the leverage guard and the three split fits.  The
  variances are shared by all cells of a class (near a wall or not) and follow the largest marginal
  likelihood, one gradient step per fit.
* ``Pooled``: one rich fit over all copies of a cell, for comparison only.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from examples.interp import basis_cov, basis_shrunk
from jax_dsmc import cell_fit

MAIN = "cell:cubicv:adapt1.5:guard32:align0.9:both"


def _normal3(sign):
    return jnp.stack((jnp.zeros_like(sign), sign, jnp.zeros_like(sign)), -1)


class Main(NamedTuple):
    basis: str = MAIN
    n_species: int = 1

    def start(self):
        return jnp.zeros(())

    def fit(self, tab, state):
        """The split fit of each species' nodes; rows ``species * C + cell``."""
        rep = functools.partial(jnp.tile, reps=(self.n_species, 1))
        kinds = jnp.repeat(jnp.arange(self.n_species), tab.ids.shape[0])[:, None]
        valid = rep(tab.valid) & (rep(tab.species) == kinds)
        z = jnp.tile(tab.z, (self.n_species, 1, 1))
        val = jnp.tile(tab.val, (self.n_species, 1, 1))
        normal = _normal3(jnp.tile(tab.normal, self.n_species))
        node_normal = jnp.broadcast_to(normal[:, None], (*valid.shape, 3))
        field = cell_fit.fit_split(
            z[..., :1], z[..., 1:], valid, val, node_normal, normal,
            jnp.zeros(valid.shape[0], bool), jnp.ones(4), self.basis,
        )  # fmt: skip
        return cell_fit.stack(field), state

    def value(self, field, cell, sp, y, v):
        c = sp * (field.normal.shape[0] // self.n_species) + cell
        return cell_fit.evaluate(
            field, c, y[:, None], v, jnp.ones(4), self.basis, q_normal=field.normal[c]
        )


PARTS = ("lin", "energy", "quad", "cubic", "kernel", "side", "side_lin", "side_kernel",
         "own", "own_lin", "own_kernel", "len_v", "len_y")  # fmt: skip
START = dict(lin=1.0, energy=0.3, quad=0.3, cubic=0.01, kernel=0.3, side=1.0, side_lin=0.3, side_kernel=0.1,
             own=0.3, own_lin=0.1, own_kernel=0.1, len_v=1.5, len_y=1.0)  # fmt: skip


class CovField(NamedTuple):
    z: jax.Array  # (C, P, 4) scaled
    kind: jax.Array  # (C, P, 2): side, species
    alpha: jax.Array  # (C, P, R)
    centre: jax.Array
    scale: jax.Array
    normal: jax.Array
    logs: jax.Array  # (C, parts)
    mean: jax.Array  # (C, R)


def covariance(a, ka, b, kb, logs, off):
    """``k`` between scaled states ``a (.., 4)`` and ``b (.., 4)`` with kinds (side, species)."""
    h = jnp.where(off, 0.0, jnp.exp(logs))
    h = {n: h[..., i] for i, n in enumerate(PARTS)}
    ln = {n: jnp.exp(logs[..., PARTS.index(n)]) for n in ("len_v", "len_y")}
    vv = jnp.sum(a[..., 1:] * b[..., 1:], -1)
    line = vv + a[..., 0] * b[..., 0]
    d2 = jnp.sum((a[..., 1:] - b[..., 1:]) ** 2, -1) / ln["len_v"] ** 2
    d2 = d2 + (a[..., 0] - b[..., 0]) ** 2 / ln["len_y"] ** 2
    ker = jnp.exp(-0.5 * d2)
    side = ka[..., 0] * kb[..., 0]
    same = (ka[..., 1] == kb[..., 1]).astype(ker.dtype)
    even = (jnp.sum(a[..., 1:] ** 2, -1) - 3.0) * (jnp.sum(b[..., 1:] ** 2, -1) - 3.0)
    out = (
        BIG
        + h["lin"] * line
        + h["energy"] * even
        + h["quad"] * vv**2
        + h["cubic"] * vv**3
        + h["kernel"] * ker
    )
    out = out + side * (h["side"] + h["side_lin"] * line + h["side_kernel"] * ker)
    return out + same * (h["own"] + h["own_lin"] * line + h["own_kernel"] * ker)


BIG = 1e4  # variance of the constant about the cell mean, relative to the noise
TUNE_CELLS = 256


class CovState(NamedTuple):
    logs: jax.Array  # (3 classes, parts)
    m: jax.Array
    s: jax.Array
    t: jax.Array


class Covariance(NamedTuple):
    """``off``: parts left out.  ``held``: parts kept at ``init``.  ``rate``: step of the likelihood ascent (0: fixed variances)."""

    off: tuple = ("own", "own_lin", "own_kernel")
    held: tuple = ()
    rate: float = 0.1
    init: tuple = ()
    batch: int = 16384

    def start(self):
        logs = jnp.log(jnp.asarray([{**START, **dict(self.init)}[n] for n in PARTS]))
        logs = jnp.broadcast_to(logs, (3, len(PARTS)))
        return CovState(logs, jnp.zeros_like(logs), jnp.zeros_like(logs), jnp.zeros(()))

    def mask(self):
        return jnp.asarray([n in self.off for n in PARTS])

    def fit(self, tab, state):
        w = tab.valid.astype(jnp.float64)
        n = jnp.maximum(w.sum(1), 1.0)
        centre = jnp.einsum("cp,cpk->ck", w, tab.z) / n[:, None]
        d = (tab.z - centre[:, None]) * w[..., None]
        temp = jnp.sqrt(jnp.sum(d[..., 1:] ** 2, (1, 2)) / (3.0 * n) + 1e-12)
        scale = jnp.stack((jnp.ones_like(temp), temp, temp, temp), 1)
        side = jnp.sign(tab.z[..., 2] * tab.normal[:, None])
        kind = jnp.stack((side, tab.species.astype(jnp.float64)), -1)
        z = d / scale[:, None]
        mean = jnp.einsum("cp,cpr->cr", w, tab.val) / n[:, None]
        y = (tab.val - mean[:, None]) * w[..., None]
        group = jnp.where(tab.normal > 0, 0, jnp.where(tab.normal < 0, 2, 1))
        off = self.mask()
        if self.rate:
            state = self.tune(state, z, kind, tab.valid, y, group, off)
        logs = state.logs[group]
        chol = _factor(z, kind, tab.valid, logs, off)
        alpha = jax.vmap(functools.partial(_chol_solve))(chol, y)
        return CovField(z, kind, alpha, centre, scale, tab.normal, logs, mean), state

    def tune(self, state, z, kind, valid, y, group, off):
        """One Adam step up the likelihood on a sample of cells, those with values only."""
        pick = jnp.linspace(0, z.shape[0] - 1, min(TUNE_CELLS, z.shape[0])).astype(int)
        # evenly spaced numbers can miss a class: shift by the position in the sample
        pick = (pick + jnp.arange(pick.size) % 7) % z.shape[0]
        args = (z[pick], kind[pick], valid[pick], y[pick], group[pick], off)
        g = jax.grad(evidence)(state.logs, *args)
        held = jnp.asarray([n in self.held for n in PARTS])
        g = jnp.where(off | held | ~jnp.isfinite(g), 0.0, g)
        t = state.t + 1.0
        m, s = 0.8 * state.m + 0.2 * g, 0.95 * state.s + 0.05 * g * g
        up = m / (1 - 0.8**t) / (jnp.sqrt(s / (1 - 0.95**t)) + 1e-8)
        logs = jnp.clip(state.logs + self.rate * up, LOW, HIGH)
        use = jnp.any(y != 0.0)
        return jax.tree.map(functools.partial(jnp.where, use), CovState(logs, m, s, t), state)

    def value(self, field, cell, sp, y, v):
        ask = functools.partial(_ask, field=field, off=self.mask())
        z = jnp.concatenate((y[:, None], v), 1)
        return jax.lax.map(ask, (cell, sp, z), batch_size=self.batch)


LOW = jnp.log(jnp.asarray([1e-4] * 11 + [0.3, 0.3]))
HIGH = jnp.log(jnp.asarray([1e4] * 11 + [6.0, 6.0]))


def _ask(args, field, off):
    c, sp, z = args
    q = (z - field.centre[c]) / field.scale[c]
    kq = jnp.stack((jnp.sign(z[2] * field.normal[c]), sp.astype(jnp.float64)))
    k = covariance(q, kq, field.z[c], field.kind[c], field.logs[c], off)
    return field.mean[c] + k @ field.alpha[c]


def _factor(z, kind, valid, logs, off):
    k = covariance(
        z[:, :, None], kind[:, :, None], z[:, None], kind[:, None], logs[:, None, None], off
    )
    both = valid[:, :, None] & valid[:, None]
    return jnp.linalg.cholesky(jnp.where(both, k, 0.0) + jnp.eye(z.shape[1]))


def _chol_solve(chol, y):
    return jax.scipy.linalg.cho_solve((chol, True), y)


def evidence(logs, z, kind, valid, y, group, off):
    """Mean log marginal likelihood per node, each cell and column with its own noise scale."""
    chol = _factor(z, kind, valid, logs[group], off)
    half = jax.vmap(functools.partial(jax.scipy.linalg.solve_triangular, lower=True))(chol, y)
    n = jnp.sum(valid, 1)
    fit = jnp.sum(half**2, 1)  # (C, R)
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diagonal(chol, axis1=1, axis2=2)), 1)
    ok = (n > 2)[:, None] & (fit > 0.0)
    each = -0.5 * logdet[:, None] - 0.5 * n[:, None] * jnp.log(jnp.where(ok, fit, 1.0))
    return jnp.sum(jnp.where(ok, each, 0.0)) / jnp.maximum(jnp.sum(jnp.where(ok, n[:, None], 0)), 1)


class Shrunk(NamedTuple):
    """:mod:`examples.interp.basis_shrunk`: main's polynomial with estimated shrinkage."""

    n_species: int = 1
    rounds: int = 6

    def start(self):
        return jnp.zeros((2, len(basis_shrunk.GROUPS)))

    def fit(self, tab, state):
        normal = _normal3(tab.normal)
        beta, centre, tau = basis_shrunk.fit_nodes(
            tab.z[..., :1], tab.z[..., 1:], tab.valid, tab.val, tab.species, normal, jnp.ones(4),
            self.n_species, self.rounds,
        )  # fmt: skip
        return basis_shrunk.SpeciesField(centre, beta, normal, jnp.ones(4)), tau

    def value(self, field, cell, sp, y, v):
        return field.at(cell, y[:, None], v, sp, field.normal[cell])


class Cell(NamedTuple):
    """:mod:`examples.interp.basis_cov`."""

    settings: basis_cov.Settings = basis_cov.Settings()

    def start(self):
        return self.settings.initial(), jax.random.key(5)

    def fit(self, tab, state):
        state, key = state
        key, sub = jax.random.split(key)
        field, state = basis_cov.fit_cells(
            tab.z[..., :1], tab.z[..., 1:], tab.valid, tab.val, tab.species, _normal3(tab.normal),
            jnp.ones(1), state, self.settings, sub,
        )  # fmt: skip
        return field, (state, key)

    def value(self, field, cell, sp, y, v):
        return basis_cov.ask(field, cell, y[:, None], v, sp, self.settings)


class PoolField(NamedTuple):
    points: jax.Array  # (M, F, 4)
    side: jax.Array  # (M, F)
    beta: jax.Array
    centre: jax.Array
    scale: jax.Array
    normal: jax.Array


class Pooled(NamedTuple):
    """``cells`` fits, one per position, over every box, of ``size`` kernels and a split cubic."""

    cells: int = 4
    size: int = 500
    ridge: float = 1e-2

    def start(self):
        return jnp.zeros(())

    def fit(self, tab, state):
        c, p = tab.valid.shape
        order = (c // self.cells, self.cells)
        z = jnp.swapaxes(tab.z.reshape(*order, p, 4), 0, 1).reshape(self.cells, -1, 4)
        w = jnp.swapaxes(tab.valid.reshape(*order, p), 0, 1).reshape(self.cells, -1)
        y = jnp.swapaxes(tab.val.reshape(*order, p, -1), 0, 1).reshape(self.cells, w.shape[1], -1)
        field = jax.vmap(functools.partial(_pool_fit, size=self.size, ridge=self.ridge))(
            z, w, y, tab.normal[: self.cells]
        )
        return field, state

    def value(self, field, cell, sp, y, v):
        z = jnp.concatenate((y[:, None], v), 1)
        ask = functools.partial(_pool_ask, field=field)
        return jax.lax.map(ask, (cell % self.cells, z), batch_size=16384)


LENGTHS = (0.6, 1.5)


def _pool_features(z, side, points, p_side):
    """``(F + 48,)`` features at one scaled state."""
    mono = cell_fit.features(z, "cubicv")
    d2 = jnp.sum((z - points) ** 2, -1)
    ell = jnp.where(jnp.arange(points.shape[0]) % 2 == 0, *LENGTHS)
    ker = jnp.exp(-0.5 * d2 / ell**2) * (side == p_side)
    return jnp.concatenate((mono, jnp.where(side == 0, 0.0, side) * mono, ker))


def _pool_fit(z, w, y, normal, size, ridge):
    weight = w.astype(jnp.float64)
    n = jnp.maximum(weight.sum(), 1.0)
    centre = weight @ z / n
    temp = jnp.sqrt(weight @ jnp.sum((z - centre)[:, 1:] ** 2, 1) / (3 * n))
    scale = jnp.stack((jnp.ones(()), temp, temp, temp))
    q, side = (z - centre) / scale, jnp.sign(z[:, 2] * normal)
    # kernel centres: an even sample of the nodes
    order = jnp.nonzero(w, size=w.size, fill_value=0)[0]
    pick = order[(jnp.arange(size) * n / size).astype(int)]
    points, p_side = q[pick], side[pick]
    f = jax.vmap(functools.partial(_pool_features, points=points, p_side=p_side))(q, side)
    f = f * weight[:, None]
    gram = f.T @ f + jnp.eye(f.shape[1]) * ridge
    beta = jnp.linalg.solve(gram, f.T @ (y * weight[:, None]))
    return PoolField(points, p_side, beta, centre, scale, normal)


def _pool_ask(args, field):
    m, z = args
    q = (z - field.centre[m]) / field.scale[m]
    f = _pool_features(q, jnp.sign(z[2] * field.normal[m]), field.points[m], field.side[m])
    return f @ field.beta[m]
