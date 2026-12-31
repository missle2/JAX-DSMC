"""The value of every species as a field, fitted per cell and species to the carried values.

Interface (one step of the backward)::

    lay = plan(cfg, t, grid, nodes, alive)                  # once per step, forward data only
    field = fit(cfg, t, grid, lay, nodes, use, lam)         # every substep
    field.value(points) -> f64[B, R]                        # chem/value.py
    mine = is_own(lay, cell, species)                       # particles that keep their own history
    lam, lost = own_history(lay, field, events, lam)        # their pull-back over a substep

``nodes`` is a :class:`~jax_dsmc.chem.value.Points` of ``N`` rows, ``lam`` their carried values
``f64[N, R]``.  ``use`` masks the nodes of the fit: the living ones, less those the wall map answers.
Rows that are no particles of the forward (probes of a scarce species) may be appended to all three.

**The fit (formulation F).**  In a cell of mean velocity ``u`` and temperature ``T`` a particle of
species ``s`` has the coordinates ``w = (v - u) / sqrt(k T / m_s)``, ``e_r / k T``, ``e_v / k T`` and
``o = (x - centre) / width``.  Every (cell, species) has one least-squares polynomial in them, whose
columns come in levels (:func:`features`):

    0: 1    1: energy ``|w|^2 / 2 + e_r + e_v``    2: ``w``    3: ``e_r, e_v, o``
    4: the other squares and products of ``w``, ``e_r^2, e_v^2, o^2``    5: cubics of ``w``

Collision invariants are in levels 0-2, exactly.  A species uses the highest level that has ``adapt``
nodes per column; a query uses the highest level whose leverage (variance of the fitted value over
that of one node) is at most ``guard``, as ``cell_fit``'s guard.  With fewer than ``pool_count``
nodes the normal equations of the blocks of 3, 5, ... cells around are used, up to ``pool``.

**The reference (R).**  With ``reference="majority"`` the field of the cell's most numerous species
``m`` is subtracted from the values of the others before their fit, and added at queries:

    ``R_s(w, e, o) = even part of P_m + r (odd part of P_m)``,  ``r = sqrt(m_s / m_m)``,

``P_m`` the majority's polynomial, even and odd in ``w``.  The odd part carries ``r`` because a momentum invariant
``m_s b . v`` is ``sqrt(m_s k T) b . w``; the even part is the energy invariant's.  So ``R`` is exact
up to a constant for every collision invariant.  Any other field can be given to :func:`fit` as
``reference``; it is subtracted from all species.

**Own history (H).**  :func:`own_history` pulls the value of a scarce particle through its realised
events, the other particles' values read from the field (chem_adjoint.tex, eq. H).

**The choice** (``Layout.own``, the levels, the pooling) depends on particle counts only.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.tree_util import register_dataclass

from jax_dsmc.chem.energy import Internal
from jax_dsmc.chem.value import Points, no_particle
from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.grid import cell_bounds, cell_neighbourhood
from jax_dsmc.state import static_field

jax.config.update("jax_enable_x64", True)

CHUNK = 32768
"""Rows of a fit or a query handled at once: it bounds the memory of their ``(p, p)`` gathers."""
N_LEVELS = 6


@dataclass(frozen=True)
class FieldConfig:
    """Static options.

    The defaults are the choice for species that do not react (``examples/chem/value_gate.py``).  No
    choice has passed its test for a reacting trace species, so ``own_below`` is 0 (off), not measured
    best.
    """

    levels: int = 4
    """Highest level fitted."""
    adapt: float = 1.5
    """Nodes per column a level needs."""
    adapt_rest: float = 1.5
    """The same for the species other than the cell's most numerous one.  6 lowers the noise where
    the species' value is shaped as the majority's; where it is not, a species with too few nodes for
    the energy column loses its energy gradients (measured at 2 per cell, blocks of 5)."""
    guard: float = 1e6
    """Largest leverage at a query; the default is off.  4 biases gradients by 30 % and more: fast and
    excited particles lose the energy and quadratic columns (``examples/chem/adjoint_box.py``)."""
    floor: int = 0
    """Levels up to this one are used at a query whatever their leverage (if the counts allow them)."""
    reference: str = "majority"
    """``"majority"`` or ``"none"``."""
    pool: int = 2
    """Largest radius of the pooled block, in cells."""
    pool_count: float = 8.0
    """Nodes below which a (cell, species) is pooled."""
    own_below: float = 0.0
    """A species with fewer particles than this in a cell keeps its own history there."""
    ridge: float = 1e-8

    def __post_init__(self):
        if not 0 <= self.levels < N_LEVELS or self.reference not in ("majority", "none"):
            raise ValueError(f"unknown level or reference: {self}")


class Layout(NamedTuple):
    """What is chosen from the forward's particles."""

    count: jax.Array  # f64[C, S]
    u: jax.Array  # f64[C, 3], mean velocity
    temp: jax.Array  # f64[C], translational temperature of the mixture
    major: jax.Array  # i32[C], the most numerous species
    refer: jax.Array  # f64[C, S], 1 where the majority reference is subtracted
    own: jax.Array  # bool[C, S], the species keeps its own history


class Frame(NamedTuple):
    """Coordinates of every cell."""

    u: jax.Array
    temp: jax.Array
    centre: jax.Array  # f64[C, D]
    width: jax.Array  # f64[C, D]
    mass: jax.Array  # f64[S]


# --- the plan ---------------------------------------------------------------


def plan(cfg: FieldConfig, t, grid, nodes: Points, alive) -> Layout:
    """:class:`Layout` of a step from its particles (rows not ``alive`` are ignored)."""
    n_cells, n_s = cell_neighbourhood(grid, 0)[0].shape[0], t.n_species
    s = jnp.maximum(nodes.species, 0)
    m = t.vss.mass[s]
    at = jnp.where(alive & (nodes.species >= 0), nodes.cell, n_cells)
    count = jnp.zeros((n_cells, n_s)).at[at, s].add(1.0, mode="drop")
    rows = jnp.column_stack((m, m[:, None] * nodes.v, m * jnp.sum(nodes.v**2, axis=1)))
    total = jnp.sum(rows * (at < n_cells)[:, None], axis=0)
    sums = jnp.zeros((n_cells, 5)).at[at].add(rows, mode="drop")
    number = jnp.sum(count, axis=1)
    everywhere = _temperature(total, jnp.sum(number))
    u = sums[:, 1:4] / jnp.where(sums[:, :1] > 0.0, sums[:, :1], 1.0)
    temp = _temperature(sums, number)
    temp = jnp.where((number >= 3) & (temp > 1e-3 * everywhere), temp, everywhere)
    major = jnp.argmax(count, axis=1).astype(jnp.int32)
    is_major = jnp.arange(n_s) == major[:, None]
    refer = jnp.where(is_major, 0.0, 1.0 if cfg.reference == "majority" else 0.0)
    own = (count < cfg.own_below) & ~is_major
    return lax.stop_gradient(Layout(count, u, temp, major, refer, own))


def _temperature(sums, number):
    """Translational temperature from ``(m, m v, m v^2)`` summed over ``number`` particles."""
    mass = jnp.where(sums[..., 0] > 0.0, sums[..., 0], 1.0)
    thermal = sums[..., 4] - jnp.sum(sums[..., 1:4] ** 2, axis=-1) / mass
    return jnp.maximum(thermal, 0.0) / (3.0 * K_BOLTZ * jnp.maximum(number - 1.0, 1.0))


def is_own(lay: Layout, cell, species):
    """``bool[N]``: the particles whose value :func:`own_history` pulls back."""
    c = jnp.clip(cell, 0, lay.own.shape[0] - 1)
    return lay.own[c, jnp.maximum(species, 0)] & (species >= 0)


# --- coordinates and columns ------------------------------------------------


def _frame(t, grid, lay: Layout) -> Frame:
    low, high = cell_bounds(grid)
    return Frame(lay.u, lay.temp, 0.5 * (low + high), high - low, t.vss.mass)


def _coordinates(frame: Frame, cell, species, x, v, erot, evib):
    kt = K_BOLTZ * frame.temp[cell]
    w = (v - frame.u[cell]) / jnp.sqrt(kt / frame.mass[species])[:, None]
    return w, erot / kt, evib / kt, (x - frame.centre[cell]) / frame.width[cell]


def level_of_column(dim, levels=N_LEVELS - 1) -> np.ndarray:
    """``int[p]``: the level of every column of :func:`features`."""
    every = [0, 1] + [2] * 3 + [3] * (2 + dim) + [4] * (7 + dim) + [5] * 10
    return np.array([level for level in every if level <= levels])


def column_exists(t, dim, levels) -> np.ndarray:
    """``bool[S, p]``: false for the energies a species does not have."""
    out = np.ones((t.n_species, level_of_column(dim).size), bool)
    square = 12 + dim  # the column e_r^2
    for column, dof in ((5, t.rotdof), (6, t.vibdof), (square, t.rotdof), (square + 1, t.vibdof)):
        out[:, column] = np.array(dof) > 0
    return out[:, : level_of_column(dim, levels).size]


def features(w, er, ev, o, levels):
    """The columns ``f64[B, p]`` of levels up to ``levels``, in the order of the levels."""
    a, b, c = w[:, 0], w[:, 1], w[:, 2]
    space = [o[:, d] for d in range(o.shape[1])]
    out = [jnp.ones_like(a), 0.5 * (a * a + b * b + c * c) + er + ev, a, b, c, er, ev, *space]
    if levels >= 4:
        out += [a * b, a * c, b * c, a * a - c * c, b * b - c * c, er * er, ev * ev]
        out += [z * z for z in space]
    if levels >= 5:
        out += [a**3, b**3, c**3, a * a * b, a * a * c, b * b * a, b * b * c]
        out += [c * c * a, c * c * b, a * b * c]
    return jnp.stack(out[: level_of_column(o.shape[1], levels).size], axis=1)


# --- the fitted field -------------------------------------------------------


@register_dataclass
@dataclass(frozen=True)
class CellSpeciesField:
    """One polynomial per (cell, species), row ``cell * S + species``, plus the references."""

    frame: Frame
    whiten: jax.Array  # f64[C S, p, p], inverse Cholesky factor of the normal matrix
    coef: jax.Array  # f64[C S, p, R], the fit in whitened columns
    top: jax.Array  # i32[C S], highest level the counts allow
    support: jax.Array  # f64[C S], nodes of the (pooled) fit
    major: jax.Array  # i32[C]
    refer: jax.Array  # f64[C, S]
    outer: object  # a field subtracted from the values before the fit, or None
    guard: float = static_field()
    floor: int = static_field()
    levels: int = static_field()

    def value(self, points: Points):
        out = self.polynomial(points)
        if self.outer is not None:
            out = out + self.outer.value(points)
        return no_particle(points, out)

    def polynomial(self, points: Points):
        """The fits alone, with the majority reference."""
        rows = (points.cell, jnp.maximum(points.species, 0), points.x, points.v)
        rows = (*rows, points.internal.erot, points.internal.evib)
        if rows[0].shape[0] <= CHUNK:
            return self._rows(rows)
        return lax.map(self._one, rows, batch_size=CHUNK)

    def _one(self, row):
        return self._rows(jax.tree.map(_as_batch, row))[0]

    def _rows(self, rows):
        cell, species = rows[:2]
        cell = jnp.clip(cell, 0, self.frame.u.shape[0] - 1)
        at = _coordinates(self.frame, cell, *rows[1:])
        f = features(*at, self.levels)
        major, refer = self.major[cell], self.refer[cell, species][:, None]
        ratio = jnp.sqrt(self.frame.mass[species] / self.frame.mass[major])[:, None]
        scaled = f * _parity(ratio, self.frame.centre.shape[1], self.levels)
        return self._fit_at(cell, species, f, f) + refer * self._fit_at(cell, major, f, scaled)

    def _fit_at(self, cell, species, f, columns):
        """With ``z = L^-1 f`` the fit of the first ``q`` columns has the leverage
        ``sum_{i<q} z_i^2``, and its value at ``columns`` is ``sum_{i<q} (L^-1 columns)_i c_i``:
        every level from one product.  ``columns`` is ``f``, or ``f`` with its odd part scaled."""
        row = cell * self.refer.shape[1] + species
        whiten = self.whiten[row]
        z = jnp.einsum("bij,bj->bi", whiten, f)
        level_of = level_of_column(self.frame.centre.shape[1], self.levels)
        last = np.searchsorted(level_of, np.arange(self.levels + 1), side="right") - 1
        leverage = jnp.cumsum(z**2, axis=1)[:, last]
        level = jnp.arange(self.levels + 1)
        ok = ((leverage <= self.guard) | (level <= self.floor)) & (level <= self.top[row][:, None])
        # the leverage grows with the level, so the allowed ones come first; the mean always is
        level = lax.stop_gradient(jnp.maximum(jnp.sum(ok, axis=1) - 1, 0))
        used = jnp.asarray(level_of) <= level[:, None]
        z = z if columns is f else jnp.einsum("bij,bj->bi", whiten, columns)
        return jnp.einsum("bi,bir->br", jnp.where(used, z, 0.0), self.coef[row])


def _parity(ratio, dim, levels):
    """The factor of every column in the reference: ``ratio`` where it is odd in ``w``, else 1."""
    level = level_of_column(dim, levels)
    return jnp.where(jnp.asarray((level == 2) | (level == 5)), ratio, 1.0)


class Sums(NamedTuple):
    """The normal equations of every (cell, species), before pooling and references."""

    normal: jax.Array  # f64[C S, p, p]
    rhs: jax.Array  # f64[C S, p, R]
    count: jax.Array  # f64[C S]


def fit(cfg: FieldConfig, t, grid, lay: Layout, nodes: Points, use, lam, reference=None):
    """:class:`CellSpeciesField` of the values ``lam`` at the rows ``use`` of ``nodes``."""
    if reference is not None:
        lam = lam - reference.value(nodes)
    return solve(cfg, t, grid, lay, gather(cfg, t, grid, lay, nodes, use, lam), reference)


def gather(cfg: FieldConfig, t, grid, lay: Layout, nodes: Points, use, lam) -> Sums:
    """:class:`Sums` over the rows ``use``.  ``new + gamma * old`` of two steps is a fit that
    remembers about ``1 / (1 - gamma)`` steps (:func:`remember`)."""
    n_cells, n_s = lay.count.shape
    use = use & (nodes.species >= 0) & (nodes.cell < n_cells)
    cell, s = jnp.clip(nodes.cell, 0, n_cells - 1), jnp.maximum(nodes.species, 0)
    row = jnp.where(use, cell * n_s + s, n_cells * n_s)
    at = _coordinates(_frame(t, grid, lay), cell, s, nodes.x, nodes.v, *nodes.internal[:2])
    f = features(*at, cfg.levels)
    normal, count = _moments(row, f, f, n_cells * n_s)
    return Sums(normal, _moments(row, f, lam, n_cells * n_s)[0], count)


def remember(new: Sums, old: Sums, gamma) -> Sums:
    return jax.tree.map(functools.partial(_fade, gamma), new, old)


def _fade(gamma, new, old):
    return new + gamma * old


def solve(cfg: FieldConfig, t, grid, lay: Layout, sums: Sums, reference=None):
    """The field of the normal equations ``sums``."""
    n_cells, n_s = lay.count.shape
    frame, dim = _frame(t, grid, lay), grid.lo.shape[0]
    radius = _pool_radius(cfg, grid, sums.count.reshape(n_cells, n_s))
    support = _pooled(cfg, grid, radius, sums.count)
    adapt = jnp.where(jnp.arange(n_s) == lay.major[:, None], cfg.adapt, cfg.adapt_rest)
    normal = _pooled(cfg, grid, radius, sums.normal)
    whiten, top = _factor(cfg, t, normal, support, adapt.reshape(-1), dim)
    coefficients = functools.partial(_coefficients, cfg, grid, radius, whiten, support, sums.count)
    coef = coefficients(sums.rhs)
    if cfg.reference != "none":
        # the majority's polynomial at the other species' nodes, from their normal matrix
        first = jnp.arange(n_cells) * n_s + lay.major
        raw = jnp.repeat(jnp.einsum("cji,cjr->cir", whiten[first], coef[first]), n_s, axis=0)
        ratio = jnp.sqrt(frame.mass / frame.mass[lay.major][:, None]).reshape(-1, 1)
        raw = raw * (_parity(ratio, dim, cfg.levels) * lay.refer.reshape(-1, 1))[..., None]
        coef = coefficients(sums.rhs - jnp.einsum("cij,cjr->cir", sums.normal, raw))
    # a (cell, species) without any node in reach takes the species' mean over all cells
    whiten = whiten.at[:, 0, 0].set(jnp.where(support > 0.0, whiten[:, 0, 0], 1.0))
    return CellSpeciesField(
        frame,
        whiten,
        coef,
        top,
        support,
        lay.major,
        lay.refer,
        reference,
        cfg.guard,
        cfg.floor,
        cfg.levels,
    )


def _coefficients(cfg, grid, radius, whiten, support, count, rhs):
    """The whitened coefficients ``[C S, p, R]`` of the right-hand sides ``rhs``."""
    coef = jnp.einsum("cij,cjr->cir", whiten, _pooled(cfg, grid, radius, rhs))
    n_cells, n_s = radius.shape
    total = jnp.sum(rhs[:, 0].reshape(n_cells, n_s, -1), axis=0)
    number = jnp.sum(count.reshape(n_cells, n_s), axis=0)[:, None]
    mean = jnp.tile(total / jnp.where(number > 0.0, number, 1.0), (n_cells, 1))
    return coef.at[:, 0].set(jnp.where((support > 0.0)[:, None], coef[:, 0], mean))


def _as_batch(a):
    return a[None]


def _factor(cfg: FieldConfig, t, normal, count, adapt, dim):
    """``(inverse Cholesky factors, highest level)`` of the normal matrices ``[C S, p, p]``;
    ``adapt f64[C S]`` nodes per column."""
    columns = level_of_column(dim, cfg.levels)
    exists = column_exists(t, dim, cfg.levels)
    need = np.stack([(exists & (columns <= g)).sum(1) for g in range(cfg.levels + 1)], axis=1)
    species = jnp.arange(count.shape[0]) % t.n_species
    top = jnp.sum(jnp.asarray(need)[species] * adapt[:, None] <= count[:, None], axis=1) - 1
    top = jnp.maximum(top, 0)
    keep = jnp.asarray(exists)[species] & (jnp.asarray(columns) <= top[:, None])
    keep = keep & (count > 0.0)[:, None]
    both = keep[:, :, None] & keep[:, None, :]
    size = jnp.trace(jnp.where(both, normal, 0.0), axis1=1, axis2=2)
    ridge = cfg.ridge * size / jnp.maximum(jnp.sum(keep, axis=1), 1)
    ridge = ridge[:, None] * (np.arange(columns.size) > 0)
    diagonal = jnp.where(keep, ridge, 1.0)
    m = jnp.where(both, normal, 0.0) + diagonal[:, :, None] * jnp.eye(columns.size)
    eye = jnp.broadcast_to(jnp.eye(columns.size), m.shape)
    inverse = jax.scipy.linalg.solve_triangular(jnp.linalg.cholesky(m), eye, lower=True)
    return jnp.where(both, inverse, 0.0), top


def _moments(row, f, y, size):
    """``(sum f y^T f64[size, p, q], nodes f64[size])`` over the rows of each index."""
    n = row.shape[0]
    count = jnp.zeros(size).at[row].add(1.0, mode="drop")
    parts = -(-n // CHUNK)
    pad = parts * CHUNK - n if parts > 1 else 0
    padded = (jnp.pad(row, (0, pad), constant_values=size), _pad(pad, f), _pad(pad, y))
    chunks = jax.tree.map(functools.partial(_chunks, parts), padded)
    total, _ = lax.scan(_add_moments, jnp.zeros((size, f.shape[1], y.shape[1])), chunks)
    return total, count


def _pad(n, a):
    return jnp.pad(a, ((0, n), (0, 0)))


def _chunks(parts, a):
    return a.reshape(parts, -1, *a.shape[1:])


def _add_moments(total, chunk):
    row, f, y = chunk
    return total.at[row].add(jnp.einsum("bi,bj->bij", f, y), mode="drop"), None


# --- pooling over neighbouring cells ----------------------------------------


def _pool_radius(cfg: FieldConfig, grid, count):
    """``i32[C, S]``: the smallest block radius that holds ``pool_count`` nodes, else ``pool``."""
    radius, held = jnp.zeros(count.shape, jnp.int32), count
    for r in range(1, cfg.pool + 1):
        short = held < cfg.pool_count
        radius = jnp.where(short, r, radius)
        held = jnp.where(short, _block_sum(grid, r, count), held)
    return radius


def _pooled(cfg: FieldConfig, grid, radius, a):
    """``a[C S, ...]`` summed over each row's block.  Offsets stay relative to the neighbour's
    own frame: what varies between cells is left to the reference."""
    table = a.reshape(*radius.shape, -1)
    out = table
    for r in range(1, cfg.pool + 1):
        out = jnp.where((radius == r)[:, :, None], _block_sum(grid, r, table), out)
    return out.reshape(a.shape)


def _block_sum(grid, r, a):
    index, exists = cell_neighbourhood(grid, r)
    zero = jnp.zeros_like(a)
    return lax.scan(functools.partial(_add_cell, a), zero, (index.T, exists.T))[0]


def _add_cell(a, total, neighbour):
    index, exists = neighbour
    return total + a[index] * exists.reshape(-1, *(1,) * (a.ndim - 1)), None


# --- own history ------------------------------------------------------------


class OwnEvents(NamedTuple):
    """Realised events, ``E`` rows, roles ``I, J, K`` as in ``collide.ReactPairs``: ``K`` is the new
    particle of a dissociation (no state before) or the third body of a recombination."""

    cell: jax.Array  # i32[E]
    k: jax.Array  # i32[E], the attempt's number in its cell
    on: jax.Array  # bool[E]
    reacts: jax.Array  # bool[E]
    slot: jax.Array  # i32[E, 3]
    x: jax.Array  # f64[E, 3, D]
    species: tuple  # (before, after), i32[E, 3], -1 where absent
    v: tuple  # (before, after), f64[E, 3, 3]
    erot: tuple  # (before, after), f64[E, 3]
    evib: tuple


def events_of_pairs(pairs, x, inside) -> OwnEvents:
    """:class:`OwnEvents` of a ``collide.ReactPairs``; ``x f64[N, D]`` the slots' positions,
    those of the new particles included."""
    rows, cells = pairs.pi.shape
    slot = jnp.stack((pairs.pi, pairs.pj, pairs.pk), axis=-1).reshape(-1, 3)
    before = (pairs.int_i, pairs.int_j, pairs.int_k)
    after = (pairs.int_i_post, pairs.int_j_post, pairs.int_k_post)
    return OwnEvents(
        cell=jnp.tile(jnp.arange(cells, dtype=jnp.int32), rows),
        k=jnp.repeat(jnp.arange(rows, dtype=jnp.int32), cells),
        on=(pairs.accept & inside).reshape(-1),
        reacts=(pairs.reaction >= 0).reshape(-1),
        slot=slot,
        x=x[jnp.minimum(slot, x.shape[0] - 1)],
        species=(pairs.species.reshape(-1, 3), pairs.species_post.reshape(-1, 3)),
        v=(_roles(pairs.vi, pairs.vj, pairs.vk),
           _roles(pairs.vi_post, pairs.vj_post, pairs.vk_post)),
        erot=(_roles(*(i.erot for i in before)), _roles(*(i.erot for i in after))),
        evib=(_roles(*(i.evib for i in before)), _roles(*(i.evib for i in after))),
    )  # fmt: skip


def _roles(*arrays):
    a = jnp.stack(arrays, axis=2)
    return a.reshape(-1, *a.shape[2:])


def own_history(lay: Layout, field, events: OwnEvents, lam, attempts, capacity):
    """``(lam, lost)``: the values of the own species' particles before ``events``, newest first.

    Args:
        lam: ``f64[N, R]`` after the events.  Only rows of an own species *before* its event are
            changed; the caller decides what the others become.
        attempts: static, a bound on ``events.k + 1``.
        capacity: static, events with an own particle that can be treated; ``lost`` counts the
            others, whose particles keep the value after.

    Without a reaction ``lam_i = lam_i' + F(j') - F(j)``.  With one, ``lam_i`` is the sum over the
    products (carried if of an own species, else ``F``) less ``F`` of the other reactants.  A third
    body gets ``lam_k' + F(product) - F(i) - F(j)``: this leaves out the mean elastic increment
    of ``i`` and ``j``, which the exact expression has instead of zero."""
    own = tuple(_own_role(lay, events.cell, s) for s in events.species)
    wanted = events.on & jnp.any(own[0], axis=1)
    rows = jnp.nonzero(wanted, size=capacity, fill_value=wanted.shape[0])[0]
    lost = jnp.sum(wanted) - jnp.sum(rows < wanted.shape[0])
    at = jnp.minimum(rows, wanted.shape[0] - 1)
    e, own = jax.tree.map(functools.partial(_take, at), (events, own))
    n_cells = lay.count.shape[0]
    table = jnp.full((attempts, n_cells), capacity, jnp.int32)
    column = jnp.where(rows < wanted.shape[0], e.cell, n_cells)
    table = table.at[e.k, column].set(jnp.arange(capacity, dtype=jnp.int32), mode="drop")
    values = (_role_values(field, e, 0), _role_values(field, e, 1))
    body = functools.partial(_own_step, e=e, own=own, values=values)
    return lax.scan(body, lam, table, reverse=True)[0], lost


def _take(index, a):
    return a[index]


def _own_role(lay, cell, species):
    return lay.own[cell[:, None], jnp.maximum(species, 0)] & (species >= 0)


def _role_values(field, e: OwnEvents, side):
    """``f64[E, 3, R]``: the field at the states of the three roles before (0) or after (1)."""
    n = e.cell.shape[0]
    points = Points(
        jnp.repeat(e.cell, 3), e.species[side].reshape(-1), e.x.reshape(3 * n, -1),
        e.v[side].reshape(-1, 3), Internal(e.erot[side].reshape(-1), e.evib[side].reshape(-1)),
    )  # fmt: skip
    return field.value(points).reshape(n, 3, -1)


def _own_step(lam, row, e: OwnEvents, own, values):
    """One attempt number in all cells."""
    size, n_part = e.cell.shape[0], lam.shape[0]
    there = row < size
    row = jnp.minimum(row, size - 1)
    slot = e.slot[row]
    held = lam[jnp.minimum(slot, n_part - 1)]
    before, after = values[0][row], values[1][row]
    mixed = jnp.where(own[1][row][..., None], held, after)
    merges = (e.species[0][row][:, 2] >= 0)[:, None]
    gone = jnp.sum(before, axis=1)
    fields = jnp.sum(after, axis=1)
    alone = jnp.arange(3) == 2  # a third body: its partners' products from the field
    products = jnp.where(merges, mixed[:, 0] + after[:, 2], jnp.sum(mixed, axis=1))
    reacted = products[:, None] - (gone[:, None] - before)
    third = held + (fields[:, None] - after) - (gone[:, None] - before)
    reacted = jnp.where((merges & alone)[..., None], third, reacted)
    plain = held + (fields[:, None] - after) - (gone[:, None] - before)
    new = jnp.where(e.reacts[row][:, None, None], reacted, plain)
    write = there[:, None] & own[0][row]
    slot = jnp.where(write, slot, n_part)
    return lam.at[slot.reshape(-1)].set(new.reshape(-1, lam.shape[1]), mode="drop"), None
