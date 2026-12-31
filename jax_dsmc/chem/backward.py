"""The reverse sweep of a captured reacting run: values of all particles, all gradients at once.

Interface::

    gas = Gas.of(t, rx, cfg, grid, params)
    carry = start(final, phi_final f64[N, R], gas, opt, walls, inflow)
    carry, out = backward(record, carry, gas, grid, field, key, opt, reward=, walls=, inflow=)

``record`` is a stacked :class:`~jax_dsmc.chem.capture.StepRecord`; a long run is swept block by
block (last block first), the carry going from one to the next.  ``carry.lam`` is the value
``d E[J] / d (one more particle)`` of every slot at the start of the block; ``carry.total`` the
gradients summed so far.

**One step backwards** (the forward's order reversed): surface births leave; attached particles
are set aside; the step's reward joins; the collisions are pulled back (:func:`collisions`); the
wall part takes the values through the recorded hits; entrants leave to the source part.

**Collisions** (chem_adjoint.tex, eq. virtual, thirdbody, boundary).  The attempts are cut in
``substeps`` parts.  In each, with the population after it as nodes: fit the field; give every
particle the increments of ``partners`` virtual pairs (``increments.increment`` or, with the
parameter gradients, ``pair_params.gradient``) and of ``third_partners`` pairs whose third body it
is; then move the values to the population before the substep.

**Pluggable parts**, all pytrees:

* ``field.plan(k, nodes, last)`` once a step, ``field.fit(plan, nodes, lam, key, use=None)`` every
  substep, which returns something with ``value(points)``: :class:`Known`, :class:`Means`,
  :class:`Fitted`, :class:`WallMapped`.  A builder that remembers earlier fits has
  ``begin(n_r) -> memory`` and ``recall(plan, nodes, lam, key, memory, use=None) -> (field, memory)``.
* ``draws.rows(k, substep, partner, slot, n) -> Rows``: :class:`Fresh`, or a fixed table in tests.
* ``reward(k, population) -> f64[N, R]``: gas reward after the collisions of step ``k``.
* ``walls``: :class:`Walls` or :class:`Adsorbing`; ``inflow``: :class:`Inflow`.

Outputs per step (:class:`Out`): ``cell_all`` and ``cell_density`` are the sums over reactant pairs
that the cut-volume term needs, ``rms`` the growth check's.
"""

from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.tree_util import register_dataclass

from jax_dsmc.chem import (
    capture,
    coverage_adjoint,
    fields,
    increments,
    pair_params,
    source_adjoint,
    wall_adjoint,
)
from jax_dsmc.chem.energy import ChemStatic
from jax_dsmc.chem.tables import NONE
from jax_dsmc.chem.value import Points
from jax_dsmc.collide.vss import collision_rate
from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.grid import cell_volume, collision_cell, num_cells
from jax_dsmc.sort import stable_cell_order
from jax_dsmc.state import static_field

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class Options:
    """Static options of the sweep."""

    substeps: int = 4
    partners: int = 8
    param_partners: int = 0
    """How many of the partners also give the gradients of the gas parameters (0: none)."""
    third_partners: int = 2
    """Pairs a particle is a third body to (used only with recombinations)."""
    nodes: str = "staged"
    """``"staged"``: the population at every substep.  ``"post"``: that after the collisions for
    all of them; only for a gas without reactions."""
    boundary: str = "carry"
    """A particle whose state a realised collision changed: ``"carry"`` its value moves by the field's
    difference (main); ``"reset"`` it takes the field's value at the earlier state."""
    rows: int = 1 << 16
    """Pairs treated at once."""
    floor: float | None = None
    """Smallest probability with which an energy exchange is tried (importance sampling)."""
    keep_lam: bool = False
    """Return ``lam f64[M, N, R]``."""
    keep_collision: bool = False
    """Return every slot's increment ``f32[M, N, R]``."""

    def __post_init__(self):
        if self.nodes not in ("staged", "post") or not 0 <= self.param_partners <= self.partners:
            raise ValueError(f"unknown nodes or too many param_partners: {self}")


@register_dataclass
@dataclass(frozen=True)
class Gas:
    """What the collisions depend on."""

    t: object
    rx: object
    per_volume: jax.Array  # f64[C], F_num / V_c, 0 for a cell without volume
    cfg: ChemStatic = static_field()  # noqa: RUF009

    @classmethod
    def of(cls, t, rx, cfg, grid, params):
        volume = cell_volume(grid)
        there = volume > 0.0
        return cls(t, rx, jnp.where(there, params.fnum / jnp.where(there, volume, 1.0), 0.0), cfg)

    @property
    def reacts(self):
        return increments.has_reactions(self.rx, self.cfg)

    @property
    def recombines(self):
        return self.reacts and increments.recombines(self.rx)


class Nodes(NamedTuple):
    """A population sorted by cell: the slots of cell ``c`` are
    ``order[starts[c] : starts[c] + counts[c]]``."""

    points: Points  # N rows, by slot; species -1 and cell C where there is no particle
    order: jax.Array  # i32[N]
    starts: jax.Array  # i32[C]
    counts: jax.Array  # i32[C]


class Rows(NamedTuple):
    """The draws of a batch of virtual pairs."""

    second: jax.Array  # f64[B], chooses the partner
    third: jax.Array  # f64[B], chooses the third body
    pair: increments.Uniforms


class Totals(NamedTuple):
    """Gradients summed over the steps, ``None`` where a part is absent."""

    gas: object  # pair_params.Gradient
    walls: object
    inflow: object


class Carry(NamedTuple):
    lam: jax.Array  # f64[N, R]
    total: Totals
    parts: object  # what the wall part carries from step to step
    lost: jax.Array  # rows the parts could not treat: must stay 0
    memory: object = None  # of the field builder


class Out(NamedTuple):
    """Per step, stacked."""

    cell_all: jax.Array  # f64[M, C, R], sum of w / 2 (two + three) over reactant pairs
    cell_density: jax.Array  # f64[M, C, R], sum of w / 2 d three / d log n
    rms: jax.Array  # f64[M, S, R], of the values before the collisions
    lam: jax.Array | None  # f64[M, N, R], after the move
    collision: jax.Array | None  # f32[M, N, R], every slot's increment, both parts


class Sums(NamedTuple):
    """What a pass over the virtual pairs adds up."""

    delta: jax.Array  # f64[N, R]
    cell_all: jax.Array  # f64[C, R]
    cell_density: jax.Array
    gas: object


# --- fields -------------------------------------------------------------------


@register_dataclass
@dataclass(frozen=True)
class Known:
    """A given field, for tests."""

    field: object

    def plan(self, k, nodes, last):
        return None

    def fit(self, plan, nodes, lam, key, use=None):
        return self.field


class MeanField(NamedTuple):
    mean: jax.Array  # f64[C, S, R]

    def value(self, points):
        c = jnp.clip(points.cell, 0, self.mean.shape[0] - 1)
        out = self.mean[c, jnp.maximum(points.species, 0)]
        return jnp.where((points.species >= 0)[:, None], out, 0.0)


@dataclass(frozen=True)
class Means:
    """The mean value of each species in each cell: the simplest fit.  Static."""

    n_species: int

    def plan(self, k, nodes, last):
        return None

    def fit(self, plan, nodes, lam, key, use=None):
        n_cells, s = nodes.counts.shape[0], self.n_species
        p = nodes.points
        on = p.species >= 0 if use is None else use & (p.species >= 0)
        at = jnp.where(on, p.cell * s + p.species, n_cells * s)
        rows = jnp.concatenate([lam, jnp.ones((lam.shape[0], 1))], axis=1)
        sums = jnp.zeros((n_cells * s, rows.shape[1])).at[at].add(rows, mode="drop")
        mean = sums[:, :-1] / jnp.maximum(sums[:, -1:], 1.0)
        return MeanField(mean.reshape(n_cells, s, -1))


jax.tree_util.register_static(Means)


@register_dataclass
@dataclass(frozen=True)
class Fitted:
    """The fits of :mod:`jax_dsmc.chem.fields`, with their own-history particles."""

    t: object
    grid: object
    cfg: fields.FieldConfig = static_field(default=fields.FieldConfig())  # noqa: RUF009
    capacity: int = static_field(default=1 << 12)
    """Events of own-history particles treated in a substep; more are counted as lost."""
    attempts: int = static_field(default=0)
    """Bound on a cell's attempts (``SimStatic.A_max``); needed for own histories."""
    gamma: float = static_field(default=0.0)
    """Weight that the normal equations of a substep keep in the next one (0: no memory)."""

    @property
    def keeps_history(self):
        return self.cfg.own_below > 0.0

    def plan(self, k, nodes, last):
        return fields.plan(self.cfg, self.t, self.grid, nodes.points, nodes.points.species >= 0)

    def fit(self, plan, nodes, lam, key, use=None):
        on = nodes.points.species >= 0
        use = on if use is None else use & on
        return fields.fit(self.cfg, self.t, self.grid, plan, nodes.points, use, lam)

    def begin(self, n_r):
        if self.gamma == 0.0:
            return None
        rows = num_cells(self.grid) * self.t.n_species
        p = fields.level_of_column(self.grid.lo.shape[0], self.cfg.levels).size
        return fields.Sums(jnp.zeros((rows, p, p)), jnp.zeros((rows, p, n_r)), jnp.zeros(rows))

    def recall(self, plan, nodes, lam, key, memory, use=None):
        on = nodes.points.species >= 0
        use = on if use is None else use & on
        ask = (self.cfg, self.t, self.grid, plan)
        sums = fields.remember(fields.gather(*ask, nodes.points, use, lam), memory, self.gamma)
        return fields.solve(*ask, sums), sums


def _recall(field, plan, nodes, lam, key, memory, use=None):
    """``(field, memory)``: a new fit, with the memory of the builder where there is one."""
    if memory is None:
        return field.fit(plan, nodes, lam, key, use), None
    return field.recall(plan, nodes, lam, key, memory, use)


class _Ahead(NamedTuple):
    """``inside`` where ``last``, else ``mapped``: after the last step no wall is ahead."""

    inside: object
    mapped: object
    last: jax.Array

    def value(self, points):
        return jnp.where(self.last, self.inside.value(points), self.mapped.value(points))


@register_dataclass
@dataclass(frozen=True)
class WallMapped:
    """A field that knows the walls: states that hit one in the next move get the value of what
    leaves it, and the fit uses the others only (``wall_adjoint.Mapped``)."""

    inner: object
    walls: object  # Walls, with ``wm.at = "start"``
    attached: jax.Array | None = None  # set by the sweep: attached values after the next move

    @property
    def keeps_history(self):
        return getattr(self.inner, "keeps_history", False)

    def plan(self, k, nodes, last):
        return k, last, self.inner.plan(k, nodes, last)

    def begin(self, n_r):
        return _begin(self.inner, n_r)

    def fit(self, plan, nodes, lam, key, use=None):
        return self.recall(plan, nodes, lam, key, None, use)[0]

    def recall(self, plan, nodes, lam, key, memory, use=None):
        k, last, inner = plan
        wm = self.walls.at(k + 1)
        if self.attached is not None:
            wm = dataclasses.replace(wm, attached=self.attached)
        hits = wall_adjoint.Mapped(None, wm, key).hits(nodes.points) & ~last
        use = ~hits if use is None else use & ~hits
        f, memory = _recall(self.inner, inner, nodes, lam, key, memory, use)
        return _Ahead(f, wall_adjoint.Mapped(f, wm, key), last), memory


def _begin(field, n_r):
    return field.begin(n_r) if hasattr(field, "begin") else None


def _history(field, plan):
    """The builder and plan that keep own histories, below a wall map or not."""
    if isinstance(field, WallMapped):
        return _history(field.inner, plan[2])
    return field, plan


def own_events(rec: capture.StepRecord, inside) -> fields.OwnEvents:
    """The realised events ``inside`` (``bool[E]``) with the states before and after."""
    ev, n = rec.events, rec.alive.shape[0]
    size = ev.pi.shape[0]
    found, short = capture.before(rec), ev.reactions
    none = jnp.full(size, NONE, jnp.int32)
    zero = jnp.zeros((size, 3))
    slot_k, was_k, is_k, species = none + 1 + n, none, none, (found.species_i, found.species_j)
    v_k, w_k, e_k, f_k = zero, zero, zero[:, :2], zero[:, :2]
    if short is not None:
        put = functools.partial(_to_rows, short.row)
        slot_k, is_k = put(slot_k, short.slot), put(none, short.species[:, 2])
        species = (put(species[0], short.species[:, 0]), put(species[1], short.species[:, 1]))
        was_k = put(none, found.species_k)
        v_k, w_k = put(zero, found.vk), put(zero, short.v)
        e_k, f_k = put(e_k, _energies(found.int_k)), put(f_k, _energies(short.internal))
    old = jnp.stack([_energies(found.int_i), _energies(found.int_j), e_k], axis=1)
    new = jnp.stack([_energies(ev.int_i), _energies(ev.int_j), f_k], axis=1)
    slot = jnp.stack([ev.pi, ev.pj, slot_k], axis=1)
    x = capture.after_collisions(rec).x[jnp.minimum(slot, n - 1)]  # each at its own place
    return fields.OwnEvents(
        cell=ev.cell, k=ev.k, on=inside, reacts=ev.reaction >= 0,
        slot=slot, x=x,
        species=(jnp.stack([found.species_i, found.species_j, was_k], axis=1),
                 jnp.stack([*species, is_k], axis=1)),
        v=(jnp.stack([found.vi, found.vj, v_k], axis=1), jnp.stack([ev.vi, ev.vj, w_k], axis=1)),
        erot=(old[:, :, 0], new[:, :, 0]), evib=(old[:, :, 1], new[:, :, 1]),
    )  # fmt: skip


def _to_rows(row, a, value):
    return a.at[row].set(value.astype(a.dtype), mode="drop")


def _energies(internal):
    return jnp.stack([internal.erot, internal.evib], axis=1)


# --- populations ----------------------------------------------------------------


def nodes_of(pop: capture.Population, grid, normal=None) -> Nodes:
    """``pop`` as fit nodes and cell lists."""
    n_cells, n = num_cells(grid), pop.alive.shape[0]
    cell = jnp.where(pop.alive, collision_cell(pop.x, grid), n_cells).astype(jnp.int32)
    order, keys = stable_cell_order(cell, n_cells + 1)
    bounds = jnp.searchsorted(keys, jnp.arange(n_cells + 1, dtype=jnp.int32), side="left")
    bounds = bounds.astype(jnp.int32)
    points = points_of(pop, cell, normal)
    assert points.v.shape[0] == n
    return Nodes(points, order, bounds[:-1], bounds[1:] - bounds[:-1])


def points_of(pop: capture.Population, cell, normal=None) -> Points:
    species = jnp.where(pop.alive, pop.species, NONE)
    internal = capture.full_internal(pop.internal, species.shape[0])
    return Points(cell, species, pop.x, pop.v, internal, normal)


def _at(tree, idx):
    return jax.tree.map(functools.partial(_row, idx), tree)


def _row(idx, a):
    return a[idx]


def cell_temperature(t, nodes: Nodes):
    """``f64[C]`` translational temperature of the mixture."""
    p, n_cells = nodes.points, nodes.counts.shape[0]
    m = jnp.where(p.species >= 0, t.vss.mass[jnp.maximum(p.species, 0)], 0.0)[:, None]
    row = jnp.concatenate([m, m * p.v, m * jnp.sum(p.v**2, axis=1, keepdims=True)], axis=1)
    s = jnp.zeros((n_cells, 5)).at[p.cell].add(row, mode="drop")
    kinetic = s[:, 4] - jnp.sum(s[:, 1:4] ** 2, axis=1) / jnp.where(s[:, 0] > 0.0, s[:, 0], 1.0)
    temp = kinetic / (3.0 * K_BOLTZ * jnp.maximum(nodes.counts - 1, 1))
    everywhere = jnp.sum(kinetic) / (3.0 * K_BOLTZ * jnp.maximum(jnp.sum(nodes.counts), 1))
    return jnp.where((nodes.counts > 1) & (temp > 0.0), temp, everywhere)


# --- virtual pairs ----------------------------------------------------------------


@register_dataclass
@dataclass(frozen=True)
class Fresh:
    """Independent draws for every row."""

    key: jax.Array
    gas: Gas

    def rows(self, k, substep, partner, slot, n):
        key = self.key
        for i in (k, substep, partner, slot[0]):  # a batch is known by its first slot
            key = jax.random.fold_in(key, i)
        ends, pair = jax.random.split(key)
        u = jax.random.uniform(ends, (2, slot.shape[0]), jnp.float64)
        return Rows(u[0], u[1], increments.uniforms(pair, n, self.gas.t, self.gas.rx, self.gas.cfg))


class Batch(NamedTuple):
    """``B`` particles and two different other members of each one's cell."""

    slot: jax.Array  # N where unused
    cell: jax.Array
    count: jax.Array
    second: jax.Array  # slot of the partner; a row with less than 2 members is off
    third: jax.Array  # slot of the third member, meaningful where count >= 3
    on: jax.Array


def _below(u, n):
    n = jnp.maximum(n, 1)
    return jnp.minimum((u * n).astype(jnp.int32), n - 1)


def _batch(nodes: Nodes, first, slot_rows, draw: Rows) -> Batch:
    """The particles at the sorted positions ``first + 0, 1, ..`` and their partners."""
    n = nodes.order.shape[0]
    position = first + jnp.arange(slot_rows.shape[0], dtype=jnp.int32)
    live = position < jnp.sum(nodes.counts)
    cell = jnp.where(live, nodes.points.cell[slot_rows], 0)
    count, start = nodes.counts[cell], nodes.starts[cell]
    rank = position - start
    a = 1 + _below(draw.second, count - 1)
    b = 1 + _below(draw.third, count - 2)
    b = b + (b >= a)
    size = jnp.maximum(count, 1)
    pick = [nodes.order[jnp.minimum(start + (rank + o) % size, n - 1)] for o in (a, b)]
    on = live & (count >= 2)
    return Batch(jnp.where(on, slot_rows, n), cell, count, *pick, on)


def _off(points: Points, on):
    return points._replace(species=jnp.where(on, points.species, NONE))


class Collision(NamedTuple):
    """What the passes of a substep read."""

    nodes: Nodes
    field: object
    own: jax.Array  # f64[N, R], the field at the nodes
    n_att: jax.Array
    sigma: jax.Array
    temp: jax.Array
    k: jax.Array
    substep: jax.Array


def _rate(t, one: Points, two: Points):
    s1, s2 = jnp.maximum(one.species, 0), jnp.maximum(two.species, 0)
    return collision_rate(one.v, two.v, s1, s2, t.vss)


def _reactant_rows(sums: Sums, batch: Batch, draw, c: Collision, gas: Gas, opt, scored):
    """The pairs (particle, partner): the reactant role of eq. virtual."""
    p = c.nodes.points
    who = jnp.minimum(batch.slot, p.v.shape[0] - 1)
    one, two = _off(_at(p, who), batch.on), _off(_at(p, batch.second), batch.on)
    third, own = None, (c.own[who], c.own[batch.second])
    if gas.recombines:
        third = _off(_at(p, batch.third), batch.on & (batch.count >= 3))
        own = (*own, c.own[batch.third])
    pairs = increments.Pairs(one, two, third, batch.count * gas.per_volume[batch.cell])
    per = 2.0 * c.n_att[batch.cell] / jnp.maximum(batch.count, 1) / c.sigma[batch.cell]
    w = per * _rate(gas.t, one, two) / (opt.partners * opt.substeps)
    w = jnp.where(batch.on, w, 0.0)
    ask = (c.field, gas.t, gas.rx, gas.cfg, pairs, draw.pair)
    total = sums.gas
    if scored:
        half = 0.5 * w * opt.partners / opt.param_partners
        inc, more = pair_params.gradient(*ask, half, c.temp[batch.cell], own=own)
        total = jax.tree.map(jnp.add, total, more)
    else:
        inc = increments.increment(*ask, own=own, floor=opt.floor)
    w = w[:, None]
    n_cells = c.n_att.shape[0]
    at = jnp.where(batch.on, batch.cell, n_cells)
    both = w * (inc.two + inc.three)
    return Sums(
        sums.delta.at[batch.slot].add(both, mode="drop"),
        sums.cell_all.at[at].add(0.5 * both, mode="drop"),
        sums.cell_density.at[at].add(0.5 * w * inc.density, mode="drop"),
        total,
    ), _clipping(at, 0.5 * w * (inc.density - inc.three), n_cells)


def _clipping(at, value, n_cells):
    """What a clipped recombination probability gives to all members of a cell."""
    return jnp.zeros((n_cells, value.shape[1])).at[at].add(value, mode="drop")


def _third_rows(sums: Sums, batch: Batch, draw, c: Collision, gas: Gas, opt, scored):
    """The pairs (partner, third member) with the particle as third body: eq. thirdbody."""
    del scored
    p = c.nodes.points
    who = jnp.minimum(batch.slot, p.v.shape[0] - 1)
    on = batch.on & (batch.count >= 3)
    slots = (batch.second, batch.third, who)
    one, two, third = (_off(_at(p, s), on) for s in slots)
    pairs = increments.Pairs(one, two, third, batch.count * gas.per_volume[batch.cell])
    per = c.n_att[batch.cell] / jnp.maximum(batch.count, 1) / c.sigma[batch.cell]
    w = jnp.where(on, per * _rate(gas.t, one, two), 0.0) / (opt.third_partners * opt.substeps)
    own = tuple(c.own[s] for s in slots)
    inc = increments.increment(
        c.field, gas.t, gas.rx, gas.cfg, pairs, draw.pair, own=own, floor=opt.floor
    )
    delta = sums.delta.at[batch.slot].add(w[:, None] * inc.three, mode="drop")
    return sums._replace(delta=delta), None


def _rows_of(i, state, partner, role, c: Collision, draws, gas, opt, scored):
    """Batch ``i`` of a pass over all particles, in cell order."""
    sums, clip = state
    n = c.nodes.order.shape[0]
    size = min(opt.rows, n)
    first = i * size
    slot = c.nodes.order[jnp.minimum(first + jnp.arange(size), n - 1)]
    draw = draws.rows(c.k, c.substep, partner, slot, size)
    batch = _batch(c.nodes, first, slot, draw)
    sums, more = role(sums, batch, draw, c, gas, opt, scored)
    return sums, clip if more is None else clip + more


def _partner(state, partner, **kw):
    """One virtual partner of every particle; batches without a living particle are skipped."""
    c, opt = kw["c"], kw["opt"]
    size = min(opt.rows, c.nodes.order.shape[0])
    batches = -(-jnp.sum(c.nodes.counts) // size)
    body = functools.partial(_rows_of, partner=partner, **kw)
    return lax.fori_loop(0, batches, body, state), None


def _increments(sums: Sums, c: Collision, draws, gas: Gas, opt: Options):
    """All virtual pairs of a substep."""
    state = (sums, jnp.zeros_like(sums.cell_all))
    kw = {"c": c, "draws": draws, "gas": gas, "opt": opt}
    scored, all_ = opt.param_partners, opt.partners
    parts = [(_reactant_rows, 0, scored, True), (_reactant_rows, scored, all_, False)]
    if gas.recombines:
        parts.append((_third_rows, all_, all_ + opt.third_partners, False))
    for role, first, last, with_params in parts:
        if last > first:
            body = functools.partial(_partner, role=role, scored=with_params, **kw)
            state, _ = lax.scan(body, state, jnp.arange(first, last))
    sums, clip = state
    if not gas.recombines:
        return sums
    p = c.nodes.points
    share = (clip / jnp.maximum(c.nodes.counts, 1)[:, None])[jnp.minimum(p.cell, clip.shape[0] - 1)]
    return sums._replace(delta=sums.delta + jnp.where((p.species >= 0)[:, None], share, 0.0))


# --- one step's collisions ------------------------------------------------------------


def _differs(a: capture.Population, b: capture.Population):
    """Slots whose particle changed in anything the value depends on."""
    out = jnp.any(a.v != b.v, axis=1) | (a.species != b.species)
    for x, y in zip(jax.tree.leaves(a.internal), jax.tree.leaves(b.internal), strict=True):
        out = out | jnp.any((x != y).reshape(x.shape[0], -1), axis=1)
    return out


def _move_values(lam, f, nodes: Nodes, here, there, grid, reset):
    """eq. boundary: the values ``lam`` on the population ``here`` as values on ``there``, the
    earlier one.  A changed particle's value moves by the field's difference, a destroyed one
    takes the field's value, a created one leaves."""
    n_cells = nodes.counts.shape[0]
    cell = jnp.where(there.alive, collision_cell(there.x, grid), n_cells).astype(jnp.int32)
    changed = _differs(here, there)
    lost = there.alive & ~here.alive
    before = points_of(there, cell, nodes.points.normal)
    old = f.value(_off(before, changed | lost))
    new = f.value(_off(nodes.points, changed))
    move = (here.alive & there.alive & changed)[:, None]
    lam = jnp.where(move, old if reset else lam + old - new, lam)
    lam = jnp.where(lost[:, None], old, lam)
    return jnp.where(there.alive[:, None], lam, 0.0)


def _keep(lam, memory, *args):
    del args
    return lam, memory


def _substep(carry, s, rec, gas: Gas, grid, field, draws, key, opt: Options, plan, temp):
    """Attempts ``s / S .. (s + 1) / S`` of every cell, backwards."""
    lam, here, sums, lost, memory = carry
    if opt.nodes == "staged":
        there = capture.stage(rec, s / opt.substeps)
    else:
        there = here
    nodes = nodes_of(here, grid)
    key = jax.random.fold_in(key, s)
    k_fit, k_move = jax.random.split(key)
    f, _ = _recall(field, plan, nodes, lam, k_fit, memory)
    c = Collision(
        nodes, f, f.value(nodes.points), rec.events.n_att, rec.events.sigma, temp, rec.step, s
    )
    before, after = sums.delta, lam
    sums = _increments(sums, c, draws, gas, opt)
    lam = lam + sums.delta - before
    if opt.nodes == "staged":
        lam, memory = _shift(lam, memory, plan, nodes, here, there, k_move, field, grid, opt)
    if getattr(field, "keeps_history", False):
        lam, missed = _own(rec, after, lam, plan, f, field, there, s, grid, opt)
        lost = lost + missed
    return (lam, there, sums, lost, memory), None


def _own(rec, after, lam, plan, f, field, there, s, grid, opt):
    """The values of scarce particles by their realised events (eq. H), the others' kept."""
    fraction = capture.attempt_fraction(rec.events)
    used = jnp.arange(fraction.shape[0]) < rec.events.n
    inside = used & (fraction >= s / opt.substeps) & (fraction < (s + 1) / opt.substeps)
    builder, layout = _history(field, plan)
    own, lost = fields.own_history(
        layout, f, own_events(rec, inside), after, builder.attempts, builder.capacity
    )
    n_cells = layout.count.shape[0]
    cell = jnp.where(there.alive, collision_cell(there.x, grid), n_cells).astype(jnp.int32)
    mine = there.alive & fields.is_own(layout, cell, there.species)
    return jnp.where(mine[:, None], own, lam), lost


def _shift(lam, memory, plan, nodes, here, there, key, field, grid, opt):
    """``(values on there, memory)``: a fit to the values on ``here``, then :func:`_move_values`.
    Without memory both are skipped where nothing changed."""
    act = functools.partial(_fit_and_move, field=field, grid=grid, reset=opt.boundary == "reset")
    args = (lam, memory, plan, nodes, here, there, key)
    if memory is not None:
        return act(*args)
    moved = jnp.any(_differs(here, there)) | jnp.any(here.alive != there.alive)
    return lax.cond(moved, act, _keep, *args)


def _fit_and_move(lam, memory, plan, nodes, here, there, key, field, grid, reset):
    f, memory = _recall(field, plan, nodes, lam, key, memory)
    return _move_values(lam, f, nodes, here, there, grid, reset), memory


def collisions(rec, lam, gas: Gas, grid, field, draws, key, opt: Options, last=False, memory=None):
    """``(lam on the gas before the collisions, Sums, lost, memory)`` from ``lam f64[N, R]`` after them."""
    if opt.nodes == "post" and gas.reacts:
        raise ValueError('nodes="post" is for a gas without reactions')
    n_r, n_cells = lam.shape[1], rec.events.n_att.shape[0]
    zero = jnp.zeros((n_cells, n_r))
    sums = Sums(jnp.zeros_like(lam), zero, zero, zero_gradient(gas, n_r, opt))
    end, start = capture.after_collisions(rec), capture.moved(rec)
    lam = jnp.where(end.alive[:, None], lam, 0.0)
    temp = cell_temperature(gas.t, nodes_of(start, grid))
    if getattr(field, "keeps_history", False) and opt.nodes == "post":
        raise ValueError('own histories need nodes="staged"')
    nodes = nodes_of(end, grid)
    plan = field.plan(rec.step, nodes, last)
    body = functools.partial(
        _substep, rec=rec, gas=gas, grid=grid, field=field, draws=draws, key=key, opt=opt,
        plan=plan, temp=temp,
    )  # fmt: skip
    init = (lam, end, sums, jnp.int64(0), memory)
    (lam, _, sums, lost, memory), _ = lax.scan(body, init, jnp.arange(opt.substeps), reverse=True)
    if opt.nodes == "post":
        lam, memory = _shift(
            lam, memory, plan, nodes, end, start, jax.random.fold_in(key, opt.substeps), field,
            grid, opt,
        )  # fmt: skip
    return lam, sums, lost, memory


def zero_gradient(gas: Gas, n_r, opt: Options):
    """An empty ``pair_params.Gradient``, or ``None`` without parameter gradients."""
    if not opt.param_partners:
        return None
    like = functools.partial(_zeros_with, n_r)
    rx = gas.rx if gas.reacts else None
    each = [jnp.zeros((n_r, 0 if rx is None else rx.n_reactions))] * 4
    return pair_params.Gradient(jax.tree.map(like, gas.t), *each)


def _zeros_with(n_r, a):
    return jnp.zeros((n_r, *jnp.shape(a)))


# --- the parts around the collisions ----------------------------------------------------


@register_dataclass
@dataclass(frozen=True)
class Walls:
    """Walls without a surface state: ``wall_adjoint.pull_back`` and its parameter gradients."""

    wm: object  # wall_adjoint.WallMap, whose reward is per step
    window: jax.Array | None = None
    """``f64[M]`` by step index less ``first``: factor of the reward; ``None``: 1."""
    first: jax.Array | int = 0
    gradients: str = static_field(default="score")
    """``"score"``: from the realised events; ``"branch"``: every branch's value from the fit of the
    values after the move (less noise, the fit's bias); ``"none"``."""
    attached: jax.Array | None = None
    """``f64[E, S, R]``, sticking walls: reward at the end of a particle attached to a surface, by
    species.  Needed for ``"branch"`` and for :class:`WallMapped`, which must know what sticking is
    worth: this table is then carried back (``wall_adjoint.attached_table``).  A table cannot know
    the velocity a specular release remembers: full accommodation only.  The carried values and the
    score gradients use the real attached particles and need no table."""
    points: tuple | None = None
    """``(x f64[P, D], surface i32[P])``: points on every sticking surface (:func:`face_points`)."""
    stuck_rows: int = static_field(default=1 << 12)
    """Rows for the attached particles of a step (``"branch"``); more are counted as lost."""

    def zeros(self, n_r):
        if self.gradients == "none":
            return None
        like = functools.partial(_zeros_with, n_r)
        return jax.tree.map(like, wall_adjoint.parameters(self.wm.params))

    def start(self, n_r):
        """The attached values after a step's move, and after the next one's."""
        del n_r
        if self.attached is None:
            return None
        if self.points is None:
            raise ValueError("a table of attached values needs points on the surfaces")
        acc = self.wm.params.acc
        if not isinstance(acc, jax.core.Tracer) and jnp.any(jnp.asarray(acc) < 1.0):
            raise ValueError("attached values by surface and species need full accommodation")
        return self.attached, jnp.zeros_like(self.attached)

    def at(self, k):
        """The wall map with the reward of step ``k``."""
        if self.window is None:
            return self.wm
        scale = self.window[k - self.first]
        reward = jax.tree.map(functools.partial(jnp.multiply, scale), self.wm.reward)
        return dataclasses.replace(self.wm, reward=reward)

    def begin(self, rec, parts, fit, key):
        """Before the collisions are undone: nothing."""
        del rec, fit, key
        return parts, None

    def step(self, rec, lam, parts, fit, key):
        """``(lam before the move, parts, gradients, lost)``; ``lam``: attached values included;
        ``fit(key)``: the field of the values after the move."""
        wm = self.at(rec.step)
        before, hits = wall_adjoint.pull_back(wm, rec.hits, lam)
        grads, lost, field = None, 0, None
        k_fit, k_hit, k_table, k_stuck = jax.random.split(key, 4)
        if parts is not None or self.gradients == "branch":
            field = fit(k_fit)
            end = dataclasses.replace(wm, at="end", attached=None if parts is None else parts[0])
        if self.gradients == "branch":
            grads = wall_adjoint.hit_gradients(end, field, rec.hits, k_hit)
            if rec.held is not None:
                at, lost = wall_adjoint.attached_at_start(end, rec.hits, rec, self.stuck_rows)
                more = wall_adjoint.attached_gradients(end, field, at, k_stuck)
                grads = jax.tree.map(jnp.add, grads, more)
        if self.gradients == "score":
            attached = None if rec.held is None else (rec.held, rec.species, lam)
            grads = wall_adjoint.score_gradients(wm, rec.hits, hits, attached)
        if parts is not None:
            table = wall_adjoint.attached_table(end, field, *self.points, k_table)
            parts = (table, parts[0])
        return before, parts, grads, lost


def face_points(grid, face_ids, n, key):
    """``(x, surface)``: ``n`` uniform points on each of the box faces ``2 axis + side``."""
    d = grid.lo.shape[0]
    face = jnp.repeat(jnp.asarray(face_ids, jnp.int32), n)
    x = grid.lo + (grid.hi - grid.lo) * jax.random.uniform(key, (face.shape[0], d), jnp.float64)
    wall = jnp.where((face % 2 == 0)[:, None], grid.lo, grid.hi)
    return jnp.where(jnp.arange(d) == (face // 2)[:, None], wall, x), face


@register_dataclass
@dataclass(frozen=True)
class Adsorbing:
    """Walls with adsorbed species (``adsorb_wall.AdsorbWall``): :mod:`.coverage_adjoint`.

    Rewards per hit are the wall map's (``wm.reward``, with ``wm.params`` the ``AdsorbParams``) and
    must also be given as ``hit_reward`` for the branches that did not happen."""

    wm: object
    last_state: object  # wall state after the last captured step
    hit_reward: object = None  # coverage_adjoint.HitReward
    events: jax.Array | None = None  # f64[gas reactions, R], reward of each
    released: jax.Array | None = None  # f64[surface reactions, R]
    model: object = static_field(default=None)
    samples: int = static_field(default=4)

    def zeros(self, n_r):
        like = functools.partial(_zeros_with, n_r)
        return jax.tree.map(like, coverage_adjoint.rates_of(self.wm.params))

    def start(self, n_r):
        return coverage_adjoint.start(self.wm.params, self.last_state, n_r), self.last_state

    def begin(self, rec, parts, fit, key):
        """The surface's own reactions, the last act of a step."""
        carry, after = parts
        k_fit, k_sync = jax.random.split(key)
        carry, grads = coverage_adjoint.back_sync(
            self.model, self.wm.params, carry, rec.step, after, fit(k_fit), self.wm.grid, k_sync,
            samples=self.samples, events=self.released,
        )  # fmt: skip
        return (carry, after), grads

    def step(self, rec, lam, parts, fit, key):
        carry, _ = parts
        model, params, n = self.model, self.wm.params, lam.shape[0]
        k_fit, k_hit = jax.random.split(key)
        gas = coverage_adjoint.branch_values(
            model,
            params,
            rec.hits,
            fit(k_fit),
            self.wm.grid,
            k_hit,
            n,
            self.hit_reward,
            self.events,
        )
        count = rec.wall_state.coverage.count
        carry, extra, grads = coverage_adjoint.back_hits(
            model, params, carry, rec.hits, count, gas, n
        )
        if self.events is not None:
            real = rec.hits.reaction
            extra = extra + jnp.where((real >= 0)[:, None], self.events[jnp.maximum(real, 0)], 0.0)
        before, _ = wall_adjoint.pull_back(self.wm, rec.hits, lam, extra)
        return before, (carry, rec.wall_state), grads, 0


@register_dataclass
@dataclass(frozen=True)
class Inflow:
    """The entrants' gradients: ``source_adjoint.gradient``."""

    source: object  # source_adjoint.FluxSource
    design: object  # source_adjoint.Design
    t: object
    cfg: ChemStatic = static_field()  # noqa: RUF009

    def zeros(self, n_r):
        return jax.tree.map(functools.partial(_zeros_with, n_r), self.design)

    def step(self, rec, lam):
        """``lam f64[N, R]`` before the move."""
        n = lam.shape[0]
        value = lam.at[rec.entrants.slot].get(mode="fill", fill_value=0.0)
        births = source_adjoint.entrant_births(rec.entrants, n)
        return source_adjoint.gradient(self.t, self.cfg, self.source, self.design, births, value)


# --- the sweep ----------------------------------------------------------------------------


def start(
    final: capture.Population,
    phi_final,
    gas: Gas,
    opt: Options,
    walls=None,
    inflow=None,
    field=None,
):
    """The carry after the last captured step; ``phi_final f64[N, R]``: the reward collected on
    the final state (attached particles included).  ``field``: needed if it has a memory."""
    lam = jnp.where(final.alive[:, None], phi_final, 0.0)
    n_r = lam.shape[1]
    total = Totals(
        zero_gradient(gas, n_r, opt),
        None if walls is None else walls.zeros(n_r),
        None if inflow is None else inflow.zeros(n_r),
    )
    return Carry(
        lam, total, None if walls is None else walls.start(n_r), jnp.int64(0), _begin(field, n_r)
    )


def _species_rms(rec, lam, n_species):
    """``f64[S, R]`` root mean square of the living particles' values."""
    at = jnp.where(rec.alive, rec.species, n_species)
    ones = jnp.ones((lam.shape[0], 1))
    s = jnp.zeros((n_species, lam.shape[1] + 1)).at[at]
    s = s.add(jnp.concatenate([lam**2, ones], axis=1), mode="drop")
    return jnp.sqrt(s[:, :-1] / jnp.maximum(s[:, -1:], 1.0))


def _fit_on(pop, lam, key, k, field, grid):
    """The field of the values ``lam`` on ``pop``, without wall map."""
    inner = field.inner if isinstance(field, WallMapped) else field
    nodes = nodes_of(pop, grid)
    return inner.fit(inner.plan(k, nodes, True), nodes, lam, key)


def _add(total, more):
    return total if more is None else jax.tree.map(jnp.add, total, more)


def _step(carry: Carry, xs, gas, grid, field, draws, key, opt, reward, walls, inflow, final_step):
    """One captured step backwards."""
    rec = xs
    lam, total, parts = carry.lam, carry.total, carry.parts
    key = jax.random.fold_in(key, rec.step)
    k_sync, k_wall = jax.random.split(jax.random.fold_in(key, opt.substeps + 1))
    fit = functools.partial(_fit_on, k=rec.step, field=field, grid=grid)
    lost = carry.lost + capture.lost_rows(rec)
    if rec.emitted is not None:
        fresh = jnp.zeros(rec.alive.shape, bool).at[rec.emitted.slot].set(True, mode="drop")
        lam = jnp.where(fresh[:, None], 0.0, lam)
    stuck = 0.0 if rec.held is None else jnp.where((rec.held >= 0)[:, None], lam, 0.0)
    end = capture.after_collisions(rec)
    if walls is not None:
        parts, more = walls.begin(rec, parts, functools.partial(fit, end, lam), k_sync)
        total = total._replace(walls=_add(total.walls, more))
    if reward is not None:
        lam = lam + jnp.where(end.alive[:, None], reward(rec.step, end), 0.0)
    last = rec.step == final_step
    if isinstance(field, WallMapped) and isinstance(walls, Walls) and parts is not None:
        field = dataclasses.replace(field, attached=parts[1])  # those after the next move
    lam, sums, missed, memory = collisions(
        rec, lam, gas, grid, field, draws, key, opt, last, carry.memory
    )
    out = Out(
        sums.cell_all, sums.cell_density, _species_rms(rec, lam, gas.t.n_species),
        lam if opt.keep_lam else None,
        sums.delta.astype(jnp.float32) if opt.keep_collision else None,
    )  # fmt: skip
    total = total._replace(gas=_add(total.gas, sums.gas))
    lam, lost = lam + stuck, lost + missed
    if walls is not None:
        here = functools.partial(fit, capture.moved(rec), lam)
        lam, parts, more, missed = walls.step(rec, lam, parts, here, k_wall)
        lost = lost + missed
        total = total._replace(walls=_add(total.walls, more))
    if rec.entrants is not None:
        if inflow is not None:
            total = total._replace(inflow=_add(total.inflow, inflow.step(rec, lam)))
        lam = lam.at[rec.entrants.slot].set(0.0, mode="drop")
    return Carry(lam, total, parts, lost, memory), out


def backward(
    record, carry: Carry, gas: Gas, grid, field, key, opt: Options, *,
    draws=None, reward=None, walls=None, inflow=None, final_step=None,
):  # fmt: skip
    """``(Carry, Out)``: the sweep over a stacked record, last step first.

    ``final_step``: index of the run's last step, by default the record's; the move after it is
    outside the window, so a field with a wall map must not see it.  ``reward(k, population)``:
    gas reward per slot (a hashable function or a pytree with ``__call__``)."""
    draws = Fresh(jax.random.fold_in(key, 1), gas) if draws is None else draws
    final_step = record.step[-1] if final_step is None else final_step
    body = functools.partial(
        _step, gas=gas, grid=grid, field=field, draws=draws, key=key, opt=opt, reward=reward,
        walls=walls, inflow=inflow, final_step=final_step,
    )  # fmt: skip
    return lax.scan(body, carry, record, reverse=True)


def by_blocks(starts, capture_block, sweep, carry: Carry):
    """The sweep of a run whose record does not fit in memory: ``(Carry, [Out per block])``.

    ``starts``: what the forward stood at before each block of steps, kept from a run without
    capture (its trajectory is the same).  ``capture_block(start) -> record`` runs a block again and
    records it; ``sweep(record, carry)`` is :func:`backward` with ``final_step`` given."""
    outs = []
    for start_of_block in reversed(starts):
        record = capture_block(start_of_block)
        capture.check_record(record)
        carry, out = sweep(record, carry)
        del record
        outs.append(out)
    return carry, outs[::-1]


def growth(rms, window):
    """Largest factor by which the rms value (of the species where it is largest) grew over
    ``window`` steps of the sweep.

    ``rms f64[M, S, R]``; compared with the largest rms of the ``window`` later steps, so that a
    reward that has just begun does not count.  A stable sweep of a mixing gas stays near 1."""
    rms, m = jnp.max(rms, axis=1), rms.shape[0]
    if m <= 2 * window:
        return jnp.float64(0.0)
    later = jnp.stack([rms[k + window : m - window + k + 1] for k in range(window)])
    now, top = rms[: m - 2 * window + 1], jnp.max(later[:, : m - 2 * window + 1], axis=0)
    return jnp.max(jnp.where(top > 0.0, now / jnp.where(top > 0.0, top, 1.0), 0.0))
