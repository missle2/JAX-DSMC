"""The captured record of a reacting run: what the reverse sweep reads, and its exact replay.

``simulate.run(..., capture=True)`` with a chemistry ``collide_fn`` (and, for walls or inflow, a
``move_fn`` = :class:`~jax_dsmc.chem.track.Tracker`) appends a :class:`StepRecord`, stacked over
the steps, to its output.  Nothing is stored for a rejected attempt.

**One step**, in the forward's order::

    entrants join -> attached particles leave -> move, wall hits      -> x, v, .., alive, held
    -> collisions (`events`)                                          -> `after_collisions`
    -> attached particles visible again, surface births (`emitted`)   -> `next_state`

Every row list has a static length; unused rows have ``slot`` (or ``pi``) ``= N``, and rows that did
not fit are counted in ``lost`` (:func:`check_record` raises).

**Order.**  ``events`` rows of one cell are in execution order (``k`` increasing); cells are
interleaved in no fixed way, which does not matter: a particle collides in one cell only.
``hits`` rows are in pass order, and a row's second product appears only in later passes, so going
through the rows (or passes) backwards visits every descendant before its parent.

**States between.**  :func:`stage` gives the population after a fraction of each cell's attempts,
:func:`before` the states each event found.  Velocities are stored in full, so all of it is exact.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from jax_dsmc.chem.energy import Internal
from jax_dsmc.compaction import prefix_count
from jax_dsmc.state import INTERNAL_FIELDS

jax.config.update("jax_enable_x64", True)

HIT, RELEASE = 0, 1


class Reactions(NamedTuple):
    """The reacting events of a step, ``R`` rows: what :class:`Events` does not hold."""

    row: jax.Array  # i32[R], the event's row in Events; E where unused
    slot: jax.Array  # i32[R], K: the new particle of a dissociation, the third body; N: none
    species: jax.Array  # i32[R, 3] after, of the particles I, J, K; -1: destroyed or none
    third: jax.Array  # i32[R], species of the third body offered, -1: none
    x: jax.Array  # f64[R, D], where the event is (I's position): a new particle's position
    v: jax.Array  # f64[R, 3], K after
    internal: Internal  # [R], K after


class Events(NamedTuple):
    """The accepted collisions of a step, ``E`` rows."""

    n: jax.Array  # i32, rows used
    cell: jax.Array  # i32[E], C where unused
    k: jax.Array  # i32[E], the attempt's number in its cell
    pi: jax.Array  # i32[E], slot of I; N where unused
    pj: jax.Array  # i32[E]
    vi: jax.Array  # f64[E, 3], I after
    vj: jax.Array  # f64[E, 3], J after (unchanged where a recombination destroyed it)
    int_i: Internal  # [E], after
    int_j: Internal
    reaction: jax.Array  # i32[E], index into ReactionData, -1: none
    reactions: Reactions | None  # None for a gas without reactions
    sigma: jax.Array  # f64[C], the majorant
    n_att: jax.Array  # i32[C], attempts made
    lost: jax.Array  # i32, rows that did not fit


class Entrants(NamedTuple):
    """Particles that entered through ``INFLOW`` faces this step, ``B`` rows, as sampled: before
    their flight.  They are in the move, so ``alive[slot]`` says whether they survived it."""

    slot: jax.Array  # i32[B], N where unused
    face: jax.Array  # i32[B], box face 2 * axis + side
    species: jax.Array  # i32[B]
    x: jax.Array  # f64[B, D], on the face
    v: jax.Array  # f64[B, 3]
    internal: Internal
    left: jax.Array  # f64[B], s, their flight time in this step
    lost: jax.Array


class WallRows(NamedTuple):
    """Events at diffuse faces and mesh elements, ``W`` rows (surface ids as in ``track``).

    ``HIT``: a particle arrives; ``out_i`` and, for a second product, ``slot_j`` / ``out_j`` leave.
    ``hold``: it stays attached instead, and ``out_i`` is what came in.  ``RELEASE``: an attached
    particle leaves as ``out_i`` (``*_in`` is what it carried while attached); with a residence
    time shorter than the step this row follows the ``HIT`` row of the same slot and pass, else
    ``turn = -1``."""

    slot: jax.Array  # i32[W], N where unused
    kind: jax.Array  # i32[W], HIT or RELEASE
    turn: jax.Array  # i32[W], the pass, -1: a release at the start of the step
    surface: jax.Array  # i32[W], surface id: box face, or 2 D + mesh element
    x: jax.Array  # f64[W, D], the hit point
    left: jax.Array  # f64[W], s, flown after the event
    reaction: jax.Array  # i32[W], HitResult.reaction (-1 none or not given)
    species_in: jax.Array
    v_in: jax.Array
    int_in: Internal
    species_i: jax.Array  # -1: gone
    v_i: jax.Array
    int_i: Internal
    hold: jax.Array  # bool[W]
    slot_j: jax.Array  # i32[W], the second product, N: none
    species_j: jax.Array  # -1: none
    v_j: jax.Array
    int_j: Internal
    lost: jax.Array


class Emitted(NamedTuple):
    """Particles a surface released after the collisions (``WallModel.finish``), ``F`` rows."""

    slot: jax.Array  # i32[F], N where unused
    surface: jax.Array
    species: jax.Array
    x: jax.Array
    v: jax.Array
    internal: Internal
    left: jax.Array  # f64[F], s, flown in the next step's move
    reaction: jax.Array  # i32[F], track.Births.reaction (-1 not given)


class StepRecord(NamedTuple):
    """One step (or a stack of them, every leaf with a leading ``M``)."""

    step: jax.Array  # i32, the forward's step index
    x: jax.Array  # f64[N, D], after the move and before the collisions
    v: jax.Array  # f64[N, 3]
    species: jax.Array  # i32[N]
    internal: Internal  # None where the state carries none
    alive: jax.Array  # bool[N], gas particles: attached ones are not counted
    held: jax.Array | None  # i32[N], surface id of an attached particle, -1: none
    events: Events
    entrants: Entrants | None
    hits: WallRows | None
    emitted: Emitted | None
    wall_state: object  # the wall model's state at the start of the step's move


class Population(NamedTuple):
    """The gas at one moment of a collision step, one row per slot."""

    x: jax.Array
    v: jax.Array
    species: jax.Array
    internal: Internal
    alive: jax.Array


class Before(NamedTuple):
    """What the ``E`` events found: the states of I and J before each, and of the third body of
    the ``R`` rows of ``Reactions`` (``species_k = -1``: K is a new particle, or there is none)."""

    species_i: jax.Array
    species_j: jax.Array
    vi: jax.Array
    vj: jax.Array
    int_i: Internal
    int_j: Internal
    species_k: jax.Array | None
    vk: jax.Array | None
    int_k: Internal | None


# --- small helpers ------------------------------------------------------------


def _join(*parts):
    return jnp.concatenate(parts)


def _joined(*trees):
    return jax.tree.map(_join, *trees)


def _set(at, a, value):
    return a.at[at].set(value.astype(a.dtype), mode="drop")


def _put(tree, at, values):
    return jax.tree.map(functools.partial(_set, at), tree, values)


def _get(idx, a):
    return a[idx]


def _take(tree, idx):
    return jax.tree.map(functools.partial(_get, idx), tree)


def _pick(mask, a, b):
    return jnp.where(mask.reshape(mask.shape + (1,) * (a.ndim - 1)), a, b)


def _where(mask, a, b):
    return jax.tree.map(functools.partial(_pick, mask), a, b)


def like_state(internal: Internal, other: Internal) -> Internal:
    """``other`` without the fields ``internal`` does not carry."""
    return Internal(*(None if a is None else b for a, b in zip(internal, other, strict=True)))


def full_internal(internal: Internal, n) -> Internal:
    """``erot`` and ``evib`` as zeros where the state carries none."""
    zero = jnp.zeros(n)
    rot = zero if internal.erot is None else internal.erot
    return Internal(rot, zero if internal.evib is None else internal.evib, internal.vlevel)


def _last(slot, row, n_part):
    """Which entries hold the largest ``row`` of their ``slot`` (rows are unique per slot)."""
    top = jnp.full(n_part + 1, -1, jnp.int32).at[slot].max(row)
    return (slot < n_part) & (top[slot] == row)


# --- replay of the collisions -------------------------------------------------


def moved(rec: StepRecord) -> Population:
    """The gas after the move, as the collisions found it."""
    return Population(rec.x, rec.v, rec.species, rec.internal, rec.alive)


def created(short: Reactions):
    """``bool[R]``: the reactions whose K is a new particle."""
    return (short.species[:, 1] >= 0) & (short.species[:, 2] >= 0)


def _replay(rec: StepRecord, done):
    """The gas after the events ``done`` (``bool[E]``), a leading part of every cell's events."""
    ev, n = rec.events, rec.alive.shape[0]
    size = ev.pi.shape[0]
    rows = jnp.arange(size, dtype=jnp.int32)
    start = moved(rec)
    slot = jnp.where(_join(done, done), _join(ev.pi, ev.pj), n)
    row, after = _join(rows, rows), _joined((ev.vi, ev.int_i), (ev.vj, ev.int_j))
    short = ev.reactions
    if short is not None:
        on = (short.row < size) & done[jnp.minimum(short.row, size - 1)]
        slot = _join(slot, jnp.where(on, short.slot, n))
        row, after = _join(row, short.row), _joined(after, (short.v, short.internal))
    at = jnp.where(_last(slot, row, n), slot, n)
    v, internal = _put((start.v, full_internal(start.internal, n)), at, after)
    state = start._replace(v=v, internal=like_state(start.internal, internal))
    return state if short is None else _replay_reactions(state, ev, on)


def _replay_reactions(state: Population, ev: Events, on):
    """Species, positions of new particles and ``alive`` after the reactions ``on``."""
    short, n = ev.reactions, state.alive.shape[0]
    size = ev.pi.shape[0]
    at = jnp.minimum(short.row, size - 1)
    slot = _join(ev.pi[at], ev.pj[at], short.slot)
    slot = jnp.where(_join(on, on, on), slot, n)
    row, species = jnp.tile(short.row, 3), short.species.T.reshape(-1)
    there = species >= 0
    alive = _set(jnp.where(_last(slot, row, n), slot, n), state.alive, there)
    kept = jnp.where(there, slot, n)  # a destroyed particle's label stays, as in the forward
    kept = jnp.where(_last(kept, row, n), kept, n)
    new = jnp.where(on & created(short), short.slot, n)
    return state._replace(
        x=_set(new, state.x, short.x), species=_set(kept, state.species, species), alive=alive
    )


def attempt_fraction(ev: Events):
    """``f64[E]``: the part of its cell's attempts made before each event."""
    n_cells = ev.n_att.shape[0]
    n_att = ev.n_att[jnp.minimum(ev.cell, n_cells - 1)]
    return ev.k / jnp.maximum(n_att, 1)


def stage(rec: StepRecord, fraction) -> Population:
    """The gas after the first ``fraction`` of each cell's attempts; ``>= 1``: all."""
    ev = rec.events
    used = jnp.arange(ev.pi.shape[0]) < ev.n
    return _replay(rec, used & (attempt_fraction(ev) < fraction))


def after_collisions(rec: StepRecord) -> Population:
    """The gas after the step's collisions, bitwise the forward's (dead slots included)."""
    return _replay(rec, jnp.arange(rec.events.pi.shape[0]) < rec.events.n)


def next_state(rec: StepRecord) -> Population:
    """The state the next step starts from: attached particles and surface births included."""
    state = after_collisions(rec)
    if rec.held is not None:
        state = state._replace(alive=state.alive | (rec.held >= 0))
    new = rec.emitted
    if new is None:
        return state
    return Population(
        _set(new.slot, state.x, new.x),
        _set(new.slot, state.v, new.v),
        _set(new.slot, state.species, new.species),
        _put(state.internal, new.slot, like_state(state.internal, new.internal)),
        state.alive.at[new.slot].set(True, mode="drop"),
    )


def before(rec: StepRecord) -> Before:
    """The states each event found: those the particle's previous event left, or the moved gas."""
    ev, n = rec.events, rec.alive.shape[0]
    size = ev.pi.shape[0]
    rows, none = jnp.arange(size, dtype=jnp.int32), jnp.full(size, -1, jnp.int32)
    slot, row = _join(ev.pi, ev.pj), _join(rows, rows)
    label, after = _join(none, none), _joined((ev.vi, ev.int_i), (ev.vj, ev.int_j))
    short = ev.reactions
    if short is not None:
        label = label.at[_join(short.row, jnp.where(short.row < size, short.row + size, 2 * size))]
        label = label.set(_join(short.species[:, 0], short.species[:, 1]), mode="drop")
        slot, row = _join(slot, short.slot), _join(row, short.row)
        label = _join(label, short.species[:, 2])
        after = _joined(after, (short.v, short.internal))
    order = jnp.lexsort((row, slot))
    slot = slot[order]
    same = jnp.concatenate([jnp.zeros(1, bool), slot[1:] == slot[:-1]])
    own = jnp.minimum(slot, n - 1)
    first = (rec.v[own], full_internal(_take(rec.internal, own), own.shape[0]))
    v, internal = _where(same, _take(after, jnp.roll(order, 1)), first)
    # the label after an entry: that of the last one at or before it which set it, else the start
    at = jnp.arange(slot.shape[0], dtype=jnp.int32)
    start = jax.lax.cummax(jnp.where(same, 0, at))
    label = label[order]
    setter = jax.lax.cummax(jnp.where(label >= 0, at, -1))
    now = jnp.where(setter >= start, label[jnp.maximum(setter, 0)], rec.species[own])
    species = jnp.where(same, jnp.roll(now, 1), rec.species[own])
    back = jnp.zeros_like(order).at[order].set(jnp.arange(order.shape[0]))
    i, j, k = back[:size], back[size : 2 * size], back[2 * size :]
    out = (species[i], species[j], v[i], v[j], _take(internal, i), _take(internal, j))
    if short is None:
        return Before(*out, None, None, None)
    merges = (short.slot < n) & ~created(short)
    return Before(*out, jnp.where(merges, species[k], -1), v[k], _take(internal, k))


# --- building and checking a record -------------------------------------------


def internal_of(state) -> Internal:
    """The internal energies of a ``ParticleState``, ``None`` where it carries none."""
    return Internal(*(getattr(state, name) for name in INTERNAL_FIELDS))


def packed(mask, size):
    """``(idx, on, lost)``: the positions of the first ``size`` set entries of ``mask``."""
    n = mask.shape[0]
    at = jnp.where(mask, prefix_count(mask) - 1, size)
    idx = jnp.full(size, n, jnp.int32).at[at].set(jnp.arange(n, dtype=jnp.int32), mode="drop")
    lost = jnp.maximum(jnp.sum(mask, dtype=jnp.int32) - size, 0)
    return jnp.minimum(idx, n - 1), idx < n, lost


def step_record(step, gas, events, held=None, entrants=None, hits=None, wall_state=None):
    """The record of a step but for its surface births; ``gas``: the state the collisions saw."""
    return StepRecord(
        step, gas.x, gas.v, gas.species, internal_of(gas), gas.alive, held, events, entrants,
        hits, None, wall_state,
    )  # fmt: skip


def _lost(rec: StepRecord):
    lists = {"events": rec.events, "entrants": rec.entrants, "hits": rec.hits}
    return {name: jnp.sum(part.lost) for name, part in lists.items() if part is not None}


def lost_rows(rec: StepRecord):
    """Rows of all lists that did not fit (summed over the steps of a stack)."""
    return sum(_lost(rec).values())


def check_record(rec: StepRecord):
    """Raise if a list was too short: the replay and every gradient would be wrong."""
    lost = {name: int(n) for name, n in _lost(rec).items() if int(n)}
    if lost:
        raise ValueError(f"rows of the captured record did not fit: {lost}; enlarge these lists")


def record_bytes(rec):
    return sum(a.size * a.dtype.itemsize for a in jax.tree.leaves(rec))


def compact(rec: StepRecord) -> StepRecord:
    """``rec`` with small integers stored small (:func:`expand` undoes it)."""
    return rec._replace(species=_narrow(rec.species, jnp.int8), internal=_levels(rec, jnp.int16))


def _narrow(a, dtype):
    return a.astype(dtype)


def _levels(rec, dtype):
    level = rec.internal.vlevel
    return rec.internal._replace(vlevel=None if level is None else level.astype(dtype))


def expand(rec: StepRecord) -> StepRecord:
    return rec._replace(species=_narrow(rec.species, jnp.int32), internal=_levels(rec, jnp.int32))
