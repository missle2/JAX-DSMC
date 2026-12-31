"""The particle move of the reacting forward: box faces, a 2-D body and a :class:`WallModel`.

Forward only (``while_loop``); main's tracker (``wall_adjoint``) is untouched.  One dense pass
moves every particle; those with a box-face or element event are packed into a static lane and
advanced by bounded passes.  What does not fit is counted and fails ``require_valid``.

**Surface ids** (``Hits.element``, the tallies, ``n_elements``): box faces ``0 .. 2D-1``
(``(lo_0, hi_0, lo_1, hi_1, ..)``), then mesh element ``e`` as ``2D + e``.  Box faces that are
``SPECULAR``, ``PERIODIC``, ``OUTFLOW`` or ``INFLOW`` are handled here; a ``DIFFUSE`` face and
every mesh element go to the model.

**Use**::

    tracker = Tracker(model)  # static, hashable
    wcarry = tracker.start(wall_params, grid, mesh, state)
    (state, cstate, wcarry), (out, diag, tally) = simulate.run(
        ..., faces=faces, mesh=mesh, move_fn=tracker, move_params=wall_params, move_state=wcarry
    )

``wcarry.model`` is the model's ``wstate``; ``tally`` is a :class:`WallTally` stacked over steps.

**The model** (subclass :class:`WallModel` as a frozen dataclass)::

    n_uniforms: int                       # uniforms per hit, u[B, n_uniforms]
    start(params, n_elements) -> wstate   # a pytree, () if none
    hit(params, wstate, hits) -> (wstate, HitResult)
    finish(params, wstate, step, key) -> (wstate, Births | None)

``hit`` runs once per pass (several times a step) on a lane of ``B`` rows; only rows with
``hits.on`` count, and ``wstate`` may only be changed by sums over them.  ``HitResult.out_i``
with species ``-1``: the particle is gone.  ``out_j`` with species ``>= 0``: a new particle at
``hits.x`` flying ``hits.remaining``.  ``finish`` runs after the collisions; each row of
``Births`` with ``out.species >= 0`` takes a dead slot and flies ``left`` seconds in the next
move (``0 <= left``).  Its emission is tallied (``compute surf`` with no incident particle).

A model that keeps particles attached sets ``holds = True``, returns ``HitResult.hold``, and has::

    release(params, species, available, u) -> (released, left)   # u[B]: leave within ``available``?
    emit(params, wstate, hits) -> (wstate, Outgoing)             # the re-emitted particle

An attached particle keeps its slot, its incident velocity and its internal energy; it is
``alive`` between steps but is hidden from sorting, collisions and moments.
``WallCarry.held[slot]`` is its surface id (``-1``: free).
"""

from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from jax_dsmc import inflow, sort
from jax_dsmc.boundary import BC
from jax_dsmc.chem.capture import HIT, RELEASE, Emitted, Entrants, WallRows
from jax_dsmc.chem.energy import Internal
from jax_dsmc.chem.surface import HitTally, Outgoing, tally
from jax_dsmc.chem.tables import NONE
from jax_dsmc.compaction import prefix_count
from jax_dsmc.geometry import first_hit as box_first_hit
from jax_dsmc.grid import cell_of, collision_cell, num_cells
from jax_dsmc.mesh import geometry as mesh_geometry
from jax_dsmc.rng import STAGE_INFLOW, STAGE_WALL, key_for
from jax_dsmc.state import INTERNAL_FIELDS, CellTable, species_mass
from jax_dsmc.wall_adjoint import lane_slots

jax.config.update("jax_enable_x64", True)

N_TALLY = 16
"""Scalar columns of :class:`~jax_dsmc.chem.surface.HitTally` (vectors count 3)."""


class Hits(NamedTuple):
    """One row per lane, ``B`` rows; rows with ``on = False`` are ignored."""

    on: jax.Array  # bool[B]
    element: jax.Array  # i32[B], surface id
    species: jax.Array  # i32[B]
    v: jax.Array  # f64[B, 3], incident
    internal: Internal
    normal: jax.Array  # f64[B, 3], into the flow
    x: jax.Array  # f64[B, D], the hit point
    remaining: jax.Array  # f64[B], s, of the move after the hit
    slot: jax.Array  # i32[B]
    u: jax.Array  # f64[B, model.n_uniforms]


class HitResult(NamedTuple):
    out_i: Outgoing  # species -1: the particle is gone
    out_j: Outgoing  # species -1: none; else a new particle at Hits.x, flying Hits.remaining
    heat: jax.Array  # f64[B], reaction energy, for the tally
    hold: jax.Array | None = None  # bool[B], sticking wall: I stays on Hits.element
    reaction: jax.Array | None = None  # i32[B], the model's own index, -1: none; for the record


class Births(NamedTuple):
    """Particles a surface releases after the collisions; ``B`` rows."""

    out: Outgoing  # species -1: none
    x: jax.Array  # f64[B, D], on the surface
    left: jax.Array  # f64[B], s, flown in the next move
    element: jax.Array  # i32[B], surface id
    normal: jax.Array  # f64[B, 3]
    reaction: jax.Array | None = None  # i32[B], the model's own index; for the record


class WallModel:
    """What happens at a diffuse face or a mesh element (see the module docstring)."""

    n_uniforms: int = 0
    holds = False

    def start(self, params, n_elements: int):
        return ()

    def hit(self, params, wstate, hits: Hits):
        raise NotImplementedError

    def finish(self, params, wstate, step, key):
        return wstate, None


class WallCarry(NamedTuple):
    """What the walls keep between steps."""

    model: object
    left: jax.Array  # f64[N], flight time of a slot born at a surface, -1: dt
    held: jax.Array  # i32[N], surface id of an attached particle, -1: none


class WallTally(NamedTuple):
    """Sums over one step, per surface id (``n_elements`` rows), per simulated particle."""

    surf: HitTally  # ``compute surf`` values (``fnum / dt`` gives flows)
    species: jax.Array  # f64[E, S], incident particles by species


class Lane(NamedTuple):
    on: jax.Array
    slot: jax.Array
    x: jax.Array
    v: jax.Array
    species: jax.Array
    internal: Internal
    rem: jax.Array
    exclude: jax.Array  # surface id just left, -1: none


class Arrays(NamedTuple):
    """The particle arrays the passes write."""

    x: jax.Array
    v: jax.Array
    species: jax.Array
    alive: jax.Array
    internal: Internal
    held: jax.Array


class Counters(NamedTuple):
    hits: jax.Array
    lane_overflow: jax.Array
    born_overflow: jax.Array


class HitLog(NamedTuple):
    """The wall events so far, packed: the rows of ``capture.WallRows``, written a lane at a time
    (one lane of spare rows, so that a lane written past the end is harmless)."""

    n: jax.Array
    ints: jax.Array  # i32[W + lane, 10]
    vals: jax.Array  # f64[W + lane, w]


class Event(NamedTuple):
    """What the model did at a lane's hits, kept for the record."""

    out: Outgoing  # I after the hit; what came in where it is held
    hold: jax.Array
    reaction: jax.Array | None
    released: jax.Array | None  # held, and gone again within the step
    again: Outgoing | None
    left: jax.Array | None


class Loop(NamedTuple):
    k: jax.Array
    lane: Lane
    arrays: Arrays
    wstate: object
    rows: jax.Array  # f64[E, N_TALLY + S]
    used: jax.Array  # dead slots handed out
    count: Counters
    log: HitLog | None  # with capture only


class Context(NamedTuple):
    """What the passes read."""

    grid: object
    mesh: object
    faces: object
    sp: object
    params: object  # the model's
    model: WallModel
    free: jax.Array  # i32[born], dead slots, -1: none
    n_free: jax.Array
    key: jax.Array
    n_part: int
    n_elements: int


class _Masses(NamedTuple):
    vss: object


# --- small pieces -------------------------------------------------------------


def _pick(mask, a, b):
    """``where`` with ``mask`` ``[B]`` against arrays with extra trailing axes."""
    if a is None:
        return None
    return jnp.where(mask.reshape(mask.shape + (1,) * (a.ndim - 1)), a, b)


def _select(mask, a, b):
    return jax.tree.map(functools.partial(_pick, mask), a, b)


def _gather(a, idx):
    return a[idx]


def _take(tree, idx):
    return jax.tree.map(functools.partial(_gather, idx=idx), tree)


def _put(a, value, at):
    return a.at[at].set(value, mode="drop")


def _scatter(tree, at, values):
    return jax.tree.map(functools.partial(_put, at=at), tree, values)


def _join(a, b):
    return jnp.concatenate([a, b])


def _count(mask):
    return jnp.sum(mask, dtype=jnp.int32)


def _internal_of(state) -> Internal:
    """The state's internal energies, ``None`` where it carries none."""
    return Internal(*(getattr(state, name) for name in INTERNAL_FIELDS))


def _full_internal(internal: Internal, n) -> Internal:
    """``erot`` / ``evib`` as zeros where the state has none."""
    zero = jnp.zeros(n)
    return Internal(
        zero if internal.erot is None else internal.erot,
        zero if internal.evib is None else internal.evib,
        internal.vlevel,
    )


def _like(internal: Internal, other: Internal) -> Internal:
    """``other`` in the structure of ``internal`` (absent fields dropped)."""
    return Internal(*(None if a is None else b for a, b in zip(internal, other, strict=True)))


def _normal(ctx: Context, surface, x):
    """Unit normal into the flow as a 3-vector."""
    if ctx.mesh is not None:
        n = mesh_geometry.surface_normal(ctx.mesh, surface, x, ctx.grid)
    else:
        d = x.shape[1]
        axis = jnp.clip(surface // 2, 0, d - 1)
        sign = jnp.where(surface % 2 == 0, 1.0, -1.0)
        n = sign[:, None] * (jnp.arange(d)[None, :] == axis[:, None]).astype(jnp.float64)
    return jnp.concatenate([n, jnp.zeros((n.shape[0], 3 - n.shape[1]))], axis=1)


def _next_surface(ctx: Context, x, v, exclude, remaining):
    """``(time, surface id)`` of the first surface along each ray."""
    if ctx.mesh is None:
        return box_first_hit(x, v, ctx.grid)
    d = x.shape[1]
    element = jnp.where(exclude >= 2 * d, exclude - 2 * d, -1)
    return mesh_geometry.first_hit(x, v, ctx.grid, ctx.mesh, element, remaining)


def _nobody(like: Outgoing) -> Outgoing:
    return Outgoing(jnp.full_like(like.species, NONE), *jax.tree.map(jnp.zeros_like, like[1:]))


def _where_out(mask, a: Outgoing, b: Outgoing) -> Outgoing:
    return _select(mask, a, b)


def _tally_rows(ctx: Context, on, element, incident: Outgoing, out_i, out_j, heat, normal):
    """One scattered add of the hits' :class:`HitTally` columns and incidence by species."""
    hits = tally(_Masses(ctx.sp), incident, out_i, out_j, heat, normal)
    n_species = ctx.sp.mass.shape[0]
    by_species = jax.nn.one_hot(incident.species, n_species, dtype=jnp.float64)
    columns = [a if a.ndim == 2 else a[:, None] for a in hits]
    row = jnp.concatenate([*columns, by_species], axis=1)
    at = jnp.where(on, element, ctx.n_elements)
    return jnp.zeros((ctx.n_elements, row.shape[1])).at[at].add(row, mode="drop")


def unpack_tally(rows) -> WallTally:
    """:class:`WallTally` of the packed columns (any leading axes)."""
    values, at = [], 0
    for name in HitTally._fields:
        width = 3 if name in ("force", "shear") else 1
        part = rows[..., at : at + width]
        values.append(part if width == 3 else part[..., 0])
        at += width
    return WallTally(HitTally(*values), rows[..., at:])


def _no_attach(ctx: Context, lane: Lane):
    """Uniforms-free placeholder of the hold mask."""
    return jnp.zeros(lane.on.shape, bool)


# --- one pass -------------------------------------------------------------------


def _box_rules(ctx: Context, lane: Lane, hit, surface, x, v):
    """Specular, periodic and open faces: ``(x, v, gone, walled)``."""
    d = x.shape[1]
    gone = jnp.zeros_like(hit)
    walled = hit & (surface >= 2 * d)
    for axis in range(d):
        for side in (0, 1):
            on = hit & (surface == 2 * axis + side)
            rule = ctx.faces.of(axis, side)
            here = (ctx.grid.lo if side == 0 else ctx.grid.hi)[axis]
            there = (ctx.grid.hi if side == 0 else ctx.grid.lo)[axis]
            x = x.at[:, axis].set(jnp.where(on, there if rule is BC.PERIODIC else here, x[:, axis]))
            if rule is BC.SPECULAR:
                v = v.at[:, axis].set(jnp.where(on, -v[:, axis], v[:, axis]))
            elif rule is BC.DIFFUSE:
                walled = walled | on
            elif rule is not BC.PERIODIC:
                gone = gone | on
    return x, v, gone, walled


def _attached(ctx: Context, wstate, hits: Hits, hold, key):
    """Rows that stuck and leave again within the step: ``(wstate, released, out, left)``."""
    k_wait, k_emit = jax.random.split(key)
    u = jax.random.uniform(k_wait, hits.on.shape, jnp.float64)
    released, left = ctx.model.release(ctx.params, hits.species, hits.remaining, u)
    released = released & hold
    u_emit = jax.random.uniform(k_emit, hits.u.shape, jnp.float64)
    wstate, out = ctx.model.emit(ctx.params, wstate, hits._replace(on=released, u=u_emit))
    return wstate, released, out, left


def _model_hits(ctx: Context, wstate, lane: Lane, walled, surface, x, rem, key):
    """The model at the walled rows.

    Returns ``(wstate, I, J, rem, stuck, rows, Event)``: the outgoing particles, I's remaining
    time, the rows that stay attached, and the tally."""
    k_hit, k_stick = jax.random.split(key)
    normal = _normal(ctx, surface, x)
    u = jax.random.uniform(k_hit, (lane.on.shape[0], ctx.model.n_uniforms), jnp.float64)
    hits = Hits(
        walled, surface, lane.species, lane.v, lane.internal, normal, x, rem, lane.slot, u
    )  # fmt: skip
    wstate, result = ctx.model.hit(ctx.params, wstate, hits)
    incident = Outgoing(lane.species, lane.v, lane.internal)
    out_i = _where_out(walled, result.out_i, incident)
    out_j = _where_out(walled, result.out_j, _nobody(result.out_j))
    hold = walled & (_no_attach(ctx, lane) if result.hold is None else result.hold)
    stuck = hold
    if ctx.model.holds:
        out_i = _where_out(hold, _nobody(out_i), out_i)
    rows = _tally_rows(ctx, walled, surface, incident, out_i, out_j, result.heat, normal)
    if ctx.model.holds:
        out_i = _where_out(hold, incident, out_i)  # an attached particle keeps what it came with
    event = Event(out_i, hold, result.reaction, None, None, None)
    if ctx.model.holds:
        wstate, released, out, left = _attached(ctx, wstate, hits, hold, k_stick)
        rows = rows + _tally_rows(
            ctx, released, surface, _nobody(out), out, _nobody(out), 0.0 * result.heat, normal
        )
        out_i = _where_out(released, out, out_i)
        rem = jnp.where(released, left, rem)
        stuck = hold & ~released
        event = event._replace(released=released, again=out, left=left)
    return wstate, out_i, out_j, rem, stuck, rows, event


def _claim(ctx: Context, wants, used):
    """Dead slots for the rows that want one: ``(slot, granted, used, refused)``."""
    rank = used + prefix_count(wants) - 1
    granted = wants & (rank < ctx.n_free)
    slot = ctx.free[jnp.clip(rank, 0, ctx.free.shape[0] - 1)]
    slot = jnp.where(granted, slot, ctx.n_part)
    return slot, granted, used + _count(granted), _count(wants & ~granted)


def _write(ctx: Context, arrays: Arrays, lane: Lane, on, alive, held):
    """Rows ``on`` of the lane back to their slots."""
    at = jnp.where(on, lane.slot, ctx.n_part)
    return Arrays(
        _put(arrays.x, lane.x, at),
        _put(arrays.v, lane.v, at),
        _put(arrays.species, lane.species, at),
        _put(arrays.alive, alive, at),
        _scatter(arrays.internal, at, _like(arrays.internal, lane.internal)),
        _put(arrays.held, held, at),
    )


def _compact(lane: Lane, size):
    """The ``on`` rows of ``lane`` in a lane of ``size`` rows: ``(lane, lost)``."""
    idx, lost = lane_slots(lane.on, size)
    out = _take(lane, jnp.maximum(idx, 0))
    return out._replace(on=idx >= 0), _count(lost)


def _pass(state: Loop, ctx: Context) -> Loop:
    """Advance every lane row to its next event; finished rows are written back."""
    lane = state.lane
    d = lane.x.shape[1]
    time, surface = _next_surface(ctx, lane.x, lane.v, lane.exclude, lane.rem)
    hit = lane.on & (time <= lane.rem)
    flown = jnp.where(hit, time, lane.rem)
    x = lane.x + flown[:, None] * lane.v[:, :d]
    x, v, gone, walled = _box_rules(ctx, lane, hit, surface, x, lane.v)
    rem = lane.rem - flown
    key = jax.random.fold_in(ctx.key, state.k)
    wstate, out_i, out_j, rem, stuck, rows, event = _model_hits(
        ctx, state.wstate, lane, walled, surface, x, rem, key
    )  # fmt: skip
    species = jnp.where(walled, out_i.species, lane.species)
    v = _pick(walled, out_i.v, v)
    internal = _select(walled, _like(lane.internal, out_i.internal), lane.internal)
    alive = lane.on & ~gone & (species >= 0)
    onward = alive & hit & ~stuck
    moved = lane._replace(
        x=x,
        v=v,
        species=jnp.where(species >= 0, species, lane.species),
        internal=internal,
        rem=rem,
        exclude=jnp.where(walled, surface, NONE).astype(jnp.int32),
    )
    held = jnp.where(stuck, surface, NONE).astype(jnp.int32)
    arrays = _write(ctx, state.arrays, moved, lane.on & ~onward, alive, held)
    born = walled & (out_j.species >= 0)
    slot, granted, used, refused = _claim(ctx, born, state.used)
    new = moved._replace(
        on=granted,
        slot=slot.astype(jnp.int32),
        v=out_j.v,
        species=out_j.species,
        internal=_like(lane.internal, out_j.internal),
        rem=lane.rem - flown,
    )
    both = jax.tree.map(_join, moved._replace(on=onward), new)
    lane, lost = _compact(both, lane.on.shape[0])
    count = Counters(
        state.count.hits + _count(walled),
        state.count.lane_overflow + lost,
        state.count.born_overflow + refused,
    )
    log = state.log
    if log is not None:
        log = _log_hits(log, state.lane, walled, surface, x, state.lane.rem - flown, state.k, event,
                        slot, out_j)  # fmt: skip
    return Loop(state.k + 1, lane, arrays, wstate, state.rows + rows, used, count, log)


# --- the record -------------------------------------------------------------------


def _pack(tree):
    """The leaves ``[B]`` or ``[B, n]`` side by side as f64 columns (levels are exact)."""
    leaves = [x.astype(jnp.float64) for x in jax.tree.leaves(tree)]
    return jnp.concatenate([x.reshape(x.shape[0], -1) for x in leaves], axis=1)


def _unpack(rows, like):
    leaves, treedef = jax.tree.flatten(like)
    out, at = [], 0
    for a in leaves:
        width = a.size // a.shape[0]
        out.append(rows[:, at : at + width].reshape(-1, *a.shape[1:]).astype(a.dtype))
        at += width
    return jax.tree.unflatten(treedef, out)


def _values_like(x, internal: Internal):
    """The layout of a row's values: x, left, then (v, internal) of the incident, I and J."""
    one = _take(internal, jnp.zeros(1, jnp.int32))
    v = jnp.zeros((1, 3))
    return x[:1], jnp.zeros(1), v, one, v, one, v, one


def _empty_hits(x, internal, rows):
    width = _pack(_values_like(x, internal)).shape[1]
    return HitLog(jnp.int32(0), jnp.zeros((rows, 10), jnp.int32), jnp.zeros((rows, width)))


def _add_hits(log: HitLog, on, ints, values):
    """Append the rows ``on`` of a lane."""
    at = jnp.minimum(log.n, log.ints.shape[0] - on.shape[0])
    idx, _ = lane_slots(on, on.shape[0])
    idx = jnp.maximum(idx, 0)
    ints = jnp.stack([a.astype(jnp.int32) for a in ints], axis=1)[idx]
    vals = _pack(values)[idx]
    zero = jnp.int32(0)
    return HitLog(
        log.n + _count(on),
        lax.dynamic_update_slice(log.ints, ints, (at, zero)),
        lax.dynamic_update_slice(log.vals, vals, (at, zero)),
    )


def _log_hits(log, lane: Lane, walled, surface, x, rem, turn, event: Event, slot_j, out_j):
    """Record a pass: its hits, then the attached particles that leave again at once."""
    like = functools.partial(_like, lane.internal)
    turn, zero = jnp.full(surface.shape, turn), jnp.zeros_like(surface)
    reaction = zero + NONE if event.reaction is None else event.reaction
    ints = (lane.slot, zero + HIT, turn, surface, reaction, lane.species, event.out.species,
            event.hold, slot_j, out_j.species)  # fmt: skip
    values = (x, rem, lane.v, lane.internal, event.out.v, like(event.out.internal), out_j.v,
              like(out_j.internal))  # fmt: skip
    log = _add_hits(log, walled, ints, values)
    if event.released is None:
        return log
    return _log_releases(
        log, lane, event.released, surface, x, event.left, turn, event.again, slot_j
    )


def _log_releases(log, lane: Lane, on, surface, x, left, turn, out: Outgoing, slot_j):
    none, no = jnp.full(surface.shape, NONE, jnp.int32), jnp.zeros(surface.shape, bool)
    ints = (lane.slot, none * 0 + RELEASE, turn, surface, none, lane.species, out.species, no,
            jnp.full_like(slot_j, NONE), none)  # fmt: skip
    internal = _like(lane.internal, out.internal)
    values = (x, left, lane.v, lane.internal, out.v, internal, jnp.zeros_like(out.v),
              jax.tree.map(jnp.zeros_like, internal))  # fmt: skip
    return _add_hits(log, on, ints, values)


def _wall_rows(log: HitLog, rows, n_part, x, internal: Internal) -> WallRows:
    used = jnp.arange(rows) < log.n
    c = [log.ints[:rows, k] for k in range(10)]
    vals = _pick(used, log.vals[:rows], jnp.zeros_like(log.vals[:rows]))
    x, left, v_in, int_in, v_i, int_i, v_j, int_j = _unpack(vals, _values_like(x, internal))
    none = functools.partial(_or_none, used)
    slot_j = jnp.where(used & (c[8] >= 0), c[8], n_part)
    return WallRows(
        jnp.where(used, c[0], n_part), none(c[1]), none(c[2]), none(c[3]), x, left, none(c[4]),
        none(c[5]), v_in, int_in, none(c[6]), v_i, int_i, used & (c[7] > 0), slot_j,
        none(c[9]), v_j, int_j, jnp.maximum(log.n - rows, 0),
    )  # fmt: skip


def _or_none(used, a):
    return jnp.where(used, a, NONE)


def _pending(state: Loop, max_passes):
    return (state.k < max_passes) & jnp.any(state.lane.on)


# --- the move ---------------------------------------------------------------------


def _dense(ctx: Context, state, wcarry: WallCarry, remaining):
    """Every particle's free flight: ``(x, moving, hit, overrun)``; ``hit``: has an event."""
    d = state.x.shape[1]
    moving = state.alive & (wcarry.held < 0)
    none = jnp.full(state.alive.shape, NONE, jnp.int32)
    v = jnp.where(moving[:, None], state.v, 0.0)
    time, _ = _next_surface(ctx, state.x, v, none, remaining)
    hit = moving & (time <= remaining)
    x = jnp.where((moving & ~hit)[:, None], state.x + remaining[:, None] * v[:, :d], state.x)
    overrun = jnp.int32(0)
    if ctx.mesh is not None:
        ok = mesh_geometry.stencil_sufficient(v, remaining, ctx.grid, ctx.mesh, state.x)
        overrun = _count(moving & ~ok)
    return x, moving, hit, overrun


def _release_dense(ctx: Context, state, wcarry: WallCarry, dt, key):
    """Attached particles that leave in this step: ``(released, left)`` over every slot."""
    u = jax.random.uniform(key, state.alive.shape, jnp.float64)
    species = jnp.maximum(state.species, 0)
    released, left = ctx.model.release(ctx.params, species, jnp.full(u.shape, dt), u)
    return released & (wcarry.held >= 0), left


def _emit(ctx: Context, wstate, lane: Lane, leaving, element, key, log):
    """Re-emit the released rows of the first lane; returns ``(wstate, lane, rows, log)``."""
    x = lane.x
    normal = _normal(ctx, jnp.maximum(element, 0), x)
    u = jax.random.uniform(key, (lane.on.shape[0], ctx.model.n_uniforms), jnp.float64)
    hits = Hits(
        leaving, element, lane.species, lane.v, lane.internal, normal, x, lane.rem, lane.slot, u
    )  # fmt: skip
    wstate, out = ctx.model.emit(ctx.params, wstate, hits)
    if log is not None:
        turn, none = jnp.full(element.shape, NONE), jnp.full_like(lane.slot, NONE)
        log = _log_releases(log, lane, leaving, element, x, lane.rem, turn, out, none)
    rows = _tally_rows(
        ctx, leaving, element, _nobody(out), out, _nobody(out), jnp.zeros(x.shape[0]), normal
    )
    internal = _select(leaving, _like(lane.internal, out.internal), lane.internal)
    lane = lane._replace(
        v=_pick(leaving, out.v, lane.v),
        species=jnp.where(leaving, out.species, lane.species),
        internal=internal,
        exclude=jnp.where(leaving, element, lane.exclude).astype(jnp.int32),
    )
    return wstate, lane, rows, log


def _first_lane(ctx: Context, state, wcarry, x, hit, remaining, size, released, dt_left):
    """The lane of the dense pass's events and the released particles."""
    wants = hit if released is None else hit | released
    rem = remaining if released is None else jnp.where(released, dt_left, remaining)
    idx, lost = lane_slots(wants, size)
    take = jnp.maximum(idx, 0)
    species = state.species[take]
    lane = Lane(
        idx >= 0,
        jnp.where(idx >= 0, idx, ctx.n_part),
        x[take],
        state.v[take],
        species,
        _take(_full_internal(_internal_of(state), ctx.n_part), take),
        rem[take],
        jnp.full(size, NONE, jnp.int32),
    )
    lane = lane._replace(slot=lane.slot.astype(jnp.int32))
    leaving = None if released is None else (idx >= 0) & released[take]
    element = None if released is None else wcarry.held[take]
    return lane, _count(lost), leaving, element


@dataclass(frozen=True)
class Tracker:
    """The static options of the move.  ``0``: a default from the particle count."""

    model: WallModel
    lane: int = 0  # particles with an event in a step
    born: int = 0  # new particles from walls in a step
    max_passes: int = 8  # events of one particle in a step, then it is counted as overflow
    log: int = 0  # capture: wall events recorded per step (0: as many as `lane`)

    def sizes(self, n_part: int):
        lane = self.lane or min(n_part, max(1024, n_part // 8))
        born = self.born or min(n_part, max(256, n_part // 32))
        return lane, born

    def n_elements(self, grid, mesh) -> int:
        return 2 * len(grid.n) + (0 if mesh is None else mesh.n_elements)

    def start(self, params, grid, mesh, state) -> WallCarry:
        n = state.alive.shape[0]
        wstate = self.model.start(params, self.n_elements(grid, mesh))
        return WallCarry(wstate, jnp.full(n, -1.0), jnp.full(n, NONE, jnp.int32))

    def _context(self, state, carry, grid, sp, faces, mesh, params, k, base_key):
        n = state.alive.shape[0]
        free, _ = lane_slots(~state.alive & (carry.held < 0), self.sizes(n)[1])
        return Context(
            grid, mesh, faces, sp, params, self.model, free, _count(free >= 0),
            key_for(base_key, k, STAGE_WALL), n, self.n_elements(grid, mesh),
        )  # fmt: skip

    def move(
        self, state, carry: WallCarry, grid, sp, faces, mesh, params, dt, k, base_key, capture=False
    ):  # fmt: skip
        """Move every particle by ``dt`` (a slot born at a surface or an inflow face by its own
        time, ``carry.left``).  Returns ``(state, carry, rows, overflow)``; ``rows`` is the
        packed tally (:func:`unpack_tally`).  ``capture`` appends the
        :class:`~jax_dsmc.chem.capture.WallRows`."""
        ctx = self._context(state, carry, grid, sp, faces, mesh, params, k, base_key)
        remaining = jnp.where(carry.left >= 0.0, carry.left, dt)
        x, _moving, hit, overrun = _dense(ctx, state, carry, remaining)
        size = self.sizes(ctx.n_part)[0]
        released = dt_left = None
        if self.model.holds:
            k_rel = jax.random.fold_in(ctx.key, 1001)
            released, dt_left = _release_dense(ctx, state, carry, dt, k_rel)
        lane, lost, leaving, element = _first_lane(
            ctx, state, carry, x, hit, remaining, size, released, dt_left
        )  # fmt: skip
        wstate = carry.model
        rows = jnp.zeros((ctx.n_elements, N_TALLY + sp.mass.shape[0]))
        held = carry.held
        log, n_log = None, self.log or size
        if capture:
            log = _empty_hits(lane.x, lane.internal, n_log + size)
        if self.model.holds:
            wstate, lane, rows_emit, log = _emit(
                ctx, wstate, lane, leaving, element, jax.random.fold_in(ctx.key, 1002), log
            )  # fmt: skip
            rows = rows + rows_emit
            held = jnp.where(released, NONE, held)
        arrays = Arrays(x, state.v, state.species, state.alive, _internal_of(state), held)
        zero = jnp.int32(0)
        first = Loop(
            jnp.int32(0), lane, arrays, wstate, rows, zero, Counters(zero, lost, zero), log
        )  # fmt: skip
        end = lax.while_loop(
            functools.partial(_pending, max_passes=self.max_passes),
            functools.partial(_pass, ctx=ctx),
            first,
        )
        state, overflow = _finish_move(ctx, state, end)
        overflow["wall_stencil_overflow"] = overrun
        carry = WallCarry(end.wstate, jnp.full(ctx.n_part, -1.0), end.arrays.held)
        if not capture:
            return state, carry, end.rows, overflow
        made = _wall_rows(end.log, n_log, ctx.n_part, lane.x, lane.internal)
        return state, carry, end.rows, overflow, made

    def entrants(self, state, carry: WallCarry, faces, details, capacity) -> Entrants:
        """The particles :meth:`inject` has just added, for the record."""
        n_faces = sum(rule is BC.INFLOW for rule in faces.bcs)
        n = state.alive.shape[0]
        size = max(1, min(n, n_faces * capacity))
        idx, lost = lane_slots(details.born_face >= 0, size)
        on, at = idx >= 0, jnp.maximum(idx, 0)
        rows = (state.x, state.v, _full_internal(_internal_of(state), n), carry.left)
        zeros = jax.tree.map(jnp.zeros_like, _take(rows, at))
        x, v, internal, left = _select(on, _take(rows, at), zeros)
        return Entrants(
            jnp.where(on, at, n).astype(jnp.int32), _or_none(on, details.born_face[at]),
            _or_none(on, state.species[at]), x, v, internal, left, _count(lost),
        )  # fmt: skip

    def inject(
        self, state, carry, grid, faces, res, sp, fnum, dt, k, base_key, capacity, internal_fn,
        internal_params,
    ):  # fmt: skip
        """``inflow.inject`` without tracking, the entrants put back on their faces with their
        flight time in ``carry.left``, so that :meth:`move` flies them with the rest.
        Returns ``(state, carry, injected, shortfall, details)``."""
        state, injected, shortfall, details = inflow.inject(
            state,
            grid,
            faces,
            res,
            species_mass(sp),
            fnum,
            dt,
            key_for(base_key, k, STAGE_INFLOW),
            capacity,
            return_diagnostics=True,
            internal_fn=internal_fn,
            internal_params=internal_params,
        )
        d = state.x.shape[1]
        born = details.born_face >= 0
        face = jnp.maximum(details.born_face, 0)
        axis, side = face // 2, face % 2
        on_axis = jnp.arange(d)[None, :] == axis[:, None]
        wall = jnp.where((side == 0)[:, None], grid.lo[None, :], grid.hi[None, :])
        normal_v = jnp.sum(jnp.where(on_axis, state.v[:, :d], 0.0), axis=1)
        gap = jnp.sum(jnp.where(on_axis, state.x - wall, 0.0), axis=1)
        flown = gap / jnp.where(born, normal_v, 1.0)
        back = jnp.where(on_axis, wall, state.x - flown[:, None] * state.v[:, :d])
        x = jnp.where(born[:, None], back, state.x)
        left = jnp.where(born, flown, carry.left)
        state = dataclasses.replace(state, x=x)
        return state, carry._replace(left=left), injected, shortfall, details

    def table(self, state, carry: WallCarry, grid):
        """``(gas, table)``: the state without the attached particles and its cell table.  They
        are sorted after the free slots, so a reaction takes one only when no slot is free."""
        if not self.model.holds:
            return state, sort.build_table(state, grid)
        attached = carry.held >= 0
        gas = dataclasses.replace(state, alive=state.alive & ~attached)
        n_cells = num_cells(grid)
        c = collision_cell(state.x, grid)
        key = jnp.where(gas.alive, c, jnp.where(attached, n_cells + 1, n_cells))
        order, keys = sort.stable_cell_order(key.astype(jnp.int32), n_cells + 2)
        bounds = jnp.searchsorted(keys, jnp.arange(n_cells + 1, dtype=jnp.int32), side="left")
        bounds = bounds.astype(jnp.int32)
        table = CellTable(order, bounds[:n_cells], bounds[1:] - bounds[:n_cells], key)
        return gas, table

    def restore(self, state, carry: WallCarry):
        """``(state, overflow)``: attached particles alive again after the collisions."""
        if not self.model.holds:
            return state, jnp.int32(0)
        attached = carry.held >= 0
        taken = _count(state.alive & attached)
        return dataclasses.replace(state, alive=state.alive | attached), taken

    def finish(self, state, carry: WallCarry, grid, sp, mesh, params, k, base_key, capture=False):
        """The model's step end: ``(state, carry, rows, refused)``, with ``capture`` also the
        :class:`~jax_dsmc.chem.capture.Emitted` particles (or ``None``)."""
        key = jax.random.fold_in(key_for(base_key, k, STAGE_WALL), 1000)
        wstate, births = self.model.finish(params, carry.model, k, key)
        carry = carry._replace(model=wstate)
        n_elements = self.n_elements(grid, mesh)
        rows = jnp.zeros((n_elements, N_TALLY + sp.mass.shape[0]))
        if births is None:
            return (state, carry, rows, jnp.int32(0), *((None,) if capture else ()))
        n = state.alive.shape[0]
        on = births.out.species >= 0
        free, _ = lane_slots(~state.alive, on.shape[0])
        rank = prefix_count(on) - 1
        granted = on & (rank < _count(free >= 0))
        at = jnp.where(granted, free[jnp.clip(rank, 0, on.shape[0] - 1)], n)
        kept = _internal_of(state)
        state = dataclasses.replace(
            state,
            x=_put(state.x, births.x, at),
            v=_put(state.v, births.out.v, at),
            species=_put(state.species, births.out.species, at),
            alive=_put(state.alive, True, at),
            logh_acc=_put(state.logh_acc, 0.0, at),
            **{
                name: _put(a, getattr(births.out.internal, name), at)
                for name, a in zip(INTERNAL_FIELDS, kept, strict=True)
                if a is not None
            },
        )
        left = _put(carry.left, births.left, at)
        ctx = Context(
            grid, mesh, None, sp, params, self.model, None, None, key, n, n_elements
        )  # fmt: skip
        nobody = _nobody(births.out)
        rows = _tally_rows(
            ctx, on & granted, births.element, nobody, births.out, nobody,
            jnp.zeros(on.shape), births.normal,
        )  # fmt: skip
        done = (state, carry._replace(left=left), rows, _count(on & ~granted))
        return (*done, _emitted(births, at, granted)) if capture else done


def _emitted(births: Births, slot, on) -> Emitted:
    none = functools.partial(_or_none, on)
    reaction = none(on * 0 + NONE if births.reaction is None else births.reaction)
    return Emitted(
        slot, none(births.element), none(births.out.species), births.x, births.out.v,
        births.out.internal, births.left, reaction,
    )  # fmt: skip


def _finish_move(ctx: Context, state, end: Loop):
    """The new state and the counters that must be zero."""
    arrays = end.arrays
    alive = arrays.alive
    lane, unresolved = end.lane, _count(end.lane.on)
    held = arrays.held[jnp.minimum(lane.slot, ctx.n_part - 1)]
    arrays = _write(ctx, arrays, lane, lane.on, lane.on, held)
    alive = arrays.alive
    fresh = (jnp.arange(ctx.free.shape[0]) < end.used) & (ctx.free >= 0)
    logh = _put(state.logh_acc, 0.0, jnp.where(fresh, ctx.free, ctx.n_part))
    inside = jnp.int32(0)
    if ctx.mesh is not None:
        gas = alive & (arrays.held < 0)
        odd = mesh_geometry.inside_polygon(
            arrays.x, cell_of(arrays.x, ctx.grid), ctx.mesh, ctx.grid, gas
        )
        inside = _count(odd & gas)
        alive = alive & ~(odd & gas)
    state = dataclasses.replace(
        state,
        x=arrays.x,
        v=arrays.v,
        species=arrays.species,
        alive=alive,
        logh_acc=logh,
        **{
            name: a
            for name, a in zip(INTERNAL_FIELDS, arrays.internal, strict=True)
            if a is not None
        },
    )
    counts = end.count
    overflow = {
        "wall_hits": counts.hits,
        "wall_lane_overflow": counts.lane_overflow,
        "wall_born_overflow": counts.born_overflow,
        "wall_pass_overflow": unresolved,
        "wall_inside_overflow": inside,
    }
    return state, overflow
