"""The adjoint of the reacting walls: value of a hit, move pull-back, wall parameters.

Everything is per ONE step; values are ``f64[.., R]``, ``R`` objectives at once.  The wall models
are those of :mod:`.walls`, the surfaces those of :mod:`.track` (box faces, then mesh elements).

**A hit's value** (chem_adjoint.tex, eq. wall).  A state of species ``s`` at the wall is worth

    reward(what came in) + sum_r p_r [ reward(heat_r, reaction r)
                                       + sum over products (reward(emitting it) + its value) ]

with every product re-emitted by the forward's ``surface.reemit``.  The law of a product does not
depend on the reaction it came from, so each distinct product species is emitted once and shared by
the reactions (:func:`emission_table`): fewer queries, and branch differences without noise where
two reactions leave the same particle.

**Uses**

* :class:`Mapped` ``(field, wm, key)`` is a field (``.value(points)``) that knows the wall: states
  that meet a wall in the next move get the value above, all others ``field``'s.  ``.hits(points)``
  says which; leave those out of a fit.
* :func:`pull_back` takes the values after a move to the values before it, along the record.
* :func:`hit_gradients`, :func:`attached_gradients` (from a field) and :func:`score_gradients`
  (from the realised values) give ``d J / d parameter`` as a dict, leaves ``[R, *shape]``.

:class:`WallMap` holds the inputs.  ``at = "start"``: the field is the value at the start of a move
(after the collisions), and an outgoing particle is looked up where it would have started,
``x_wall - v * elapsed``.  ``at = "end"``: the value after the move, looked up at
``x_wall + v * left``.  With ``rehits = n`` the outgoing particle is followed through ``n`` further
events of the move (``"end"``: also specular, periodic and open faces) instead of being looked up
as if there were none.

**Score or pathwise.**  By default the re-emission's temperature, wall velocity and residence time
act on the value-to-go through the score of the sampled velocity, energies and wait, because the
slope of a fitted value is poor; ``pathwise = True`` uses the field's slopes.  The hit's own reward
is always pathwise.  Discrete levels always use their score.  The probabilities (reactions,
accommodation, sticking, staying attached) are sums over the branches.
"""

from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.tree_util import register_dataclass

from jax_dsmc.boundary import Faces
from jax_dsmc.chem import energy, surface, track
from jax_dsmc.chem.capture import HIT, RELEASE, WallRows
from jax_dsmc.chem.energy import ChemStatic, Internal
from jax_dsmc.chem.surface import HitTally, Outgoing
from jax_dsmc.chem.tables import NONE
from jax_dsmc.chem.value import Points
from jax_dsmc.chem.walls import WallInput, n_reactions, wall_at
from jax_dsmc.grid import collision_cell
from jax_dsmc.state import static_field
from jax_dsmc.wall_adjoint import lane_slots

jax.config.update("jax_enable_x64", True)

VECTORS = ("force", "shear")


class Reward(NamedTuple):
    """What a hit is worth to the objectives: derivatives of the ``R`` objectives."""

    tally: jax.Array  # f64[E, 16 + S, R], by the tracker's packed tally row (track.unpack_tally)
    count: jax.Array | None = None  # f64[n_reactions, R], by the number of each reaction


@register_dataclass
@dataclass(frozen=True)
class WallMap:
    """Everything the value of a hit depends on besides the field."""

    params: WallInput
    reward: Reward
    grid: object
    mesh: object
    dt: jax.Array
    cfg: ChemStatic = static_field()  # noqa: RUF009
    faces: Faces = static_field()  # noqa: RUF009
    attached: jax.Array | None = None
    """``f64[E, S, R]``, sticking wall: value of an attached particle at the end of the move."""
    at: str = static_field(default="start")
    draws: int = static_field(default=1)
    """Re-emissions averaged per product."""
    rehits: int = static_field(default=0)
    scatter: str = static_field(default="draw")
    """Partly specular walls: ``"draw"`` one of the two, or ``"sum"`` over both."""
    lane: int = static_field(default=0)
    """:class:`Mapped`: rows for the states that hit, 0: as many as points."""
    pathwise: bool = static_field(default=False)

    def __post_init__(self):
        if self.at not in ("start", "end") or self.scatter not in ("draw", "sum"):
            raise ValueError(f"at={self.at!r}, scatter={self.scatter!r}")


class Arriving(NamedTuple):
    """States at a wall, before the hit; ``B`` rows."""

    cell: jax.Array
    species: jax.Array  # -1: no particle
    v: jax.Array
    internal: Internal
    surface: jax.Array
    normal: jax.Array  # f64[B, 3], into the gas
    x: jax.Array  # f64[B, D], the hit point
    left: jax.Array  # f64[B], s, of the move after the hit


class HitValues(NamedTuple):
    """Per record row: its reward, and the values of the particles it left behind."""

    gain: jax.Array  # f64[W, R]
    after_i: jax.Array  # f64[W, R]; attached: the value of the attached particle
    after_j: jax.Array  # f64[W, R]


# --- rewards ------------------------------------------------------------------


def _column(name):
    """The column of a scalar of :class:`HitTally` in the packed row."""
    before = HitTally._fields[: HitTally._fields.index(name)]
    return sum(3 if f in VECTORS else 1 for f in before)


ECHEM, ETOT = _column("echem"), _column("etot")


def _nobody(like: Outgoing) -> Outgoing:
    none = jnp.full_like(like.species, NONE)
    return Outgoing(none, *jax.tree.map(jnp.zeros_like, (like.v, like.internal)))


def event_reward(t, reward: Reward, at_surface, incident, out_i, out_j, heat, normal):
    """``f64[B, R]``: ``reward`` times the tally row of each event."""
    row = surface.tally(t, incident, out_i, out_j, heat, normal)
    columns = [c for a in row for c in ([a] if a.ndim == 1 else [a[:, k] for k in range(3)])]
    out = sum(c[:, None] * reward.tally[at_surface, k] for k, c in enumerate(columns))
    came = incident.species >= 0
    return out + _where(came, reward.tally[at_surface, len(columns) + incident.species], 0.0)


def _where(mask, a, b):
    return jnp.where(mask.reshape(mask.shape + (1,) * (a.ndim - 1)), a, b)


def _reaction_reward(params: WallInput, reward: Reward, at_surface, reaction):
    """Heat and count of ``reaction`` (``-1``: none), ``f64[B, R]``."""
    out = jnp.zeros((reaction.shape[0], reward.tally.shape[-1]))
    chem = getattr(params, "chem", None)
    if chem is not None and not isinstance(chem, surface.GlobalReaction):
        heat = surface.reaction_heat(chem, reaction)
        weight = reward.tally[at_surface, ECHEM] + reward.tally[at_surface, ETOT]
        out = out + heat[:, None] * weight
    if reward.count is not None:
        out = out + _where(reaction >= 0, reward.count[jnp.maximum(reaction, 0)], 0.0)
    return out


# --- the branches ---------------------------------------------------------------


class Emissions(NamedTuple):
    """Host-side: the ``K`` distinct particles that can leave after a hit of each species, and
    which of the ``1 + L`` branches (no reaction first, then the species' list) leaves them."""

    species: np.ndarray  # i32[S, K], -1: unused
    second: np.ndarray  # bool[S, K], the new particle: starts with no internal energy
    member: np.ndarray  # f64[S, 1 + L, K], 0 or 1
    reaction: np.ndarray  # i32[S, 1 + L], reaction of the branch, -1: none (or unused)


def emission_table(chem, n_species) -> Emissions:
    branches = []
    for s in range(n_species):
        if chem is None:
            made = []
        elif isinstance(chem, surface.GlobalReaction):
            made = [(0, (NONE, NONE)), (1, (s, s))]
        else:
            made = [(r, chem.products[r]) for r in chem.of_species[s]]
        branches.append([(NONE, (s, NONE)), *made])
    leaving = [
        sorted({(k, p[k]) for _, p in rows for k in (0, 1) if p[k] != NONE}) for rows in branches
    ]
    width, k_max = max(map(len, branches)), max(map(len, leaving))
    out = Emissions(
        np.full((n_species, k_max), NONE, np.int32), np.zeros((n_species, k_max), bool),
        np.zeros((n_species, width, k_max)), np.full((n_species, width), NONE, np.int32),
    )  # fmt: skip
    for s, rows in enumerate(branches):
        for k, (role, species) in enumerate(leaving[s]):
            out.species[s, k], out.second[s, k] = species, role == 1
            for b, (_, products) in enumerate(rows):
                out.member[s, b, k] = float(products[role] == species)
        out.reaction[s, : len(rows)] = [r for r, _ in rows]
    return out


def branch_probabilities(chem, s):
    """``f64[B, 1 + L]``: no reaction, then the reactions of species ``s`` in file order."""
    if chem is None:
        return jnp.ones((*s.shape, 1))
    if isinstance(chem, surface.GlobalReaction):
        p = surface.global_probabilities(chem, s)
    else:
        p = surface.probabilities(chem, s)
    return jnp.concatenate([1.0 - jnp.sum(p, axis=-1, keepdims=True), p], axis=-1)


# --- the flight after the hit -----------------------------------------------------


def _context(wm: WallMap):
    """What the tracker's geometry functions read."""
    none = dict.fromkeys(track.Context._fields)
    return track.Context(**{**none, "grid": wm.grid, "mesh": wm.mesh, "faces": wm.faces})


def _next_event(wm: WallMap, on, x, v, exclude, left):
    """The first event of a flight: ``(hit, walled, gone, time, surface, x, v)`` just after it."""
    ctx = _context(wm)
    time, at_surface = track._next_surface(ctx, x, v, exclude, left)
    hit = on & (time <= left)
    time = jnp.where(hit, time, 0.0)
    x = x + time[:, None] * v[:, : x.shape[1]]
    x, v, gone, walled = track._box_rules(ctx, None, hit, at_surface, x, v)
    return hit, walled, gone, time, at_surface, x, v


def arrive(wm: WallMap, cell, species, internal, v, x, at_surface, left) -> Arriving:
    """States meeting the surfaces ``at_surface`` at ``x``, for :func:`wall_value`; ``left``:
    what is left of the move.  ``cell``: the collision cell to look up a "start" field in."""
    normal = track._normal(_context(wm), jnp.maximum(at_surface, 0), x)
    return Arriving(cell, species, v, internal, jnp.maximum(at_surface, 0), normal, x, left)


def _look_up(wm: WallMap, field, at: Arriving, out: Outgoing, x, v, left):
    """The field's value of ``out`` flying on from ``x`` for ``left``."""
    d = x.shape[1]
    if wm.at == "start":
        x = x - (wm.dt - left)[:, None] * v[:, :d]
        cell = at.cell
    else:
        x = x + left[:, None] * v[:, :d]
        cell = collision_cell(x, wm.grid)
    return field.value(Points(cell, out.species, x, v, out.internal, at.normal))


def _flight_value(wm: WallMap, field, at: Arriving, out: Outgoing, key):
    """Value of the particles ``out`` leaving the wall at ``at.x`` with ``at.left`` to fly."""
    if wm.rehits == 0:
        return _look_up(wm, field, at, out, at.x, out.v, at.left)
    hit, walled, gone, time, where, x, v = _next_event(
        wm, out.species >= 0, at.x, out.v, at.surface, at.left
    )
    left = at.left - time
    # the parameters act on this hit; the next one is a hit of its own
    deeper = dataclasses.replace(
        wm, rehits=wm.rehits - 1, draws=1, scatter="draw", params=lax.stop_gradient(wm.params)
    )
    on_wall = jnp.where(walled, out.species, NONE)
    again = arrive(wm, at.cell, on_wall, out.internal, out.v, x, where, left)
    second = wall_value(deeper, field, again, key)
    if wm.at == "start":
        return _where(walled, second, _look_up(wm, field, at, out, at.x, out.v, at.left))
    free = _look_up(wm, field, at, out, x, v, left)
    return _where(walled, second, _where(gone & hit, jnp.zeros_like(free), free))


# --- the value of a hit -------------------------------------------------------------


def _centred(a):
    """``a`` with value 0 and its derivative."""
    return a - lax.stop_gradient(a)


def _emitted(wm: WallMap, field, at: Arriving, species, internal, acc, u, key):
    """Reward plus value of re-emitting ``species`` at ``at``, ``f64[B, R]``.  ``acc``: ``None``
    for the wall's own, 1 or 0 to force the diffuse or the specular branch."""
    t, cfg = wm.params.species, wm.cfg
    wall = wall_at(wm.params, at.surface)
    if acc is not None:
        wall = wall._replace(acc=acc)
    frozen = lax.stop_gradient(wall)
    out = surface.reemit(t, cfg, wall, species, at.v, internal, at.normal, u)
    seen = out
    if not wm.pathwise:
        seen = surface.reemit(t, cfg, frozen, species, at.v, internal, at.normal, u)
    value = _flight_value(wm, field, at, seen, key)
    none = _nobody(out)
    gain = event_reward(
        t, wm.reward, at.surface, none, out, none, jnp.zeros(species.shape), at.normal
    )
    diffuse = u[:, 0] <= frozen.acc
    smooth, level = surface.log_reemission(t, cfg, wall, lax.stop_gradient(out), at.normal)
    total = gain + value
    total = total + _where(diffuse, _centred(level)[:, None] * lax.stop_gradient(total), 0.0)
    if not wm.pathwise:
        total = total + _where(diffuse, _centred(smooth)[:, None] * lax.stop_gradient(value), 0.0)
    return total


def _reemitted(wm: WallMap, field, at: Arriving, species, internal, u, key):
    """:func:`_emitted` under the wall's accommodation."""
    if wm.scatter == "draw":
        return _emitted(wm, field, at, species, internal, None, u, key)
    acc = jnp.broadcast_to(wall_at(wm.params, at.surface).acc, species.shape)[:, None]
    diffuse = _emitted(wm, field, at, species, internal, 1.0, u, key)
    specular = _emitted(wm, field, at, species, internal, 0.0, u, key)
    return acc * diffuse + (1.0 - acc) * specular


def _repeat(tree, n):
    return jax.tree.map(functools.partial(jnp.repeat, repeats=n, axis=0), tree)


def _uniforms(wm: WallMap, key, rows, copies):
    """``[rows * copies * draws, n]``: the copies of a row share their draws."""
    n = surface.n_uniforms_reemit(wm.params.species, wm.cfg)
    u = jax.random.uniform(key, (rows, 1, wm.draws, n), jnp.float64, minval=surface.U_MIN)
    return jnp.broadcast_to(u, (rows, copies, wm.draws, n)).reshape(-1, n)


def _incident_reward(wm: WallMap, at: Arriving):
    came = surface.present(at.species, at.v, at.internal)
    none = _nobody(came)
    zero = jnp.zeros(at.left.shape)
    return event_reward(wm.params.species, wm.reward, at.surface, came, none, none, zero, at.normal)


def branch_values(wm: WallMap, field, at: Arriving, key):
    """``(p f64[B, 1 + L], Omega f64[B, 1 + L, R])``: the branches of ``surf_react`` and what each
    is worth, without the reward of what came in (the same for all)."""
    chem = wm.params.chem
    table = emission_table(chem, len(wm.params.species.names))
    b, k = at.species.shape[0], table.species.shape[1]
    s, on = jnp.maximum(at.species, 0), at.species >= 0
    k_u, k_next = jax.random.split(key)
    many = _repeat(at, k * wm.draws)
    leaving = jnp.where(on[:, None], jnp.asarray(table.species)[s], NONE)
    species = jnp.repeat(leaving.reshape(-1), wm.draws)
    second = jnp.repeat(jnp.asarray(table.second)[s].reshape(-1), wm.draws)
    cold = energy.no_internal(wm.params.species, wm.cfg, species.shape)
    internal = jax.tree.map(functools.partial(_where, second), cold, many.internal)
    value = _reemitted(
        wm, field, many, species, internal, _uniforms(wm, k_u, b, k), k_next
    )  # fmt: skip
    value = jnp.mean(value.reshape(b, k, wm.draws, -1), axis=2)
    omega = jnp.einsum("blk,bkr->blr", jnp.asarray(table.member)[s], value)
    reaction = jnp.where(on[:, None], jnp.asarray(table.reaction)[s], NONE)
    own = [
        _reaction_reward(wm.params, wm.reward, at.surface, reaction[:, j])
        for j in range(reaction.shape[1])
    ]
    return branch_probabilities(chem, s), omega + jnp.stack(own, axis=1)


def _released(wm: WallMap, field, at: Arriving, key):
    """``(P, value)``: probability of leaving within ``at.left`` and the mean value on leaving."""
    b = at.species.shape[0]
    k_wait, k_u, k_next = jax.random.split(key, 3)
    many = _repeat(at, wm.draws)
    sw, s = wm.params.sticking, jnp.maximum(many.species, 0)
    tau = sw.tau[s]
    leave = surface.desorption_probability(sw, s, many.left)
    u = jax.random.uniform(k_wait, s.shape, jnp.float64)
    wait = -tau * jnp.log1p(-u * leave)
    if not wm.pathwise:
        wait = lax.stop_gradient(wait)
    many = many._replace(left=many.left - wait)
    value = _reemitted(
        wm, field, many, many.species, many.internal, _uniforms(wm, k_u, b, 1), k_next
    )  # fmt: skip
    if wm.pathwise:
        part = leave[:, None] * value
    else:
        log_wait = -jnp.log(tau) - wait / tau
        part = lax.stop_gradient(leave)[:, None] * value * (1.0 + _centred(log_wait))[:, None]
    chance = surface.desorption_probability(sw, jnp.maximum(at.species, 0), at.left)
    return chance, jnp.mean(part.reshape(b, wm.draws, -1), axis=1)


def _with_table(wm: WallMap, at: Arriving):
    if wm.attached is None:
        raise ValueError("a sticking wall needs WallMap.attached")
    on = at.species >= 0
    return _where(on, wm.attached[at.surface, jnp.maximum(at.species, 0)], 0.0)


def attached_value(wm: WallMap, field, at: Arriving, key):
    """Value of a particle attached for the next ``at.left`` seconds: it leaves in that time, or
    is worth ``wm.attached`` at the end.  ``f64[B, R]``."""
    chance, part = _released(wm, field, at, key)
    return part + (1.0 - chance)[:, None] * _with_table(wm, at)


def wall_value(wm: WallMap, field, at: Arriving, key):
    """``f64[B, R]``: expected reward and value-to-go of a state arriving at a wall.
    Differentiable in ``wm.params``; rows of species -1 are 0."""
    came = _incident_reward(wm, at)
    if wm.params.sticking is None:
        p, omega = branch_values(wm, field, at, key)
        return came + jnp.einsum("bl,blr->br", p, omega)
    if wm.params.chem is not None:
        raise ValueError("the sticking wall has no reactions")
    k_now, k_u, k_late = jax.random.split(key, 3)
    b = at.species.shape[0]
    many = _repeat(at, wm.draws)
    now = _reemitted(
        wm, field, many, many.species, many.internal, _uniforms(wm, k_u, b, 1), k_now
    )  # fmt: skip
    now = jnp.mean(now.reshape(b, wm.draws, -1), axis=1)
    late = attached_value(wm, field, at, k_late)
    stick = surface.stick_probability(wm.params.sticking, jnp.maximum(at.species, 0))[:, None]
    return came + (1.0 - stick) * now + stick * late


# --- the field that knows the wall ----------------------------------------------------


@register_dataclass
@dataclass(frozen=True)
class Mapped:
    """``field`` (values at the start of a move) under the wall map ``wm``: a field itself."""

    field: object
    wm: WallMap
    key: jax.Array

    def _arriving(self, points: Points):
        left = jnp.broadcast_to(jnp.asarray(self.wm.dt, float), points.species.shape)
        none = jnp.full(points.species.shape, NONE, jnp.int32)
        _, walled, _, time, where, x, _ = _next_event(
            self.wm, points.species >= 0, points.x, points.v, none, left
        )
        return walled, (points.cell, points.species, points.internal, points.v, x, where,
                        left - time)  # fmt: skip

    def hits(self, points: Points):
        """``bool[B]``: does the state meet a wall first in the next move."""
        return self._arriving(points)[0]

    def value(self, points: Points):
        walled, rows = self._arriving(points)
        base = self.field.value(points)
        n = walled.shape[0]
        idx, lost = lane_slots(walled, self.wm.lane or n)
        on, take = idx >= 0, jnp.maximum(idx, 0)
        rows = jax.tree.map(functools.partial(_gather, idx=take), rows)
        at = arrive(self.wm, rows[0], jnp.where(on, rows[1], NONE), *rows[2:])
        inner = dataclasses.replace(self.wm, lane=0)
        mapped = wall_value(inner, self.field, at, self.key)
        out = base.at[jnp.where(on, idx, n)].set(mapped, mode="drop")
        return jnp.where(jnp.any(lost), jnp.nan, out)


def _gather(a, idx):
    return a[idx]


# --- the move pull-back ------------------------------------------------------------------


def _products(rows: WallRows):
    """``(incident, I, J)`` of each row as the tally sees them (attached: nobody leaves; a
    release: nobody comes)."""
    comes = jnp.where(rows.kind == HIT, rows.species_in, NONE)
    leaves = jnp.where(rows.hold, NONE, rows.species_i)
    full = functools.partial(_full, rows)
    return (
        surface.present(comes, rows.v_in, full(rows.int_in)),
        surface.present(leaves, rows.v_i, full(rows.int_i)),
        surface.present(rows.species_j, rows.v_j, full(rows.int_j)),
    )


def _full(rows, internal):
    return track._full_internal(internal, rows.slot.shape[0])


def row_normals(wm: WallMap, rows: WallRows):
    return track._normal(_context(wm), jnp.maximum(rows.surface, 0), rows.x)


def row_rewards(wm: WallMap, rows: WallRows):
    """``f64[W, R]``: the reward of each event of the record."""
    at_surface = jnp.maximum(rows.surface, 0)
    zero = jnp.zeros(rows.left.shape)
    gain = event_reward(
        wm.params.species, wm.reward, at_surface, *_products(rows), zero, row_normals(wm, rows)
    )
    return gain + _reaction_reward(wm.params, wm.reward, at_surface, rows.reaction)


def _undo(rows: WallRows, now, state):
    """The events ``now`` (one per slot at most), last to first."""
    lam, after_i, after_j, gain = state
    n = lam.shape[0]
    slot = jnp.where(now, rows.slot, n)
    second = jnp.where(now, rows.slot_j, n)
    got_i = lam.at[slot].get(mode="fill", fill_value=0.0)
    got_i = _where(rows.species_i >= 0, got_i, 0.0)
    got_j = lam.at[second].get(mode="fill", fill_value=0.0)
    lam = lam.at[slot].set(gain + got_i + got_j, mode="drop")
    lam = lam.at[second].set(0.0, mode="drop")
    return lam, _where(now, got_i, after_i), _where(now, got_j, after_j), gain


def _undo_pass(rows: WallRows, last, i, state):
    now = (rows.turn == last - i) & (rows.slot < state[0].shape[0])
    state = _undo(rows, now & (rows.kind == RELEASE), state)
    return _undo(rows, now & (rows.kind == HIT), state)


def pull_back(wm: WallMap, rows: WallRows, lam, extra=None):
    """Values before the move from the values ``lam`` ``f64[N, R]`` after it.

    ``lam``: 0 for a slot without particle, the value of the attached particle where one is held.
    A second product adds its value to its parent's and leaves 0 in its slot.  Returns
    ``(lam_before, HitValues)``.  Exact for the realised hits: no field.  ``extra`` ``f64[W, R]``
    is added to the rewards (what a hit adds to a surface coverage is worth)."""
    gain = row_rewards(wm, rows)
    if extra is not None:
        gain = gain + extra
    used = rows.slot < lam.shape[0]
    last = jnp.max(jnp.where(used, rows.turn, -2), initial=-2)
    zero = jnp.zeros_like(gain)
    lam, after_i, after_j, _ = lax.fori_loop(
        0, last + 2, functools.partial(_undo_pass, rows, last), (lam, zero, zero, gain)
    )
    return lam, HitValues(gain, after_i, after_j)


# --- parameter gradients ------------------------------------------------------------------


def parameters(params: WallInput) -> dict:
    """The differentiable wall parameters that ``params`` has."""
    out = {"temp": jnp.asarray(params.temp, float), "acc": jnp.asarray(params.acc, float)}
    chem = params.chem
    if isinstance(chem, surface.GlobalReaction):
        out |= {"destroy": jnp.asarray(chem.destroy, float)}
        out |= {"create": jnp.asarray(chem.create, float)}
    elif chem is not None:
        out |= {"prob": chem.prob, "heat": chem.heat}
    if params.sticking is not None:
        out |= {"stick": params.sticking.stick, "tau": params.sticking.tau}
    if params.velocity is not None:
        out |= {"velocity": params.velocity}
    return out


def with_parameters(params: WallInput, values: dict) -> WallInput:
    """``params`` with ``values`` (some or all of :func:`parameters`) put in."""
    own = {k: values[k] for k in ("temp", "acc", "velocity") if k in values}
    chem = {k: values[k] for k in ("prob", "heat", "destroy", "create") if k in values}
    hold = {k: values[k] for k in ("stick", "tau") if k in values}
    if chem:
        own["chem"] = dataclasses.replace(params.chem, **chem)
    if hold:
        own["sticking"] = dataclasses.replace(params.sticking, **hold)
    return dataclasses.replace(params, **own)


def _with(wm: WallMap, values):
    return dataclasses.replace(wm, params=with_parameters(wm.params, values))


def arriving(wm: WallMap, rows: WallRows) -> Arriving:
    """The ``HIT`` rows of a record as states at the wall."""
    species = jnp.where(rows.kind == HIT, rows.species_in, NONE)
    cell = collision_cell(rows.x, wm.grid)
    return arrive(
        wm, cell, species, _full(rows, rows.int_in), rows.v_in, rows.x, rows.surface, rows.left
    )


def _sum_value(values, wm, field, at, key, of):
    return jnp.sum(of(_with(wm, values), field, at, key), axis=0)


def _gradient(wm: WallMap, field, at, key, of):
    wm = dataclasses.replace(wm, scatter="sum")
    of_values = functools.partial(_sum_value, wm=wm, field=field, at=at, key=key, of=of)
    return jax.jacrev(of_values)(parameters(wm.params))


def hit_gradients(wm: WallMap, field, rows: WallRows, key):
    """``d J / d`` each wall parameter from the real hits of a step and a field: the derivative of
    :func:`wall_value` at the states that arrived.  Works at probability 0."""
    return _gradient(wm, field, arriving(wm, rows), key, wall_value)


def attached_gradients(wm: WallMap, field, at: Arriving, key):
    """The same for the particles that were attached when the step began (``at.left = dt``; see
    :func:`attached_at_start`): residence time, and the re-emission of those that leave."""
    return _gradient(wm, field, at, key, attached_value)


def stayed(rows: WallRows, held):
    """``bool[N]``: attached when the step began and all through it (``held``: after the move)."""
    return (held >= 0).at[rows.slot].set(False, mode="drop")


def attached_at_start(wm: WallMap, rows: WallRows, rec, size):
    """``(Arriving, lost)``: the particles attached when the step began, in ``size`` rows.
    ``rec``: the step's record (``x, v, species, internal, held``)."""
    n = rec.held.shape[0]
    on = stayed(rows, rec.held)
    idx, lost = lane_slots(on, size)
    take = jnp.maximum(idx, 0)
    internal = jax.tree.map(
        functools.partial(_gather, idx=take), track._full_internal(rec.internal, n)
    )
    species = jnp.where(idx >= 0, rec.species[take], NONE)
    parts = (species, internal, rec.v[take], rec.x[take], rec.held[take])
    gone = jnp.where((rows.kind == RELEASE) & (rows.turn < 0), rows.species_in, NONE)
    more = (gone, _full(rows, rows.int_in), rows.v_in, rows.x, rows.surface)
    species, internal, v, x, where = jax.tree.map(_join, parts, more)
    left = jnp.full(species.shape, wm.dt)
    at = arrive(wm, collision_cell(x, wm.grid), species, internal, v, x, where, left)
    return at, jnp.sum(lost)


def _join(a, b):
    return jnp.concatenate([a, b])


def attached_table(wm: WallMap, field, x, at_surface, key):
    """``f64[E, S, R]``: value at the start of a step of an attached particle by surface and
    species, from ``wm.attached`` at its end; the mean over the points ``x`` ``f64[P, D]`` on the
    surfaces ``at_surface`` ``i32[P]`` (surfaces without a point: 0).

    A specular release remembers the velocity that came in, which a table cannot: it is exact
    for full accommodation."""
    e, s, _ = wm.attached.shape
    p = at_surface.shape[0]
    many = _repeat((x, at_surface), s)
    species = jnp.tile(jnp.arange(s, dtype=jnp.int32), p)
    normal = track._normal(_context(wm), many[1], many[0])
    internal = energy.no_internal(wm.params.species, wm.cfg, species.shape)
    left = jnp.full(species.shape, wm.dt)
    cell = collision_cell(many[0], wm.grid)
    at = arrive(wm, cell, species, internal, -normal, *many, left)
    value = attached_value(wm, field, at, key)
    total = jnp.zeros_like(wm.attached).at[many[1], species].add(value)
    count = jnp.zeros((e, s)).at[many[1], species].add(1.0)
    return total / jnp.maximum(count, 1.0)[:, :, None]


# --- scores of the realised events ----------------------------------------------------------


def _rescaled(wm: WallMap, frozen, out: Outgoing, at_surface):
    """``out`` as a function of the wall's temperature and velocity, its draws held fixed."""
    wall, was = wall_at(wm.params, at_surface), wall_at(frozen.params, at_surface)
    ratio = jnp.broadcast_to(jnp.asarray(wall.temp / was.temp), out.species.shape)
    drift = (0.0, 0.0) if wall.velocity is None else (wall.velocity, was.velocity)
    v = drift[0] + (out.v - drift[1]) * jnp.sqrt(ratio)[:, None]
    smooth = wm.cfg.vibrate == "smooth"
    internal = out.internal._replace(
        erot=out.internal.erot * ratio,
        evib=out.internal.evib * ratio if smooth else out.internal.evib,
    )
    moved = surface.present(out.species, v, internal)
    return moved


def _product_score(wm: WallMap, frozen, rows, normal, out: Outgoing, after):
    """Accommodation, temperature and wall velocity at one outgoing particle per row."""
    at_surface, on = jnp.maximum(rows.surface, 0), out.species >= 0
    zero, none = jnp.zeros(on.shape), _nobody(out)
    diffuse = on & ~surface.is_specular(rows.v_in, out.v, normal)
    worth = functools.partial(event_reward, wm.params.species, wm.reward, at_surface, none)
    moved = _rescaled(wm, frozen, out, at_surface)
    gain = _where(diffuse, worth(moved, none, zero, normal), 0.0)
    total = lax.stop_gradient(worth(out, none, zero, normal)) + after
    wall = wall_at(wm.params, at_surface)
    smooth, level = surface.log_reemission(wm.params.species, wm.cfg, wall, out, normal)
    acc = jnp.broadcast_to(wall.acc, on.shape)
    log_acc = jnp.log(jnp.where(diffuse, acc, jnp.where(on, 1.0 - acc, 1.0)))
    log_all = log_acc + jnp.where(diffuse, level, 0.0)
    log_velocity = jnp.where(diffuse, smooth, 0.0)
    return gain + log_all[:, None] * total + log_velocity[:, None] * after


def _reaction_score(wm: WallMap, rows, total):
    chem, s = wm.params.chem, jnp.maximum(rows.species_in, 0)
    hit = rows.kind == HIT
    table = emission_table(chem, len(wm.params.species.names))
    p = branch_probabilities(chem, s)
    branch = jnp.asarray(table.reaction)[s] == rows.reaction[:, None]
    column = jnp.where(rows.reaction >= 0, jnp.argmax(branch, axis=1), 0)
    taken = jnp.take_along_axis(p, column[:, None], axis=1)[:, 0]
    return jnp.where(hit, jnp.log(jnp.where(hit, taken, 1.0)), 0.0)[:, None] * total


def _sticking_score(wm: WallMap, rows, hv: HitValues, held, species, lam):
    sw, s = wm.params.sticking, jnp.maximum(rows.species_in, 0)
    hit, hold = rows.kind == HIT, rows.hold
    p = surface.stick_probability(sw, s)
    log_p = jnp.log(jnp.where(hold, p, jnp.where(hit, 1.0 - p, 1.0)))
    total = jnp.sum(log_p[:, None] * (hv.gain + hv.after_i), axis=0)
    # the density of a wait w is exp(-w / tau) / tau, and exp(-a / tau) of staying all of a.  A
    # wait is (time available) - (time flown after), so each row needs only its own times
    tau = sw.tau[s]
    release = rows.kind == RELEASE
    total = total - jnp.sum(jnp.where(hold, rows.left / tau, 0.0)[:, None] * hv.after_i, axis=0)
    first = jnp.where(rows.turn < 0, wm.dt, 0.0)
    log_wait = jnp.where(release, (rows.left - first) / tau - jnp.log(tau), 0.0)
    total = total + jnp.sum(log_wait[:, None] * (hv.gain + hv.after_i), axis=0)
    kept = jnp.where(stayed(rows, held), wm.dt / sw.tau[jnp.maximum(species, 0)], 0.0)
    return total - jnp.sum(kept[:, None] * lam, axis=0)


def _surrogate(values, wm, rows, hv: HitValues, attached):
    """A function whose derivative is the estimate, ``f64[R]``."""
    new, normal = _with(wm, values), row_normals(wm, rows)
    _, out_i, out_j = _products(rows)
    heat = _reaction_reward(new.params, wm.reward, jnp.maximum(rows.surface, 0), rows.reaction)
    total = jnp.sum(heat, axis=0)
    for out, after in ((out_i, hv.after_i), (out_j, hv.after_j)):
        total = total + jnp.sum(_product_score(new, wm, rows, normal, out, after), axis=0)
    if wm.params.chem is not None:
        whole = hv.gain + hv.after_i + hv.after_j
        total = total + jnp.sum(_reaction_score(new, rows, whole), axis=0)
    if wm.params.sticking is not None:
        total = total + _sticking_score(new, rows, hv, *attached)
    return total


def score_gradients(wm: WallMap, rows: WallRows, hv: HitValues, attached=None):
    """``d J / d`` each wall parameter from the realised events of a step and their realised
    values (:func:`pull_back`): unbiased, no field, noisier than :func:`hit_gradients`.

    ``attached``: for a sticking wall, ``(held, species, lam)`` of every slot after the move.
    An event of probability 0 is never seen, so its derivative does not exist here: ``nan``."""
    if wm.params.sticking is not None and attached is None:
        raise ValueError("a sticking wall needs attached = (held, species, lam)")
    hv = lax.stop_gradient(hv)
    values = parameters(wm.params)
    of_values = functools.partial(_surrogate, wm=wm, rows=rows, hv=hv, attached=attached)
    grads = jax.jacrev(of_values)(values)
    lost = _unseen(wm.params, values)
    return {k: jnp.where(lost[k], jnp.nan, g) if k in lost else g for k, g in grads.items()}


def _unseen(params: WallInput, values):
    """Which probabilities a score cannot differentiate."""
    out = {"acc": (values["acc"] <= 0.0) | (values["acc"] >= 1.0)}
    chem = params.chem
    if isinstance(chem, surface.GlobalReaction):
        full = chem.destroy + chem.create >= 1.0
        out |= {"destroy": (chem.destroy <= 0.0) | full, "create": (chem.create <= 0.0) | full}
    elif chem is not None and n_reactions(chem) and chem.formula:
        s = jnp.arange(len(params.species.names))
        full = branch_probabilities(chem, s)[:, 0] <= 1e-12
        out |= {"prob": (chem.prob <= 0.0) | full[jnp.asarray(chem.reactant)]}
    if params.sticking is not None:
        stick = params.sticking.stick
        out |= {"stick": (stick <= 0.0) | (stick >= 1.0)}
    return out
