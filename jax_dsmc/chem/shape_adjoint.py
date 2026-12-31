"""The shape gradient of multispecies, reacting flow past reacting walls.

``dJ / d geometry`` of one captured step, from its wall rows (:class:`.capture.WallRows`), the
carried values ``lam`` (after the move, before the collisions) and a value field.  Conventions of
:mod:`jax_dsmc.shape`; equations: ``docs/math/chem_adjoint.tex``, section "Shape".

**Method.**  The random choices of the move are data, so a wall event depends on the geometry only
through where and when the ray meets the surface and through the normal there.  :func:`_local`
is that dependence for one row (the hit point from one Newton step on the surface).  The rows of a
step are chained: a row's outgoing particle I goes to the next row of its slot, a second product J
to the first row of ``slot_j``.  Cotangents run back through the chain (:func:`_chain_back`): each
product has its own path, both share the hit point and the time.  Nothing is re-tracked and no
random number is drawn again.

**Use**, in the reverse sweep, once per step after the collision pull-back::

    ctx = Context(mesh, grid, dt, mass, temp)
    terms, held, info = step_terms(geom, rec, lam, held, ctx, field, reward, window, ...)
    total = total_of(terms)  # leaves [R, *geom]
    volume_weights(c_all, c_density, grid.volume)  # -> shape.volume_cotangent

``R`` objectives are carried at once.  ``info.lost`` must be 0 and ``info.error`` small.

**Terms** (:class:`Terms`): ``x``, ``v`` slopes of the value at the end of the move; ``tally`` the
hit's own reward; ``score`` the diffuse law's dependence on the normal, each product weighted with
the value of its own descendants; ``timing`` rewards that start or stop at a step; ``order`` the
hit that slips behind the step's collisions; ``stuck`` the hold that is not released before the
step ends; ``held`` positions of attached particles; ``membership``; ``silhouette``; ``birth``
particles a polygon releases.

**Limits.**  Re-emission is diffuse (full Maxwellian at the wall temperature) or mirror; a row that
is neither is treated as diffuse, so CLL and TD walls need their own score (not here).  Reaction
probabilities do not depend on the normal.  No silhouette for polygons.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from jax_dsmc import shape
from jax_dsmc.chem import energy, surface
from jax_dsmc.chem.capture import HIT, RELEASE, WallRows
from jax_dsmc.chem.energy import Internal
from jax_dsmc.chem.tables import NONE
from jax_dsmc.chem.value import Points, slopes
from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.grid import collision_cell, num_cells, spacing
from jax_dsmc.mesh import analytic, levelset
from jax_dsmc.mesh import geometry as mesh_geometry
from jax_dsmc.sampling import _tangent_frame, log_diffuse_density, thermal_speed
from jax_dsmc.wall_adjoint import lane_slots

jax.config.update("jax_enable_x64", True)

MIRROR_TOL = 1e-9
"""Relative distance to the mirror velocity below which an outgoing particle is specular."""
MAX_CHAIN = 64
"""Longest chain of wall events of one step; a longer one is reported in ``Info.lost``."""


class Context(NamedTuple):
    """What every step shares."""

    mesh: object
    grid: object
    dt: jax.Array
    mass: jax.Array  # f64[S]
    temp: jax.Array  # wall temperature, scalar or by surface id


class Strike(NamedTuple):
    """One wall event as a reward sees it; differentiable in ``x``, ``normal`` and velocities.
    Species -1: no such particle (a release has none coming in, a hold none going out)."""

    surface: jax.Array  # i32[W], surface id
    reaction: jax.Array  # i32[W], -1: none
    x: jax.Array
    normal: jax.Array  # f64[W, 3]
    incident: surface.Outgoing
    out_i: surface.Outgoing
    out_j: surface.Outgoing


class HitObjective(NamedTuple):
    """Reward of a wall event: derivatives of the objective in one step's packed tally and in the
    reaction counts, the layout of ``wall_adjoint.Reward`` (same arrays)."""

    table: object  # SpeciesTable
    tally: jax.Array  # f64[E, 16 + S, R], by surface id, columns of track.unpack_tally
    count: jax.Array  # f64[n reactions, R]
    released: jax.Array  # f64[n reactions], J: heat of each surface reaction

    def value(self, s: Strike):
        chem = jnp.append(self.released, 0.0)[s.reaction]
        got = surface.tally(self.table, s.incident, s.out_i, s.out_j, chem, s.normal)
        came = jax.nn.one_hot(s.incident.species, self.tally.shape[1] - 16, dtype=jnp.float64)
        row = jnp.concatenate([a if a.ndim == 2 else a[:, None] for a in (*got, came)], axis=1)
        worth = jnp.einsum("wc,wcr->wr", row, self.tally[s.surface])
        return worth + jnp.concatenate([self.count, 0.0 * self.count[:1]])[s.reaction]


def hit_objective(table, n_surfaces, columns, first=0, released=None, count=None, **weights):
    """A :class:`HitObjective`.  ``weights``: name of a :class:`.surface.HitTally` column ->
    ``f64[R]`` (``f64[3, R]`` for a vector), or ``species`` -> ``f64[S, R]`` per incoming particle.
    Surface ids below ``first`` (the box: ``2 D``) count nothing."""
    n_s, row = table.vss.mass.shape[0], []
    for name in surface.HitTally._fields:
        width = 3 if name in ("force", "shear") else 1
        row.append(jnp.reshape(weights.pop(name, jnp.zeros((width, columns))), (width, columns)))
    row.append(jnp.asarray(weights.pop("species", jnp.zeros((n_s, columns)))))
    if weights:
        raise ValueError(f"unknown tally columns {sorted(weights)}")
    on = (jnp.arange(n_surfaces) >= first)[:, None, None]
    n_r = 1 if released is None else released.shape[0]
    return HitObjective(
        table,
        jnp.where(on, jnp.concatenate(row).astype(jnp.float64), 0.0),
        jnp.zeros((max(n_r, 1), columns)) if count is None else jnp.asarray(count, jnp.float64),
        jnp.zeros(1) if released is None else jnp.asarray(released, jnp.float64),
    )


class Window(NamedTuple):
    """The objective's weight at one step."""

    now: jax.Array  # this step's weight on hit rewards
    edge: jax.Array  # what a hit loses by slipping into the next step (:func:`edge_weights`)
    band: jax.Array = 1.0  # fraction of the step end whose hits estimate the edge


class Held(NamedTuple):
    """Slope of the value of every attached slot in its position and carried velocity: the
    position is a point of the wall and moves with it.  The sweep carries this between steps."""

    x: jax.Array  # f64[N, R, D]
    v: jax.Array  # f64[N, R, 3]


def no_held(n, columns, dim):
    return Held(jnp.zeros((n, columns, dim)), jnp.zeros((n, columns, 3)))


class Terms(NamedTuple):
    """Shape gradient by term, leaves ``[R, *geometry]``."""

    x: object
    v: object
    tally: object
    score: object
    timing: object
    order: object
    stuck: object
    held: object
    membership: object
    silhouette: object
    birth: object


CHAINED = Terms._fields[:9]
"""The terms that go through the chain of wall rows."""


class Info(NamedTuple):
    error: jax.Array  # largest relative disagreement of the rows with each other and the record
    lost: jax.Array  # rows that did not fit (chains, silhouette band): must be 0
    band: jax.Array  # particles in the silhouette band
    realised: object  # the silhouette with the misses' own values (:func:`silhouette_loss`)


def total_of(terms: Terms):
    return jax.tree.map(_add_all, *terms)


def _add_all(*parts):
    return functools.reduce(jnp.add, parts)


# --- the window ----------------------------------------------------------------------------


def edge_weights(weights, width=1):
    """``f64[M]``: what a hit's reward loses by slipping from step ``k`` to ``k + 1``,
    ``w_k - w_{k+1}`` (0 after the last step), each change spread over the ``width`` steps up to
    it.  A window that opens within the first ``width`` captured steps loses part of its edge."""
    drop = weights - jnp.append(weights[1:], 0.0)
    ahead = jnp.stack([jnp.append(drop[j:], jnp.zeros(j)) for j in range(width)])
    return jnp.sum(ahead, axis=0) / width


# --- one wall event ------------------------------------------------------------------------


def signed_distance(mesh, grid, surface_id, x):
    """``(F f64[W], grad F f64[W, D])`` of the surface each row meets, ``F > 0`` in the gas."""
    d = x.shape[1]
    e = jnp.clip(surface_id - 2 * d, 0, mesh.n_elements - 1)
    if mesh.kind == "surface":
        n = mesh.normals[e]
        body = jnp.sum((x - mesh.body.points[mesh.body.elements[e, 0]]) * n, axis=1), n
    elif mesh.kind == "levelset":
        body = levelset.value_and_grad(mesh.body, x)
    else:
        rel = x - mesh.body.centre
        far = jnp.linalg.norm(rel, axis=1)
        body = far - mesh.body.radius, rel / far[:, None]
    axis, side = jnp.clip(surface_id // 2, 0, d - 1), surface_id % 2
    n = jnp.where(side == 0, 1.0, -1.0)[:, None] * jax.nn.one_hot(axis, d, dtype=jnp.float64)
    wall = jnp.where(side == 0, grid.lo[axis], grid.hi[axis])
    box = jnp.sum(n, axis=1) * (jnp.take_along_axis(x, axis[:, None], 1)[:, 0] - wall)
    on_body = surface_id >= 2 * d
    return jnp.where(on_body, body[0], box), jnp.where(on_body[:, None], body[1], n)


class Local(NamedTuple):
    """A wall event as a function of the geometry and of the arriving particle."""

    x: jax.Array  # f64[W, D], the point
    normal: jax.Array  # f64[W, 3]
    left: jax.Array  # f64[W], flight time after it
    v_i: jax.Array  # mirror images follow the normal; diffuse velocities are data
    v_j: jax.Array
    reward: jax.Array  # f64[W, R], with diffuse velocities that turn with the normal


def _delay(mesh, grid, rows, x, v):
    """0, with the derivative of the hit time (``Mesh.body.grazing`` bounds ``1 / v . n``)."""
    d = x.shape[1]
    value, grad = signed_distance(mesh, grid, rows.surface, x)
    rate = jnp.sum(v[:, :d] * grad, axis=1)
    speed = jnp.linalg.norm(v[:, :d], axis=1) * jnp.linalg.norm(grad, axis=1)
    floor = lax.stop_gradient(getattr(mesh.body, "grazing", 0.0) * speed)
    rate = jnp.where(rows.kind == HIT, lax.stop_gradient(rate), -1.0)
    rate = jnp.where(rate == 0.0, -1.0, rate)
    t = levelset.regularised_quotient(value, rate, floor)
    return jnp.where(rows.kind == HIT, -(t - lax.stop_gradient(t)), 0.0)


def _turned(v_in, normal, v_out, base_v, base_n):
    """``v_out`` as fixed components in the emission frame of ``(normal, v_in)``."""
    t1, t2 = _tangent_frame(base_n, base_v)
    a, b, c = (jnp.sum(v_out * e, axis=1) for e in (base_n, t1, t2))
    return surface.in_frame(v_in, normal, a, b, c)


def _carried(normal, v_out, base_v, base_n):
    """``v_out`` turned with the normal in the frame of ``sampling.diffuse_velocity_general``: the
    tangents are carried along instead of following the incident velocity, whose direction in the
    wall has an unbounded derivative at normal incidence.  Same law, less variance."""
    first, second = _tangent_frame(base_n, base_v)
    a, b, c = (jnp.sum(v_out * e, axis=1, keepdims=True) for e in (base_n, first, second))
    t1 = first - jnp.sum(first * normal, axis=1, keepdims=True) * normal
    t1 = t1 / jnp.linalg.norm(t1, axis=1, keepdims=True)
    return a * normal + b * t1 + c * jnp.cross(normal, t1)


def _three(a):
    return jnp.pad(a, ((0, 0), (0, 3 - a.shape[1])))


class Fixed(NamedTuple):
    """What of the rows does not depend on the geometry."""

    rows: WallRows  # unused rows hold a harmless state
    used: jax.Array  # bool[W]
    normal: jax.Array  # f64[W, 3]
    mirror_i: jax.Array  # bool[W], left as the mirror image
    mirror_j: jax.Array


def _where(mask, a, b):
    return jnp.where(mask[:, None], a, b)


def _mirrored(v_out, v_in, normal, on):
    off = jnp.max(jnp.abs(v_out - surface.specular(v_in, normal)), axis=1)
    return on & (off <= MIRROR_TOL * jnp.max(jnp.abs(v_in), axis=1))


def _fixed(rows: WallRows, n_slots, mesh, grid) -> Fixed:
    used = rows.slot < n_slots
    idle = jnp.array([1.0, 0.5, 0.25])
    rows = rows._replace(
        surface=jnp.where(used, rows.surface, 0),
        x=_where(used, rows.x, grid.hi),
        v_in=_where(used, rows.v_in, idle),
        v_i=_where(used, rows.v_i, idle),
        v_j=_where(used & (rows.species_j >= 0), rows.v_j, idle),
        species_in=jnp.where(used, rows.species_in, NONE),
        species_i=jnp.where(used, rows.species_i, NONE),
        species_j=jnp.where(used, rows.species_j, NONE),
        kind=jnp.where(used, rows.kind, RELEASE),
        hold=used & rows.hold,
    )
    normal = _three(mesh_geometry.surface_normal(mesh, rows.surface, rows.x, grid))
    return Fixed(
        rows,
        used,
        normal,
        _mirrored(rows.v_i, rows.v_in, normal, (rows.species_i >= 0) & ~rows.hold),
        _mirrored(rows.v_j, rows.v_in, normal, rows.species_j >= 0),
    )


def _energies(internal: Internal, like):
    """Energies as arrays (0 where the gas has none), without the levels."""
    zero = jnp.zeros(like.shape[0])
    erot, evib = (zero if e is None else e for e in internal[:2])
    return Internal(erot, evib, None)


def _strike(rows, x, normal, v, v_i, v_j) -> Strike:
    release = rows.kind == RELEASE
    return Strike(
        rows.surface,
        rows.reaction,
        x,
        normal,
        surface.present(jnp.where(release, NONE, rows.species_in), v, _energies(rows.int_in, v)),
        surface.present(jnp.where(rows.hold, NONE, rows.species_i), v_i, _energies(rows.int_i, v)),
        surface.present(rows.species_j, v_j, _energies(rows.int_j, v)),
    )


def _local(geom, x, v, left, fixed: Fixed, ctx: Context, reward, turning=False) -> Local:
    """``x``: where the arriving particle is at the recorded hit time; ``left``: the flight time
    it has then.  ``turning``: diffuse velocities follow the geometry exactly as the forward's at
    fixed random numbers, instead of being data."""
    rows, d = fixed.rows, x.shape[1]
    mesh = shape.with_geometry(ctx.mesh, geom)
    delay = _delay(mesh, ctx.grid, rows, x, v)
    x = x + delay[:, None] * v[:, :d]
    normal = _three(mesh_geometry.surface_normal(mesh, rows.surface, x, ctx.grid))
    mirror = surface.specular(v, normal)
    base = {"base_v": rows.v_in, "base_n": fixed.normal}
    turn = functools.partial(_carried, normal, **base)
    if turning:
        turn = functools.partial(_turned, v, normal, **base)
    v_i = _where(rows.hold, v, _where(fixed.mirror_i, mirror, rows.v_i))
    v_j = _where(fixed.mirror_j, mirror, rows.v_j)
    path_i = _where(fixed.mirror_i, mirror, turn(rows.v_i))
    path_j = _where(fixed.mirror_j, mirror, turn(rows.v_j))
    worth = reward.value(_strike(rows, x, normal, v, path_i, path_j))
    if turning:
        v_i, v_j = _where(rows.hold, v, path_i), path_j
    return Local(x, normal, left - delay, v_i, v_j, _where(fixed.used, worth, 0.0))


# --- the chain of a step's rows ------------------------------------------------------------


class Leg(NamedTuple):
    """Where one outgoing particle of each row goes."""

    on: jax.Array  # bool[W], there is such a particle
    slot: jax.Array  # i32[W]
    after: jax.Array  # i32[W], the row it meets next, W: none
    flown: jax.Array  # f64[W], s, until then or until the end of the move
    sign: jax.Array  # f64[W, D], -1: the flight was mirrored at a box face
    done: jax.Array  # bool[W], flies to the end of the move and is alive
    stays: jax.Array  # bool[W], still attached at the end of the move
    flies: jax.Array  # bool[W], moves until then (an attached particle does not)
    v: jax.Array  # f64[W, D], its velocity


class Chain(NamedTuple):
    i: Leg
    j: Leg
    first: jax.Array  # bool[W], no row before this one
    depth: jax.Array  # i32, longest chain
    keys: jax.Array  # i64[W], sorted slot * W + row
    order: jax.Array


def _first_row(keys, order, rows, slot, start):
    """The first row ``>= start`` of ``slot``, ``W`` if none."""
    w = keys.shape[0]
    at = jnp.searchsorted(keys, slot.astype(jnp.int64) * w + start)
    row = order[jnp.minimum(at, w - 1)]
    found = (at < w) & (rows.slot[row] == slot) & (row >= start)
    return jnp.where(found, row, w)


def _signs(a, b):
    return jnp.where(a * b < 0.0, -1.0, 1.0)


def _leg(rows, on, slot, v, after, rec, left):
    """``left``: the flight time at the start of the leg."""
    w, d = rows.slot.shape[0], rec.x.shape[1]
    met = after < w
    nxt = jnp.minimum(after, w - 1)
    at = jnp.minimum(slot, rec.x.shape[0] - 1)
    release = met & (rows.kind[nxt] == RELEASE)
    v_next = _where(met, rows.v_in[nxt], rec.v[at])
    sign = _where(release, 1.0, _signs(v[:, :d], v_next[:, :d]))
    flown = jnp.where(met, jnp.where(release, 0.0, left - rows.left[nxt]), left)
    held = jnp.zeros_like(on) if rec.held is None else rec.held[at] >= 0
    stays = on & ~met & held
    flies = on & ~stays & ~release
    done = on & ~met & rec.alive[at] & ~held
    return Leg(on, slot, after, jnp.where(flies, flown, 0.0), sign, done, stays, flies, v[:, :d])


def _deeper(state, chain_i, chain_j):
    depth, _ = state
    below = jnp.append(depth, 0)
    new = 1 + jnp.maximum(below[chain_i], below[chain_j])
    return new, jnp.any(new != depth) & (jnp.max(new) <= MAX_CHAIN)


def _keep_going(state):
    return state[1]


def chain_of(rows: WallRows, used, rec) -> Chain:
    """Links between the rows of a step (rows are in pass order)."""
    w = rows.slot.shape[0]
    index = jnp.arange(w)
    key = rows.slot.astype(jnp.int64) * w + index
    order = jnp.argsort(key)
    find = functools.partial(_first_row, key[order], order, rows)
    on_i, on_j = used & (rows.species_i >= 0), used & (rows.species_j >= 0)
    after_i = jnp.where(on_i, find(rows.slot, index + 1), w)
    after_j = jnp.where(on_j, find(jnp.where(on_j, rows.slot_j, 0), index + 1), w)
    first = used.at[after_i].set(False, mode="drop").at[after_j].set(False, mode="drop")
    v_i = _where(rows.hold, rows.v_in, rows.v_i)
    step = functools.partial(_deeper, chain_i=after_i, chain_j=after_j)
    depth, _ = lax.while_loop(_keep_going, step, (jnp.ones(w, jnp.int32), jnp.array(True)))
    return Chain(
        _leg(rows, on_i, rows.slot, v_i, after_i, rec, rows.left),
        _leg(rows, on_j, rows.slot_j, rows.v_j, after_j, rec, rows.left),
        first,
        jnp.max(depth),
        key[order],
        order,
    )


def _next_or(end, table, leg):
    met = leg.after < table.shape[0]
    return _where(met, table[jnp.minimum(leg.after, table.shape[0] - 1)], end)


def _go_step(_i, state, reward, end_i, end_j, chain):
    before, _, _ = state
    v_i, v_j = _next_or(end_i, before, chain.i), _next_or(end_j, before, chain.j)
    return reward + v_i + v_j, v_i, v_j


def values_to_go(reward, lam, chain: Chain):
    """``(before, i, j)`` ``f64[W, R]``: value of the arriving particle just before each row, and
    of each outgoing particle just after it (its own descendants only)."""
    n = lam.shape[0]
    end_i, end_j = (
        _where(leg.done | leg.stays, lam[jnp.minimum(leg.slot, n - 1)], 0.0)
        for leg in (chain.i, chain.j)
    )
    step = functools.partial(_go_step, reward=reward, end_i=end_i, end_j=end_j, chain=chain)
    zero = jnp.zeros_like(reward)
    return lax.fori_loop(0, chain.depth, step, (zero, zero, zero))


class Cot(NamedTuple):
    """Cotangent on a particle: ``Q`` of them, for each of ``W`` rows."""

    x: jax.Array  # f64[Q, W, D]
    v: jax.Array  # f64[Q, W, 3]
    left: jax.Array  # f64[Q, W]


def no_cot(q, w, dim):
    return Cot(jnp.zeros((q, w, dim)), jnp.zeros((q, w, 3)), jnp.zeros((q, w)))


def _back_flight(leg: Leg, end: Cot) -> Cot:
    """From the end of a flight to its start.  The end is at a fixed time, so a particle that
    starts with more time left has flown further; an attached one hands its time on."""
    d = end.x.shape[-1]
    x = leg.sign * end.x
    v = jnp.concatenate([leg.sign * end.v[..., :d], end.v[..., d:]], axis=-1)
    v = v.at[..., :d].add(leg.flown[:, None] * x)
    return Cot(x, v, jnp.where(leg.flies, jnp.sum(x * leg.v, axis=-1), end.left))


def _outgoing(leg: Leg, before: Cot, end: Cot) -> Cot:
    """Cotangent on an outgoing particle: from the row it meets, or from the end."""
    w = before.left.shape[1]
    met, nxt = leg.after < w, jnp.minimum(leg.after, w - 1)
    there = Cot(
        jnp.where(met[:, None], before.x[:, nxt], end.x),
        jnp.where(met[:, None], before.v[:, nxt], end.v),
        jnp.where(met, before.left[:, nxt], end.left),
    )
    return _back_flight(leg, there)


class Direct(NamedTuple):
    """Cotangents put on the rows themselves."""

    end_i: Cot  # on the outgoing particles that meet no further row
    end_j: Cot
    left: jax.Array  # f64[Q, W]
    normal: jax.Array  # f64[Q, W, 3]
    reward: jax.Array  # f64[Q, W, R]


def _row_cotangent(before: Cot, direct: Direct, chain: Chain) -> Local:
    out_i = _outgoing(chain.i, before, direct.end_i)
    out_j = _outgoing(chain.j, before, direct.end_j)
    return Local(
        out_i.x + out_j.x,
        direct.normal,
        out_i.left + out_j.left + direct.left,
        out_i.v,
        out_j.v,
        direct.reward,
    )


def _chain_step(_i, before, pull, direct, chain):
    return Cot(*jax.vmap(pull)(_row_cotangent(before, direct, chain)))


def _chain_back(geom, fixed: Fixed, chain: Chain, direct: Direct, ctx, reward, turning):
    """``(before, d geom [Q, ..])``: cotangents on every row's arriving particle and the
    geometry's, for ``Q`` sets of direct cotangents."""
    rows = fixed.rows
    q, w, d = direct.end_i.x.shape
    local = functools.partial(_local, fixed=fixed, ctx=ctx, reward=reward, turning=turning)
    inner = functools.partial(local, geom)
    _, pull = jax.vjp(inner, rows.x, rows.v_in, rows.left)
    step = functools.partial(_chain_step, pull=pull, direct=direct, chain=chain)
    before = lax.fori_loop(0, chain.depth, step, no_cot(q, w, d))
    _, pull_geom = jax.vjp(functools.partial(_only_geometry, local, rows), geom)
    (out,) = jax.vmap(pull_geom)(_row_cotangent(before, direct, chain))
    return before, out


def _only_geometry(local, rows, geom):
    return local(geom, rows.x, rows.v_in, rows.left)


# --- the end of the move -------------------------------------------------------------------


class Fields(NamedTuple):
    """Values the terms rest on."""

    value: object  # field of lam at the start of the collisions
    collision: object = None  # field of dt L* lam; None: no order and membership terms
    coll: jax.Array | None = None  # f64[N, R], dt L* lam of each slot
    timing: jax.Array | None = None  # f64[N, R], value of the timing rewards
    virtual: object = None  # value of a hit that did not happen: :class:`WallLaw`
    leaving: object = None  # :class:`Leaving`; None: the slopes of ``value``
    start: object = None  # :class:`Start`, in place of ``timing`` in a steady flow


class Sided(NamedTuple):
    """A field with separate fits of the particles that move away from the near surface and of
    the others: the two differ by a jump at the wall."""

    away: object
    toward: object

    def value(self, points: Points):
        normal = jnp.zeros_like(points.v) if points.normal is None else points.normal
        inward = jnp.sum(points.v * normal, axis=1) < 0.0
        return jnp.where(inward[:, None], self.toward.value(points), self.away.value(points))


class Start(NamedTuple):
    """The value at the first captured step, and one over the captured time.

    In a steady flow with a fixed objective window the timing terms of all steps add up, in the
    mean, to this value alone: a hit's change with time is the difference of the values of two
    steps, and the sum over the steps leaves the first one (the last is zero).  The edges of the
    window cancel.  Leave out the timing reward (``Window.edge = 0``) with it."""

    field: object
    rate: jax.Array  # 1 / (captured steps * dt)


class Leaving(NamedTuple):
    """What the slopes main uses at a wall need (one-sided weighted fit in the wall's frame), one
    fit for each species.

    That fit has no energies among its variables, so it follows the energies' own slopes as well.
    They are fitted in the same way and taken away, times the derivative in the energy of
    ``base`` at the query: what is left is the slope at fixed energies."""

    lam: jax.Array  # f64[N, R]
    base: object  # field that knows the energies
    temp: jax.Array  # K, scale of the velocities
    npc_max: int  # largest number of particles in a cell
    basis: str = shape.WEIGHTED_ALONG[-1]


def moves_away(x, v, grid, mesh):
    """``bool[N]``: not flying towards the near surface (True where none is near)."""
    return jnp.sum(shape._frame_normal(x, grid, mesh) * v, axis=1) >= 0.0


def _species_slopes(which, columns, fit: Leaving, rec, slot, on, direction, ctx: Context):
    """``(d/dx f64[N, D], d/dv f64[N, 3], lost)`` of one species and column."""
    species, column = which
    own = rec.species == species
    at = jnp.minimum(slot, own.shape[0] - 1)
    speed = jnp.sqrt(K_BOLTZ * fit.temp / ctx.mass[species])
    return shape.frame_gradients(
        rec.x, rec.v, rec.alive & own, columns[:, column], ctx.grid, ctx.mesh, fit.npc_max,
        jnp.concatenate((spacing(ctx.grid), jnp.full(3, speed))), 0, fit.basis, 4096, direction, 1,
        None, jnp.where(on & own[at], at, -1), 0.25, compact=True,
    )  # fmt: skip


def leaving_slopes(fit: Leaving, rec, slot, normal, on, points, ctx: Context):
    """``(d/dx f64[B, R, D], d/dv f64[B, R, 3], lost)`` at the rows' slots."""
    n, size = fit.lam.shape
    at = jnp.minimum(slot, n - 1)
    direction = jnp.zeros((n, 3)).at[jnp.where(on, slot, n)].set(normal, mode="drop")
    kinds, unit = ctx.mass.shape[0], K_BOLTZ * fit.temp
    internal = _full(rec.internal, n)
    columns = jnp.column_stack([fit.lam, internal.erot / unit, internal.evib / unit])
    total = size + 2
    which = (jnp.repeat(jnp.arange(kinds), total), jnp.tile(jnp.arange(total), kinds))
    each = functools.partial(
        _species_slopes, columns=columns, fit=fit, rec=rec, slot=slot, on=on, direction=direction,
        ctx=ctx,
    )  # fmt: skip
    x, v, lost = jax.lax.map(each, which)
    x = jnp.moveaxis(x[:, at].reshape(kinds, total, *points.x.shape).sum(0), 0, 1)
    v = jnp.moveaxis(v[:, at].reshape(kinds, total, *points.v.shape).sum(0), 0, 1)
    known = slopes(fit.base, points)
    per = jnp.stack([known.erot, known.evib], axis=-1) * unit  # [B, R, 2]
    x = x[:, :size] - jnp.einsum("bre,bed->brd", per, x[:, size:])
    v = v[:, :size] - jnp.einsum("bre,bed->brd", per, v[:, size:])
    return x, v, jnp.sum(lost)


def _points(rec, slot, normal, grid):
    at = jnp.minimum(slot, rec.x.shape[0] - 1)
    x = rec.x[at]
    return Points(
        jnp.minimum(collision_cell(x, grid), num_cells(grid) - 1),
        jnp.where(slot < rec.x.shape[0], rec.species[at], NONE),
        x,
        rec.v[at],
        _full(jax.tree.map(functools.partial(_at, at=at), rec.internal), at.shape[0]),
        normal,
    )


def _at(a, at):
    return a[at]


def _full(internal, n):
    zero = jnp.zeros(n)
    return Internal(
        zero if internal.erot is None else internal.erot,
        zero if internal.evib is None else internal.evib,
        internal.vlevel,
    )


def end_slopes(fields: Fields, rec, slot, normal, on, ctx: Context):
    """``(d/dx f64[B, R, D], d/dv f64[B, R, 3], lost)`` of the value at the end of the move, the
    part of ``d/dx`` along the flight from ``v . grad = -T - L* lam``
    (:func:`jax_dsmc.shape.along_flight`) when the collision and timing values are given."""
    points = _points(rec, jnp.where(on, slot, rec.x.shape[0]), normal, ctx.grid)
    if fields.leaving is None:
        slope, lost = slopes(fields.value, points), 0.0
        x, v = slope.x, slope.v
    else:
        x, v, lost = leaving_slopes(fields.leaving, rec, slot, normal, on, points, ctx)
    late = _lateness(fields, jnp.minimum(slot, rec.x.shape[0] - 1), points, ctx)
    if late is not None:
        gx = jax.vmap(shape.along_flight, in_axes=(1, None, 1))(x, points.v, late)
        x = jnp.moveaxis(gx, 0, 1)
    return jnp.where(on[:, None, None], x, 0.0), jnp.where(on[:, None, None], v, 0.0), lost


def _lateness(fields: Fields, at, points, ctx: Context):
    """``f64[B, R]``, ``T + L* lam`` at the end points; None: neither is known.

    With a one-sided collision field its value is used, not the slot's own noisy one: the same
    field stands in the order term, where it is taken away again."""
    parts = []
    if fields.start is not None:
        parts.append(-fields.start.rate * fields.start.field.value(points))
    elif fields.timing is not None:
        parts.append(fields.timing[at])
    if isinstance(fields.collision, Sided):
        parts.append(fields.collision.value(points) / ctx.dt)
    elif fields.coll is not None:
        parts.append(fields.coll[at] / ctx.dt)
    return sum(parts) if parts else None


def membership_slopes(collision, rec, slot, normal, on, ctx: Context, band):
    """``f64[B, R, D]``: the value's jump where the end point crosses a cell face, spread over
    ``band`` cells: the particle then collides in the neighbour cell
    (:func:`jax_dsmc.shape.membership_cotangent`)."""
    grid = ctx.grid
    points = _points(rec, jnp.where(on, slot, rec.x.shape[0]), normal, grid)
    here = collision.value(points)
    dx, n_axis = spacing(grid), jnp.asarray(grid.n)
    rel = (points.x - grid.lo) / dx
    i = jnp.clip(jnp.floor(rel), 0, n_axis - 1)
    out = []
    for a in range(points.x.shape[1]):
        total = jnp.zeros_like(here)
        for side, sign in ((0, -1.0), (1, 1.0)):
            gap = rel[:, a] - i[:, a] if side == 0 else 1.0 - (rel[:, a] - i[:, a])
            face = grid.lo[a] + (i[:, a] + side) * dx[a]
            x = points.x.at[:, a].set(face + sign * 1e-6 * dx[a])
            there = i[:, a] + sign
            ok = on & (gap < 0.5 * band) & (there >= 0) & (there <= n_axis[a] - 1)
            cell = jnp.minimum(collision_cell(x, grid), num_cells(grid) - 1)
            if grid.volume.shape[0]:
                ok = ok & (grid.volume[cell] > 0.0)
            across = collision.value(points._replace(x=x, cell=cell))
            total = total + _where(ok, sign * (across - here) / (band * dx[a]), 0.0)
        out.append(total)
    return jnp.stack(out, axis=-1)


# --- cotangents of each term ---------------------------------------------------------------


def _law_score(normal, v, temp, mass, floor):
    zero = jnp.zeros_like(v)
    return jnp.sum(log_diffuse_density(v, normal, temp, mass, zero, floor))


def normal_scores(v, normal, species, on, surface_id, ctx: Context):
    """``f64[W, 3]``: derivative of the log density of a diffuse re-emission in the normal, with
    each particle's own mass; 0 where not ``on``."""
    temp = jnp.asarray(ctx.temp, jnp.float64)
    temp = jnp.broadcast_to(temp[surface_id] if temp.ndim else temp, species.shape)
    mass = ctx.mass[jnp.maximum(species, 0)]
    floor = getattr(ctx.mesh.body, "grazing", 0.0) * jnp.linalg.norm(v, axis=1)
    return _where(on, jax.grad(_law_score)(normal, v, temp, mass, floor), 0.0)


def _by_column(a):
    """``[W, R, ..]`` -> ``[R, W, ..]``."""
    return jnp.moveaxis(a, 1, 0)


def _score_cotangent(fixed: Fixed, on_body, to_go, ctx):
    rows = fixed.rows
    out = 0.0
    for v, s, mirror, go in (
        (rows.v_i, rows.species_i, fixed.mirror_i, to_go[1]),
        (rows.v_j, rows.species_j, fixed.mirror_j, to_go[2]),
    ):
        on = on_body & (s >= 0) & ~mirror & ~rows.hold
        out = out + go[:, :, None] * normal_scores(v, fixed.normal, s, on, rows.surface, ctx)[:, None]  # fmt: skip
    return _by_column(out)


def order_loss(collision, fixed: Fixed, on_body, ctx: Context):
    """``f64[W, R]``: ``c(x_w, incoming) - sum over products c(x_w, outgoing)``, the change of the
    objective when the hit slips behind the step's collisions.  An attached particle does not
    collide, so a hold subtracts nothing.  Releases: see :func:`stuck_edge`."""
    rows, w = fixed.rows, fixed.used.shape[0]
    cell = jnp.minimum(collision_cell(rows.x, ctx.grid), num_cells(ctx.grid) - 1)
    hit = on_body & (rows.kind == HIT)
    parts = (
        (rows.species_in, rows.v_in, rows.int_in),
        (jnp.where(rows.hold, NONE, rows.species_i), rows.v_i, rows.int_i),
        (rows.species_j, rows.v_j, rows.int_j),
    )
    species, v, internal = jax.tree.map(_join3, *parts)
    three = functools.partial(jnp.tile, reps=3)
    points = Points(
        three(cell), jnp.where(three(hit), species, NONE), jnp.tile(rows.x, (3, 1)), v,
        _full(internal, 3 * w), jnp.tile(fixed.normal, (3, 1)),
    )  # fmt: skip
    c = collision.value(points).reshape(3, w, -1)
    return c[0] - c[1] - c[2]


def _join3(a, b, c):
    return jnp.concatenate([a, b, c])


def stuck_edge(fields: Fields, fixed: Fixed, chain: Chain, lam, window, reward, ctx, key):
    """``f64[W, R]``: derivative in the time left after a hit that is still held at the end of
    the move, beyond the paths: with less time left the particle is less often released before
    the step's collisions, ``(value if released just then - value held) / tau``."""
    rows, law = fixed.rows, fields.virtual
    on = chain.i.stays & rows.hold
    out = law.emission(rows, fixed.normal, on, key)
    points = Points(
        jnp.minimum(collision_cell(rows.x, ctx.grid), num_cells(ctx.grid) - 1),
        out.species, rows.x, out.v, _full(out.internal, on.shape[0]), fixed.normal,
    )  # fmt: skip
    nobody = jax.tree.map(jnp.zeros_like, out)._replace(species=jnp.full_like(out.species, NONE))
    strike = Strike(rows.surface, jnp.full_like(rows.reaction, NONE), rows.x, fixed.normal, nobody,
                    out, nobody)  # fmt: skip
    free = fields.value.value(points) + window.now * _where(on, reward.value(strike), 0.0)
    stuck = lam[jnp.minimum(rows.slot, lam.shape[0] - 1)]
    tau = law.input.sticking.tau[jnp.maximum(rows.species_in, 0)]
    return _where(on, (free - stuck) / tau[:, None], 0.0)


def timing_reward(fixed_reward, left, window: Window, dt):
    """``f64[W, R]``: change of the objective per unit delay of each wall event of the step (the
    window edge; :func:`jax_dsmc.shape.timing_cotangent`).  The sweep pulls it back like a reward
    to get ``Fields.timing``."""
    late = left < window.band * dt
    return _where(late, -window.edge * fixed_reward / (window.band * dt), 0.0)


# --- outcomes that did not happen ----------------------------------------------------------


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class WallLaw:
    """The value of hitting the wall, all reaction branches summed with their probabilities,
    for :class:`.walls.SurfaceWall` (``surf_react prob`` / ``global`` or none)."""

    input: object  # walls.WallInput
    cfg: energy.ChemStatic = dataclasses.field(metadata={"static": True})

    def _branches(self, species):
        """``(p f64[B, L], reaction, s_i, s_j i32[B, L])``, no reaction last."""
        chem, s = self.input.chem, jnp.maximum(species, 0)
        if chem is None:
            p = jnp.zeros((s.shape[0], 0))
            reaction = jnp.zeros((s.shape[0], 0), jnp.int32)
        elif isinstance(chem, surface.GlobalReaction):
            p = surface.global_probabilities(chem, s)
            reaction = jnp.broadcast_to(jnp.arange(2, dtype=jnp.int32), p.shape)
        else:
            p = surface.probabilities(chem, s)
            reaction = jnp.asarray(surface.reaction_array(chem.of_species))[s]
        p = jnp.concatenate([p, 1.0 - jnp.sum(p, axis=1, keepdims=True)], axis=1)
        reaction = jnp.pad(reaction, ((0, 0), (0, 1)), constant_values=NONE)
        wide = jnp.broadcast_to(s[:, None], p.shape)
        if chem is None:
            return p, reaction, wide, jnp.full_like(wide, NONE)
        if isinstance(chem, surface.GlobalReaction):
            return p, reaction, *surface.global_products(wide, reaction)
        return p, reaction, *surface.products(chem, wide, reaction)

    def _reemit(self, species, v, internal, normal, surface_id, u):
        t = self.input.species
        temp = jnp.asarray(self.input.temp, float)
        wall = surface.Wall(temp[surface_id] if temp.ndim else temp, self.input.acc)
        return surface.reemit(t, self.cfg, wall, species, v, internal, normal, u)

    def emission(self, rows, normal, on, key):
        """A released particle for each row (:class:`.walls.StickingWallModel`)."""
        t = self.input.species
        shape_u = (on.shape[0], surface.n_uniforms_reemit(t, self.cfg))
        u = jax.random.uniform(key, shape_u, jnp.float64)
        s = jnp.where(on, rows.species_in, NONE)
        return self._reemit(s, rows.v_in, rows.int_in, normal, rows.surface, u)

    def hit_value(self, field, reward, weight, points: Points, left, grid, key):
        """``f64[B, R]``: ``sum_r p_r (reward + value of the products after flying left)`` of the
        particles ``points`` at the wall (``points.normal``), one draw of the re-emission."""
        if self.input.sticking is not None:
            raise ValueError("WallLaw has no value for a particle that sticks: pass another one")
        t, d = self.input.species, points.x.shape[1]
        p, reaction, s_i, s_j = self._branches(points.species)
        b, n_branch = p.shape
        u = jax.random.uniform(key, (b, surface.n_uniforms_hit(t, self.cfg)), jnp.float64)
        wide = functools.partial(jnp.repeat, repeats=n_branch, axis=0)
        x, v, normal, left, u = (wide(a) for a in (points.x, points.v, points.normal, left, u))
        internal, on = jax.tree.map(wide, points.internal), wide(points.species >= 0)
        n = surface.n_uniforms_reemit(t, self.cfg)
        body = jnp.full(on.shape, 2 * d, jnp.int32)
        s_i, s_j = (jnp.where(on, a.reshape(-1), NONE) for a in (s_i, s_j))
        cold = energy.no_internal(t, self.cfg, on.shape)
        out_i = self._reemit(s_i, v, internal, normal, body, u[:, 1 : 1 + n])
        out_j = self._reemit(s_j, v, cold, normal, body, u[:, 1 + n : 1 + 2 * n])
        came = surface.present(jnp.where(on, wide(points.species), NONE), v, internal)
        total = weight * reward.value(Strike(body, reaction.reshape(-1), x, normal, came, out_i,
                                             out_j))  # fmt: skip
        both = jax.tree.map(_join, out_i, out_j)
        end = jnp.tile(x + left[:, None] * out_i.v[:, :d], (2, 1))
        end = end.at[on.shape[0] :].set(x + left[:, None] * out_j.v[:, :d])
        after = field.value(at_points(end, both.species, both.v, both.internal,
                                      jnp.tile(normal, (2, 1)), grid))  # fmt: skip
        total = _where(on, total, 0.0) + after[: on.shape[0]] + after[on.shape[0] :]
        return jnp.sum(p[:, :, None] * total.reshape(b, n_branch, -1), axis=1)


def _join(a, b):
    return jnp.concatenate([a, b])


def at_points(x, species, v, internal, normal, grid) -> Points:
    """:class:`Points` clipped to the box."""
    margin = 1e-9 * (grid.hi - grid.lo)
    x = jnp.clip(x, grid.lo + margin, grid.hi - margin)
    cell = jnp.minimum(collision_cell(x, grid), num_cells(grid) - 1)
    return Points(cell, species, x, v, _full(internal, species.shape[0]), normal)


class AtWall(NamedTuple):
    """The field as the forward has it AT the wall: a state flying into the wall hits it at the
    start of the next move, so its value is that of the hit.  For the tagged particle of a
    collision increment evaluated at a hit point (``points.normal`` the wall's there)."""

    field: object
    law: WallLaw
    reward: object
    weight: jax.Array  # the next step's window weight
    grid: object
    key: jax.Array

    def value(self, points: Points):
        inward = jnp.sum(points.v * points.normal, axis=1) < 0.0
        now = jnp.zeros(inward.shape)
        hit = self.law.hit_value(
            self.field, self.reward, self.weight, points, now, self.grid, self.key
        )  # fmt: skip
        return _where(inward, hit, self.field.value(points))


# --- silhouette ----------------------------------------------------------------------------


def closest_approach(mesh, x, v, candidate):
    """``(distance, path length)`` at the point of the ray nearest to the body (< 0: inside)."""
    if mesh.kind == "levelset":
        return levelset.closest_approach_culled(x, v, mesh.body, candidate)
    d = x.shape[1]
    speed = jnp.linalg.norm(v[:, :d], axis=1)
    ahead = v[:, :d] / jnp.where(speed > 0, speed, 1.0)[:, None]
    s = jnp.maximum(-jnp.sum((x - mesh.body.centre) * ahead, axis=1), 0.0)
    gap = jnp.linalg.norm(x + s[:, None] * ahead - mesh.body.centre, axis=1) - mesh.body.radius
    return jnp.where(candidate, gap, jnp.inf), s


def _near(mesh, x, path, band):
    if mesh.kind == "levelset":
        return levelset.path_lower_bound(mesh.body, x, path) < band
    return jnp.ones(x.shape[0], bool)


class Passing(NamedTuple):
    """Rays that pass the surface within the band: ``B`` rows."""

    on: jax.Array
    hit: jax.Array  # it did hit
    species: jax.Array
    x: jax.Array  # f64[B, D], the closest point (a miss), the hit point (a hit)
    v: jax.Array
    internal: Internal
    left: jax.Array  # flight time from ``x`` to the end of the move
    after: jax.Array  # flight time from ``nearest`` to the end of the move
    nearest: jax.Array  # f64[B, D], the closest point
    value: jax.Array  # f64[B, R], of the outcome that happened
    gap: jax.Array  # least distance to the surface along the ray (negative: depth)


def _take(a, at):
    return a[at]


def passing_rays(rec, fixed: Fixed, before, lam, flown, touched, ctx: Context, band, size):
    """``(Passing, lost)``.  A miss counts in the step that contains its closest point, a hit in
    the step it hits: one passing per trajectory."""
    rows, d, n = fixed.rows, rec.x.shape[1], rec.x.shape[0]
    speed = jnp.linalg.norm(rec.v[:, :d], axis=1)
    x0 = rec.x - flown[:, None] * rec.v[:, :d]
    free = rec.alive & ~touched & (speed > 0.0)
    free = free & _near(ctx.mesh, x0, speed * flown, band)
    gap, s = closest_approach(ctx.mesh, x0, rec.v, free)
    # a ray that leaves the surface has s = 0; any larger cutoff would drop slow particles
    miss = free & (jnp.abs(gap) < band) & (s > 0.0) & (s <= speed * flown)
    hits = fixed.used & (rows.kind == HIT) & (rows.surface >= 2 * d)
    gap_h, s_h = closest_approach(ctx.mesh, rows.x, rows.v_in, hits)
    deep = hits & (jnp.abs(gap_h) < band)
    at, lost = lane_slots(jnp.concatenate([miss, deep]), size)
    pick = functools.partial(_take, at=jnp.maximum(at, 0))
    rate = 1.0 / jnp.where(speed > 0, speed, 1.0)
    speed_h = jnp.linalg.norm(rows.v_in[:, :d], axis=1)
    nearest = x0 + (s * rate)[:, None] * rec.v[:, :d]
    nearest_h = rows.x + (s_h / speed_h)[:, None] * rows.v_in[:, :d]
    joined = jax.tree.map(
        _join,
        Passing(miss, jnp.zeros(n, bool), rec.species, nearest, rec.v, _full(rec.internal, n),
                flown - s * rate, flown - s * rate, nearest, lam, gap),
        Passing(deep, hits, rows.species_in, rows.x, rows.v_in, _full(rows.int_in, hits.shape[0]),
                rows.left, jnp.maximum(rows.left - s_h / speed_h, 0.0), nearest_h, before, gap_h),
    )  # fmt: skip
    out = jax.tree.map(pick, joined)
    return out._replace(on=at >= 0), jnp.sum(lost, dtype=jnp.int32)


def _gap_at(geom, mesh, grid, x):
    body = jnp.full(x.shape[0], 2 * x.shape[1], jnp.int32)
    return signed_distance(shape.with_geometry(mesh, geom), grid, body, x)[0]


def silhouette_loss(p: Passing, fields: Fields, window, reward, ctx: Context, band, key):
    """``(f64[B, R], f64[B, R])``: value of hitting minus value of missing, in two ways.

    The value of missing is the particle's own where it missed.  The value of hitting is always
    that of a hit at the closest point, tangent to the surface.  A real hit of depth ``g`` meets a
    normal turned by about ``sqrt(2 g / R)``, so its own value would leave an error of the order
    ``sqrt(band / R)``; this way the errors of the two sides cancel to second order.

    The second takes the value of missing from the misses alone and not from the field for the
    hits, whose nodes include particles about to hit (:func:`jax_dsmc.shape.silhouette_realised`):
    weights ``2 (4 - 6 u)``, ``u = |gap| / band``, of mean 2 and no first moment.  Noisier."""
    d, body = p.x.shape[1], jnp.full(p.on.shape, 2 * p.x.shape[1], jnp.int32)
    normal = _three(mesh_geometry.surface_normal(ctx.mesh, body, p.nearest, ctx.grid))
    species = jnp.where(p.on, p.species, NONE)
    end = p.x + p.left[:, None] * p.v[:, :d]
    missed = at_points(end, jnp.where(p.hit, species, NONE), p.v, p.internal, normal, ctx.grid)
    struck = at_points(p.nearest, species, p.v, p.internal, normal, ctx.grid)
    v_miss = fields.value.value(missed)
    v_hit = fields.virtual.hit_value(
        fields.value, reward, window.now, struck, p.after, ctx.grid, key
    )  # fmt: skip
    fitted = v_hit - _where(p.hit, v_miss, p.value)
    weight = jnp.where(p.hit, 0.0, 2.0 * (4.0 - 6.0 * jnp.abs(p.gap) / band))
    realised = v_hit - weight[:, None] * _where(p.hit, 0.0, p.value)
    return _where(p.on, fitted, 0.0), _where(p.on, realised, 0.0)


def _silhouette(geom, passing, loss, ctx, band):
    gap = functools.partial(_gap_at, mesh=ctx.mesh, grid=ctx.grid, x=passing.nearest)
    _, pull = jax.vjp(gap, geom)
    return jax.vmap(pull)(-loss.T / (2.0 * band))[0]


# --- particles released by a polygon at the end of the step before -------------------------


def _birth_state(geom, mesh, element, share):
    """``(x, normal)`` of points with fixed shares of their element's corners."""
    body = shape.with_geometry(mesh, geom)
    corners = geom[mesh.body.elements[element]]
    return jnp.sum(share[:, :, None] * corners, axis=1), _three(body.normals[element])


def _shares(corners, x):
    """Barycentric shares of ``x`` in the corners ``f64[F, D, D]``."""
    size = jnp.max(jnp.abs(corners), axis=(1, 2), keepdims=True)
    a = jnp.swapaxes(corners / size, 1, 2)
    a = jnp.concatenate([a, jnp.ones_like(a[:, :1])], axis=1)
    b = jnp.concatenate([x / size[:, 0], jnp.ones_like(x[:, :1])], axis=1)
    square = jnp.einsum("fki,fkj->fij", a, a)
    return jnp.linalg.solve(square, jnp.einsum("fki,fk->fi", a, b)[..., None])[..., 0]


def element_of(mesh, x):
    """``i32[F]``: the polygon's element each point lies on (``AdsorbWall`` does not tell)."""
    corners = mesh.body.points[mesh.body.elements]
    share = jax.vmap(_shares, in_axes=(None, 0))(corners, jnp.repeat(x[:, None], len(corners), 1))
    off = jnp.abs(jnp.einsum("fed,ed->fe", x[:, None] - corners[None, :, 0], mesh.normals))
    size = jnp.max(jnp.abs(corners))
    outside = jnp.max(jnp.maximum(-share, 0.0), axis=2)
    return jnp.argmin(off / size + outside, axis=1).astype(jnp.int32)


def birth_term(geom, born, slope_x, value, n_slots, ctx: Context):
    """``[R, *geom]`` of the particles ``born`` (:class:`.capture.Emitted`) on a polygon: their
    birth point is fixed in the element, their velocity law follows its normal.  ``slope_x``
    ``f64[F, R, D]``, ``value f64[F, R]``: at the start of the move."""
    on, d = born.slot < n_slots, born.x.shape[1]
    e = element_of(ctx.mesh, born.x)
    corners = ctx.mesh.body.points[ctx.mesh.body.elements[e]]
    share = _shares(corners, _where(on, born.x, corners[:, 0]))
    normal = _three(ctx.mesh.normals[e])
    v = _where(on, born.v, normal)
    score = normal_scores(v, normal, born.species, on, 2 * d + e, ctx)
    state = functools.partial(_birth_state, mesh=ctx.mesh, element=e, share=share)
    _, pull = jax.vjp(state, geom)
    return jax.vmap(pull)((_by_column(slope_x), _by_column(value[:, :, None] * score[:, None])))[0]


# --- one step ------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Options:
    """Static settings.  ``silhouette``: half width of the band, m (0: off)."""

    silhouette: float = 0.0
    silhouette_rows: int = 1024
    membership: float = 0.0  # width of the band at a cell face, cells (0: off)
    order: bool = True
    turning: bool = False
    """Diffuse velocities as functions of the normal (through ``d lam / d v``) instead of the
    score of their law.  Same mean; exact at fixed random numbers, which the tests use."""


DEFAULT = Options()


class _Ends(NamedTuple):
    """Slopes at the end of the move for the row products I, J and the births."""

    x: jax.Array  # f64[2 W + F, R, D]
    v: jax.Array
    member: jax.Array | None  # f64[2 W + F, R, D]
    lost: jax.Array  # tables of the slope fit too small


def _end_state(fields, rec, chain, fixed, born_leg, born_normal, ctx, options) -> _Ends:
    legs = (chain.i, chain.j) if born_leg is None else (chain.i, chain.j, born_leg)
    slot = jnp.concatenate([leg.slot for leg in legs])
    on = jnp.concatenate([leg.done for leg in legs])
    normals = [fixed.normal, fixed.normal] + ([] if born_leg is None else [born_normal])
    normal = jnp.concatenate(normals)
    x, v, lost = end_slopes(fields, rec, slot, normal, on, ctx)
    member = None
    if fields.collision is not None and options.membership > 0.0:
        member = membership_slopes(
            fields.collision, rec, slot, normal, on, ctx, options.membership
        )  # fmt: skip
    return _Ends(x, v, member, lost)


def _end_cot(x, v, left):
    return Cot(_by_column(x), _by_column(v), _by_column(left))


def _column_reward(columns, w):
    """Unit cotangent of objective ``r`` on its own reward column: ``[R, W, R]``."""
    return jnp.broadcast_to(jnp.eye(columns)[:, None, :], (columns, w, columns))


def _direct(parts, w, columns, dim):
    """:class:`Direct` of the named terms, one block of ``R`` rows each."""
    zero = {
        "end_i": no_cot(columns, w, dim),
        "end_j": no_cot(columns, w, dim),
        "left": jnp.zeros((columns, w)),
        "normal": jnp.zeros((columns, w, 3)),
        "reward": jnp.zeros((columns, w, columns)),
    }
    blocks = [Direct(**{**zero, **parts.get(name, {})}) for name in CHAINED]
    return jax.tree.map(_stack_blocks, *blocks)


def _stack_blocks(*a):
    return jnp.concatenate(a)


def _chained_parts(fields, fixed, chain, ends, held, lam, worth, window, reward, ctx, key,
                   options):  # fmt: skip
    """The direct cotangents of each term of :data:`CHAINED`."""
    rows, (w, columns), d = fixed.rows, worth.shape, ctx.grid.lo.shape[0]
    on_body = fixed.used & (rows.surface >= 2 * d)
    none = (jnp.zeros((w, columns, d)), jnp.zeros((w, columns, 3)), jnp.zeros((w, columns)))
    to_go = values_to_go(window.now * worth, lam, chain)
    at = jnp.minimum(rows.slot, lam.shape[0] - 1)
    stays = chain.i.stays[:, None, None]
    parts = {
        "x": {"end_i": _end_cot(ends.x[:w], *none[1:]), "end_j": _end_cot(ends.x[w : 2 * w], *none[1:])},
        "v": {
            "end_i": _end_cot(none[0], ends.v[:w], none[2]),
            "end_j": _end_cot(none[0], ends.v[w : 2 * w], none[2]),
        },
        "tally": {"reward": window.now * _column_reward(columns, w)},
        "score": {"normal": _score_cotangent(fixed, on_body, to_go, ctx)},
        # `left` falls as the time of the hit rises
        "timing": {"left": -timing_reward(worth, rows.left, window, ctx.dt).T},
        "held": {
            "end_i": _end_cot(
                jnp.where(stays, held.x[at], 0.0), jnp.where(stays, held.v[at], 0.0), none[2]
            )
        },
    }  # fmt: skip
    if fields.collision is not None and options.order:
        parts["order"] = {"left": -order_loss(fields.collision, fixed, on_body, ctx).T / ctx.dt}
    if ends.member is not None:
        parts["membership"] = {
            "end_i": _end_cot(ends.member[:w], *none[1:]),
            "end_j": _end_cot(ends.member[w : 2 * w], *none[1:]),
        }
    if getattr(getattr(fields.virtual, "input", None), "sticking", None) is not None:
        edge = stuck_edge(fields, fixed, chain, lam, window, reward, ctx, key)
        parts["stuck"] = {"end_i": _end_cot(*none[:2], edge)}
    if options.turning:
        del parts["score"]
    return parts, to_go


def _new_held(held: Held, before: Cot, fixed, chain, rec, columns):
    """The slopes of the slots attached at the start of the step."""
    n = held.x.shape[0]
    if rec.held is None:
        return held
    rows = fixed.rows
    start = fixed.used & (rows.kind == RELEASE) & chain.first
    at = jnp.where(start, rows.slot, n)
    touched = jnp.zeros(n, bool).at[jnp.where(fixed.used, rows.slot, n)].set(True, mode="drop")
    keep = ((rec.held >= 0) & ~touched)[:, None, None]
    out = []
    for old, new in ((held.x, before.x), (held.v, before.v)):
        total = jnp.sum(new.reshape(-1, columns, *new.shape[1:]), axis=0)
        out.append(jnp.where(keep, old, 0.0).at[at].set(jnp.moveaxis(total, 1, 0), mode="drop"))
    return Held(*out)


def _born_leg(born, chain, fixed, rec):
    """The first flight of the particles born at the end of the step before."""
    n = rec.x.shape[0]
    on = born.slot < n
    w = fixed.used.shape[0]
    after = _first_row(chain.keys, chain.order, fixed.rows, jnp.minimum(born.slot, n - 1), 0)
    after = jnp.where(on, after, w)
    return _leg(fixed.rows, on, born.slot, born.v, after, rec, born.left)  # fmt: skip


def _births(geom, born, leg, ends, before: Cot, to_go, lam, columns, ctx):
    w, n = to_go[0].shape[0], lam.shape[0]
    total = Cot(*(jnp.sum(a.reshape(-1, columns, *a.shape[1:]), axis=0) for a in before))
    x = ends.x[2 * w :] if ends.member is None else ends.x[2 * w :] + ends.member[2 * w :]
    f = born.slot.shape[0]
    end = Cot(_by_column(x), jnp.zeros((columns, f, 3)), jnp.zeros((columns, f)))
    slope = jnp.moveaxis(_outgoing(leg, total, end).x, 0, 1)
    at_end = _where(leg.done | leg.stays, lam[jnp.minimum(born.slot, n - 1)], 0.0)
    return birth_term(geom, born, slope, _next_or(at_end, to_go[0], leg), n, ctx)


def row_error(rows: WallRows, fixed: Fixed, chain: Chain, rec, ctx: Context):
    """Largest relative disagreement: rows off their surface, and flights that do not lead to the
    next row or to the recorded end (compared where no box face was met on the way)."""
    size = ctx.grid.hi - ctx.grid.lo
    off = signed_distance(ctx.mesh, ctx.grid, fixed.rows.surface, fixed.rows.x)[0]
    worst = jnp.max(jnp.where(fixed.used, jnp.abs(off), 0.0)) / jnp.max(size)
    d, w = size.shape[0], fixed.used.shape[0]
    for leg, v in ((chain.i, fixed.rows.v_i), (chain.j, fixed.rows.v_j)):
        nxt = jnp.minimum(leg.after, w - 1)
        met = leg.after < w
        at = jnp.minimum(leg.slot, rec.x.shape[0] - 1)
        target = _where(met, fixed.rows.x[nxt], rec.x[at])
        end = fixed.rows.x + leg.flown[:, None] * v[:, :d]
        inside = jnp.all((end >= ctx.grid.lo) & (end <= ctx.grid.hi), axis=1)
        plain = inside & jnp.all(leg.sign > 0, axis=1) & (met | leg.done)
        gap = jnp.max(jnp.abs(end - target) / size, axis=1)
        worst = jnp.maximum(worst, jnp.max(jnp.where(plain, gap, 0.0)))
    return worst


def step_terms(
    geom, rec, lam, held: Held, ctx: Context, fields: Fields, reward, window: Window, key,
    options: Options = DEFAULT, born=None, flown=None,
):  # fmt: skip
    """``(Terms, Held, Info)`` of one captured step.

    ``geom``: :func:`jax_dsmc.shape.geometry` of the mesh.  ``rec``: the step's
    :class:`.capture.StepRecord` (no leading axis).  ``lam`` ``f64[N, R]``: values after the move,
    before the collisions; an attached slot's is that of the attached particle.  ``held``: from the
    step after (:func:`no_held` at the last).  ``reward.value(Strike)``: ``f64[W, R]``.  ``born``:
    the ``emitted`` rows of the step BEFORE.  ``flown`` ``f64[N]``: flight time of each slot in this
    step (default ``dt``, entrants their own)."""
    n, d = rec.x.shape
    columns, w = lam.shape[1], rec.hits.slot.shape[0]
    fixed = _fixed(rec.hits, n, ctx.mesh, ctx.grid)
    chain = chain_of(fixed.rows, fixed.used, rec)
    worth = reward.value(
        _strike(fixed.rows, fixed.rows.x, fixed.normal, fixed.rows.v_in, fixed.rows.v_i, fixed.rows.v_j)
    )  # fmt: skip
    worth = _where(fixed.used, worth, 0.0)
    leg, born_normal = None, None
    if born is not None:
        leg = _born_leg(born, chain, fixed, rec)
        born_normal = _three(ctx.mesh.normals[element_of(ctx.mesh, born.x)])
    ends = _end_state(fields, rec, chain, fixed, leg, born_normal, ctx, options)
    k_stuck, k_virtual = jax.random.split(key)
    parts, to_go = _chained_parts(
        fields, fixed, chain, ends, held, lam, worth, window, reward, ctx, k_stuck, options
    )
    direct = _direct(parts, w, columns, d)
    before, out = _chain_back(geom, fixed, chain, direct, ctx, reward, options.turning)
    split = [jax.tree.map(functools.partial(_block, i=i, columns=columns), out)
             for i in range(len(CHAINED))]  # fmt: skip
    zero = jax.tree.map(jnp.zeros_like, split[0])
    birth = zero
    if born is not None:
        birth = _births(geom, born, leg, ends, before, to_go, lam, columns, ctx)
    sil, realised, lost, band = zero, zero, jnp.int32(0), jnp.int32(0)
    if options.silhouette > 0.0:
        sil, realised, lost, band = _silhouette_step(
            geom, rec, fixed, to_go[0], lam, _flown(flown, rec, ctx), ctx, fields, window, reward,
            k_virtual, options,
        )  # fmt: skip
    info = Info(
        row_error(rec.hits, fixed, chain, rec, ctx),
        lost
        + (chain.depth > MAX_CHAIN).astype(jnp.int32)
        + jnp.asarray(ends.lost).astype(jnp.int32),
        band,
        realised,
    )
    return Terms(*split, sil, birth), _new_held(held, before, fixed, chain, rec, columns), info


def _block(a, i, columns):
    return a[i * columns : (i + 1) * columns]


def _flown(flown, rec, ctx):
    if flown is not None:
        return flown
    flown = jnp.full(rec.x.shape[0], ctx.dt)
    if rec.entrants is None:
        return flown
    return flown.at[rec.entrants.slot].set(rec.entrants.left, mode="drop")


def _silhouette_step(geom, rec, fixed, before, lam, flown, ctx, fields, window, reward, key,
                     options):  # fmt: skip
    if ctx.mesh.kind == "surface":
        raise ValueError("no silhouette term for a polygon: use a level set or an analytic body")
    n = rec.x.shape[0]
    slot = jnp.where(fixed.used, fixed.rows.slot, n)
    slot_j = jnp.where(fixed.used & (fixed.rows.species_j >= 0), fixed.rows.slot_j, n)
    touched = jnp.zeros(n, bool).at[slot].set(True, mode="drop")
    touched = touched.at[slot_j].set(True, mode="drop")
    passing, lost = passing_rays(
        rec, fixed, before, lam, flown, touched, ctx, options.silhouette, options.silhouette_rows
    )
    losses = silhouette_loss(passing, fields, window, reward, ctx, options.silhouette, key)
    out, realised = (_silhouette(geom, passing, a, ctx, options.silhouette) for a in losses)
    return out, realised, lost, jnp.sum(passing.on, dtype=jnp.int32)


# --- terms that need no wall rows ----------------------------------------------------------


def volume_weights(c_all, c_density, volume):
    """``f64[C, R]``: ``dJ / dV_c`` through the collisions (eq:volume), for
    :func:`jax_dsmc.shape.volume_cotangent`.

    ``c_all`` ``f64[C, R]``: sum over the captured steps of the expected change of the objective
    by the cell's collisions, ``1/2 w (Phi + sum over third bodies)``.  ``c_density``: the same with
    each ``p_r`` replaced by ``d p_r / d log n``, ``n`` the density in the recombination
    probability; it equals the recombination part of ``c_all`` while no probability is clipped,
    which gives ``C2 + 2 C3``."""
    v = volume[:, None]
    return jnp.where(v > 0.0, -(c_all + c_density) / jnp.where(v > 0.0, v, 1.0), 0.0)


def _areas(geom, mesh, dim, box):
    if mesh.kind == "surface":
        return shape.with_geometry(mesh, geom).areas
    if mesh.kind == "levelset":
        body = dataclasses.replace(mesh.body, coef=geom)
        return levelset.body_perimeter(body, *box)[None]
    return analytic.area(geom, dim)[None]


def area_term(geom, mesh, dim, by_area, box=None):
    """``[R, *geom]`` of ``by_area`` ``f64[E, R]``, the derivative of the objectives in each
    element's area at fixed counts and hits: the coverage scale ``fnum / (A sites)`` (eq:area), an
    initial coverage given per area, an objective per area.  ``box = (lo, hi, sub)`` for a level
    set."""
    _, pull = jax.vjp(functools.partial(_areas, mesh=mesh, dim=dim, box=box), geom)
    return jax.vmap(pull)(by_area.T)[0]


def arrival_weight(rec, fixed: Fixed, chain: Chain, ctx: Context):
    """``f64[W, 2]``: how far ``coll`` of the products I, J is to be replaced by the increment at
    the hit point in the along-flight slope, :func:`jax_dsmc.shape.departure_weight` with each
    product's own thermal speed: a light product leaves a thin cut cell sooner."""
    rows, grid = fixed.rows, ctx.grid
    d, dx = rec.x.shape[1], spacing(grid)
    cell = jnp.minimum(collision_cell(rows.x, grid), num_cells(grid) - 1)
    across = dx[jnp.argmax(jnp.abs(fixed.normal[:, :d]), axis=1)]
    width = jnp.prod(dx) * grid.transverse / across**2
    temp = jnp.asarray(ctx.temp, jnp.float64)
    temp = temp[rows.surface] if temp.ndim else temp
    out = []
    for leg, s, mirror in (
        (chain.i, rows.species_i, fixed.mirror_i),
        (chain.j, rows.species_j, fixed.mirror_j),
    ):
        travel = ctx.dt * thermal_speed(temp, ctx.mass[jnp.maximum(s, 0)])
        weight = shape.departure_weight(grid.volume[cell], across, width, travel)
        out.append(jnp.where(leg.done & (rows.surface >= 2 * d) & ~mirror, weight, 0.0))
    return jnp.stack(out, axis=1)
