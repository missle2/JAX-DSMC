"""Shape adjoint: the VJP of the replayed wall map with respect to the geometry.

The ensemble adjoint (:mod:`jax_dsmc.ensemble_device`) carries the value ``lambda`` on the
particles and never linearises the geometry.  The geometry enters the forward only
through the move (:func:`jax_dsmc.boundary.apply_faces` -> :func:`jax_dsmc.wall_adjoint.advance`):
hit times, hit points, specular reflections and the normals of diffuse re-emissions.
Under the RNG contract that move is a pure function of the pre-move state, the step's
key and the geometry, so it can be **replayed** from a captured
:class:`jax_dsmc.simulate.EventRecord` and differentiated by ``jax.vjp`` with the
cotangents the ensemble backward provides (plan section 2, item 4):

* ``grad_x lambda``, ``grad_v lambda`` at every survivor's own post-move state (from the
  per-cell fit, :func:`jax_dsmc.ensemble_device.node_gradients`) on the replayed
  post-move state -- the pathwise term of hit times and specular reflections;
* ``lambda + r`` (the value after the move plus the step's hit rewards) on the move's
  log-probability (the epsilon hit-timing and accommodation branches);
* the objective's own weights on the step's surface tallies -- the pathwise part of a
  per-hit reward such as drag;
* ``(lambda + r_after) d/dn log q(v_out | n)`` on the normal of every diffuse-branch
  element hit (``r_after``: the rewards of the step's later hits; the hit's own reward
  is exact in ``v_out`` and enters pathwise through the tally of the traced sample --
  the reparameterised form with bounded weights, review section 7.8 -- when a tally
  cotangent is given, and joins the score weight otherwise);
* optionally the **hit-timing band term** on the event times: a reward that jumps at a
  hit (a velocity-dependent per-step reward; a per-hit reward at the window's edges)
  makes the expected objective depend on which step a hit falls in, a dependence the
  pathwise derivative of a fixed hit set cannot see.  Its density is estimated from the
  hits within a band ``Delta dt`` of the step end (:func:`timing_cotangent`), the
  value-preserving analogue of the epsilon hit-timing score with no forward
  regularisation (gate G3: the pathwise term alone read ``+0.82 +- 0.23`` for the
  plane's windowed ``v_y^2`` against an FD of ``+0.05 +- 0.15``; the band term is
  ``-0.43 +- 0.02``). -- the kernel score of the re-emission law's dependence on the normal
  (:func:`jax_dsmc.sampling.log_diffuse_density`; the sampled velocity itself is
  ``stop_gradient`` in :func:`jax_dsmc.wall_adjoint._element_events`, review section 5.9).

The geometry is the body's traced pytree: ``AnalyticBody`` (centre, radius) or the
``points`` of a ``Surface``; :func:`with_geometry` rebuilds the metric tables (normals,
areas) from it.  Cut volumes are not re-derived by the replay; their dependence -- the
NTC attempt count carries ``1 / V_c`` -- is the separate **cut-volume term**
(:func:`volume_weights`, :func:`volume_cotangent`: ``-sum_k sum_c (dV_c / V_c) C_kc``
with ``C_kc`` the expected change of the objective by cell ``c``'s collisions at step
``k``, from the virtual pull-back's collision increments).  The cells are fixed by design
(no face moves), but a hit particle's post-move position does, and crossing a face changes
the cell it collides in this step: the **cell-membership term**
(:func:`membership_cotangent`, ``membership_band > 0``; 2026-11-01, diagnostic until
gated).  What the VJP cannot see -- the element-assignment jumps of a flat-normal
polygon and the silhouette of a diffuse body -- is the edge-band score of plan
section 2, item 5: the polygon's is not built; the level set's silhouette band term is
:func:`silhouette_cotangent` (``gradient(silhouette_band=)``, 2026-09-21).

Everything here is module-level and ``lax.scan``-driven (decision 14); the per-step
replay is validated against the record (``replay_error``, roundoff at most).
"""

from __future__ import annotations

import dataclasses
import functools
import warnings
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from jax_dsmc import boundary, cell_fit, ensemble_backward, ensemble_device, step_axis
from jax_dsmc.collide.ntc import attempts_per_cell, step_v_post
from jax_dsmc.ensemble_device import node_gradients
from jax_dsmc.grid import cell_neighbourhood, cell_volume, collision_cell, num_cells, spacing
from jax_dsmc.mesh import geometry as mesh_geometry
from jax_dsmc.mesh import levelset as levelset_mod
from jax_dsmc.mesh import surface as surface_mod
from jax_dsmc.mesh.types import Mesh
from jax_dsmc.rng import STAGE_MOVE, key_for
from jax_dsmc.sampling import log_diffuse_density, thermal_speed
from jax_dsmc.wall_adjoint import RecordEvents, SplitEvents, as_split, lane_slots, particle_sum

jax.config.update("jax_enable_x64", True)


class EventArray(NamedTuple):
    """A per-event quantity of a lane-tracked step, aligned with
    :class:`jax_dsmc.wall_adjoint.SplitEvents`: ``head`` ``f64[1, N]`` (pass 0, every
    slot), ``tail`` ``f64[K - 1, B]`` (the lane's later passes, entry ``j`` belonging to
    the events' ``slot[j]``).  Stacked over steps the leading axis is ``M``."""

    head: jax.Array
    tail: jax.Array


class HitRewards(NamedTuple):
    """Per-hit rewards of a lane-tracked replay (stacked over the ``M`` steps): the
    per-event ``values`` (:class:`EventArray`) and the lane's ``slot`` (``i32[M, B]``).
    :func:`gradient` reads ``values``, :func:`jax_dsmc.ensemble_backward.from_device` both;
    the device backward needs only each slot's per-step total, :meth:`totals` -- formed on
    demand rather than stored next to the values (the replay's outputs stay alive through
    both backwards and the shape VJP)."""

    values: object
    slot: jax.Array

    def totals(self):
        """``f64[M, N]``: each slot's summed rewards per step."""
        return jax.vmap(particle_sum)(self.values.head, self.values.tail, self.slot)


def _tail_of(values, slot):
    """Per-slot ``values`` (``N, ...``) at the lane's entries (zero / False where unused)."""
    got = values[jnp.maximum(slot, 0)]
    valid = (slot >= 0).reshape(slot.shape + (1,) * (got.ndim - 1))
    return jnp.where(valid, got, jnp.zeros_like(got))


def _as_event_array(values, events):
    """``values`` (a dense ``K, N`` array or already an :class:`EventArray`) split like
    ``events``; ``None`` -> zeros."""
    split = as_split(events)
    if values is None:
        return EventArray(jnp.zeros(split.head.face.shape), jnp.zeros(split.tail.face.shape))
    if isinstance(values, HitRewards):
        return values.values
    if isinstance(values, EventArray):
        return values
    return EventArray(values[:1], values[1:])


def _per_part(fn, events, *args):
    """``fn(part_events, *args)`` on the head and the tail of split ``events``."""
    split = as_split(events)
    return EventArray(fn(split.head, *args), fn(split.tail, *args))


def _weighted(fn, setup):
    """The reward function ``fn`` with the objective's traced weights bound
    (``setup["reward_weight"]``: ``f64[D]``, ``dJ/d`` each component of the momentum the body
    receives -- a ratio objective's chain rule at this seed's forces, e.g. lift / drag), or
    ``fn`` itself without them.  Traced, so new weights per seed do not recompile."""
    weight = setup.get("reward_weight")
    if fn is None or weight is None:
        return fn
    return functools.partial(fn, weight=weight)


def _masked(values, survivors, slot):
    """An :class:`EventArray` with the non-survivors' events zeroed."""
    return EventArray(
        jnp.where(survivors[None, :], values.head, 0.0),
        jnp.where(_tail_of(survivors, slot)[None, :], values.tail, 0.0),
    )


def _cotangent_field(events, field, values):
    """``zeros``-structured cotangent for ``events`` with ``field`` set from the
    :class:`EventArray` ``values`` (dense events: head and tail rows stacked back)."""
    zeros = _zero_cotangent(events)
    if isinstance(events, SplitEvents):
        return zeros._replace(
            head=zeros.head._replace(**{field: values.head}),
            tail=zeros.tail._replace(**{field: values.tail}),
        )
    return zeros._replace(**{field: jnp.concatenate((values.head, values.tail))})


class Replay(NamedTuple):
    hit_reward: object
    """Per-hit rewards of the objective (zeros without ``reward``): ``f64[M, K, N]`` for
    the dense trackers, :class:`HitRewards` for ``tracker="lane"`` -- either is what
    :func:`gradient` and the device backward take."""
    tallies: object
    """Per-step :class:`SurfaceTallies` of the replayed moves."""
    replay_error: jax.Array
    """As :class:`ShapeTerms`."""
    surface_hits: jax.Array
    """``i32[M]``."""
    timing_reward: jax.Array
    """The hit-timing band term per hit (``timing_cotangent`` of the objective's
    ``timing_jump``), laid out as ``hit_reward``: the change of the objective per unit
    delay of the particle's trajectory, what the along-flight identity's second backward
    carries."""
    patch: jax.Array | None = None
    """``f64[P]``: the survivors' hits summed onto the nodes of ``patch_tally`` over the
    replayed steps (``None`` without one): e.g. the surface heat flux on a node lattice."""

    @property
    def hit_total(self):
        """``f64[M, N]`` each slot's summed hit rewards per step -- all the device backward's
        move pull-back uses (formed on demand)."""
        return _totals(self.hit_reward)

    @property
    def timing_total(self):
        """``f64[M, N]`` as :attr:`hit_total` for the timing rewards."""
        return _totals(self.timing_reward)


def _totals(rewards):
    """Per-slot per-step totals of a replay's rewards (dense ``M, K, N`` or lane)."""
    if isinstance(rewards, HitRewards):
        return rewards.totals()
    return jnp.sum(rewards, axis=1)


class ShapeTerms(NamedTuple):
    pathwise: object
    """Geometry-shaped: ``grad lambda`` on the replayed post-move state and the
    objective's weights on the tallies (the sum of the three parts below)."""
    pathwise_x: object
    """Geometry-shaped: the ``grad_x lambda`` part alone (hit times and hit points)."""
    pathwise_v: object
    """Geometry-shaped: the ``grad_v lambda`` part alone (reflected velocities)."""
    pathwise_tally: object
    """Geometry-shaped: the objective's tally weights alone (a per-hit reward's own
    dependence on the geometry through the reflected velocity)."""
    score: object
    """Geometry-shaped: ``lambda + r`` on the move's log-probability and the normal
    score of the diffuse-branch element hits."""
    timing: object
    """Geometry-shaped: the hit-timing band term (:func:`timing_cotangent`); zero unless
    ``gradient`` was given ``timing_jump``."""
    silhouette: object
    """Geometry-shaped: the silhouette band term (:func:`silhouette_cotangent`): the value
    difference between a hit and a miss for the particles whose undeflected flight passes
    within ``silhouette_band`` of the surface, times the rate at which the surface's
    motion converts one into the other.  Zero unless ``gradient`` was given a band."""
    replay_error: jax.Array
    """``f64`` largest relative ``|x_post - record|`` (per box extent) / ``|v_post - record|``
    (per the record's largest speed) over survivors, all steps.  The replay is the same
    arithmetic as the forward under the RNG contract but compiled in another context, so
    a few ulp is roundoff (amplified to ~1e-12 by grazing reflections on concave walls);
    ``1`` means a discrete outcome differs (:func:`_mismatch`).  The mesh runners reject
    anything above ``REPLAY_TOL = 1e-9``."""
    surface_hits: jax.Array
    """``i32[M]`` element hits per replayed step."""
    order: object = None
    """Geometry-shaped: the collision-order term (:func:`order_jump`): a body hit that slips
    from the end of step ``k`` into step ``k + 1`` collides in step ``k`` as the incoming
    particle instead of as the reflected one.  Zero without collisions; ``None`` unless
    ``gradient`` was given the collision increments."""
    membership: object = None
    """Geometry-shaped: the cell-membership term (:func:`membership_cotangent`): a hit
    particle whose post-move position crosses a cell face collides this step in the
    neighbouring cell.  ``None`` unless the collision increments and ``membership_band > 0``
    were given."""
    order_alt: object = None
    """Geometry-shaped: with ``order_form`` ``"wall"`` or ``"guard"`` the plain fitted form's
    order term (:func:`order_jump`), kept for paired comparison; ``None`` otherwise."""


def geometry(mesh: Mesh | None):
    """The traced geometry of a mesh: the analytic body itself, the surface points or the
    level-set coefficients (``None`` without a mesh: the box-only replay has no geometry
    control)."""
    if mesh is None:
        return None
    if mesh.kind == "surface":
        return mesh.body.points
    if mesh.kind == "levelset":
        return mesh.body.coef
    return mesh.body


def with_geometry(mesh: Mesh, geom) -> Mesh:
    """``mesh`` with its body and metric tables (normals, areas) taken from ``geom``
    (cell tables and cut volumes unchanged -- see the module docstring)."""
    if mesh.kind == "surface":
        body = dataclasses.replace(mesh.body, points=geom)
        return dataclasses.replace(
            mesh,
            body=body,
            normals=surface_mod.normals(geom, body.elements),
            areas=surface_mod.areas(geom, body.elements),
        )
    if mesh.kind == "levelset":
        return dataclasses.replace(mesh, body=dataclasses.replace(mesh.body, coef=geom))
    return dataclasses.replace(mesh, body=geom)


def wall_map(
    geom,
    x,
    v,
    alive,
    key,
    grid,
    faces,
    wall,
    mass,
    dt,
    mesh,
    epsilon=0.0,
    acc_delta=0.0,
    max_bounces=4,
    tracker="stencil",
    max_walk=8,
    lane_size=0,
):
    """The step's move as a function of the geometry: ``(x_post, v_post, alive_post,
    logp, tallies, events)`` of :func:`jax_dsmc.boundary.apply_faces` with the traced
    events (hit points, incident velocities, normals) filled."""
    mesh_g = None if mesh is None else with_geometry(mesh, geom)
    x_post, v_post, alive_post, _, logp, events, tallies = boundary.apply_faces(
        x,
        v,
        alive,
        grid,
        faces,
        wall,
        mass,
        dt,
        key,
        epsilon=epsilon,
        acc_delta=acc_delta,
        max_bounces=max_bounces,
        return_events=True,
        mesh=mesh_g,
        tracker=tracker,
        max_walk=max_walk,
        return_tallies=True,
        trace=True,
        lane_size=lane_size,
    )
    return x_post, v_post, alive_post, logp, tallies, events


def _normals_step(carry, x, grid, mesh, diffuse_faces, within):
    del carry
    return None, mesh_geometry.nearest_normal(x, grid, mesh, diffuse_faces, within)


@functools.partial(jax.jit, static_argnames=("faces", "within"))
def local_normals(records, grid, mesh, faces, within=1.0):
    """``f64[M, N, 3]``: the nearest surface normal (elements and DIFFUSE box faces within
    ``within`` cell widths, else zero) at every slot's post-move position of every captured
    step -- the ``normals`` argument that makes the backward's fits one-sided."""
    diffuse = tuple(f for f in range(2 * len(grid.n)) if faces.bcs[f] is boundary.BC.DIFFUSE)
    body = functools.partial(
        _normals_step, grid=grid, mesh=mesh, diffuse_faces=diffuse, within=within
    )
    _, out = lax.scan(body, None, records.x)
    return out


def _distances_step(carry, x, grid, mesh, diffuse_faces, within):
    del carry
    _n_all, d_all = mesh_geometry.nearest_surface(x, grid, mesh, diffuse_faces, within)
    _n_body, d_body = mesh_geometry.nearest_surface(x, grid, mesh, (), within)
    # the hit map follows the body's wall model only: off where a box face is nearer
    return None, jnp.where(d_all < d_body, jnp.inf, d_body).astype(jnp.float32)


@functools.partial(jax.jit, static_argnames=("faces", "within"))
def local_distances(records, grid, mesh, faces, within=1.0):
    """``f32[M, N]``: every slot's distance to the BODY surface whose normal
    :func:`local_normals` gives it (``inf`` where none is within ``within`` cell widths or a
    DIFFUSE box face is nearer) -- the :class:`ensemble_device.HitMap` distances."""
    diffuse = tuple(f for f in range(2 * len(grid.n)) if faces.bcs[f] is boundary.BC.DIFFUSE)
    body = functools.partial(
        _distances_step, grid=grid, mesh=mesh, diffuse_faces=diffuse, within=within
    )
    _, out = lax.scan(body, None, records.x)
    return out


def _zero_cotangent(primal):
    """Zeros of the right dtype for every leaf (``float0`` for integer / boolean leaves)."""
    return jax.tree.map(
        lambda p: (
            jnp.zeros(p.shape, jax.dtypes.float0)
            if not jnp.issubdtype(p.dtype, jnp.inexact)
            else jnp.zeros_like(p)
        ),
        primal,
    )


def _hit_rows(events, mesh, dim):
    """``WallParams`` row of every recorded hit (``K, N``): the face id for box faces,
    ``2D + model`` for elements; 0 where there is no hit."""
    face = events.face
    e = jnp.clip(face - 2 * dim, 0, mesh.n_elements - 1)
    model = mesh.body.model[e] if mesh.kind == "surface" else jnp.zeros_like(e)
    return jnp.where(face >= 2 * dim, 2 * dim + model, jnp.maximum(face, 0))


def _log_density_rows(v_out, normal, temp, vwall, floor, mass):
    return jnp.sum(log_diffuse_density(v_out, normal, temp, mass, vwall, floor))


def normal_score(events, weight, wall, mesh, mass, dim):
    """Cotangent on ``events.normal`` (``K, N, 3``): ``weight[k, i] * grad_n log q(v_out | n)``
    at every diffuse-branch ELEMENT hit (box-face normals carry no geometry).  The body's
    ``grazing`` cut-off ``eps`` (level set / analytic body; ``0`` for a polygon) floors the
    score's ``1 / (v_out . n)`` at ``eps |v_out|`` -- the emission-side twin of the
    hit-time regularisation (:func:`jax_dsmc.mesh.levelset.regularised_quotient`)."""
    rows = _hit_rows(events, mesh, dim)
    temp_rows = wall.temp if wall.temp.ndim == 1 else wall.temp[:, 0]
    temp = temp_rows[rows]
    vwall = wall.vwall[rows]
    k, n = rows.shape
    floor = getattr(mesh.body, "grazing", 0.0) * jnp.linalg.norm(events.v_out, axis=-1)
    flat = jax.vmap(jax.grad(_log_density_rows, argnums=1), in_axes=(0, 0, 0, 0, 0, None))
    grad_n = flat(
        events.v_out.reshape(k * n, 1, 3),
        events.normal.reshape(k * n, 1, 3),
        temp.reshape(k * n, 1),
        vwall.reshape(k * n, 1, 3),
        floor.reshape(k * n, 1),
        mass,
    ).reshape(k, n, 3)
    scored = (events.face >= 2 * dim) & events.diffuse
    return jnp.where(scored[..., None], weight[..., None] * grad_n, 0.0)


def timing_cotangent(events, jump, dt, band):
    """Cotangent on ``events.time`` (``K, N``) of the hit-timing band term.

    ``jump`` (``K, N``) is the change of the objective when the hit of pass ``k`` moves from
    the end of this step to the start of the next (the per-step reward's ``phi(v_out) -
    phi(v_in)``; a per-hit reward's ``+r`` at the window's last step and ``-r`` on the step
    before the window; zero elsewhere).  Hits within ``band * dt`` of the step end estimate
    the density of hit times at the boundary: moving the surface so a hit crosses it
    loses ``jump``, hence ``-jump / (band dt)`` per band hit on that hit's time.
    """
    inside = (events.face >= 0) & (events.time > dt * (1.0 - band))
    return jnp.where(inside, -jump / (band * dt), 0.0)


def _last_normal(events):
    """Normal of each slot's last recorded hit of the step (``f64[N, 3]``; zero rows for
    slots without one); dense or split events."""
    split = as_split(events)
    head = split.head
    n = head.face.shape[1]
    out = jnp.where((head.face[0] >= 0)[:, None], head.normal[0], 0.0)
    put = jnp.where(split.slot >= 0, split.slot, n)
    tail = split.tail
    for k in range(tail.face.shape[0]):
        hit = tail.face[k] >= 0
        cur = out[jnp.maximum(split.slot, 0)]
        out = out.at[put].set(jnp.where(hit[:, None], tail.normal[k], cur), mode="drop")
    return out


class ToGo(NamedTuple):
    """Reward-to-go of every event (:func:`_to_go`): ``pre`` / ``post`` are
    :class:`EventArray` -- ``lam`` plus the rewards of this event and every later one of
    the slot's step (``pre``, the value from this event's draw onward), or of the later
    ones only (``post``); ``start`` ``f64[N]`` is the value at the pre-move state."""

    pre: EventArray
    post: EventArray
    start: jax.Array


def _to_go(lam, rewards, slot):
    """:class:`ToGo` of the per-event ``rewards`` (an :class:`EventArray`) for the
    post-move values ``lam`` (``f64[N]``) -- the suffix sums of each slot's rewards in
    pass order, pass 0 in the head, the later passes in the lane's tail."""
    n = lam.shape[0]
    suffix = jnp.cumsum(rewards.tail[::-1], axis=0)[::-1]
    tail_total = jnp.sum(rewards.tail, axis=0)
    later = jnp.zeros(n).at[jnp.where(slot >= 0, slot, n)].add(tail_total, mode="drop")
    head_post = lam + later
    head_pre = head_post + rewards.head[0]
    tail_pre = _tail_of(lam, slot)[None, :] + suffix
    return ToGo(
        EventArray(head_pre[None], tail_pre),
        EventArray(head_post[None], tail_pre - rewards.tail),
        head_pre,
    )


def _step_rewards(events, tallies, rec_k, step, survivors, reward, timing_jump, setup, band):
    """Per-event hit rewards and timing rewards of one replayed step (:class:`EventArray`,
    non-survivors zeroed) and its survivors' body hits."""
    split = as_split(events)
    dim = rec_k.x.shape[1]
    r = _as_event_array(None, events)
    reward, timing_jump = _weighted(reward, setup), _weighted(timing_jump, setup)
    if reward is not None:
        r = _masked(_per_part(reward, events, tallies, rec_k, step), survivors, split.slot)
    tau = _as_event_array(None, events)
    if timing_jump is not None:
        jump = _masked(_per_part(timing_jump, events, rec_k, step), survivors, split.slot)
        tau = EventArray(
            timing_cotangent(split.head, jump.head, setup["map"]["dt"], band),
            timing_cotangent(split.tail, jump.tail, setup["map"]["dt"], band),
        )
    body = _masked(
        EventArray(
            (split.head.face >= 2 * dim).astype(jnp.float64),
            (split.tail.face >= 2 * dim).astype(jnp.float64),
        ),
        survivors,
        split.slot,
    )
    n_hits = (jnp.sum(body.head) + jnp.sum(body.tail)).astype(jnp.int32)
    return r, tau, n_hits


def _patch_totals(events, survivors, step, patch_tally):
    """``f64[P]``: ``patch_tally(part_events, step) -> (index, value)`` (``i32`` / ``f64`` of
    the events' shape plus a trailing corner axis) scattered over its ``n_nodes`` nodes, the
    non-survivors' events left out."""
    split = as_split(events)
    total = jnp.zeros(patch_tally.keywords["n_nodes"])
    parts = (
        (split.head, survivors[None, :]),
        (split.tail, _tail_of(survivors, split.slot)[None, :]),
    )
    for part, keep in parts:
        index, value = patch_tally(part, step)
        value = jnp.where(keep[..., None], value, 0.0)
        total = total.at[index.reshape(-1)].add(value.reshape(-1))
    return total


def _replay_step(carry, xs, geom, reward, timing_jump, timing_band, setup, patch_tally=None):
    """Forward-only traced replay of one step: hit rewards, timing rewards, replay check
    (and the step's ``patch_tally`` totals, :func:`_patch_totals`)."""
    x, v, alive, err = carry
    rec_k, step = xs
    key = key_for(setup["base_key"], step, STAGE_MOVE)
    x_post, v_post, alive_post, _logp, tallies, events = wall_map(
        geom, x, v, alive, key, **setup["map"]
    )
    survivors = alive & rec_k.alive & (rec_k.born_face < 0)
    err = jnp.maximum(
        err, _mismatch(x_post, v_post, alive, alive_post, rec_k, survivors, setup["map"]["grid"])
    )
    r, tau, n_hits = _step_rewards(
        events, tallies, rec_k, step, survivors, reward, timing_jump, setup, timing_band
    )
    slot = as_split(events).slot
    patch = (
        jnp.zeros(0) if patch_tally is None else _patch_totals(events, survivors, step, patch_tally)
    )
    if isinstance(events, SplitEvents):
        r = HitRewards(r, slot)
        tau = HitRewards(tau, slot)
    else:
        # dense trackers: the (K, N) layout the callers have always had
        r = jnp.concatenate((r.head, r.tail))
        tau = jnp.concatenate((tau.head, tau.tail))
    return (rec_k.x, step_v_post(rec_k), rec_k.alive, err), (r, tallies, n_hits, tau, patch)


def _mismatch(x_post, v_post, alive, alive_post, rec_k, survivors, grid):
    """The replay's disagreement with the record: ``1`` if any particle's discrete outcome
    differs (alive before the move, and alive after it in the replay but not in the record
    or the reverse -- an outflow, a deletion, a missed hit; a slot the inflow refilled is
    the record's newborn), else the largest relative error over survivors: positions per
    box extent, velocities per the record's largest speed component.

    The two parts are checked differently on purpose.  A discrete divergence (a different
    draw, a hit / miss flip) moves a particle by a sizeable fraction of its step; the
    continuous part is round-off of one arithmetic compiled twice, which grazing
    reflections on a concave wall amplify: each changes the hit point by ``delta / theta``
    along a curved wall, so four at 0.4 degrees turn one ulp into ~1e-12
    (``scratch/mesh/probe_amplification.py``, 2026-09-24; the optc runs of optimised shapes
    reported 1.8e-12 .. 7.6e-12).  Callers hold the continuous part to a tolerance far above
    that and far below any discrete divergence (``REPLAY_TOL = 1e-9``)."""
    expected = rec_k.alive & (rec_k.born_face < 0)
    flipped = jnp.any(alive & (alive_post != expected))
    dx = jnp.max(
        jnp.where(survivors[:, None], jnp.abs(x_post - rec_k.x) / (grid.hi - grid.lo), 0.0)
    )
    v_scale = jnp.maximum(jnp.max(jnp.abs(jnp.where(survivors[:, None], rec_k.v, 0.0))), 1e-300)
    dv = jnp.max(jnp.where(survivors[:, None], jnp.abs(v_post - rec_k.v), 0.0)) / v_scale
    return jnp.where(flipped, 1.0, jnp.maximum(dx, dv))


def along_flight(gx, v, lam_timing):
    """Replace the component of the fitted ``grad_x lambda`` along the flight by the
    along-flight identity: a particle at ``x - s v`` is the particle at ``x`` delayed by
    ``s``, so ``v . grad_x V = -T`` with ``T`` the expected change of the objective per
    unit delay of the trajectory (``lam_timing``: the value of the timing rewards, carried
    by a second backward).  ``gx`` (``N, D``), ``v`` (``N, 3``): the perpendicular part
    stays fitted.

    In a collisional gas the backward equation ``d_t V + v . grad_x V + L* V + r = 0``
    gives ``v . grad_x V = -T - L* V``: the extra flight time ``s`` is spent where the
    particle collides at the rate of its state.  The caller adds ``L* V`` to
    ``lam_timing`` (:func:`gradient_variants` ``collision=``: the virtual pull-back's
    per-slot increment ``dt L* lam``, :attr:`ensemble_device.Backward.collision`, over
    ``dt``); without it the identity holds only in free flight."""
    d = gx.shape[1]
    vd = v[:, :d]
    v2 = jnp.maximum(jnp.sum(vd * vd, axis=1), 1e-300)
    parallel = jnp.sum(gx * vd, axis=1) / v2
    return gx - parallel[:, None] * vd - (lam_timing / v2)[:, None] * vd


FRAME_QUERY_CELLS = 1024
"""Distinct query cells per step of :func:`frame_gradients` (more raises the step's error
flag: their queries would read zero)."""
FRAME_REACH = 4.0
"""Cell widths within which a node's frame normal is its nearest surface's (farther nodes
keep lab coordinates -- beyond any pooled block around a hit cell)."""
SPLIT_FLOOR = 1e-9
"""Smallest ``v . n`` (m/s) the wall-frame split divides by (:func:`wall_split`)."""


def min_rotate(a, b, v):
    """``v`` turned by the minimal rotation taking the unit vector ``a`` to ``b`` (rows of
    ``(.., 3)``, broadcast); the identity where ``a`` is zero (no surface: lab coordinates).
    The inverse is ``min_rotate(b, a, .)``."""
    k = jnp.cross(a, b)
    c = jnp.sum(a * b, axis=-1, keepdims=True)
    kv = jnp.cross(k, v)
    return v + kv + jnp.cross(k, kv) / jnp.maximum(1.0 + c, 1e-12)


def _frame_normal(x, grid, mesh):
    """``f64[N, 3]``: the frame normal of points ``x`` -- their nearest body surface's normal
    within :data:`FRAME_REACH` cells, zero beyond (differentiable in ``x`` for a level set
    or the analytic body; piecewise constant on a faceted surface)."""
    return mesh_geometry.nearest_surface(x, grid, mesh, (), FRAME_REACH)[0]


def _framed_velocity(x, v, ref, grid, mesh):
    """``f64[Q, 3]``: ``v`` in the frame of the reference normals ``ref`` (``Q, 3``) at ``x``."""
    return min_rotate(_frame_normal(x, grid, mesh), ref, v)


def _frame_chunk(chunk, dim, width):
    """Bound the cubic design independently of the nearest-neighbour pair budget."""
    return min(chunk, 64 if dim == 3 else 256, max(1, (1 << 18) // width))


def _packed(tables, width):
    """Node tables ``(x, v, valid, ...)`` ``(C, P, .)`` with each row's valid nodes moved to
    the front, in order, and cut to ``width``; ``(tables, lost)``, ``lost`` if a row has more.

    A pooled row is ``(2 pool + 1)^D npc_max`` wide, the fullest cell's occupancy times the
    block, and a fit's cost goes with the width: most of it was empty places."""
    valid = tables[2]
    rows, wide = valid.shape
    if width is None or width >= wide:
        return tables, jnp.zeros((), bool)
    place = jnp.where(valid, jnp.cumsum(valid, axis=1, dtype=jnp.int32) - 1, width)
    at = jnp.zeros((rows, width), jnp.int32)
    at = at.at[jnp.arange(rows)[:, None], place].set(
        jnp.arange(wide, dtype=jnp.int32)[None, :], mode="drop"
    )
    count = jnp.sum(valid, axis=1, dtype=jnp.int32)
    out = [jnp.take_along_axis(t, at.reshape(at.shape + (1,) * (t.ndim - 2)), axis=1)
           for t in (tables[0], tables[1], *tables[3:])]  # fmt: skip
    packed = jnp.arange(width)[None, :] < count[:, None]
    # the barrier keeps XLA from fusing this gather into its users: without it jax 0.6.2 on
    # a laptop GPU returned a wrong replay and wrong slopes when two packed tables met in the
    # step (the replay check caught it; CPU was right).  It is also faster.
    return lax.optimization_barrier(((out[0], out[1], packed, *out[2:]), jnp.any(count > width)))


def _occupancy_step(carry, xs, grid, nbr, exists):
    x, alive = xs
    n_cells = nbr.shape[0]
    cell = jnp.where(alive, collision_cell(x, grid), n_cells)
    count = jnp.zeros(n_cells, jnp.int32).at[cell].add(1, mode="drop")
    block = jnp.sum(jnp.where(exists, count[nbr], 0), axis=1, dtype=jnp.int32)
    return (jnp.maximum(carry[0], jnp.max(count)), jnp.maximum(carry[1], jnp.max(block))), None


@functools.partial(jax.jit, static_argnames=("pool",))
def occupancy(records, grid, pool):
    """``(cell, block)``: the most alive particles in any cell and in any ``(2 pool + 1)^D``
    block of cells over the captured steps, the widths a node table and a pooled one need
    (``npc_max`` and ``block_max`` of :func:`gradient_variants`).  On the device:
    :func:`ensemble_backward.max_occupancy` brings every step's positions to the host."""
    nbr, exists = cell_neighbourhood(grid, pool)
    step = functools.partial(_occupancy_step, grid=grid, nbr=nbr, exists=exists)
    zero = jnp.zeros((), jnp.int32)
    return lax.scan(step, (zero, zero), (records.x, records.alive))[0]


def frame_gradients(x, v, alive, lam, grid, mesh, npc_max, scale, k, basis, chunk, direction,  # noqa: PLR0915
                    pool, klass, queries, halfspace, *, compact=False, width=None):  # fmt: skip
    """``(grad_x f64[N, D], grad_v f64[N, 3], lost f64)``: :func:`node_gradients`' pooled query
    fits (``pool``, ``queries``) in WALL-FRAME velocity coordinates (2026-12-04).

    The near-wall population is stationary along a smooth body in the frame of the local
    surface, not in the lab: at fixed lab ``v`` the frame turns with position, so the value's
    lab x-slope carries a velocity-dependent rotation term that a fit sharing one x-slope
    between every velocity (no x-v monomials) averages over the block's population instead
    of reading at the query (2026-12-03, scratch/fitgate/props_wf.py: on the circle the lab
    fit's tangential slope fails at M 3 Kn 0.2 where the framed one closes).  Here every node
    velocity of a query cell's pooled block is turned by the minimal rotation from the node's
    own surface normal to the block's reference normal (mean query normal in the cell -- a gauge
    choice; in 2-D exactly the wall frame ``(v . n, v . t)``), the fit returns its gradients
    at fixed framed velocity ``w``, and the lab ones follow exactly:

        grad_v lam = M^T grad_w F,      grad_x lam = grad_x F + (d (M(x) v) / dx)^T grad_w F,

    ``M(x)`` the rotation at ``x`` (autodiff of the frame normal).  One-sided as the lab fit:
    a node enters if it moves away from its OWN surface (``w . n_ref = v . n_node > 0``).
    ``lost`` is 1 when more than :data:`FRAME_QUERY_CELLS` cells hold queries, or a block holds
    more than ``width`` nodes (:func:`_packed`; ``None``: the full padded tables)."""
    if not pool or queries is None:
        raise ValueError("frame_gradients is the pooled query fit (pool > 0, queries)")
    n = x.shape[0]
    ids, valid, cell, _, count = ensemble_device.cell_nodes(x, alive, grid, npc_max)
    n_cells = count.shape[0]
    c = jnp.minimum(cell, n_cells - 1)
    nrm = jax.lax.stop_gradient(_frame_normal(x, grid, mesh))
    used = queries >= 0
    qs = jnp.where(used, queries, 0)
    cq = jnp.where(used, c[qs], n_cells)
    cap = min(FRAME_QUERY_CELLS, n_cells)
    cells = jnp.unique(cq, size=cap, fill_value=n_cells)
    row = jnp.clip(jnp.searchsorted(cells, cq), 0, cap - 1)
    fits = cells[row] == cq
    lost = jnp.where(jnp.any(used & ~fits), 1.0, 0.0)
    rows = jnp.minimum(cells, n_cells - 1)
    tables = (x[ids], v[ids], valid, lam[ids])
    if klass is not None:
        tables = (*tables, klass[ids])
    wide = ensemble_device.pooled_tables(tables, grid, pool, rows)
    wide_n = ensemble_device.pooled_tables((x[ids], nrm[ids], valid, lam[ids]), grid, pool,
                                           rows)[1]  # fmt: skip
    # Duplicate scatter-set indices pick an arbitrary query. Use the mean
    # normal so reordering the same hits does not change the reference.
    ref = jnp.zeros((cap, 3)).at[jnp.where(used & fits, row, cap)].add(nrm[qs], mode="drop")
    length = jnp.linalg.norm(ref, axis=1, keepdims=True)
    ref = jnp.where(length > 1e-10, ref / jnp.maximum(length, 1e-10), 0.0)
    # a node whose surface faces away from the reference (the other side of a thin part)
    # has no minimal rotation to it: out of the fit
    facing = jnp.sum(wide_n * ref[:, None, :], axis=-1) > 0.0
    plain = ~jnp.any(wide_n != 0.0, axis=-1) | ~jnp.any(ref != 0.0, axis=-1)[:, None]
    wide = (
        wide[0],
        min_rotate(wide_n, ref[:, None, :], wide[1]),
        wide[2] & (facing | plain),
        *wide[3:],
    )
    wide, over = _packed(wide, width)
    lost = jnp.where(over, 1.0, lost)
    ref_q = ref[row]
    vq = min_rotate(nrm[qs], ref_q, v[qs])
    dq = None if direction is None else min_rotate(nrm[qs], ref_q, direction[qs])
    # Padded lanes can greatly outnumber actual hits. Bound the full cubic
    # design separately from FIT_PAIRS (which budgets a nearest-neighbour fit).
    _, gx_w, gv_w = ensemble_device.cell_query(
        wide, row, x[qs], vq, scale, k, basis,
        _frame_chunk(chunk, x.shape[1], wide[2].shape[1]) if compact else chunk,
        gradients=True, direction=dq,
        plane_direction=None if direction is None else direction[qs],
        active=used if compact else None,
        q_class=None if klass is None else klass[qs],
        halfspace=ensemble_device._halfspace_length(halfspace, grid),
    )  # fmt: skip
    framed = functools.partial(_framed_velocity, v=v[qs], ref=ref_q, grid=grid, mesh=mesh)
    _, pull = jax.vjp(framed, x[qs])
    gx = gx_w + pull(gv_w)[0]
    gv = min_rotate(ref_q, nrm[qs], gv_w)
    keep = (used & fits & alive[qs])[:, None]
    target = jnp.where(used, qs, n)
    grad_x = jnp.zeros((n, x.shape[1])).at[target].set(jnp.where(keep, gx, 0.0), mode="drop")
    grad_v = jnp.zeros((n, 3)).at[target].set(jnp.where(keep, gv, 0.0), mode="drop")
    return grad_x, grad_v, lost


def flight_frame_gradients(reference, x, v, alive, lam, *args, queries, **settings):
    """:func:`frame_gradients` with the next ballistic hit taken out of the fit (2026-12-23).

    ``reference`` (a bound :class:`mesh.flight.Flight`) is the impulse of a state's next
    ballistic hit.  A particle leaving a concave part of the body meets it again within a cell
    or two; the value there varies on the scale of the body's features, which no block
    polynomial follows.  The fit therefore takes ``lam`` minus the reference and the
    reference's own derivative is added at the queries.  Zero for every particle leaving a
    convex body, whose slopes are unchanged."""
    rest = lam - reference.value(x, v, 0.0, alive)
    gx, gv, lost = frame_gradients(x, v, alive, rest, *args, queries=queries, **settings)
    used = queries >= 0
    n = x.shape[0]
    qs = jnp.where(used, queries, 0)
    ahead_x, ahead_v = reference.gradients(x[qs], v[qs], used & alive[qs])
    target = jnp.where(used, qs, n)
    return gx.at[target].add(ahead_x, mode="drop"), gv.at[target].add(ahead_v, mode="drop"), lost


def endpoint_direction(normal, end, v):
    """Preserve the fitted joint angular derivative on a disk.

    A radial correction at the endpoint leaves (J x).gx + (J v).gv
    unchanged. Keep the hit direction for absent or opposite frames and
    non-leaving velocities. This direction never selects fit nodes.
    """
    use = (
        (jnp.sum(normal * v, axis=1) > 0)
        & (jnp.sum(end * v, axis=1) > 0)
        & (jnp.sum(end * normal, axis=1) > 0)
    )
    return jnp.where(use[:, None], end, normal)


def wall_split(gx, v, normal, lam_timing):
    """``grad_x lambda`` with its wall-normal component from the forward's exact split of a
    normal shift (2026-12-03): moving a leaving particle by ``delta n`` is a flight advance
    ``delta / v_n`` (worth ``-T`` per unit time, ``T = lam_timing``: the timing rewards plus
    ``L* lam``) plus a slide ``-delta v_t / v_n`` along the surface, so

        n . grad_x lam = (-T - v_t . g_t) / v_n,      g_t = (I - n n^T) grad_x lam,

    the tangential part kept fitted (the direction a near-wall fit resolves; the normal one
    is where the population changes over a flight).  ``v . grad_x lam = -T`` holds exactly.
    ``normal`` ``(N, 3)`` the slot's projection normal. Rows without one, or not leaving it,
    fall back to :func:`along_flight`."""
    d = gx.shape[1]
    nn = normal[:, :d]
    vd = v[:, :d]
    vn = jnp.sum(vd * nn, axis=1)
    gt = gx - jnp.sum(gx * nn, axis=1, keepdims=True) * nn
    vt = vd - vn[:, None] * nn
    gn = (-lam_timing - jnp.sum(vt * gt, axis=1)) / jnp.maximum(vn, SPLIT_FLOOR)
    split = gt + gn[:, None] * nn
    ok = (jnp.any(nn != 0.0, axis=1) & (vn > 0.0))[:, None]
    return jnp.where(ok, split, along_flight(gx, v, lam_timing))


_virtual_hit = ensemble_device.virtual_hit
"""The re-emitted velocity of a virtual hit (:func:`ensemble_device.virtual_hit`)."""


class Silhouette(NamedTuple):
    """One step's silhouette geometry (:func:`silhouette_geometry`), shared by every
    ``grad lambda`` estimator: the band's particles, their closest-approach points and the
    virtual outcome's state and reward."""

    in_band: jax.Array
    hit_first: jax.Array
    x_star: jax.Array
    side: jax.Array
    x_alt: jax.Array
    v_alt: jax.Array
    r_alt: jax.Array
    distance: jax.Array


SILHOUETTE_ROWS = 512
"""Query cells per pass of :func:`_band_value` (more cells: more passes)."""


def _band_pass(i, out, cells, cq, tables, q_x, q_v, grid, fit, direction, halfspace, active, width):
    """Pass ``i`` of :func:`_band_value`: the tables of its cells and their queries' values."""
    out, lost = out
    n_cells = tables[2].shape[0]
    size = min(SILHOUETTE_ROWS, n_cells)
    rows = lax.dynamic_slice_in_dim(cells, i * size, size)
    safe = jnp.minimum(rows, n_cells - 1)
    if fit["pool"]:
        wide = ensemble_device.pooled_tables(tables, grid, fit["pool"], safe)
        wide, over = _packed(wide, width)
    else:
        wide, over = tuple(t[safe] for t in tables), False
    row = jnp.clip(jnp.searchsorted(rows, cq), 0, size - 1)
    here = active & (rows[row] == cq)
    value = ensemble_device.cell_query(
        wide, row, q_x, q_v, fit["scale"], fit["k"], fit["basis"], fit["chunk"],
        direction=direction, halfspace=halfspace, active=here,
    )  # fmt: skip
    return jnp.where(here, value, out), lost | over


def _band_value(x, v, alive, lam, grid, q_x, q_v, direction, active, fit, width):
    """:func:`ensemble_device.value_query` of the ``active`` queries (zeros elsewhere),
    ``(value, lost)``.  It builds the pooled node table of the cells that hold an active
    query only, :data:`SILHOUETTE_ROWS` at a time, packed to ``width``: ``value_query``
    widens EVERY cell's table (``C x 27 npc_max`` nodes) for a few hundred band particles."""
    fit = {"basis": "quadratic_full", "chunk": 4096, "pool": 0, "halfspace": None, **fit}
    ids, valid, _cell, _, count = ensemble_device.cell_nodes(x, alive, grid, fit["npc_max"])
    tables = (x[ids], v[ids], valid, lam[ids])
    n_cells = count.shape[0]
    lo, hi = grid.lo, grid.hi
    q_x = jnp.clip(q_x, lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo))
    q_c = jnp.minimum(collision_cell(q_x, grid), n_cells - 1)
    cq = jnp.where(active, q_c, n_cells)
    size = min(SILHOUETTE_ROWS, n_cells)
    held = jnp.zeros(n_cells + 1, bool).at[cq].set(True)[:n_cells]
    total = -(-n_cells // size) * size
    cells = jnp.nonzero(held, size=total, fill_value=n_cells)[0]
    passes = (jnp.sum(held, dtype=jnp.int32) + size - 1) // size
    body = functools.partial(
        _band_pass, cells=cells, cq=cq, tables=tables, q_x=q_x, q_v=q_v, grid=grid, fit=fit,
        direction=direction, active=active, width=width,
        halfspace=ensemble_device._halfspace_length(fit["halfspace"], grid),
    )  # fmt: skip
    return lax.fori_loop(0, passes, body, (jnp.zeros(q_x.shape[0]), jnp.zeros((), bool)))


def silhouette_cotangent(geo, to_go, rec_k, lam_k, setup, fit, band, width=None):
    """The silhouette band term of one step as a cotangent ``c_i`` on ``phi`` at the
    closest-approach point ``x*_i`` of every survivor's *undeflected* flight, and the
    points: ``(c f64[N], x_star f64[N, D])``; ``geo`` is the step's
    :func:`silhouette_geometry`, ``fit`` the estimator's fit settings.

    A particle whose undeflected flight passes within ``band`` of the surface
    (``|phi_min| < band``; ``phi_min < 0`` = it hit on its first pass with that
    penetration depth, ``> 0`` = it missed by that distance) changes outcome when the
    surface moves by more than ``phi_min`` there: a miss becomes a hit, a hit a miss.
    ``phi_min`` is taken along the undeflected *line* within the search reach (a hit's
    fragility is its whole chord's depth) and every passing is counted once: a miss in
    the step whose move contains the closest-approach point (strictly inside -- a
    particle starting there has just left the surface), a hit in the step it hits.  The
    change of the objective is ``V_hit - V_miss``, the rate ``-d phi_min / d theta`` times
    the density of ``phi_min`` at zero, which the band's particles on *both* sides
    estimate (a window of width ``2 band``; the miss side alone describes an outward
    move, the hit side alone an inward one, and the derivative is the same from either
    side -- value-preserving, like :func:`timing_cotangent`); ``d phi_min / d coef_j =
    B_j(x*)`` by the envelope theorem, so the term is the VJP of ``phi(x*)`` with
    cotangent ``c = -(V_hit - V_miss) / (2 band)``.  ``V`` of the realised outcome is the particle's own
    reward-to-go; the virtual outcome's value is the fitted adjoint at the virtual
    post-move state (:func:`ensemble_device.value_query`) plus the virtual hit's reward
    (``reward``, the objective's per-hit reward).  For a specular wall ``V_hit -> V_miss``
    at grazing incidence and the term vanishes; for a diffuse wall it is the O(1) term of
    the silhouette (a grazing hit re-emits thermally).

    Only the band's particles are fitted (``value_query(active=)``, 2026-11-02: fitting
    every survivor, once per estimator, made the diffuse shape VJP ~400x the specular one
    on the cluster); the rest have ``c = 0`` either way.
    """
    # the virtual state's value from the nodes that have LEFT the surface (v . n > 0):
    # a re-emitted particle has, and a particle that grazes past the tip is from then on
    # one that left the surface there -- the approaching population carries the value of
    # the hit it is about to make, which is exactly what the virtual miss does not get
    lam_alt, lost = _band_value(
        rec_k.x, rec_k.v, rec_k.alive, lam_k, setup["grid"], geo.x_alt, geo.v_alt, geo.side,
        geo.in_band, fit, width,
    )  # fmt: skip
    # a block wider than `width` would drop nodes: no number is better than a wrong one
    lam_alt = jnp.where(lost, jnp.nan, lam_alt)
    v_actual = to_go.start
    v_virtual = lam_alt + jnp.where(geo.hit_first, 0.0, geo.r_alt)
    # V_hit - V_miss
    diff = jnp.where(geo.hit_first, v_actual - v_virtual, v_virtual - v_actual)
    c = jnp.where(geo.in_band, -diff / (2.0 * band), 0.0)
    return c, geo.x_star


def silhouette_realised(geo, to_go, band):
    """:func:`silhouette_cotangent` without a fit (2026-12-26): ``V_hit - V_miss`` at the
    tangent point from the band's own outcomes.

    The fitted value of a virtual miss is contaminated: its nodes include the particles about
    to hit, worth a full impulse where the miss is worth none (5 % of the silhouette of the
    diffuse sphere at M10 at any density, scratch/fitgate/sil_fm_fit3d.py).  Here the hits
    alone give the value after a hit and the misses alone that of a miss.  Both vary across the
    band (the gas layer at the wall), so each one-sided average carries the boundary weight
    ``4 - 6 u``, ``u = |phi_min| / band``: unit mean and zero first moment on ``[0, 1]``, exact
    for a value linear in the distance.  The hit's reward has no such spread: it is the
    virtual hit's at the tangent point (``r_alt``) for either side, averaged over the whole
    window ``2 band``."""
    linear = (4.0 - 6.0 * geo.distance / band) / band
    value = jnp.where(geo.hit_first, to_go.post.head[0], -to_go.start)
    rate = geo.r_alt / (2.0 * band) + linear * value
    return jnp.where(geo.in_band, -rate, 0.0), geo.x_star


def silhouette_geometry(ls, x, v, survivors, events, rec_k, step, key, setup, band, reward):
    """The estimator-independent part of :func:`silhouette_cotangent` for one step: the
    closest approach of every survivor's undeflected line, the band test (one passing per
    trajectory) and the virtual outcome (state and reward).  :class:`Silhouette`.

    Only the particles that can be in the band are searched (2026-11-02, exact): a body
    hit of this step, or a miss whose move this step can come within ``band`` of the
    surface -- the level set's lower bound over every cell a path of ``|v| dt`` reaches
    (:func:`levelset.path_lower_bound`, the tracker's cull) below ``band``.  Any other
    miss has ``phi >= band`` on its whole move, so its closest approach is either outside
    the band or outside this step (``interior`` fails): it is never in the band."""
    dim = x.shape[1]
    wall, mass, dt = setup["wall"], setup["mass"], setup["dt"]
    n = x.shape[0]
    frozen = jax.lax.stop_gradient(ls)
    x_c, v_c = jax.lax.stop_gradient(x), jax.lax.stop_gradient(v)
    vd = v[:, :dim]
    speed = jnp.maximum(jnp.linalg.norm(vd, axis=1), 1e-300)
    vhat = vd / speed[:, None]
    length = speed * dt
    split = as_split(events)
    hit_first = split.head.face[0] >= 2 * dim
    hit_later = (
        particle_sum(
            jnp.zeros((1, n)), (split.tail.face >= 2 * dim).astype(jnp.float64), split.slot
        )
        > 0
    )
    near = levelset_mod.path_lower_bound(frozen, x_c, jax.lax.stop_gradient(length)) < band
    candidate = survivors & ~hit_later & (hit_first | near)
    # the closest approach of the undeflected LINE within the search reach (not just this
    # step's segment): a hit's fragility is the depth of its whole chord
    phi_min, s_min = levelset_mod.closest_approach_culled(x_c, v_c, frozen, candidate)
    phi_min = jnp.where(candidate, phi_min, jnp.inf)
    x_star = jax.lax.stop_gradient(x + s_min[:, None] * vhat)
    # one passing per trajectory: a miss counts in the step whose move contains the
    # closest-approach point (strictly inside: a particle that starts at its closest
    # approach is one that just left the surface, and one still approaching at the end
    # of the step is counted when it gets there); a hit counts in the step it hits
    interior = (s_min > 1e-3 * ls.reach) & (s_min < length)
    passing = jnp.where(hit_first, s_min > 1e-3 * ls.reach, interior)
    in_band = survivors & (jnp.abs(phi_min) < band) & ~hit_later & passing
    # the surface normal at the band's closest approaches only (a unit placeholder
    # elsewhere: those rows are never used)
    e0 = jnp.zeros(dim).at[0].set(1.0)
    n_star = jnp.where(
        in_band[:, None], levelset_mod.normal_culled(frozen, x_star, in_band), e0[None, :]
    )
    # the virtual outcome
    t_star = s_min / speed
    v_hit = _virtual_hit(x_star, n_star, v, key, wall, mass, dim)
    x_after_hit = x_star + v_hit[:, :dim] * jnp.maximum(dt - t_star, 0.0)[:, None]
    x_miss = x + vd * dt
    x_alt = jnp.where(hit_first[:, None], x_miss, x_after_hit)
    v_alt = jnp.where(hit_first[:, None], v, v_hit)
    side = jnp.zeros((n, 3)).at[:, :dim].set(n_star)
    r_alt = jnp.zeros(n)
    if reward is not None:
        head = split.head
        virtual = head._replace(
            face=jnp.full_like(head.face, 2 * dim),
            v_out=v_hit[None],
            diffuse=jnp.zeros_like(head.diffuse),
            x_hit=x_star[None],
            v_in=v[None],
            normal=side[None],
            time=t_star[None],
        )
        r_alt = reward(virtual, None, rec_k, step)[0]
    return Silhouette(in_band, hit_first, x_star, side, x_alt, v_alt, r_alt, jnp.abs(phi_min))


def _phi_at(coef, ls, x_star):
    return levelset_mod.value(dataclasses.replace(ls, coef=coef), x_star)


def _body_hit_slots(events, survivors, dim):
    """The surviving slots with a body (element) event this step, compacted into the
    lane's size (``i32[B]``, ``-1`` unused), and the number that did not fit.  A body hit
    is a pass-0 event that leaves the particle alive, so every such slot is in the
    tracker's lane and a valid forward never overflows; the count is still returned so a
    violation is an error, not a silently dropped cotangent."""
    split = as_split(events)
    head = jnp.any(split.head.face >= 2 * dim, axis=0).astype(jnp.float64)
    tail = (split.tail.face >= 2 * dim).astype(jnp.float64)
    hit = particle_sum(head[None], tail, split.slot) > 0
    slots, lost = lane_slots(hit & survivors, split.slot.shape[0])
    return slots, jnp.sum(lost, dtype=jnp.int32)


def _inexact_outputs(fn, geom):
    """``fn(geom)``'s floating leaves (the differentiable outputs) and, as auxiliary data,
    the whole output: the wall map's VJP restricted to real-valued cotangents, so a stack
    of them can be pulled back in one batched transpose (:func:`_pullbacks`)."""
    out = fn(geom)
    leaves = [a for a in jax.tree.leaves(out) if jnp.issubdtype(a.dtype, jnp.inexact)]
    return leaves, out


def _pullbacks(vjp, cotangents):
    """``[vjp(c) for c in cotangents]`` as ONE transpose of the wall map batched over the
    cotangents (``vmap``): the pull-back is linear in its cotangent, so each result is the
    separate call's up to summation order.  ``cotangents`` are full-structured (``float0``
    at the integer / boolean outputs); only their floating leaves are pulled back."""
    parts = [[a for a in jax.tree.leaves(c) if a.dtype != jax.dtypes.float0] for c in cotangents]
    stacked = [jnp.stack(column) for column in zip(*parts, strict=True)]
    (batched,) = jax.vmap(vjp)(stacked)
    return [jax.tree.map(lambda a, j=j: a[j], batched) for j in range(len(cotangents))]


ORDER_FIT = {"k": 32, "pool": 0}
"""Fit of the collision-increment field for :func:`order_jump`: the hit's own cell only
(no pooled block, which reaches across a thin body; the position half-space of the pooled
shape fits would drop every flow node for the approaching side's query)."""


def order_jump(events, survivors, rec_k, coll_k, grid, npc_max, scale, chunk, **options):
    """Per pass-0 body hit, ``J = c(x_w, v_in) - c(x_w, v_out)`` (``f64[N]``, zero off the
    hits): the change of the objective when the hit moves from the end of this step to the
    start of the next.  The move precedes the step's collisions, so the hit that slips
    collides here as the incoming particle (``v_in``) and hits at the start of the next
    step, instead of hitting now and colliding as the reflected particle (``v_out``).
    Both futures are the same after the next step's move, so the difference is the step's
    expected collision effect, ``c = dt L* lambda`` -- the backward's per-slot increment
    ``coll_k`` (:attr:`ensemble_device.Backward.collision`) fitted at the hit point on the
    approaching (``v . n < 0``) and leaving sides.  Without collisions ``c = 0``: the
    hit-timing band term (:func:`timing_cotangent`) is then the whole hit-step dependence;
    with them this is its collisional part, at every step boundary, not only at the
    window's edges.  ``options`` override :data:`ORDER_FIT` (:data:`ORDER_GUARD`)."""
    dim = rec_k.x.shape[1]
    head = as_split(events).head
    body = (head.face[0] >= 2 * dim) & survivors
    slots, _lost = lane_slots(body, as_split(events).slot.shape[0])
    used = slots >= 0
    q = jnp.where(used, slots, 0)
    n = head.normal[0][q]
    x_w = head.x_hit[0][q]
    lam = coll_k.astype(jnp.float64)
    fit = {"npc_max": npc_max, "scale": scale, "chunk": chunk, **ORDER_FIT, **options}
    c_in = ensemble_device.value_query(
        rec_k.x, rec_k.v, rec_k.alive, lam, grid, x_w, head.v_in[0][q], direction=-n, **fit
    )
    c_out = ensemble_device.value_query(
        rec_k.x, rec_k.v, rec_k.alive, lam, grid, x_w, head.v_out[0][q], direction=n, **fit
    )
    n_slots = rec_k.x.shape[0]
    target = jnp.where(used, slots, n_slots)
    return jnp.zeros(n_slots).at[target].set(jnp.where(used, c_in - c_out, 0.0), mode="drop")


ORDER_GUARD = {"basis": "quadratic_full" + ensemble_device.BOUNDED}
"""Fit options of the ``"guard"`` order form: the query sits on the edge of its one-sided
nodes, where the quadratic's value weights can have a norm far above one."""
ORDER_FORMS = ("fit", "wall", "guard")
"""``order_form`` of :func:`gradient`: ``"fit"`` -- :func:`order_jump` (the backward's per-slot
increments fitted on each side of the wall); ``"wall"`` -- :func:`order_jump_wall` (the
increment evaluated at the hit point with one value field through the wall map), with the
fitted form kept as :attr:`ShapeTerms.order_alt`; ``"guard"`` -- the fitted form with bounded
value weights (:data:`ORDER_GUARD`; diffuse walls), the plain one kept as ``order_alt``.  Being a
jump per hit, each goes through the wall map's pull-back to every coefficient of the shape in
2-D and 3-D alike."""
ORDER_PARTNERS = 16
"""Virtual partners per hit of :func:`order_jump_wall` (common to ``v_in`` and ``v_out``)."""


def _field_value(field, basis, scale, chunk, cell, x, v, normal):
    """``f64[Q]``: the virtual pull-back's value field (:func:`ensemble_device._field`) at
    queries ``(x, v)`` in cells ``cell`` with surface normals ``normal`` (its split side)."""
    return ensemble_device._query(field, cell, x, v, normal, scale, 0, basis, chunk)


def wall_value(x_w, n, u, key, value, wall, mass, cot):
    """``f64[Q]``: the post-collision value at the wall point ``x_w`` (``Q, D``; normal ``n``
    ``Q, 3`` into the flow) of velocity ``u`` (``Q, 3``) as the forward defines it.  A leaving
    ``u`` (``u . n >= 0``): the field ``value(x, v, normal)``.  An approaching ``u``: the
    particle hits the wall at once in the next move, so its value is that of its re-emission
    ``v_re`` (:func:`_virtual_hit`: ``R u`` on a specular wall, a draw of the wall's kernel
    otherwise) plus the hit's tally ``m (u - v_re) . cot`` (``cot`` ``Q, 3``: the objective's
    momentum weight of the hit's face).  On a specular wall ``v_re -> u`` and the tally -> 0
    at grazing: the field is continuous across ``u . n = 0``, as the forward's value is."""
    dim = x_w.shape[1]
    inward = jnp.sum(u * n, axis=1) < 0.0
    v_re = _virtual_hit(x_w, n[:, :dim], u, key, wall, mass, dim)
    lam = value(x=x_w, v=jnp.where(inward[:, None], v_re, u), normal=n)
    tally = mass * jnp.sum((u - v_re) * cot, axis=1)
    return lam + jnp.where(inward, tally, 0.0)


def _wall_increment(
    v0,
    key,
    x_w,
    n,
    cot,
    partner,
    value,
    wall,
    mass,
    weight,
    partner_value=None,
    tagged_value=None,
):
    """``f64[L]``: ``c(v0) = dt L* lam`` at the hit points under :func:`wall_value` for the
    hit particle (its own pre- and post-collision values), the partners' values from the
    field at their own states.  ``partner = (x_j, v_j, normal_j, lam_j, u_chi, u_eps,
    species)`` over ``L * P`` rows (``P`` partners per hit, drawn as the virtual pull-back
    draws them), ``weight`` the per-hit ``per-particle attempts / sigma_max`` of its cell;
    ``value`` is the field with the hits' cells bound (``L * P`` rows for the partner and
    post-collision queries, ``L`` for the pre-collision ones -- see :func:`order_jump_wall`)."""
    x_j, v_j, normal_j, lam_j, u_chi, u_eps, species = partner
    n_hits = x_w.shape[0]
    p = x_j.shape[0] // n_hits
    rep = functools.partial(jnp.repeat, repeats=p, axis=0)
    xw_r, n_r, cot_r = rep(x_w), rep(n), rep(cot)
    q, vi_post, vj_post = jax.vmap(ensemble_device._pair_kernel, in_axes=(0, 0, 0, 0, None))(
        rep(v0), v_j, u_chi, u_eps, species
    )
    k_post, k_pre = jax.random.split(key)
    value_r, value_1 = value
    if tagged_value is None:
        tagged_value = wall_value
    lam_i_post = tagged_value(xw_r, n_r, vi_post, k_post, value_r, wall, mass, cot_r)
    lam_i_pre = tagged_value(x_w, n, v0, k_pre, value_1, wall, mass, cot)
    if partner_value is None:
        partner_value = value_r
    lam_j_post = partner_value(x=x_j, v=vj_post, normal=normal_j)
    four = lam_i_post + lam_j_post - rep(lam_i_pre) - lam_j
    return weight * jnp.mean((q * four).reshape(n_hits, p), axis=1)


class _CellRows(NamedTuple):
    """A value field fitted in a few cells only: cell ``c`` is its row ``row[c]``."""

    field: object
    row: jax.Array


HIT_FIT_ROWS = 256
"""Most cells per pass of :func:`_field_rows`; a pass beyond the cells in use is skipped."""


def _rows_fit(cells, tables, context, scale, basis, grid, width):
    """One pass of :func:`_field_rows`: ``(field, lost)`` of the cells ``cells``."""
    pool = cell_fit.parse(basis).pool
    extra = () if context is None else (context[0],)
    wide = (*tables, *extra)
    lost = jnp.zeros((), bool)
    own = {}
    if pool:
        wide = ensemble_device.pooled_tables(wide, grid, pool, cells)
        wide, lost = _packed(wide, width)
        own = {"own_x": tables[0][cells], "own_valid": tables[2][cells]}
    else:
        wide = tuple(t[cells] for t in wide)
    if context is None:
        return cell_fit.fit(*wide, scale, basis, **own), lost
    normals = context[1][cells], context[2][cells]
    return cell_fit.fit_split(*wide, *normals, scale, basis, **own), lost


def _rows_skip(cells, shapes):
    return jax.tree.map(_zeros_of, shapes)


def _zeros_of(shape_dtype):
    return jnp.zeros(shape_dtype.shape, shape_dtype.dtype)


def _rows_pass(xs, fit, shapes):
    cells, used = xs
    return lax.cond(used, fit, functools.partial(_rows_skip, shapes=shapes), cells)


def _field_rows(cells, n_used, tables, context, scale, basis, grid, width):
    """:func:`ensemble_device._field` of the cells ``cells`` ``i32[R]`` alone, row ``j`` the
    fit of ``cells[j]``: the same nodes per cell, a pooled block's packed to ``width``
    (:func:`_packed`).  Rows from ``n_used`` on are not queried and may be left zero.  As
    :func:`ensemble_device._pooled_field`, at most ``POOL_FIT_NODES`` padded nodes a pass."""
    rows = cells.shape[0]
    pool = cell_fit.parse(basis).pool
    block = (2 * pool + 1) ** len(grid.n) * tables[2].shape[1]
    wide = block if width is None else min(width, block)
    batch = max(1, min(rows, HIT_FIT_ROWS, ensemble_device.POOL_FIT_NODES // wide))
    padded = jnp.pad(cells, (0, -rows % batch), mode="edge").reshape(-1, batch)
    fit = functools.partial(
        _rows_fit, tables=tables, context=context, scale=scale, basis=basis, grid=grid,
        width=width,
    )  # fmt: skip
    used = jnp.arange(padded.shape[0]) * batch < n_used
    body = functools.partial(_rows_pass, fit=fit, shapes=jax.eval_shape(fit, padded[0]))
    field, lost = lax.map(body, (padded, used))
    field = jax.tree.map(functools.partial(ensemble_device._unchunk, q=rows), field)
    # a block wider than `width` would drop nodes: no number is better than a wrong one
    return jax.tree.map(functools.partial(_nan_if, jnp.any(lost)), field)


def _nan_if(flag, a):
    return jnp.where(flag, jnp.nan, a) if jnp.issubdtype(a.dtype, jnp.inexact) else a


def _query_rows(q_cells, n_cells):
    """``(cells i32[R], row i32[C], n_used)``: the distinct cells of ``q_cells`` first, and the
    row of each.  The places left over repeat the last cell but never claim its row: they come
    after ``n_used``, where :func:`_field_rows` may skip the fit."""
    size = min(q_cells.shape[0], n_cells)
    cells = jnp.unique(q_cells, size=size, fill_value=n_cells)
    n_used = jnp.sum(cells < n_cells, dtype=jnp.int32)
    row = jnp.zeros(n_cells, jnp.int32)
    row = row.at[cells].set(jnp.arange(size, dtype=jnp.int32), mode="drop")
    return jnp.minimum(cells, n_cells - 1), row, n_used


def _hit_cell_field(q_cells, tables, context, reference, rec_k, cell, rank, scale, basis, grid,
                    width):  # fmt: skip
    """:func:`_step_field`'s field in the cells ``q_cells`` alone (:class:`_CellRows`).  The
    order term queries the hits' cells only, a few hundred of them: fitting every cell's
    block, step after step, was most of the shape terms' time."""
    n_cells = tables[2].shape[0]
    cells, row, n_used = _query_rows(q_cells, n_cells)
    zero_after_hit = getattr(reference, "zero_after_hit", False)
    if reference is not None:
        ref = reference.fit(tables, scale, context)
        x, v, valid, value = tables
        if isinstance(ref, ensemble_device.flight.Flight):
            # once per slot of the blocks in use, not over every cell's table
            pool = cell_fit.parse(basis).pool
            nbr, exists = cell_neighbourhood(grid, pool)
            used = jnp.zeros(n_cells + 1, bool).at[jnp.where(exists[cells], nbr[cells], n_cells)]
            used = used.set(True)[:n_cells]
            c = jnp.minimum(cell, n_cells - 1)
            active = (cell < n_cells) & used[c] & (rank < valid.shape[1])
            dt = ref.surface.dt
            start = rec_k.x + dt * rec_k.v[:, : rec_k.x.shape[1]]
            ids = ensemble_device.cell_nodes(rec_k.x, rec_k.alive, grid, valid.shape[1])[0]
            predicted = ref.value(start, rec_k.v, dt, active)[ids]
            predicted = jnp.where(valid.reshape(valid.shape + (1,) * (value.ndim - 2)),
                                  predicted, 0.0)  # fmt: skip
        else:
            predicted = ref(x, v)
        tables, reference = (x, v, valid, value - predicted), ref
    field = _field_rows(cells, n_used, tables, context, scale, basis, grid, width)
    if reference is not None:
        field = ensemble_device._ResidualField(field, reference, zero_after_hit)
    return _CellRows(field, row)


def _step_field(rec_k, lam_k, setup, scale, q_cells=None):
    """The virtual pull-back's value field of one step (``ensemble_device._substep``'s: the
    split per-cell fit of :data:`ensemble_backward.VIRTUAL_BASIS` to ``lam_k`` with the slots'
    nearest surface normals): ``(field, basis, normals f64[N, 3], (ids, cell, rank, count),
    rate f64[C])`` with ``rate`` each cell's attempts per particle over its majorant."""
    grid, mesh, faces = setup["map"]["grid"], setup["map"]["mesh"], setup["map"]["faces"]
    dim = rec_k.x.shape[1]
    basis = ensemble_backward.VIRTUAL_BASIS
    diffuse = tuple(f for f in range(2 * dim) if faces.bcs[f] is boundary.BC.DIFFUSE)
    normals = mesh_geometry.nearest_normal(rec_k.x, grid, mesh, diffuse, 1.0)
    normals = normals.astype(jnp.float64)
    ids, valid, cell, rank, count = ensemble_device.cell_nodes(
        rec_k.x, rec_k.alive, grid, setup["npc_max"]
    )
    # Keep the original population for rates, partner draws and cell normals.
    # Exclude next-move hits only from the regression, as in _substep.
    dist = setup.get("wall_hit_dist")
    if dist is not None:
        normals = normals.astype(jnp.float32).astype(jnp.float64)
    context = ensemble_device._split_context(normals, ids, valid, basis)
    if dist is not None:
        region, _, _ = ensemble_device.mapped_crossing(
            rec_k.x,
            rec_k.v,
            normals,
            dist.astype(jnp.float64),
            setup["map"]["dt"],
            setup.get("wall_hit_circle"),
        )
        valid = valid & ~region[ids]
    tables = (rec_k.x[ids], rec_k.v[ids], valid, lam_k[ids])
    reference = setup.get("wall_reference")
    if isinstance(reference, ensemble_device.flight.Index):
        reference = reference.bind(setup["wall_hit_circle"])
    # The same residual fit must price the partner before and after scattering.
    # wall_value handles the immediate hit separately at the outgoing velocity.
    if q_cells is not None and cell_fit.is_cell(basis):
        field = _hit_cell_field(
            q_cells, tables, context, reference, rec_k, cell, rank, scale, basis, grid,
            setup.get("width"),
        )  # fmt: skip
    else:
        field = ensemble_device._field(
            tables, scale, basis, grid, context, reference=reference
        )
    n_att = attempts_per_cell(rec_k.pairs, rec_k.x.shape[0])
    per_particle = jnp.where(count > 0, 2.0 * n_att / jnp.maximum(count, 1), 0.0)
    return field, basis, normals, (ids, cell, rank, count), per_particle / rec_k.sigma


TRACE_SOURCES = ("trace_stay", "trace_local", "trace_arrival")


def departure_weight(volume, dx, transverse, sigma_dt):
    """Ramp from zero to one as thermal travel spans half to all of a cut cell's gas depth,
    the gas volume over the area ``dx transverse`` of the cell face the wall faces, for a cell
    of extent ``dx`` along the wall normal's largest component.  On square cells ``transverse``
    is ``grid.transverse`` in 2-D and ``dx`` in 3-D (:func:`arrival_gate` for any cell).
    """
    depth = volume / (dx * transverse)
    ratio = sigma_dt / jnp.where(depth > 0, depth, 1.0)
    return jnp.where((depth > 0) & (depth < dx), jnp.clip(2 * ratio - 1, 0, 1), 0.0)


def arrival_gate(events, survivors, rec_k, setup):
    """``f64[N]`` in ``[0, 1]``: how far a hit slot's own collision increment is to be replaced
    by the wall point's in the along-flight slope (``"trace_arrival"``).

    A particle re-emitted by a diffuse wall in a cell whose gas layer is thinner than one
    step's thermal travel leaves that cell before it collides, so the increment stored at
    its post-move state says little about the collisions of a hit displaced along the wall
    normal.  The weight is :func:`departure_weight` of the impact cell at the wall's thermal
    speed; zero for a wall that is not fully diffuse, for a slot with more than one hit in the
    step, and unless both the impact and the arrival cell hold at least two particles."""
    model = setup["map"]
    grid, wall = model["grid"], model["wall"]
    dim = rec_k.x.shape[1]
    split = as_split(events)
    head = split.head
    bounces = particle_sum(
        (head.face >= 0).astype(jnp.int32), (split.tail.face >= 0).astype(jnp.int32), split.slot
    )
    volume = cell_volume(grid)
    n_cells = volume.shape[0]
    here = collision_cell(rec_k.x, grid)
    count = jnp.zeros(n_cells, jnp.int32).at[here].add(rec_k.alive, mode="drop")
    here = jnp.minimum(here, n_cells - 1)
    origin = jnp.minimum(collision_cell(head.x_hit[0], grid), n_cells - 1)
    dx = spacing(grid)
    across = dx[jnp.argmax(jnp.abs(head.normal[0][:, :dim]), axis=1)]
    # the face's other extent(s): volume / (across * width) is the volume per face area
    width = jnp.prod(dx) * grid.transverse / across**2
    travel = model["dt"] * thermal_speed(wall.temp[2 * dim].reshape(-1)[0], model["mass"])
    weight = departure_weight(volume[origin], across, width, travel)
    ok = (
        (head.face[0] >= 2 * dim)
        & survivors
        & (bounces == 1)
        & (count[origin] >= 2)
        & (count[here] >= 2)
        & (wall.acc[2 * dim] == 1.0)
    )
    return jnp.where(ok, weight, 0.0)


def _partner_ids(ids, c, count, rank, other, key, p):
    """Exclude the tagged slot only if it belongs to the sampled population."""
    cnt = jnp.maximum(count[c], 2)[:, None]
    size = cnt - (~other[:, None]).astype(cnt.dtype)
    u = jax.random.randint(key, (len(c), p), 0, size)
    col = jnp.where(other[:, None], u, (rank[:, None] + 1 + u) % cnt)
    return ids[c[:, None], col].reshape(-1)


def order_jump_wall(  # noqa: PLR0915 -- share the field and sampling law with the two probes
    events, survivors, rec_k, lam_k, setup, scale, chunk, species, cot_momentum, key, *, probe=None,
):  # fmt: skip
    """:func:`order_jump` with the collision increment evaluated at the hit point from the
    value field the forward implies there (:func:`wall_value`), and that increment at the
    re-emitted velocity: ``(J f64[N], c_out f64[N], hit bool[N])``, zero off the hits.

    The slip compares the step's collision as the incoming particle ``(x_w, v_in)`` with that
    as the re-emitted one ``(x_w, v_out)``, both at the wall.  At the wall the forward makes
    the approaching state's value that of its re-emission plus the hit's tally (the hit is
    immediate), so one field -- the leaving side's -- holds both; :func:`order_jump` fits the
    backward's per-slot increments on each side separately instead, two fits whose offset at
    ``v . n = 0`` survives the hit weight ``1 / (|v_n| dt)`` (2026-12-01: most of the term
    at M 3 Kn 0.2, scratch/fitgate/order_closure.py).  ``c(v) = dt L* lam`` is the virtual
    pull-back's own -- its per-cell split field (:data:`ensemble_backward.VIRTUAL_BASIS`,
    the slots' nearest surface normals) fitted to ``lam_k``, :data:`ORDER_PARTNERS`
    partners of the post-move cell, its attempts per particle over its majorant -- with
    common partner and scattering draws for ``v_in`` and ``v_out``.  ``cot_momentum``
    (``n_surf, 3``) are the objective's momentum weights of the next move's tallies (a hit's
    reward is linear in its momentum transfer), ``species`` the collisions'
    :class:`jax_dsmc.collide.vss.SpeciesParams`.

    Experimental probe mode returns the outgoing increment, thermal gate and
    crossing mask instead. "impact" evaluates the immediate wall law in the
    impact cell. "endpoint" evaluates the next-move map in the arrival cell.
    The ordinary wall jump and its use by other estimators stay unchanged."""
    dim = rec_k.x.shape[1]
    split = as_split(events)
    head = split.head
    body = (head.face[0] >= 2 * dim) & survivors
    slots, _lost = lane_slots(body, split.slot.shape[0])
    used = slots >= 0
    q = jnp.where(used, slots, 0)
    n = head.normal[0][q]
    x_w = head.x_hit[0][q]
    cot = cot_momentum[jnp.minimum(head.face[0][q], cot_momentum.shape[0] - 1)]
    n_slots = rec_k.x.shape[0]
    # the cells the field is queried in: the arrival cells (and the impact cells of a probe)
    grid = setup["map"]["grid"]
    arrival = jnp.minimum(collision_cell(rec_k.x[q], grid), num_cells(grid) - 1)
    q_cells = arrival
    if probe:
        q_cells = jnp.concatenate((arrival, jnp.minimum(collision_cell(x_w, grid),
                                                        num_cells(grid) - 1)))  # fmt: skip
    field, basis, normals, (ids, cell, rank, count), rate = _step_field(
        rec_k, lam_k, setup, scale, q_cells
    )
    c = jnp.minimum(cell[q], count.shape[0] - 1)
    if probe:
        model = setup["map"]
        grid = model["grid"]
        if dim != 2 or setup.get("wall_hit_dist") is None or not grid.volume.shape[0]:
            raise ValueError("departure needs a mapped 2D cut-cell run")
        origin = collision_cell(x_w, grid)
        cross = origin != c
        if probe in ("impact", "impact_all"):
            c = origin
    weight = jnp.where(count[c] >= 2, rate[c], 0.0)
    k_j, k_chi, k_eps, k_in, k_out = jax.random.split(key, 5)
    n_q, p = q.shape[0], ORDER_PARTNERS
    other = cross if probe in ("impact", "impact_all") else jnp.zeros_like(c, dtype=bool)
    j = _partner_ids(ids, c, count, rank[q], other, k_j, p)
    at = c
    if isinstance(field, _CellRows):
        field, at = field.field, field.row[c]
    at_r = jnp.repeat(at, p)
    on = functools.partial(_field_value, field, basis, scale, chunk)
    value = (functools.partial(on, at_r), functools.partial(on, at))
    x_j, v_j, normal_j = rec_k.x[j], rec_k.v[j], normals[j]
    # Map partners before and after scattering. The tagged state is
    # normally priced at the wall, except in the endpoint probe.
    partner_value = value[0]
    dist = setup.get("wall_hit_dist")
    if dist is not None:
        model = setup["map"]
        hit = ensemble_device.HitMap(
            None,
            cot_momentum[2 * dim],
            model["dt"],
            model["wall"],
            model["mass"],
            circle=setup.get("wall_hit_circle"),
        )

        def partner_value(x, v, normal):
            return ensemble_device.mapped_query(
                field,
                at_r,
                x,
                v,
                normal,
                scale,
                0,
                basis,
                chunk,
                None,
                (dist if dist.shape[0] == 1 else dist[j]).astype(jnp.float64),
                hit,
                jax.random.fold_in(key, 731),
            )

    partner = (
        x_j, v_j, normal_j, partner_value(x=x_j, v=v_j, normal=normal_j),
        jax.random.uniform(k_chi, (n_q * p,)), jax.random.uniform(k_eps, (n_q * p,)), species,
    )  # fmt: skip
    inc = functools.partial(
        _wall_increment, x_w=x_w, n=n, cot=cot, partner=partner, value=value,
        partner_value=partner_value,
        wall=setup["map"]["wall"], mass=setup["map"]["mass"], weight=weight,
    )  # fmt: skip
    if probe:
        # Use the same draws, partner map and wall model as the original query.
        # For the endpoint the tagged post-scatter state can fly into the wall
        # on its next move, just like a partner. Do not force an immediate hit.
        if probe == "endpoint":

            def endpoint(x, v, normal, rng, query, wall, mass, cot):
                rep = x.shape[0] // n_q
                return ensemble_device.mapped_query(
                    field,
                    jnp.repeat(at, rep),
                    x,
                    v,
                    normal,
                    scale,
                    0,
                    basis,
                    chunk,
                    None,
                    jnp.repeat(dist[q].astype(jnp.float64), rep),
                    hit,
                    rng,
                )

            source = inc(
                head.v_out[0][q], k_out, x_w=rec_k.x[q], n=normals[q], tagged_value=endpoint
            )
        elif probe in ("impact", "impact_all"):
            source = inc(head.v_out[0][q], k_out)
        else:
            raise ValueError(probe)
        temp = model["wall"].temp[2 * dim].reshape(-1)[0]
        travel = model["dt"] * thermal_speed(temp, model["mass"])
        gate = departure_weight(grid.volume[origin], spacing(grid)[0], grid.transverse, travel)
        # Only single bounces. Skip unpopulated cells and partial accommodation.
        bounces = particle_sum(
            (head.face >= 0).astype(jnp.int32), (split.tail.face >= 0).astype(jnp.int32), split.slot
        )
        valid = (
            used
            & (cross | (probe == "impact_all"))
            & (count[origin] >= 2)
            & (count[cell[q]] >= 2)
            & (model["wall"].acc[2 * dim] == 1.0)
            & (bounces[q] == 1)
        )
        target = jnp.where(valid, slots, n_slots)

        def scatter(y):
            return jnp.zeros(n_slots).at[target].set(y, mode="drop")

        # A stayer is in its own impact population. For that subset the
        # virtual wall source and the impact source use identical draws.
        if probe == "impact_all":
            return scatter(source), scatter(gate), scatter(jnp.where(cross, 0., gate))
        return scatter(source), scatter(gate), scatter(jnp.ones_like(gate))
    c_in = inc(head.v_in[0][q], k_in)
    c_out = inc(head.v_out[0][q], k_out)
    target = jnp.where(used, slots, n_slots)
    zeros = jnp.zeros(n_slots)
    jump = zeros.at[target].set(jnp.where(used, c_in - c_out, 0.0), mode="drop")
    c_hit = zeros.at[target].set(jnp.where(used, c_out, 0.0), mode="drop")
    hit = jnp.zeros(n_slots, bool).at[target].set(used, mode="drop")
    return jump, c_hit, hit


def membership_cotangent(events, survivors, rec_k, coll_k, direction, grid, npc_max, scale, chunk,
                         band):  # fmt: skip
    """``f64[N, D]``: the cotangent on the hit slots' post-move positions of their cell
    membership.  The step's collisions are drawn per cell from the post-move positions, so
    the value at the post-move state jumps across a cell face by the difference of the
    step's collision effect, ``c_B - c_A`` with ``c = dt L* lambda`` (the backward's per-slot
    increment ``coll_k``, fitted in the query's own cell -- :data:`ORDER_FIT` -- at the
    hit's post-move state, one-sided on its last normal ``direction``): ``A`` the particle's
    cell, ``B`` the neighbour across the face.  Smoothed over a band of ``band`` cells about
    each face, the jump's derivative is ``+-(c_B - c_A) / (band dx)`` along the face normal
    for the slots within ``band / 2`` of it.  The fits of ``grad lambda`` see nothing of it:
    within a cell the step's collisions do not depend on position, and a per-cell fit has
    no node across the face (a pooled one smears it into its slope, so for those variants
    part of it may already be in ``pathwise_x``).  Later steps' crossings are not jumps of
    the current value: they shift the particle's residence time per cell continuously and
    are in the fitted slope.  Only the slots with a body event (the post-move states that
    depend on the geometry); a face into the body or out of the box is skipped."""
    dim = rec_k.x.shape[1]
    slots, _lost = _body_hit_slots(events, survivors, dim)
    used = slots >= 0
    q = jnp.where(used, slots, 0)
    x, v, nrm = rec_k.x[q], rec_k.v[q], direction[q]
    fit = {"npc_max": npc_max, "scale": scale, "chunk": chunk, **ORDER_FIT}
    query = functools.partial(
        ensemble_device.value_query, rec_k.x, rec_k.v, rec_k.alive, coll_k.astype(jnp.float64),
        grid, direction=nrm, **fit,
    )  # fmt: skip
    c_here = query(x, v)
    dx = spacing(grid)
    n_axis = jnp.asarray(grid.n)
    rel = (x - grid.lo) / dx
    i = jnp.clip(jnp.floor(rel), 0, n_axis - 1)
    frac = rel - i
    volume = grid.volume
    cot = jnp.zeros_like(x)
    for a in range(dim):
        for side, sign in ((0, -1.0), (1, 1.0)):
            dist = frac[:, a] if side == 0 else 1.0 - frac[:, a]
            neighbour = i[:, a] + sign
            face = grid.lo[a] + (i[:, a] + side) * dx[a]
            across = x.at[:, a].set(face + sign * 1e-6 * dx[a])
            ok = used & (dist < 0.5 * band) & (neighbour >= 0) & (neighbour <= n_axis[a] - 1)
            if volume.shape[0]:
                ok = ok & (
                    volume[jnp.minimum(collision_cell(across, grid), volume.shape[0] - 1)] > 0
                )
            c_across = query(across, v)
            cot = cot.at[:, a].add(jnp.where(ok, sign * (c_across - c_here) / (band * dx[a]), 0.0))
    n_slots = rec_k.x.shape[0]
    target = jnp.where(used, slots, n_slots)
    return jnp.zeros_like(rec_k.x).at[target].set(cot, mode="drop")


def _gradient_step(  # noqa: PLR0912, PLR0915 -- one step's cotangents, kept in one place
    carry,
    xs,
    geom,
    setup,
    fits,
    tally_cotangent,
    timing_jump,
    timing_band,
    silhouette_band,
    reward,
    hit_fits,
    membership_band=0.0,
    order_form="fit",
    species=None,
):
    """One step of the shape VJP (module-level ``scan`` body).  ``fits`` is a tuple of
    ``grad lambda`` estimators (the fit settings plus ``"along"``); the per-estimator
    carries ``g_x``, ``g_v``, ``g_sil`` are tuples over it, the rest is shared.  With
    ``order_form`` ``"wall"`` or ``"guard"`` (:data:`ORDER_FORMS`) ``g_order`` is the pair
    (that form, plain fitted form)."""
    x, v, alive, g_x, g_v, g_tally, g_score, g_time, g_sil, g_order, g_mem, err = carry
    rec_k, lam_k, step, r_k, tally_weight, lam_timing_k, klass_k, coll_k, wall_weight, ref, dist = xs  # fmt: skip
    reward, timing_jump = _weighted(reward, setup), _weighted(timing_jump, setup)
    key = key_for(setup["base_key"], step, STAGE_MOVE)
    f = functools.partial(wall_map, x=x, v=v, alive=alive, key=key, **setup["map"])
    _floats, vjp, primal = jax.vjp(functools.partial(_inexact_outputs, f), geom, has_aux=True)
    x_post, v_post, alive_post, _logp, _tallies, events = primal
    dim = x.shape[1]
    survivors = alive & rec_k.alive & (rec_k.born_face < 0)
    err = jnp.maximum(
        err, _mismatch(x_post, v_post, alive, alive_post, rec_k, survivors, setup["map"]["grid"])
    )
    # value gradients at the post-move state (the record's), on survivors only, from the
    # one-sided fit over the nodes on the hit particle's side of its last surface, of the
    # particle's own class (a body hit ahead or not).  `hit_fits`: only where the post-move
    # state depends on the geometry -- with epsilon = 0 that is the slots with a body
    # event this step; every other slot's cotangent multiplies an exact zero in the VJP
    queries = None
    if hit_fits:
        queries, lost = _body_hit_slots(events, survivors, dim)
        err = jnp.maximum(err, jnp.where(lost > 0, 1.0, 0.0))
    direction = _last_normal(events)
    zeros = _zero_cotangent(primal)
    wall_order = coll_k is not None and order_form != "fit"
    if wall_order:
        if tally_cotangent is None:
            raise ValueError("this order_form needs the tally cotangent (a per-hit reward)")
        fit0 = fits[0]
        jump_w, c_hit_w, hit_w = order_jump_wall(
            events, survivors, rec_k, lam_k,
            {**setup, "npc_max": fit0["npc_max"], "wall_reference": ref, "wall_hit_dist": dist},
            fit0["scale"], fit0["chunk"], species, wall_weight * tally_cotangent.momentum,
            jax.random.fold_in(key, 0x0DE5),
        )  # fmt: skip
    depart = any(f["along"] in ("departure", "departure_full", "departure_replace") for f in fits)
    trace_wall = any(f["along"] in ("trace_stay", "trace_local") for f in fits)
    if any(f["along"] == "trace_arrival" for f in fits):
        if not wall_order or dist is None:
            raise ValueError("trace_arrival needs the wall order form and mapped wall partners")
        thin = arrival_gate(events, survivors, rec_k, setup)
    if depart or trace_wall:
        if not wall_order:
            raise ValueError("departure needs wall order")

        def probe(which):
            return order_jump_wall(
                events,
                survivors,
                rec_k,
                lam_k,
                {**setup, "npc_max": fit0["npc_max"], "wall_reference": ref, "wall_hit_dist": dist},
                fit0["scale"],
                fit0["chunk"],
                species,
                wall_weight * tally_cotangent.momentum,
                jax.random.fold_in(key, 0x0DE5),
                probe=which,
            )

        if depart:
            impact, gate, active = probe("impact")
            endpoint, _, _ = probe("endpoint")
        if trace_wall:
            local, thin_all, stay = probe("impact_all")
    cotangents = []
    projection = direction
    if any(fit["endpoint"] for fit in fits):
        mesh = with_geometry(setup["map"]["mesh"], jax.lax.stop_gradient(geom))
        end = _frame_normal(rec_k.x, setup["map"]["grid"], mesh)
        projection = endpoint_direction(direction, end, rec_k.v)
    # estimators that differ in the along-flight treatment only share their fit
    fitted_x = {}
    keys = []
    for fit in fits:
        key_fit = tuple(fit[name] for name in FIT_KEYS)
        keys.append(key_fit)
        if key_fit in fitted_x:
            gx, gv = fitted_x[key_fit]
        elif fit["frame"]:
            settings = _fit_settings(fit)
            if fit["frame_basis"]:
                settings["basis"] = fit["frame_basis"]
            gradients = frame_gradients
            if fit["flight"]:
                ahead = ensemble_device.flight.Flight(setup["slope_surface"], ref.step, True)
                gradients = functools.partial(flight_frame_gradients, ahead)
            gx, gv, lost_f = gradients(
                rec_k.x, rec_k.v, rec_k.alive, lam_k, setup["map"]["grid"],
                with_geometry(setup["map"]["mesh"], jax.lax.stop_gradient(geom)),
                compact=setup.get("compact_frame", False), width=setup.get("width"),
                direction=direction, klass=klass_k, queries=queries, **settings,
            )  # fmt: skip
            err = jnp.maximum(err, lost_f)
        else:
            gx, gv = node_gradients(
                rec_k.x,
                rec_k.v,
                rec_k.alive,
                lam_k,
                setup["map"]["grid"],
                direction=direction,
                klass=klass_k,
                queries=queries,
                **_fit_settings(fit),
            )
        fitted_x[key_fit] = (gx, gv)
        if fit["along"]:
            # v . grad_x V = -T - L* V: the collision increment dt L* lam over dt
            t_k = lam_timing_k if coll_k is None else lam_timing_k + coll_k / setup["map"]["dt"]
            # diagnostic modes (2026-11-02, pathwise_x split): "free" keeps only the timing
            # part T, "perp" drops the along-flight component altogether
            if fit["along"] == "free":
                t_k = lam_timing_k
            elif fit["along"] == "perp":
                t_k = jnp.zeros_like(lam_timing_k)
            elif fit["along"] in ("departure", "departure_full", "departure_replace"):
                ref_source = coll_k if fit["along"] == "departure_replace" else endpoint
                factor = active if fit["along"] == "departure_full" else gate
                delta = jnp.where(factor > 0, factor * (impact - ref_source), 0.0)
                t_k += delta / setup["map"]["dt"]
            elif fit["along"] in TRACE_SOURCES:
                if fit["along"] == "trace_arrival":
                    source, factor = c_hit_w, thin
                else:
                    source, factor = local, stay if fit["along"] == "trace_stay" else thin_all
                t_k += jnp.where(factor > 0, factor * (source - coll_k), 0.) / setup["map"]["dt"]
            elif fit["along"] == "wall":
                # the hit slots' L* V from the wall form's field (order_jump_wall's c_out)
                if not wall_order:
                    raise ValueError('along "wall" needs order_form="wall"')
                t_k = lam_timing_k + jnp.where(hit_w, c_hit_w, coll_k) / setup["map"]["dt"]
            elif fit["along"] == "split_wall":
                if not wall_order:
                    raise ValueError('along "split_wall" needs order_form="wall"')
                t_k = lam_timing_k + jnp.where(hit_w, c_hit_w, coll_k) / setup["map"]["dt"]
            if fit["along"] in ("split", "split_wall"):
                # the normal slope from the forward's split of a normal shift (wall_split);
                # "split": the backward's own increment (exact at the hit under a hit map),
                # "split_wall": the order term's wall-point increment
                gx = wall_split(gx, rec_k.v, projection if fit["endpoint"] else direction, t_k)
            else:
                gx = along_flight(gx, rec_k.v, t_k)
        gx = jnp.where(survivors[:, None], gx, 0.0)
        gv = jnp.where(survivors[:, None], gv, 0.0)
        cotangents.append((gx, zeros[1], zeros[2], zeros[3], zeros[4], zeros[5]))
    # grad_v is the fit's alone: one pull-back per distinct fit
    distinct = list(fitted_x)
    for key_fit in distinct:
        gv = jnp.where(survivors[:, None], fitted_x[key_fit][1], 0.0)
        cotangents.append((zeros[0], gv, zeros[2], zeros[3], zeros[4], zeros[5]))
    split = as_split(events)
    rewards = _masked(_as_event_array(r_k, events), survivors, split.slot)
    to_go = _to_go(jnp.where(survivors, lam_k, 0.0), rewards, split.slot)
    # --- score: the move's log-probability and the diffuse normals ---
    # with a tally cotangent the hit's own reward is pathwise through the traced sample
    # (`wall_adjoint._element_events`), so the normal score carries the value-to-go
    # AFTER the hit; without one the reward's whole dependence is in the score
    score_weight = to_go.pre if tally_cotangent is None else to_go.post
    scored = functools.partial(
        normal_score,
        wall=setup["map"]["wall"],
        mesh=setup["map"]["mesh"],
        mass=setup["map"]["mass"],
        dim=dim,
    )
    cot_events = _cotangent_field(
        events,
        "normal",
        EventArray(scored(split.head, score_weight.head), scored(split.tail, score_weight.tail)),
    )
    cotangents.append((zeros[0], zeros[1], zeros[2], to_go.start, zeros[4], cot_events))
    # --- pathwise: the objective's tally weights ---
    if tally_cotangent is not None:
        cot_tally = zeros[4]._replace(
            momentum=tally_weight * tally_cotangent.momentum,
            energy=tally_weight * tally_cotangent.energy,
            heat=tally_weight * tally_cotangent.heat,
        )
        cotangents.append((zeros[0], zeros[1], zeros[2], zeros[3], cot_tally, zeros[5]))
    if timing_jump is not None:
        jump = _masked(_per_part(timing_jump, events, rec_k, step), survivors, split.slot)
        dt_ = setup["map"]["dt"]
        cot_time = _cotangent_field(
            events,
            "time",
            EventArray(
                timing_cotangent(split.head, jump.head, dt_, timing_band),
                timing_cotangent(split.tail, jump.tail, dt_, timing_band),
            ),
        )
        cotangents.append((zeros[0], zeros[1], zeros[2], zeros[3], zeros[4], cot_time))
    if coll_k is not None:
        # the collisional part of the hit-step dependence (order_jump), whole-step band:
        # the hit times of a stationary flow are uniform within the step
        fit0 = fits[0]
        fitted = functools.partial(
            order_jump, events, survivors, rec_k, coll_k, setup["map"]["grid"],
            fit0["npc_max"], fit0["scale"], fit0["chunk"],
        )  # fmt: skip
        jumps = [fitted()]
        if wall_order:
            jumps.insert(0, fitted(**ORDER_GUARD) if order_form == "guard" else jump_w)
        for jump_o in jumps:
            # timing_cotangent takes the objective's loss (before - after) when the hit slips
            head_o = timing_cotangent(split.head, -jump_o[None, :], setup["map"]["dt"], 1.0)
            head_o = jnp.where(split.head.face >= 2 * dim, head_o, 0.0)
            cot_order = _cotangent_field(
                events, "time", EventArray(head_o, jnp.zeros_like(split.tail.time))
            )
            cotangents.append((zeros[0], zeros[1], zeros[2], zeros[3], zeros[4], cot_order))
    membership = coll_k is not None and membership_band > 0.0
    if membership:
        fit0 = fits[0]
        cot_mem = membership_cotangent(
            events, survivors, rec_k, coll_k, direction, setup["map"]["grid"],
            fit0["npc_max"], fit0["scale"], fit0["chunk"], membership_band,
        )  # fmt: skip
        cot_mem = jnp.where(survivors[:, None], cot_mem, 0.0)
        cotangents.append((cot_mem, zeros[1], zeros[2], zeros[3], zeros[4], zeros[5]))
    pulled = _pullbacks(vjp, cotangents)
    n_fit = len(fits) + len(distinct)
    g_x = tuple(jax.tree.map(jnp.add, g, d) for g, d in zip(g_x, pulled[: len(fits)], strict=True))
    of_fit = [pulled[len(fits) + distinct.index(key_fit)] for key_fit in keys]
    g_v = tuple(jax.tree.map(jnp.add, g, d) for g, d in zip(g_v, of_fit, strict=True))
    g_score = jax.tree.map(jnp.add, g_score, pulled[n_fit])
    rest = pulled[n_fit + 1 :]
    if tally_cotangent is not None:
        g_tally = jax.tree.map(jnp.add, g_tally, rest.pop(0))
    if timing_jump is not None:
        g_time = jax.tree.map(jnp.add, g_time, rest.pop(0))
    if wall_order:
        g_order = tuple(jax.tree.map(jnp.add, g, rest.pop(0)) for g in g_order)
    elif coll_k is not None:
        g_order = jax.tree.map(jnp.add, g_order, rest.pop(0))
    if membership:
        g_mem = jax.tree.map(jnp.add, g_mem, rest.pop(0))
    if silhouette_band > 0.0:
        mesh_g = with_geometry(setup["map"]["mesh"], geom)
        # the band's geometry once per step; only the virtual outcome's value is per estimator
        geo = silhouette_geometry(
            mesh_g.body, x, v, survivors, events, rec_k, step, jax.random.fold_in(key, 7919),
            setup["map"], silhouette_band, reward,
        )  # fmt: skip
        sil = []
        done = {}
        for fit, g in zip(fits, g_sil, strict=True):
            settings = _fit_settings(fit)
            key_sil = tuple(settings[name] for name in ("pool", "k", "basis", "halfspace"))
            if fit["realised"]:
                key_sil = "realised"
            if key_sil not in done:
                if fit["realised"]:
                    c_sil, x_star = silhouette_realised(geo, to_go, silhouette_band)
                else:
                    c_sil, x_star = silhouette_cotangent(
                        geo, to_go, rec_k, lam_k, setup["map"], settings, silhouette_band,
                        setup.get("width"),
                    )  # fmt: skip
                phi = functools.partial(_phi_at, ls=mesh_g.body, x_star=x_star)
                (done[key_sil],) = jax.vjp(phi, geom)[1](c_sil)
            sil.append(jax.tree.map(jnp.add, g, done[key_sil]))
        g_sil = tuple(sil)
    hit_tail = (split.tail.face >= 2 * dim) & _tail_of(survivors, split.slot)[None, :]
    n_hits = jnp.sum((split.head.face >= 2 * dim) & survivors[None, :], dtype=jnp.int32)
    n_hits = n_hits + jnp.sum(hit_tail, dtype=jnp.int32)
    return (
        rec_k.x,
        step_v_post(rec_k),
        rec_k.alive,
        g_x,
        g_v,
        g_tally,
        g_score,
        g_time,
        g_sil,
        g_order,
        g_mem,
        err,
    ), n_hits


FIT_KEYS = ("pool", "k", "halfspace", "basis", "frame", "frame_basis", "flight")
"""The entries of an estimator that fix its fitted gradients."""


def _fit_settings(fit):
    """The :func:`ensemble_device.node_gradients` / ``value_query`` keywords of an
    estimator entry, excluding the projection and frame-only settings."""
    return {
        name: value for name, value in fit.items()
        if name not in ("along", "frame", "endpoint", "frame_basis", "flight", "realised")
    }


def _setup(
    base_key, grid, faces, wall, mass, dt, mesh, epsilon, acc_delta, static, reward_weight=None
):
    return {
        "base_key": base_key,
        "reward_weight": reward_weight,
        "map": {
            "grid": grid,
            "faces": faces,
            "wall": wall,
            "mass": mass,
            "dt": dt,
            "mesh": mesh,
            "epsilon": epsilon,
            "acc_delta": acc_delta,
            "max_bounces": static.K_bounce,
            "tracker": static.tracker,
            "max_walk": static.K_walk,
            "lane_size": static.lane_size,
        },
    }


def _step_alone(xs_k, pre, body, zeros):
    """One step of the shape VJP's ``body`` from its own pre-move state ``pre`` with zero
    accumulators: the step's contributions (the carry less the state) and its hit count."""
    carry, hits = body((*pre, *zeros), xs_k)
    return carry[3:], hits


def _batched_chunk(carry, c, body, xs, size):
    """``scan`` body of :func:`_batched_scan`: chunk ``c`` of ``size`` steps through
    ``vmap``."""
    xs_c = jax.tree.map(lambda a: lax.dynamic_slice_in_dim(a, c * size, size), xs)
    x, v, alive, *acc = carry
    rec = xs_c[0]
    x_post, v_post, alive_post = rec.x, jax.vmap(step_v_post)(rec), rec.alive
    pre = tuple(
        jnp.concatenate((a[None], b[:-1]))
        for a, b in ((x, x_post), (v, v_post), (alive, alive_post))
    )
    zeros = jax.tree.map(jnp.zeros_like, tuple(acc))
    batched = jax.vmap(
        functools.partial(_step_alone, body=body, zeros=zeros), axis_name=step_axis.STEPS
    )
    parts, hits = batched(xs_c, pre)
    *sums, err = acc
    *steps, errs = parts
    sums = jax.tree.map(lambda a, d: a + jnp.sum(d, axis=0), tuple(sums), tuple(steps))
    err = jnp.maximum(err, jnp.max(errs))
    return (x_post[-1], v_post[-1], alive_post[-1], *sums, err), hits


def _batched_scan(body, init, xs, batch):
    """``lax.scan(body, init, xs)`` of the shape VJP with ``batch`` steps at a time (the
    largest divisor of the step count up to it).  The steps are independent: a step's
    pre-move state is the previous step's recorded post-move state (the scan carries
    nothing else but sums), so a chunk's steps run side by side through ``vmap`` -- one
    kernel launch for ``batch`` steps' work.  The per-step replay and pull-back are
    hundreds of small kernels and data-dependent conditionals (each a device-to-host
    sync on GPU); batched, each conditional is taken once for the chunk, on its predicate
    reduced over the steps (:mod:`jax_dsmc.step_axis`).  Sums differ from the sequential
    scan's in their order only."""
    m = jax.tree.leaves(xs[0])[0].shape[0]
    b = max(d for d in range(1, min(batch, m) + 1) if m % d == 0)
    chunk = functools.partial(_batched_chunk, body=body, xs=xs, size=b)
    carry, hits = lax.scan(chunk, init, jnp.arange(m // b, dtype=jnp.int32))
    return carry, hits.reshape(m)


@functools.partial(
    jax.jit,
    static_argnames=("faces", "static", "reward", "timing_jump", "timing_band", "patch_tally"),
)
def replay(
    records,
    steps,
    state0,
    base_key,
    grid,
    faces,
    wall,
    mass,
    dt,
    mesh,
    epsilon,
    acc_delta,
    static,
    reward=None,
    timing_jump=None,
    timing_band=0.2,
    reward_weight=None,
    patch_tally=None,
):
    """Traced replay of the captured steps: a :class:`Replay`.

    ``records`` is the stacked :class:`EventRecord`, ``steps`` ``i32[M]`` their absolute
    step indices (the key contract), ``state0`` the pre-move state of the first captured
    step.  ``reward(events, tallies, rec_k, step) -> f64[K, N]`` (module-level, constants
    bound with ``partial``) is the per-hit reward of the objective, already divided by
    its normalization; a survivor's rewards are kept, a newborn's are the source's.
    ``timing_jump`` (as in :func:`gradient`) adds the per-hit timing rewards.
    ``reward_weight`` (``f64[D]``, or any pytree the reward takes, traced) is bound to both as
    ``weight=`` (:func:`_weighted`).  ``patch_tally`` (module-level, a ``partial`` carrying
    ``n_nodes``) sums the survivors' hits onto a node lattice (:attr:`Replay.patch`).
    """
    setup = _setup(
        base_key, grid, faces, wall, mass, dt, mesh, epsilon, acc_delta, static, reward_weight
    )
    body = functools.partial(
        _replay_step,
        geom=geometry(mesh),
        reward=reward,
        timing_jump=timing_jump,
        timing_band=timing_band,
        setup=setup,
        patch_tally=patch_tally,
    )
    init = (state0.x, state0.v, state0.alive, jnp.float64(0.0))
    (_, _, _, err), (r, tallies, hits, tau, patch) = lax.scan(body, init, (records, steps))
    return Replay(r, tallies, err, hits, tau, None if patch_tally is None else patch.sum(axis=0))


def next_move_weights(weights):
    """Collision at step k precedes move k+1. No tally follows the last collision."""
    return jnp.concatenate((weights[1:], jnp.zeros_like(weights[:1])))


@functools.partial(
    jax.jit,
    static_argnames=(
        "faces",
        "static",
        "npc_max",
        "basis",
        "chunk",
        "timing_jump",
        "estimators",
        "silhouette_band",
        "reward",
        "value_class",
        "hit_fits",
        "batch",
        "membership_band",
        "order_form",
        "compact_frame",
        "slope_reach",
        "block_max",
    ),
)
def _gradient(
    records,
    lam,
    steps,
    state0,
    base_key,
    grid,
    faces,
    wall,
    mass,
    dt,
    mesh,
    epsilon,
    acc_delta,
    static,
    scale,
    npc_max,
    hit_reward=None,
    tally_cotangent=None,
    tally_weight=None,
    basis="quadratic_full",
    chunk=4096,
    timing_jump=None,
    timing_band=0.2,
    estimators=((0, 32, False),),
    lam_timing=None,
    silhouette_band=0.0,
    reward=None,
    value_class="none",
    hit_fits=False,
    collision=None,
    batch=1,
    reward_weight=None,
    membership_band=0.0,
    order_form="fit",
    species=None,
    wall_reference=None,
    wall_tally_weight=None,
    wall_hit_dist=None,
    wall_hit_circle=None,
    compact_frame=False,
    slope_reach=0.0,
    block_max=None,
):
    """:func:`gradient` for several ``grad lambda`` estimators ``(pool, k, along)`` at once
    (a tuple of :class:`ShapeTerms`, one per estimator): one wall-map replay and one
    batched pull-back per step serve them all -- only the fits differ.  ``batch > 1``
    evaluates that many steps at once (:func:`_batched_scan`).  ``slope_reach`` (m, ``0`` =
    the backward's) is how far a ``"wf_flight"`` slope looks for the next hit."""
    if value_class not in ("hit_ahead", "none"):
        raise ValueError(value_class)
    if order_form not in ORDER_FORMS:
        raise ValueError(order_form)
    wall_order = collision is not None and order_form != "fit"
    if wall_order and species is None:
        raise ValueError("this order_form needs the species parameters")
    setup = _setup(
        base_key, grid, faces, wall, mass, dt, mesh, epsilon, acc_delta, static, reward_weight
    )
    setup["wall_hit_circle"] = wall_hit_circle
    setup["compact_frame"] = compact_frame
    setup["width"] = block_max
    geom = geometry(mesh)
    fits = tuple(
        {"npc_max": npc_max, "scale": scale, "k": k_e,
         "basis": e[4] if len(e) > 4 else basis, "chunk": chunk,
         "pool": pool, "along": along, "halfspace": e[3] if len(e) > 3 else None,
         "frame": bool(e[5]) if len(e) > 5 else False,
         "endpoint": bool(e[6]) if len(e) > 6 else False,
         "frame_basis": e[7] if len(e) > 7 else None,
         "flight": bool(e[8]) if len(e) > 8 else False,
         "realised": bool(e[9]) if len(e) > 9 else False}
        for e in estimators
        for pool, k_e, along in (e[:3],)
    )  # fmt: skip
    level_flight = isinstance(wall_reference, ensemble_device.flight.Index)
    if any(fit["flight"] for fit in fits) and not level_flight:
        raise ValueError("this estimator needs the level-set flight reference")
    setup["slope_surface"] = wall_hit_circle
    if slope_reach > 0.0 and any(fit["flight"] for fit in fits):
        setup["slope_surface"] = ensemble_device.flight.extended(wall_hit_circle, slope_reach)
    if any(e[2] for e in estimators) and lam_timing is None:
        raise ValueError("an along-flight estimator needs lam_timing")
    body = functools.partial(
        _gradient_step,
        geom=geom,
        setup=setup,
        fits=fits,
        tally_cotangent=tally_cotangent,
        timing_jump=timing_jump,
        timing_band=timing_band,
        silhouette_band=silhouette_band if mesh is not None and mesh.kind == "levelset" else 0.0,
        reward=reward,
        hit_fits=hit_fits,
        membership_band=membership_band,
        order_form=order_form,
        species=species,
    )
    m = lam.shape[0]
    if tally_weight is None:
        tally_weight = jnp.ones(m)
    klass = hit_ahead(records, mesh) if value_class == "hit_ahead" else None
    zero_g = jax.tree.map(jnp.zeros_like, geom)
    per = (zero_g,) * len(fits)
    init = (
        state0.x,
        state0.v,
        state0.alive,
        per,
        per,
        zero_g,
        zero_g,
        zero_g,
        per,
        (zero_g, zero_g) if wall_order else zero_g,
        zero_g,
        jnp.float64(0.0),
    )
    if wall_order and wall_tally_weight is None:
        wall_tally_weight = next_move_weights(tally_weight)
    xs = (records, lam, steps, hit_reward, tally_weight, lam_timing, klass, collision,
          wall_tally_weight, wall_reference, wall_hit_dist)  # fmt: skip
    if batch > 1:
        (_, _, _, g_x, g_v, g_tally, g_score, g_time, g_sil, g_order, g_mem, err), hits = (
            _batched_scan(body, init, xs, batch)
        )
    else:
        (_, _, _, g_x, g_v, g_tally, g_score, g_time, g_sil, g_order, g_mem, err), hits = lax.scan(
            body, init, xs
        )
    return tuple(
        ShapeTerms(
            jax.tree.map(lambda a, b, c: a + b + c, gx, gv, g_tally),
            gx,
            gv,
            g_tally,
            g_score,
            g_time,
            gs,
            err,
            hits,
            None if collision is None else (g_order[0] if wall_order else g_order),
            None if collision is None or membership_band <= 0.0 else g_mem,
            g_order[1] if wall_order else None,
        )
        for gx, gv, gs in zip(g_x, g_v, g_sil, strict=True)
    )


def gradient(
    records,
    lam,
    steps,
    state0,
    base_key,
    grid,
    faces,
    wall,
    mass,
    dt,
    mesh,
    epsilon,
    acc_delta,
    static,
    scale,
    npc_max,
    hit_reward=None,
    tally_cotangent=None,
    tally_weight=None,
    k=32,
    basis="quadratic_full",
    chunk=4096,
    timing_jump=None,
    timing_band=0.2,
    pool=0,
    lam_timing=None,
    silhouette_band=0.0,
    reward=None,
    value_class="none",
    hit_fits=False,
    batch=1,
    reward_weight=None,
):
    """The shape gradient of the captured window: :class:`ShapeTerms` shaped like
    :func:`geometry` ``(mesh)``.  ``silhouette_band > 0`` (a length, level-set bodies
    only) switches on :func:`silhouette_cotangent` with ``reward`` the objective's per-hit
    reward function (as :func:`replay`) for the virtual hits.

    ``lam`` ``f64[M, N]`` is the ensemble backward's adjoint at the post-move states
    (``Backward.lam``), ``hit_reward`` the array the backward was given (``None`` = no hit
    rewards), ``tally_cotangent`` a :class:`SurfaceTallies`-shaped ``dJ/d tally`` (its
    ``hits`` ignored) applied with the per-step factor ``tally_weight`` ``f64[M]`` (the
    window indicator), ``scale``/``npc_max``/``k``/``basis``/``chunk`` the fit settings
    of the backward.  ``timing_jump(events, rec_k, step) -> f64[K, N]`` (module-level)
    switches on the hit-timing band term of width ``timing_band`` (a fraction of ``dt``),
    see :func:`timing_cotangent`.  ``pool`` widens the fit's node set to the ``(2 pool +
    1)^D`` block of cells; ``lam_timing`` ``f64[M, N]`` (the value of the timing rewards of
    :func:`replay`, from a second backward) switches the along-flight component of
    ``grad_x lambda`` to the identity of :func:`along_flight`.

    ``value_class`` stratifies the ``grad lambda`` fits (:func:`node_gradients`):
    ``"none"`` (default) fits from the mixed pool.  ``"hit_ahead"`` is **diagnostic only,
    never a correct estimator**: it fits a particle's value from the particles of its own
    class, class = a body hit at a later captured step -- a property of the particle's
    FUTURE, not of its state.  With ``lambda = P lam_1 + (1 - P) lam_0`` (``P`` the
    probability of a later hit) a fit within the class estimates ``P grad lam_1 + (1 - P)
    grad lam_0`` and drops ``grad P (lam_1 - lam_0)``; restoring it needs ``grad P`` from
    the same local regression, which turns the estimator back into the mixed-pool fit with
    more variance.  Measured: coarse ``cos 2 theta`` +40 %, free-molecular squash +4..20 %
    (2026-10-02/03; docs/math/shape_validation.tex, Finding 1).  Stratification is
    legitimate only by a function of the current state (the one-sided ``v . n`` rule, the
    ``halfspace`` plane), which is what the fits use.

    ``hit_fits=True`` fits ``grad lambda`` only at the slots with a body event in the step
    (:func:`_body_hit_slots`) instead of every slot -- the same gradient (to the last bit)
    at ~1/200 of the fitting work, **valid only for ``epsilon = 0``**: with the regularised
    flight time every particle's post-move state depends on the geometry through the hit
    set, and the restriction would drop those terms.  (``epsilon`` is traced, so this is
    the caller's declaration; ``examples.ensemble_mesh.shape_terms`` runs at 0.)

    ``batch > 1`` evaluates that many captured steps side by side (:func:`_batched_scan`):
    the same terms up to summation order, fewer kernel launches, more memory.
    ``reward_weight`` as :func:`replay`.
    """
    _warn_value_class(value_class)
    (terms,) = _gradient(
        records,
        lam,
        steps,
        state0,
        base_key,
        grid,
        faces,
        wall,
        mass,
        dt,
        mesh,
        epsilon,
        acc_delta,
        static,
        scale,
        npc_max,
        hit_reward=hit_reward,
        tally_cotangent=tally_cotangent,
        tally_weight=tally_weight,
        basis=basis,
        chunk=chunk,
        timing_jump=timing_jump,
        timing_band=timing_band,
        estimators=((pool, k, lam_timing is not None),),
        lam_timing=lam_timing,
        silhouette_band=silhouette_band,
        reward=reward,
        value_class=value_class,
        hit_fits=hit_fits,
        batch=batch,
        reward_weight=reward_weight,
    )
    return terms


def hit_ahead(records, mesh):
    """``bool[M, N]``: does the slot hit the body (a surface id ``>= 2D``) at a captured
    step *after* this one -- the value class of the stratified fit (the reward of that
    hit is in the slot's value; a slot without one carries only what collisions and the
    window edges give it)."""
    dim = records.x.shape[-1]
    del mesh
    walls = records.walls
    if isinstance(walls, RecordEvents):
        head = jnp.any(walls.head.face >= 2 * dim, axis=1)  # (M, N)
        n = head.shape[1]
        # the record's later-pass events folded onto their slots, step by step
        body = (walls.face >= 2 * dim) & (walls.slot >= 0)  # (M, E)
        target = jnp.where(body, walls.slot, n)
        steps = jnp.arange(head.shape[0])[:, None]
        hit = head.at[steps, target].set(True, mode="drop")
    elif isinstance(walls, SplitEvents):
        head = jnp.any(walls.head.face >= 2 * dim, axis=1)  # (M, N)
        tail = jnp.any(walls.tail.face >= 2 * dim, axis=1).astype(jnp.float64)  # (M, B)
        # the lane's hits folded onto their slots, step by step
        folded = jax.vmap(particle_sum)(
            jnp.zeros_like(head, jnp.float64)[:, None], tail[:, None], walls.slot
        )
        hit = head | (folded > 0)
    else:
        hit = jnp.any(walls.face >= 2 * dim, axis=1)  # (M, N)
    later = jnp.flip(jnp.cumsum(jnp.flip(hit, 0), axis=0), 0) - hit.astype(jnp.int32)
    return later > 0


VARIANTS = {
    # (pool, k, along, halfspace, basis, frame, endpoint, frame_basis, flight, realised).
    # Optional entries after along default to the unframed fit. frame_basis
    # changes the outgoing derivatives only, keeping silhouette values fixed.
    # compared in review section 7.6 item 5; every one of them is one-sided (the last hit's
    # normal)
    "one": (0, 32, False),
    "one_pool": (1, 96, False),
    "along": (0, 32, True),
    "along_pool": (1, 96, True),
    # the pooled fits without the nodes more than a quarter cell behind the hit's tangent
    # plane: a body thinner than the 3^D block puts its far side's particles in the pool
    # (2026-10-02 bias study)
    "one_pool_plane": (1, 96, False, 0.25),
    "along_pool_plane": (1, 96, True, 0.25),
    # (2026-10-29 variant gate) a fifth entry is the fit's basis: a "cell:..." polynomial
    # (jax_dsmc.cell_fit) fitted to the query's selected nodes -- the cell's or the pooled
    # block's, tricube-weighted around the query -- with its order cap and leverage guard,
    # differentiated analytically (ensemble_device._polynomial_query); k is unused.  The
    # collision field's own polynomial (cubic in v), the per-query fit's (quad, guarded) and
    # one with the x-v products (quadfull)
    **{
        f"{fit}{'_along' if along else ''}{'_pool' if pool else ''}_plane": (
            pool,
            0,
            along,
            0.25,
            f"cell:{poly}:adapt1.5:guard32{':pool1' if pool else ''}",
        )
        for fit, poly in (("cell", "cubicv"), ("cellq", "quad"), ("cellxv", "quadfull"))
        for pool in (0, 1)
        for along in (False, True)
    },
    # (2026-12-04) the wall-frame split of the normal slope (wall_split: "split" with the
    # backward's own increment, "split_wall" with the order term's wall-point one), on the
    # lab fit or the wall-frame fit (frame_gradients: a sixth entry True)
    **{
        f"cell{'wf' if frame else ''}_{along}_pool_plane": (
            1,
            0,
            along,
            0.25,
            "cell:cubicv:adapt1.5:guard32:pool1",
            frame,
        )
        for frame in (False, True)
        for along in ("split", "split_wall")
    },
}

# Explicit requests only. Preserve the historical all-variants sweep and its
# order, including fitgate's dynamically registered diagnostics.
WEIGHTED_ALONG = (
    1, 0, True, 0.25, "cell:cubicv:adapt1.5:guard32:pool1", True, False,
    "cell:cubic:adapt1.5:guard32:pool1:slope32:weight_ridge",
)  # fmt: skip

WALL_VARIANTS = {
    "wf_weight_along": WEIGHTED_ALONG,
    "wf_arrival": (*WEIGHTED_ALONG[:2], "trace_arrival", *WEIGHTED_ALONG[3:]),
    "wf_band": (*WEIGHTED_ALONG[:2], "trace_arrival", *WEIGHTED_ALONG[3:], False, True),
    "wf_flight": (*WEIGHTED_ALONG, True),
}
"""``"wf_arrival"`` is ``"wf_weight_along"`` with :func:`arrival_gate`'s source; the two are
identical on a wall that is not fully diffuse.  ``"wf_band"`` is ``"wf_arrival"`` with the
silhouette's values read from the realised outcomes (:func:`silhouette_realised`).  ``"wf_flight"`` differentiates the next
ballistic hit exactly (:func:`flight_frame_gradients`; needs ``level_flight``) and is
``"wf_weight_along"`` on a convex body."""

REVIEW_VARIANTS = (
    "one", "one_pool", "along", "along_pool", "one_pool_plane", "along_pool_plane",
)  # fmt: skip
"""The estimators an FD gate reports by default (examples/ensemble_mesh): the per-query
k-nearest fits; the polynomial ones are asked for by name (scratch/fitgate/variant_gate.py)."""


def _warn_value_class(value_class):
    if value_class == "hit_ahead":
        warnings.warn(
            'value_class="hit_ahead" is biased by construction (it conditions the fits on '
            "the particle's future); diagnostic use only -- see shape.gradient",
            RuntimeWarning,
            stacklevel=3,
        )


def gradient_variants(lam_timing, names=None, collision=None, **kwargs):
    """:func:`gradient` for every entry of :data:`VARIANTS` (the same records, cotangents
    and rewards; only the estimate of ``grad_x lambda`` differs): ``{name: ShapeTerms}``.
    ``lam_timing`` is the timing-reward value of the along-flight variants; ``names``
    restricts the set.  One scan serves all of them (:func:`_gradient`): the wall-map
    replay, its pull-back and the shared terms are computed once per step.

    ``collision`` ``f64[M, N]`` (:attr:`ensemble_device.Backward.collision` of the
    objective's value column, ``dt L* lam``) adds the collision term of the along-flight
    identity, ``v . grad_x V = -T - L* V`` (:func:`along_flight`); required for a
    collisional run, a no-op (zeros) without collisions.

    For wall order, pass the backward's time-stacked ``wall_reference`` supporting
    scalar objective nodes. Virtual hits use the next move's tally weight by
    default. ``wall_tally_weight`` overrides only those virtual rewards, e.g.
    for a comparison with the old same-step convention. For mapped partners
    pass the same stacked ``wall_hit_dist`` and optional analytic
    ``wall_hit_circle`` as the collision backward."""
    _warn_value_class(kwargs.get("value_class", "none"))
    variants = VARIANTS
    if names is not None:
        # a script's own registration of a name (reference_gate.py) wins
        extra = {k: v for k, v in WALL_VARIANTS.items() if k in names and k not in VARIANTS}
        variants = {**VARIANTS, **extra}
    chosen = [name for name in variants if names is None or name in names]
    estimators = tuple(variants[name] for name in chosen)
    along = any(e[2] for e in estimators)
    for name in ("pool", "k", "lam_timing"):
        kwargs.pop(name, None)
    terms = _gradient(
        **kwargs,
        estimators=estimators,
        lam_timing=lam_timing if along else None,
        collision=collision,
    )
    return dict(zip(chosen, terms, strict=True))


# --- the cut-volume term ------------------------------------------------------------------


def volume_weights(cell_collision, grid):
    """``g_c = -sum_k C_kc / V_c`` (``f64[C]``, ``C`` the collision cells): the cut-volume
    term's weight on each cell's flow volume, ``dJ/dtheta |_V = sum_c g_c dV_c/dtheta``.

    NTC attempts ``N_c (N_c - 1) F (sigma g)_max dt / (2 V_c)`` pairs per step, so every
    collision probability of cell ``c`` scales as ``1 / V_c``, and the expected objective
    changes by ``-(dV_c / V_c) C_kc`` per step with ``C_kc`` the expected change of the
    objective by the cell's collisions -- the same form as the kernel-parameter term with
    ``d log q`` replaced by ``-d log V_c``.  ``cell_collision`` ``f64[M, C]`` is
    :attr:`ensemble_device.Backward.cell_collision`: ``C_kc = 1/2 sum_{i in c}
    collision_ki``, each slot's increment being ``sum_j P_ij Phi_ij`` and every pair seen
    from both ends."""
    total = jnp.sum(cell_collision, axis=0)
    volume = grid.volume
    return jnp.where(volume > 0.0, -total / jnp.where(volume > 0.0, volume, 1.0), 0.0)


VOLUME_CHUNK_POINTS = 1 << 20
"""Sample points per chunk of :func:`volume_cotangent` (2026-10-24: every Cartesian cell's
``32^3`` samples at once was 6.3 GB on the 3-D sphere, the first 3-D optimiser run)."""
VOLUME_SATURATION = 20.0
"""Cells whose centre is further than this many Heaviside widths (plus the half-diagonal)
from the surface are left out of the cut-volume term: ``tanh`` is 1 there to double precision,
the samples' derivative ``~ 4 exp(-40)``."""


def _cell_samples(cells, grid, sub):
    """Centred ``sub^D`` sample points of the Cartesian cells ``cells`` (flat indices,
    row-major: grid.cell_of's order), ``f64[len(cells) sub^D, D]``, the collision cell each
    lies in (a split cell's sub-cell by its region raster) and the volume each stands for
    (with ``grid.transverse``)."""
    d = len(grid.n)
    dx = spacing(grid)
    idx = jnp.stack(jnp.unravel_index(cells, grid.n), axis=-1)
    offs = jnp.stack(jnp.meshgrid(*[(jnp.arange(sub) + 0.5) / sub] * d, indexing="ij"), axis=-1)
    x = grid.lo + (idx.reshape(-1, 1, d) + offs.reshape(1, -1, d)) * dx
    x = x.reshape(-1, d)
    return x, collision_cell(x, grid), jnp.prod(dx) / sub**d * grid.transverse


def _near_surface_cells(ls, grid, width):
    """Flat indices of the Cartesian cells within :data:`VOLUME_SATURATION` widths of the
    surface (centre ``|phi|`` against the half-diagonal plus that margin), padded with ``-1``
    to a power of two (iterates share compilations)."""
    d = len(grid.n)
    dx = np.asarray(spacing(grid))
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in grid.n], indexing="ij"), axis=-1)
    centres = np.asarray(grid.lo) + (idx.reshape(-1, d) + 0.5) * dx
    phi = np.asarray(levelset_mod.value(ls, jnp.asarray(centres)))
    reach = 0.5 * float(np.linalg.norm(dx)) + VOLUME_SATURATION * width
    near = np.nonzero(np.abs(phi) <= reach)[0]
    size = 1 << max(int(near.size - 1).bit_length(), 0)
    return np.concatenate((near, np.full(size - near.size, -1)))


def _weighted_flow_volume(coef, ls, x, w_sample, width):
    """``sum_c weights_c V_c`` with ``V_c`` the smoothed flow volume of collision cell
    ``c``: its samples' ``1 - H_w(-phi)`` (``phi < 0`` is the body), ``w_sample`` the
    weight of each sample's cell times its volume."""
    phi = levelset_mod.value(dataclasses.replace(ls, coef=coef), x)
    flow = 0.5 * (1.0 + jnp.tanh(phi / width))
    return jnp.sum(w_sample * flow)


def _chunk_cotangent(cot, cells, coef, ls, grid, weights, sub, width):
    """:func:`lax.scan` body of :func:`volume_cotangent`: one chunk of cells' samples
    (``-1`` padding: weight 0) added to the cotangent."""
    valid = cells >= 0
    x, cell, area = _cell_samples(jnp.where(valid, cells, 0), grid, sub)
    keep = jnp.repeat(valid, sub ** len(grid.n))
    w_sample = jnp.where(keep, weights[cell] * area, 0.0)
    part = jax.grad(_weighted_flow_volume)(coef, ls, x, w_sample, width)
    return cot + part, None


def volume_cotangent(geom, mesh, grid, weights, sub=32, width=None):
    """The cut-volume term as a cotangent on the level-set coefficients ``geom``:
    ``sum_c weights_c dV_c / dcoef`` with ``V_c`` the smoothed flow volume of each
    collision cell (``sub^D`` centred samples per Cartesian cell, each assigned to its
    collision cell -- a split cell's samples to their sub-cells by the region raster --
    Heaviside half-width ``width``, default a quarter of the knot spacing), i.e.
    ``int_c delta(phi) B_j`` -- the shape derivative of the cut volume,
    ``int_{Gamma cap c} B_j / |grad phi|``.  ``weights`` from :func:`volume_weights`.  The
    sample spacing must resolve ``width`` (the default ``sub = 32`` gives 4 samples per
    ``width`` on a cell of 8 knots).  Only the cells near the surface are sampled
    (:func:`_near_surface_cells`; the rest add nothing), :data:`VOLUME_CHUNK_POINTS` samples
    at a time."""
    if mesh.kind != "levelset":
        raise ValueError("the cut-volume term is built for level-set bodies")
    ls = mesh.body
    width = ls.h / 4.0 if width is None else float(width)
    cells = _near_surface_cells(dataclasses.replace(ls, coef=geom), grid, width)
    per = max(1, VOLUME_CHUNK_POINTS // sub ** len(grid.n))
    per = min(per, cells.size)
    cells = np.concatenate((cells, np.full(-cells.size % per, -1)))
    body = functools.partial(
        _chunk_cotangent, coef=geom, ls=ls, grid=grid, weights=weights, sub=sub, width=width
    )
    cot, _ = lax.scan(body, jnp.zeros_like(geom), jnp.asarray(cells.reshape(-1, per)))
    return cot
