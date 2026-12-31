"""Surface chemistry without a surface state: ``surf_react prob`` / ``global``, re-emission,
the per-hit tally, and the sticking wall.

Pure batched kernels: one row per wall hit, uniforms come in.  SPARTA sources:
``surf_react_prob.cpp``, ``surf_react_global.cpp``, ``surf_collide_diffuse.cpp``,
``surf_collide_specular.cpp``, ``compute_surf.cpp``.  The sticking wall is dsmcFoam+'s
``dsmcStickingDiffuseWallPatch``, without its saturation.

Order at a hit (:func:`wall_hit`), as in ``SurfCollideDiffuse::collide``: the reaction is chosen
first; then every outgoing particle -- the hitting slot I and, after a dissociation, a new
particle J, both starting from the **incident** velocity -- is re-emitted with its *product* mass.

**Gradients.**  Velocities and continuous energies are pathwise in the wall temperature.  The
decisions (which reaction, diffuse or specular, stick, vibrational level) carry none: their
probabilities are returned by :func:`probabilities`, :func:`global_probabilities` and
:func:`stick_probability` for the branch-difference and score terms.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_dataclass

from jax_dsmc.chem import energy
from jax_dsmc.chem.energy import ChemStatic, Internal
from jax_dsmc.chem.tables import NONE, SpeciesTable, SurfReactionData
from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.safe import safe_sqrt
from jax_dsmc.sampling import _tangent_frame, log_diffuse_density

jax.config.update("jax_enable_x64", True)

U_MIN = 1e-300
VELOCITY_DRAWS = 4
"""Uniforms of one re-emission besides the internal energy: accommodation, normal speed,
azimuth, tangential speed."""


class Wall(NamedTuple):
    """The wall state at each hit; every field broadcasts against the batch ``B``."""

    temp: jax.Array
    """``f64[B]`` or scalar, K."""
    acc: jax.Array = 1.0
    """Probability of the diffuse branch; the rest is specular."""
    velocity: jax.Array | None = None
    """``f64[B, 3]`` or ``f64[3]``, tangential to the wall: added to diffuse re-emissions."""


class Outgoing(NamedTuple):
    """One outgoing particle per hit.  ``species = -1``: none, and the rest is zero."""

    species: jax.Array
    v: jax.Array
    internal: Internal


class HitTally(NamedTuple):
    """What one hit gives the wall, in SI per simulated particle (``weight = 1``).

    ``compute surf``'s values are these summed over the hits of an element, times
    ``fnum / (area dt)`` (``fnum / dt`` for its ``fx fy fz``).
    """

    nflux: jax.Array
    """Incoming minus outgoing particles."""
    mflux: jax.Array
    """Incoming minus outgoing mass."""
    nflux_in: jax.Array
    mflux_in: jax.Array
    force: jax.Array
    """``f64[B, 3]``: momentum given to the wall (``fx fy fz``)."""
    press: jax.Array
    """``-force . normal``, positive for a push into the wall."""
    shear: jax.Array
    """``f64[B, 3]``: tangential part of ``force``."""
    ke: jax.Array
    erot: jax.Array
    evib: jax.Array
    echem: jax.Array
    """The reaction's second coefficient: heat released to the wall."""
    etot: jax.Array
    """``ke + erot + evib + echem``."""


# --- choosing the reaction ----------------------------------------------------


def reaction_array(of_species) -> np.ndarray:
    """``i32[S, L]``: the reactions of each species in file order, padded with ``-1``."""
    width = max(1, max((len(ids) for ids in of_species), default=0))
    out = np.full((len(of_species), width), NONE, np.int32)
    for s, ids in enumerate(of_species):
        out[s, : len(ids)] = ids
    return out


def probabilities(sr: SurfReactionData, s):
    """``f64[B, L]``: probability of each reaction of species ``s``, in file order.

    Differentiable in ``sr.prob``.  No reaction: ``1 - sum``.
    """
    ids = jnp.asarray(reaction_array(sr.of_species))[s]
    return jnp.append(sr.prob, 0.0)[ids]  # -1 is the appended zero


def choose(p, u, start=0.0):
    """``i32[B]``: first column whose cumulative probability exceeds ``u``, ``-1`` for none.

    ``start``: probability already used before the first column (``surf_react adsorb`` puts the
    no-reaction branch first; ``prob`` puts it last).
    """
    above = jnp.expand_dims(jnp.asarray(start), -1) + jnp.cumsum(p, axis=-1) > u[..., None]
    return jnp.where(jnp.any(above, axis=-1), jnp.argmax(above, axis=-1), NONE).astype(jnp.int32)


def reaction_of(of_species, s, column):
    """Reaction id of ``column`` of species ``s``'s list; ``-1`` stays ``-1``."""
    ids = jnp.asarray(reaction_array(of_species))[s, jnp.maximum(column, 0)]
    return jnp.where(column >= 0, ids, NONE)


def react(sr: SurfReactionData, s, u):
    """``i32[B]``: the reaction of each hit (``-1``: none) from one uniform."""
    return reaction_of(sr.of_species, s, choose(probabilities(sr, s), u))


def products(sr: SurfReactionData, s, reaction):
    """``(s_i, s_j)``: species of the hitting slot and of the new particle, ``-1`` for none."""
    table = jnp.asarray(np.array([*sr.products, (NONE, NONE)], np.int32))
    out = table[reaction]
    return jnp.where(reaction >= 0, out[..., 0], s), out[..., 1]


def reaction_heat(sr: SurfReactionData, reaction):
    """``f64[B]``, J: the second coefficient of the reaction, 0 for none."""
    return jnp.append(sr.heat, 0.0)[reaction]


@register_dataclass
@dataclass(frozen=True)
class GlobalReaction:
    """``surf_react global``: any species is destroyed or doubled."""

    destroy: jax.Array
    create: jax.Array


def global_probabilities(gr: GlobalReaction, s):
    """``f64[B, 2]``: destroy, create."""
    p = jnp.stack([jnp.asarray(gr.destroy, float), jnp.asarray(gr.create, float)])
    return jnp.broadcast_to(p, (*jnp.shape(s), 2))


def global_products(s, reaction):
    """``(s_i, s_j)`` for :func:`choose` on :func:`global_probabilities` (0 destroy, 1 create)."""
    return jnp.where(reaction == 0, NONE, s), jnp.where(reaction == 1, s, NONE)


# --- re-emission ----------------------------------------------------------------


def n_uniforms_reemit(t: SpeciesTable, cfg: ChemStatic) -> int:
    """Length of the last axis of ``u`` in :func:`reemit` (static)."""
    return VELOCITY_DRAWS + energy.n_uniforms_sample(t, cfg)


def n_uniforms_hit(t: SpeciesTable, cfg: ChemStatic) -> int:
    """Length of the last axis of ``u`` in :func:`wall_hit` (static)."""
    return 1 + 2 * n_uniforms_reemit(t, cfg)


def specular(v, normal):
    """Mirror reflection about the plane of ``normal``."""
    return v - 2.0 * jnp.sum(v * normal, axis=-1, keepdims=True) * normal


def in_frame(v_in, normal, perp, tan1, tan2):
    """``perp n + tan1 t1 + tan2 t2``; ``t1`` is along the incident tangential velocity."""
    t1, t2 = _tangent_frame(normal, v_in)
    return perp[:, None] * normal + tan1[:, None] * t1 + tan2[:, None] * t2


def half_maxwellian(v_in, normal, scale_n, scale_t, u):
    """Flux-weighted Maxwellian leaving the wall, ``u`` ``[B, 3]``: normal speed, azimuth,
    tangential speed.  ``scale``: most probable speeds ``sqrt(2 k T / m)``."""
    e = -jnp.log(jnp.maximum(u, U_MIN))
    theta = 2.0 * jnp.pi * u[:, 1]
    tangential = scale_t * safe_sqrt(e[:, 2])
    return in_frame(
        v_in,
        normal,
        scale_n * safe_sqrt(e[:, 0]),
        tangential * jnp.sin(theta),
        tangential * jnp.cos(theta),
    )


def _pick(mask, a, b):
    """``where`` with ``mask`` ``[B]`` against leaves with extra trailing axes."""
    return jnp.where(mask.reshape(mask.shape + (1,) * (a.ndim - mask.ndim)), a, b)


def present(species, v, internal: Internal) -> Outgoing:
    """An :class:`Outgoing` with the rows of no particle zeroed."""
    on = species >= 0
    zeroed = jax.tree.map(lambda x: _pick(on, x, jnp.zeros_like(x)), (v, internal))
    return Outgoing(species, *zeroed)


def reemit(t: SpeciesTable, cfg: ChemStatic, wall: Wall, s, v_in, internal, normal, u) -> Outgoing:
    """``SurfCollideDiffuse::diffuse`` for species ``s`` (the product) at each hit.

    With probability ``acc`` a flux-weighted Maxwellian at ``temp`` and fresh rotational and
    vibrational energy; else a mirror reflection that keeps ``internal`` unchanged.  ``u`` is
    ``[B, n_uniforms_reemit]``.  Rows with ``s = -1`` return no particle.
    """
    i = jnp.maximum(s, 0)
    temp = jnp.broadcast_to(jnp.asarray(wall.temp, float), s.shape)
    scale = jnp.sqrt(2.0 * K_BOLTZ * temp / t.vss.mass[i])
    fresh = half_maxwellian(v_in, normal, scale, scale, u[:, 1:4])
    if wall.velocity is not None:
        fresh = fresh + wall.velocity
    u_int = u[:, VELOCITY_DRAWS : n_uniforms_reemit(t, cfg)]
    fresh_int = energy.sample_internal(t, cfg, i, temp, u_int)
    diffuse = u[:, 0] <= wall.acc  # `random->uniform() > acc` is the specular branch
    v = _pick(diffuse, fresh, specular(v_in, normal))
    return present(s, v, jax.tree.map(partial(_pick, diffuse), fresh_int, internal))


def is_specular(v_in, v_out, normal):
    """``bool[B]``: was the diffuse/specular decision of :func:`reemit` specular."""
    miss = jnp.max(jnp.abs(v_out - specular(v_in, normal)), axis=-1)
    return miss <= 1e-9 * jnp.max(jnp.abs(v_in), axis=-1)


def log_reemission(t: SpeciesTable, cfg: ChemStatic, wall: Wall, out: Outgoing, normal):
    """``(log f, log p)`` of a *diffuse* :func:`reemit`: the density of its velocity and
    continuous energies, and the probability of its vibrational levels (0 unless discrete).

    Their derivatives in ``wall`` are the scores of the re-emission; 0 where no particle."""
    i, on = jnp.maximum(out.species, 0), out.species >= 0
    temp = jnp.broadcast_to(jnp.asarray(wall.temp, float), on.shape)
    drift = 0.0 if wall.velocity is None else wall.velocity
    v = _pick(on, out.v, normal)
    smooth = log_diffuse_density(v, normal, temp, t.vss.mass[i], drift)
    discrete = cfg.vibrate == "discrete"
    rest = replace(cfg, vibrate="no") if discrete else cfg
    smooth = smooth + energy.log_internal_density(t, rest, i, out.internal, temp)
    level = jnp.zeros(on.shape)
    if discrete:
        only = replace(cfg, rotate="no")
        level = energy.log_internal_density(t, only, i, out.internal, temp)
    return jnp.where(on, smooth, 0.0), jnp.where(on, level, 0.0)


def wall_hit(t: SpeciesTable, cfg: ChemStatic, sr, wall: Wall, s, v, internal, normal, u):
    """One hit with ``surf_react prob`` or ``global``: ``(reaction, out_i, out_j)``.

    ``sr``: :class:`SurfReactionData`, :class:`GlobalReaction` (``reaction`` 0 destroy, 1 create)
    or ``None`` (no chemistry).  The new particle J starts with the incident velocity and zero
    internal energy; I keeps its own, so after a *specular* reflection a product carries the
    internal energy of the reactant (SPARTA).
    """
    n = n_uniforms_reemit(t, cfg)
    if sr is None:
        reaction, s_i, s_j = jnp.full(s.shape, NONE, jnp.int32), s, jnp.full(s.shape, NONE)
    elif isinstance(sr, GlobalReaction):
        reaction = choose(global_probabilities(sr, s), u[:, 0])
        s_i, s_j = global_products(s, reaction)
    else:
        reaction = react(sr, s, u[:, 0])
        s_i, s_j = products(sr, s, reaction)
    cold = energy.no_internal(t, cfg, s.shape)
    out_i = reemit(t, cfg, wall, s_i, v, internal, normal, u[:, 1 : 1 + n])
    out_j = reemit(t, cfg, wall, s_j, v, cold, normal, u[:, 1 + n : 1 + 2 * n])
    return reaction, out_i, out_j


# --- tally ------------------------------------------------------------------------


def nobody(t: SpeciesTable, cfg: ChemStatic, n: int) -> Outgoing:
    """``n`` rows of no particle."""
    s = jnp.full((n,), NONE, jnp.int32)
    return Outgoing(s, jnp.zeros((n, 3)), energy.no_internal(t, cfg, (n,)))


def _carried(t, p: Outgoing):
    """``(number, mass, momentum, ke, erot, evib)`` of a particle; zero where there is none."""
    on = p.species >= 0
    mass = jnp.where(on, t.vss.mass[jnp.maximum(p.species, 0)], 0.0)
    ke = 0.5 * mass * jnp.sum(p.v**2, axis=-1)
    erot, evib = (jnp.where(on, e, 0.0) for e in p.internal[:2])
    return on.astype(float), mass, mass[:, None] * p.v, ke, erot, evib


def tally(t: SpeciesTable, incident: Outgoing, out_i: Outgoing, out_j: Outgoing, heat, normal):
    """``ComputeSurf::surf_tally`` per hit: incident minus outgoing, plus ``heat``.

    An ``incident`` without particle (``species = -1``) tallies a pure emission, e.g. a
    desorption; SPARTA skips those (``!iorig && reaction``).
    """
    came, i, j = (_carried(t, p) for p in (incident, out_i, out_j))
    number, mass, force, ke, erot, evib = (a - b - c for a, b, c in zip(came, i, j, strict=True))
    along = jnp.sum(force * normal, axis=-1)
    return HitTally(
        nflux=number,
        mflux=mass,
        nflux_in=came[0],
        mflux_in=came[1],
        force=force,
        press=-along,
        shear=force - along[:, None] * normal,
        ke=ke,
        erot=erot,
        evib=evib,
        echem=heat,
        etot=ke + erot + evib + heat,
    )


def _sum_by_element(value, element, n_elements):
    return jax.ops.segment_sum(value, element, num_segments=n_elements)


def sum_tally(hits: HitTally, element, on, n_elements: int) -> HitTally:
    """Per-element sums of the rows with ``on``."""
    element = jnp.where(on, element, n_elements)  # out of range: dropped
    return jax.tree.map(
        partial(_sum_by_element, element=element, n_elements=n_elements),
        hits,
    )


# --- sticking wall ------------------------------------------------------------------


@register_dataclass
@dataclass(frozen=True)
class StickingWall:
    """A hit sticks with probability ``stick[s]`` and leaves after ``Exp(tau[s])``.

    No saturation: the particles are independent, and each keeps its slot while attached.
    """

    stick: jax.Array  # f64[S]
    tau: jax.Array  # f64[S], mean residence time, s


def stick_probability(sw: StickingWall, s):
    """``f64[B]``: sticking probability of a hit."""
    return sw.stick[s]


def desorption_probability(sw: StickingWall, s, dt):
    """``f64[B]``: probability ``1 - exp(-dt / tau)`` of leaving within ``dt``."""
    return -jnp.expm1(-dt / sw.tau[s])


def sticks(sw: StickingWall, s, u):
    """``bool[B]``: does the hit stick."""
    return stick_probability(sw, s) > u


def release(sw: StickingWall, s, available, u):
    """``(released, left)`` for a particle attached during ``available`` seconds.

    One uniform gives both the decision, with :func:`desorption_probability` of ``available``,
    and the time ``left`` to fly after the release (0 if it stays).  Memoryless, so the residence
    time is exponential for any step: use ``available = `` the rest of the step at the hit, and
    ``dt`` in later steps.  ``left`` is pathwise in ``tau``.
    """
    wait = -sw.tau[s] * jnp.log1p(-u)
    released = wait < available
    return released, jnp.where(released, available - wait, 0.0)
