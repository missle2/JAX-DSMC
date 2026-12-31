"""Gradients with respect to the gas that enters: inflow faces and the initial state.

Interface::

    design = inflow_design(res, t) | initial_design(flow, t)
    source = FluxSource(grid, fnum, dt, faces) | StartSource(count, lo, hi)
    births = entrant_births(rec_k.entrants, n_slots) | initial_births(state0)
    g = gradient(t, cfg, source, design, births, lam, ghosts=None, centre=True)
    c = composition(design, g, balance=None, fixed="number")

``g`` is a :class:`Design` whose leaves have a leading axis of ``R`` rewards: one step's part of
``dJ / d design``; add the steps.  ``lam`` ``f64[B, R]`` is each newborn's value *before its flight*:
its own wall hits' rewards included, 0 if it escapes.

**Why not autodiff.**  How many particles of a species enter is a frozen integer, so autodiff of the
forward gives 0 for density and fractions and only half of the temperature's and stream's effect.
With ``N_fs`` the expected count of species ``s`` at face ``f`` (``inflow.target_count``, each
species its own speed ratio) and ``p_fs`` the law of its newborns' velocity and internal energy,

    dJ = sum_fs dN_fs E_fs[lam] + sum_births lam_b dlog p_fs(b).

The mean value ``E_fs[lam]`` is ``sum_b lam_b / N_fs``: unbiased, since the rounded count has mean
``N_fs``.  ``centre`` subtracts from ``lam_b`` in the second term the mean over the *other* newborns
of its species and face (the score has mean 0): less noise.

**Absent species.**  With ``N_fs = 0`` nothing is born and the fraction's gradient is NaN, never a
silent 0.  :class:`Ghosts` supply it: births drawn from the same samplers, valued by a field and not
simulated.  If the field's values at the real births are given too, the field is also a control
variate for the species that are present.

**Fractions.**  ``g.fraction`` treats all fractions as independent at fixed ``nrho``;
:func:`composition` turns it into gradients that keep the sum at 1.

:func:`pathwise_gradient` moves velocities and energies at fixed uniforms instead of scoring them.
It needs a field that is right in its slope, and a value without jumps (a newborn that starts to
hit a body): a check and a variance reduction, not the default.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.tree_util import register_dataclass

from jax_dsmc import inflow
from jax_dsmc.chem import energy
from jax_dsmc.chem.energy import Internal
from jax_dsmc.chem.value import Points
from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.grid import collision_cell
from jax_dsmc.rng import indexed_uniform
from jax_dsmc.sampling import sample_maxwellian
from jax_dsmc.state import GridSpec, static_field

jax.config.update("jax_enable_x64", True)


class Design(NamedTuple):
    """The parameters of ``F`` reservoirs (box faces, or parts of the initial gas) and the species
    data their laws use.  As a gradient every leaf has a leading ``R``; the gradients of ``mass``
    and ``vibtemp`` are then only the sources' share of the whole."""

    nrho: jax.Array  # f64[F]
    temp: jax.Array  # f64[F]
    vstream: jax.Array  # f64[F, 3]
    fraction: jax.Array  # f64[F, S]
    mass: jax.Array  # f64[S]
    vibtemp: jax.Array  # f64[S, M]


class Births(NamedTuple):
    """Newborns as sampled, before their flight, ``B`` rows."""

    face: jax.Array  # i32[B], reservoir, -1: unused row
    species: jax.Array  # i32[B]
    x: jax.Array  # f64[B, D], where the flight starts
    v: jax.Array  # f64[B, 3]
    internal: Internal
    left: jax.Array  # f64[B], s, flight time in the step of birth


class Ghosts(NamedTuple):
    """``F S n`` births drawn for valuation only (:func:`ghost_births`)."""

    births: Births
    value: jax.Array  # f64[F S n, R], the field's
    at_births: jax.Array | None = None
    """``f64[B, R]``: the same field at the real births.  ``None``: ghosts serve absent species
    only."""


def _speed(design, face, species):
    return jnp.sqrt(2.0 * K_BOLTZ * design.temp[face] / design.mass[species])


# --- the two kinds of source ------------------------------------------------------


@register_dataclass
@dataclasses.dataclass(frozen=True)
class FluxSource:
    """``INFLOW`` faces of the box: ``inflow.inject``."""

    grid: GridSpec
    fnum: jax.Array
    dt: jax.Array
    faces: tuple = static_field()
    """Face ids ``2 axis + side`` that emit."""

    def counts(self, design):
        """``f64[F, S]``: mean births per step, 0 at faces that do not emit."""
        res = inflow.InflowParams(design.nrho, design.temp, design.vstream, design.fraction)
        none = jnp.zeros_like(design.fraction[0])
        rows = [
            inflow.target_count(res, self.grid, f // 2, f % 2, design.mass, self.fnum, self.dt)
            if f in self.faces
            else none
            for f in range(design.nrho.shape[0])
        ]
        return jnp.stack(rows)

    def normals(self, n_faces):
        """``f64[F, 3]``, into the box."""
        f = jnp.arange(n_faces)
        return jnp.where(f % 2 == 0, 1.0, -1.0)[:, None] * jnp.eye(3)[f // 2]

    def log_velocity(self, design, face, species, v):
        """``log`` density of ``inflow.sample_surface_velocities``: ``v.n`` times a Maxwellian."""
        normal, c = self.normals(design.nrho.shape[0])[face], _speed(design, face, species)
        ratio = jnp.sum(design.vstream[face] * normal, axis=1) / c
        inward = jnp.maximum(jnp.sum(v * normal, axis=1), 1e-300)
        away = jnp.sum((v - design.vstream[face]) ** 2, axis=1) / c**2
        return jnp.log(inward) - away - 4.0 * jnp.log(c) - jnp.log(inflow.flux_integral(ratio))

    def moved(self, design, start, face, species, v):
        """The velocities ``v`` drawn under ``start``, redrawn under ``design`` with the same
        uniforms."""
        normal = self.normals(design.nrho.shape[0])[face]
        c0, c1 = _speed(start, face, species), _speed(design, face, species)
        u0, u1 = start.vstream[face], design.vstream[face]
        speed, s0, s1 = (jnp.sum(a * normal, axis=1) for a in (v, u0, u1))
        eps = jnp.finfo(jnp.float64).eps
        draw = jnp.clip(inflow.flux_cdf(speed / c0, s0 / c0), eps, 1.0 - eps)
        new = c1 * inflow.flux_quantile(lax.stop_gradient(draw), s1 / c1)
        gaussian = u1 + (v - u0) * (c1 / c0)[:, None]
        return gaussian + (new - jnp.sum(gaussian * normal, axis=1))[:, None] * normal

    def draw(self, key, design, face, species):
        """``(x, v, left, ok)`` of births at one ``face`` (a Python int), the forward's samplers."""
        n, (k_x, k_v, k_t) = species.shape[0], jax.random.split(key, 3)
        normal = self.normals(design.nrho.shape[0])[face]
        x = inflow.sample_face_positions(k_x, n, self.grid, face // 2, face % 2)
        v, ok = inflow.sample_surface_velocities(
            k_v, n, design.temp[face], design.vstream[face], normal, design.mass[species]
        )
        return x, v, self.dt * indexed_uniform(k_t, n), ok

    def emits(self, face):
        return face in self.faces


@register_dataclass
@dataclasses.dataclass(frozen=True)
class StartSource:
    """The initial gas: a Maxwellian mixture, uniform in ``F`` boxes ``lo .. hi``.

    The forward places a fixed number of particles; ``count`` is that number per part, and
    the gradient is that of a number proportional to ``nrho`` and to each fraction."""

    count: jax.Array  # f64[F]
    lo: jax.Array  # f64[F, D]
    hi: jax.Array  # f64[F, D]

    def counts(self, design):
        size = self.count / lax.stop_gradient(
            design.nrho * jnp.sum(design.fraction, axis=1)
        )  # volume / F_num
        return (size * design.nrho)[:, None] * design.fraction

    def log_velocity(self, design, face, species, v):
        c = _speed(design, face, species)
        away = jnp.sum((v - design.vstream[face]) ** 2, axis=1) / c**2
        return -away - 3.0 * jnp.log(c)

    def moved(self, design, start, face, species, v):
        ratio = _speed(design, face, species) / _speed(start, face, species)
        return design.vstream[face] + (v - start.vstream[face]) * ratio[:, None]

    def draw(self, key, design, face, species):
        n, (k_x, k_v) = species.shape[0], jax.random.split(key)
        u = indexed_uniform(k_x, n, (self.lo.shape[1],))
        mass = design.mass[species][:, None]
        v = sample_maxwellian(k_v, n, design.temp[face], mass, design.vstream[face])
        x = self.lo[face] + u * (self.hi[face] - self.lo[face])
        return x, v, jnp.zeros(n), jnp.ones(n, bool)

    def emits(self, face):
        return True


# --- building the inputs ------------------------------------------------------------


def _fractions(fraction, faces, t):
    if fraction is None:
        if t.n_species != 1:
            raise ValueError("a mixture needs its fractions")
        return jnp.ones((faces, 1))
    return jnp.broadcast_to(fraction, (faces, t.n_species))


def inflow_design(res: inflow.InflowParams, t) -> Design:
    fraction = _fractions(res.fraction, res.nrho.shape[0], t)
    return Design(res.nrho, res.temp, res.vstream, fraction, t.vss.mass, t.vibtemp)


def initial_design(flow, t) -> Design:
    """One part (``F = 1``); stack several by hand for a start made of pieces."""
    fraction = _fractions(flow.fraction, 1, t)
    one = [jnp.asarray(a, jnp.float64)[None] for a in (flow.nrho, flow.temp, flow.vstream)]
    return Design(*one, fraction, t.vss.mass, t.vibtemp)


def _full_internal(internal, n) -> Internal:
    zero = jnp.zeros(n)
    return Internal(
        zero if internal.erot is None else internal.erot,
        zero if internal.evib is None else internal.evib,
        internal.vlevel,
    )


def entrant_births(entrants, n_slots) -> Births:
    """From ``chem.capture.Entrants`` of one step (unused rows have ``slot = n_slots``)."""
    e = entrants
    face = jnp.where(e.slot < n_slots, e.face, -1).astype(jnp.int32)
    internal = _full_internal(e.internal, face.shape[0])
    return Births(face, e.species, e.x, e.v, internal, e.left)


def initial_births(state, part=0) -> Births:
    """From the initial ``ParticleState``; ``part`` (scalar or ``i32[N]``): each one's reservoir."""
    face = jnp.where(state.alive, part, -1).astype(jnp.int32)
    n = face.shape[0]
    internal = _full_internal(Internal(state.erot, state.evib, state.vlevel), n)
    return Births(face, state.species, state.x, state.v, internal, jnp.zeros(n))


def ghost_births(key, t, cfg, source, design, n):
    """``(births, failed)``: ``n`` births of every species at every reservoir, in the order
    ``[F, S, n]`` flattened, whatever the fractions.  ``failed``: draws the velocity sampler
    refused (their rows are unused); it must be 0."""
    n_faces, n_species = design.fraction.shape
    t = dataclasses.replace(t, vibtemp=design.vibtemp)
    species = jnp.repeat(jnp.arange(n_species, dtype=jnp.int32), n)
    parts, failed = [], jnp.int32(0)
    for f in range(n_faces):
        k_state, k_internal = jax.random.split(jax.random.fold_in(key, f))
        x, v, left, ok = source.draw(k_state, design, f, species)
        u = indexed_uniform(k_internal, species.shape[0], (energy.n_uniforms_sample(t, cfg),))
        internal = energy.sample_internal(t, cfg, species, design.temp[f], u)
        face = jnp.where(ok & source.emits(f), f, -1).astype(jnp.int32)
        failed = failed + jnp.sum(~ok & source.emits(f), dtype=jnp.int32)
        parts.append(Births(face, species, x, v, internal, left))
    return jax.tree.map(_concatenate, *parts), failed


def field_ghosts(key, t, cfg, source, design, births, n, value, control=False):
    """``(Ghosts, failed)`` of one step: ``n`` ghosts per species and reservoir valued by
    ``value(births) -> f64[B, R]``, e.g. ``partial(free_flight, field=field, grid=grid)`` with the
    field of the states after this step's move.  ``control``: also value the real births, so that
    the field reduces the noise of the present species (its errors cancel in the mean)."""
    drawn, failed = ghost_births(key, t, cfg, source, design, n)
    return Ghosts(drawn, value(drawn), value(births) if control else None), failed


def _concatenate(*parts):
    return jnp.concatenate(parts)


def free_flight(births: Births, field, grid):
    """``f64[B, R]``: ``field`` at the end of a flight that meets nothing, 0 outside the box.

    Replace it where bodies or walls are within a step's flight of an inflow face."""
    x = births.x + births.left[:, None] * births.v[:, : births.x.shape[1]]
    inside = jnp.all((x >= grid.lo) & (x <= grid.hi), axis=1) & (births.face >= 0)
    species = jnp.where(inside, births.species, -1)
    normal = jnp.zeros_like(births.v)
    return field.value(
        Points(collision_cell(x, grid), species, x, births.v, births.internal, normal)
    )


# --- the gradient ---------------------------------------------------------------------


def _groups(births, shape):
    """``(group, on)``: reservoir and species as one index."""
    on = births.face >= 0
    return jnp.where(on, births.face * shape[1] + births.species, shape[0] * shape[1]), on


def _sum_by(group, value, size):
    out = jnp.zeros((size + 1, *value.shape[1:]))
    return out.at[group].add(value)[:-1]


def _centred(group, on, value, size):
    """``value`` minus the mean over the other rows of its group (groups of one: unchanged)."""
    n = _sum_by(group, on.astype(jnp.float64), size)
    total = _sum_by(group, value, size)
    at = jnp.minimum(group, size - 1)
    others = (total[at] - value) / jnp.maximum(n[at] - 1.0, 1.0)[:, None]
    return jnp.where(on[:, None], value - jnp.where(n[at] > 1, 1.0, 0.0)[:, None] * others, 0.0)


def _safe_births(births: Births) -> Births:
    """Unused rows given states at which every density is finite."""
    on = births.face >= 0
    return births._replace(
        face=jnp.maximum(births.face, 0),
        species=jnp.where(on, births.species, 0),
        v=jnp.where(on[:, None], births.v, 1.0),
    )


def _log_law(design, t, cfg, source, births):
    """``f64[B]``: log density of each birth's velocity and internal energy."""
    b = _safe_births(births)
    t = dataclasses.replace(t, vibtemp=design.vibtemp)
    internal = energy.log_internal_density(t, cfg, b.species, b.internal, design.temp[b.face])
    out = source.log_velocity(design, b.face, b.species, b.v) + internal
    return jnp.where(births.face >= 0, out, 0.0)


def _surrogate(design, t, cfg, source, mean, parts):
    """``f64[R]`` whose derivative in ``design`` is the gradient."""
    out = jnp.einsum("fs,fsr->r", source.counts(design), mean)
    for births, weight in parts:
        out = out + _log_law(design, t, cfg, source, births) @ weight
    return out


def _absent(source, design):
    """``bool[F, S]``: species a reservoir could emit but does not."""
    emits = jnp.array([source.emits(f) for f in range(design.nrho.shape[0])])
    return emits[:, None] & (design.fraction == 0.0)


def _over_counts(total, counts):
    return jnp.where(counts > 0.0, total / jnp.where(counts > 0.0, counts, 1.0), 0.0)


def _mark_absent(g: Design, absent) -> Design:
    return g._replace(fraction=jnp.where(absent, jnp.nan, g.fraction))


def gradient(t, cfg, source, design, births, lam, ghosts=None, centre=True) -> Design:
    """``dJ / d design`` of one step's births (module docstring); leaves ``f64[R, ...]``."""
    shape = design.fraction.shape
    size, counts = shape[0] * shape[1], source.counts(design)
    group, on = _groups(births, shape)
    absent = _absent(source, design)
    lam = jnp.where(on[:, None], lam, 0.0)
    known = ghosts is not None and ghosts.at_births is not None
    if known:
        lam = lam - jnp.where(on[:, None], ghosts.at_births, 0.0)
    total = _sum_by(group, lam, size).reshape(*shape, -1)
    mean = _over_counts(total, counts[..., None])
    parts = [(births, _centred(group, on, lam, size) if centre else lam)]
    if ghosts is not None:
        g_group, g_on = _groups(ghosts.births, shape)
        value = jnp.where(g_on[:, None], ghosts.value, 0.0)
        n = _sum_by(g_group, g_on.astype(jnp.float64), size).reshape(shape)
        g_mean = _over_counts(_sum_by(g_group, value, size).reshape(*shape, -1), n[..., None])
        mean = mean + (g_mean if known else jnp.where(absent[..., None], g_mean, 0.0))
        absent = absent & (n == 0.0)
        if known:
            each = _over_counts(counts, n).reshape(-1)[jnp.minimum(g_group, size - 1)]
            value = _centred(g_group, g_on, value, size) if centre else value
            parts.append((ghosts.births, each[:, None] * value))
    run = functools.partial(_surrogate, t=t, cfg=cfg, source=source, mean=mean, parts=parts)
    return _mark_absent(jax.jacrev(run)(design), absent)


def _moved_births(design, start, source, births) -> Births:
    b = _safe_births(births)
    v = source.moved(design, start, b.face, b.species, b.v)
    warm = design.temp[b.face] / start.temp[b.face]
    internal = b.internal._replace(erot=b.internal.erot * warm)
    if internal.vlevel is None:
        internal = internal._replace(evib=internal.evib * warm)
    on = births.face >= 0
    return births._replace(v=jnp.where(on[:, None], v, births.v), internal=internal)


def _level_score(design, t, cfg, births):
    b = _safe_births(births)
    t = dataclasses.replace(t, vibtemp=design.vibtemp)
    levels_only = dataclasses.replace(cfg, rotate="no")
    out = energy.log_internal_density(t, levels_only, b.species, b.internal, design.temp[b.face])
    return jnp.where(births.face >= 0, out, 0.0)


def _pathwise_surrogate(design, t, cfg, source, start, births, weight, mean, value):
    out = jnp.einsum("fs,fsr->r", source.counts(design), mean)
    moved = value(_moved_births(design, start, source, births))
    out = out + weight @ moved
    if cfg.vibrate == "discrete":
        score = _level_score(design, t, cfg, births)
        out = out + (weight * score) @ lax.stop_gradient(moved)
    return out


def pathwise_gradient(t, cfg, source, design, births, value) -> Design:
    """The gradient from births of :func:`ghost_births` alone, valued by ``value(births) ->
    f64[B, R]`` (e.g. :func:`free_flight` with its field): velocities and continuous energies move
    at fixed uniforms, discrete levels are scored."""
    shape = design.fraction.shape
    size, counts = shape[0] * shape[1], source.counts(design)
    group, on = _groups(births, shape)
    n = _sum_by(group, on.astype(jnp.float64), size)
    here = jnp.where(on[:, None], value(births), 0.0)
    total = _sum_by(group, here, size).reshape(*shape, -1)
    mean = _over_counts(total, n.reshape(*shape, 1))
    each = _over_counts(counts.reshape(-1), n)[jnp.minimum(group, size - 1)]
    run = functools.partial(
        _pathwise_surrogate, t=t, cfg=cfg, source=source, start=design, births=births,
        weight=jnp.where(on, each, 0.0), mean=mean, value=value,
    )  # fmt: skip
    absent = _absent(source, design) & (n.reshape(shape) == 0.0)
    return _mark_absent(jax.jacrev(run)(design), absent)


# --- fractions ------------------------------------------------------------------------


def all_faces(g: Design) -> Design:
    """The gradient for one reservoir behind all faces: the sum over ``F`` (kept as length 1)."""
    faces = {k: jnp.sum(getattr(g, k), axis=1, keepdims=True)
             for k in ("nrho", "temp", "vstream", "fraction")}  # fmt: skip
    return g._replace(**faces)


def composition(design: Design, g: Design, balance=None, fixed="number"):
    """``f64[R, F, S]``: gradients in the fractions that keep their sum at 1.

    With ``G = g.fraction`` (independent fractions, fixed ``nrho``) and ``M = nrho dJ/dnrho``:

    * ``balance=None``: in the amount ``c_s`` of species ``s`` added to a mixture that is then
      normalised, ``G_s - M``; their mean over the mixture is 0.
    * ``balance=b``: species ``s`` replaces species ``b``, ``G_s - G_b``.

    ``fixed="number"`` keeps the number density (at a given temperature also the pressure).
    ``fixed="mass"`` keeps the mass density: ``nrho`` then falls as the mean molecular mass rises,
    which adds ``-M (m_s - mean m) / mean m``, resp. ``-M (m_s - m_b) / mean m``."""
    if fixed not in ("number", "mass"):
        raise ValueError("fixed must be 'number' or 'mass'")
    shape = g.fraction.shape
    chi = design.fraction[: shape[1]]
    chi = chi / jnp.sum(chi, axis=1, keepdims=True)
    m = (g.nrho * design.nrho[: shape[1]])[..., None]
    mean_mass = jnp.sum(chi * design.mass, axis=1, keepdims=True)
    if balance is None:
        out, extra = g.fraction - m, design.mass - mean_mass
    else:
        out = g.fraction - g.fraction[..., balance : balance + 1]
        extra = jnp.broadcast_to(design.mass - design.mass[balance], chi.shape)
    return out if fixed == "number" else out - m * extra / mean_mass
