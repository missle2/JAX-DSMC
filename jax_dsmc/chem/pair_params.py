"""Gradients of the gas-phase parameters from virtual pairs.

Interface.  :func:`gradient` takes the same pairs, field and uniforms as ``increments.increment``
and a weight per row, ``w = 1/2 * (reactant weight of the pair)``, and returns the increments and
the :class:`Gradient` summed over the rows, for all parameters and all ``R`` columns at once.  Sum
the gradients over chunks, steps and substeps, then call :func:`to_inputs` once.

**Parts** (chem_adjoint.tex, eq. param), with ``p`` the effective probability of the drawn
reaction, ``D`` its bracket over the elastic one and ``P`` the total probability::

    w [ d log q (Phi_el + p D) + dp D                          rates: A, b, diam, tref, omega
        + (1 - P) (d log density_el Phi_el                     shapes: alpha, omega
                   + sum_modes d phi_m (Psi_m,on - Psi_m,off))       relaxation numbers
        + p (d log density_react (Psi_r - lambda - lambda_*)
             + d Psi_r / d heat) ]                             pathwise through the pool
    + the threshold term of Ea                                 chem/threshold.py

Everything but the last two lines is the reverse derivative of one scalar built from the
forward's kernels with constant coefficients (:func:`_score_terms`), so one backward pass gives
every table entry.  Angles, energy fractions and probabilities are scored, which needs values
only; the heat moves the energy shell and is followed through the products.

**Relaxation numbers.**  The score ``d phi / phi`` of the decision taken has variance ``1 / phi``.
Instead one mode is drawn, its decision reversed, and the collision redone with the other uniforms
kept: two more queries whatever the number of modes.

**Which derivative.**  ``ea`` is that of raising ``Ea`` alone and ``heat`` that of raising ``heat``
alone; for a dissociation the physical control moves both, ``ea_tied = ea - heat``, and is two-sided.
Masses, vibrational temperatures and the file's ``z`` are not offered.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from jax_dsmc.chem import collide, energy, increments, threshold
from jax_dsmc.chem.increments import at_column, per_row
from jax_dsmc.chem.tables import DISSOCIATION, NONE, RECOMBINATION, build_species
from jax_dsmc.collide.vss import collision_rate

jax.config.update("jax_enable_x64", True)

U_MIN = 1e-300
INPUTS = (
    "diam", "omega", "tref", "alpha", "rotrel", "vibrel", "zrot_inf", "tstar", "vibc1", "vibc2",
    "pair_value",
)  # fmt: skip
"""Fields of ``SpeciesData`` whose gradient is complete."""


class Gradient(NamedTuple):
    """Cotangents summed over rows, with a leading axis ``R``."""

    table: object  # SpeciesTable
    a: jax.Array  # f64[R, reactions]
    b: jax.Array
    ea: jax.Array
    heat: jax.Array


class _Terms(NamedTuple):
    """Per-row scalars whose derivatives are wanted; as coefficients, ``f64[B, R]``."""

    log_q: jax.Array
    chance: jax.Array  # effective probability of the drawn reaction over its value pi
    elastic: jax.Array  # log density of angle and fractions
    phi: jax.Array  # exchange probability of the flipped mode
    react: jax.Array  # log density of angle, fractions and levels


# --- the scored scalars -----------------------------------------------------


def _log_angle(alpha, u):
    """``log`` density of the deflection angle drawn from ``u``, held, as a function of ``alpha``."""
    log_half = jnp.log(jnp.maximum(u, U_MIN)) / lax.stop_gradient(alpha)
    return jnp.log(alpha) + (alpha - 1.0) * log_half


def _bodies(rx, pairs, reaction):
    """Species ``(a, b, c)`` that ``collide.collide_pair`` hands to the disposal, ``merges``."""
    r = jnp.maximum(reaction, 0)
    kind = np.array(rx.kind)
    product = jnp.asarray(np.array(rx.products, np.int32))[r]
    merges = (reaction >= 0) & jnp.asarray(kind == RECOMBINATION)[r]
    splits = (reaction >= 0) & jnp.asarray(kind == DISSOCIATION)[r]
    b = jnp.where(merges, pairs.third.species, product[..., 1])
    return product[..., 0], b, jnp.where(splits, product[..., 2], NONE), merges


def _pool(t, rx, pairs, reaction, a, merges):
    """The energy the products share, as in ``collide.collide_pair``; follows ``rx.heat``."""
    one, two, third = pairs.one, pairs.two, pairs.third
    pool = increments.relative_energy(t, pairs)
    pool = pool + collide._energy_of(one.internal) + collide._energy_of(two.internal)
    pool = pool + rx.heat[jnp.maximum(reaction, 0)]
    if RECOMBINATION in rx.kind:
        vcm = collide._centre(t, one.species, two.species, one.v, two.v)
        more = collide._relative_energy(t, a, third.species, vcm, third.v)
        pool = pool + jnp.where(merges, more + collide._energy_of(third.internal), 0.0)
    return jnp.maximum(pool, 0.0)


def _react_score(t, rx, cfg, pairs, reaction, u):
    """``log`` density of what a reaction draws: fractions, levels, angle."""
    a, b, c, merges = _bodies(rx, pairs, reaction)
    pool = _pool(t, rx, pairs, reaction, a, merges)
    width = energy.n_uniforms_dispose(t, cfg)
    log_p = energy.dispose_scored(t, cfg, a, b, c, pool, u.energy[..., :width], True)[-1]
    log_p = log_p + _log_angle(t.vss.alpha[a, b], u.chi)
    if cfg.dissociation_scatter == "two_stage" and DISSOCIATION in rx.kind:
        w, k = t.vss.omega, jnp.maximum(c, 0)
        shape = 2.5 - (w[a, a] + w[b, b] + w[k, k]) / 3.0
        dof = np.full(jnp.shape(pool), 3)
        _, inner = energy._fraction(energy.pool_fraction, dof, shape, u.split[..., :3], True)
        log_p = log_p + jnp.where(c >= 0, inner, 0.0)
    return log_p


def _elastic_trace(t, cfg, pairs, u):
    one, two = pairs.one, pairs.two
    width = energy.n_uniforms_exchange(t, cfg)
    return energy.exchange_traced(
        t, cfg, one.species, two.species, increments.relative_energy(t, pairs),
        one.internal, two.internal, u.energy[..., :width], shapes_scored=True,
    )[-1]  # fmt: skip


def _score_terms(inputs, rx, cfg, pairs, u, branch, mode):
    """:class:`_Terms` as a function of ``inputs = (table, a, b, heat)``.  ``Ea`` is held: its
    derivative is :mod:`jax_dsmc.chem.threshold`'s."""
    t, a, b, heat = inputs
    one, two = pairs.one, pairs.two
    log_q = jnp.log(collision_rate(one.v, two.v, one.species, two.species, t.vss) + U_MIN)
    trace = _elastic_trace(t, cfg, pairs, u)
    elastic = trace.log_draws + _log_angle(t.vss.alpha[one.species, two.species], u.chi)
    phi = at_column(trace.phi, mode) if trace.phi.shape[-1] else jnp.zeros_like(log_q)
    if branch is None:
        return _Terms(log_q, jnp.zeros_like(log_q), elastic, phi, jnp.zeros_like(log_q))
    rates = dataclasses.replace(rx, a=a, b=b)
    p = increments.chances(t, rates, cfg, pairs).total
    chance = at_column(p, branch.column) / branch.pi
    after = _react_score(t, dataclasses.replace(rx, heat=heat), cfg, pairs, branch.reaction, u)
    return _Terms(log_q, chance, elastic, phi, after)


# --- the branches with values -----------------------------------------------


def _flip(t, cfg, pairs, u):
    """``(mode, sign over its probability, Uniforms with that decision reversed)``."""
    columns = energy.decision_columns(t, cfg)
    trace = _elastic_trace(t, cfg, pairs, u)
    dof = [jnp.asarray(d)[p.species] for p in (pairs.one, pairs.two)
           for d, used in ((t.rotdof, energy._rot_draws(t, cfg)),
                           (t.vibdof, energy._vib_draws(t, cfg))) if used]  # fmt: skip
    has = jnp.stack(dof, axis=-1) > 0
    count = jnp.sum(has, axis=-1)
    # the k-th mode present, k uniform
    k = jnp.minimum((u.mode * count).astype(jnp.int32), jnp.maximum(count - 1, 0))
    mode = jnp.argmax(jnp.cumsum(has, axis=-1) > k[..., None], axis=-1).astype(jnp.int32)
    on = at_column(trace.on, mode)
    hit = jnp.asarray(columns)[mode][..., None] == jnp.arange(u.energy.shape[-1])
    drawn = jnp.where(hit, jnp.where(on, 2.0, 0.0)[..., None], u.energy)
    return mode, jnp.where(on, 1.0, -1.0) * count, u._replace(energy=drawn)


def _reacted_values(heat, field, t, rx, cfg, pairs, reaction, u):
    """Values of the three products, stacked ``[3, B, R]``, as a function of ``heat f64[B]``."""
    # the pool takes the heat of each row's own reaction; an energy added to I's rotation is the
    # same to the pool and leaves the tables alone
    moved = pairs.one.internal._replace(erot=pairs.one.internal.erot + heat)
    pairs = pairs._replace(one=pairs.one._replace(internal=moved))
    after = increments.reacting_products(t, rx, cfg, pairs, reaction, u)
    return jnp.stack(increments.ask(field, list(after)))


def _own(field, pairs, u, merges, own):
    known, todo = increments._own_values(own, u, pairs, merges)
    return known if known else increments.ask(field, todo)


# --- the gradient -----------------------------------------------------------


def _inert(before, values, flipped, stays=1.0):
    """Coefficients of the elastic branch, taken with probability ``stays``; its increment."""
    plain = values[0] + values[1] - before[0] - before[1]
    zero = jnp.zeros_like(plain)
    c = _Terms(plain, zero, stays * plain, stays * flipped, zero)
    return c, increments.Increment(plain, zero, zero)


def gradient(field, t, rx, cfg, pairs, u, w, temp, own=None, parts="both"):
    """``(Increment, Gradient)`` of ``B`` virtual pairs with weights ``w f64[B]``.

    ``temp f64[B]``: a temperature of the pairs of the row's cell, which sets the width and the
    slope of the threshold kernel (not its limit).  The other arguments as in
    ``increments.increment``.  Queries per row: 2 elastic, 2 with one exchange reversed, 3
    products and one directional derivative of these, 3 before (none with ``own``).

    ``parts``: ``"both"``; or ``"elastic"``, what a random partner should give (no reacting
    queries), and ``"reactions"``, what a partner from ``increments.focus`` should."""
    pairs = increments.ordered(pairs, u)
    here = (pairs.one.species >= 0) & (pairs.two.species >= 0)
    w = jnp.where(here, w, 0.0)
    after, _ = increments.elastic_products(t, cfg, pairs, u)
    mode, sign, points = jnp.zeros(w.shape, jnp.int32), jnp.zeros(w.shape), list(after)
    if energy.decision_columns(t, cfg) and parts != "reactions":
        mode, sign, other = _flip(t, cfg, pairs, u)
        points += list(increments.elastic_products(t, cfg, pairs, other)[0])
    values = increments.ask(field, points)
    flipped = values[0] + values[1] - sum(values[2:4]) if values[2:] else 0.0 * values[0]
    flipped = per_row(sign) * flipped
    reacts = increments.has_reactions(rx, cfg)
    branch, merges = None, jnp.zeros(w.shape, bool)
    if reacts:
        p, branch, merges = increments.branches(t, rx, cfg, pairs, u)
    before = _own(field, pairs, u, merges, own)
    if not reacts:
        c, out = _inert(before, values, flipped)
        return out, _pull(c, None, None, t, rx, cfg, pairs, u, branch, mode, w)
    stays = per_row(1.0 - jnp.sum(p.total, axis=-1))
    if parts == "elastic":
        c, out = _inert(before, values, flipped, stays)
        g = _pull(c, None, None, t, rx, cfg, pairs, u, None, mode, w)
        none = jnp.zeros((g.a.shape[0], rx.n_reactions))
        return out, Gradient(g.table, none, none, none, none)
    zero = jnp.zeros(w.shape)
    new, along = jax.jvp(
        functools.partial(
            _reacted_values, field=field, t=t, rx=rx, cfg=cfg, pairs=pairs,
            reaction=branch.reaction, u=u,
        ), (zero,), (zero + 1.0,),
    )  # fmt: skip
    out, plain, d = increments.combine(p, branch, merges, before, values, new, zero + 1.0)
    share = per_row(at_column(p.total, branch.column) / branch.pi)
    c = _Terms(plain + share * d, d, stays * plain, stays * flipped, share * (d + plain))
    if parts == "reactions":
        c = c._replace(log_q=share * d, elastic=0.0 * plain)
        out = out._replace(two=out.two - plain)
    slopes = threshold.slopes(t, rx, cfg, pairs, temp)
    edges = [at_column(s, branch.column[:, None] * jnp.ones((1, s.shape[1]), jnp.int32))
             / branch.pi[:, None] for s in slopes]  # fmt: skip
    heat = share * jnp.sum(along, axis=0)
    return out, _pull(c, (edges, d), heat, t, rx, cfg, pairs, u, branch, mode, w)


def _pull(c, edge, heat, t, rx, cfg, pairs, u, branch, mode, w):
    """:class:`Gradient` from the coefficients ``c`` of the scored scalars, the threshold weights
    ``edge`` and the pathwise derivatives ``heat``."""
    empty = jnp.zeros(0)
    parts = (t, rx.a, rx.b, rx.heat) if branch is not None else (t, empty, empty, empty)
    f = functools.partial(
        _score_terms, rx=rx, cfg=cfg, pairs=pairs, u=u, branch=branch, mode=mode
    )  # fmt: skip
    _, back = jax.vjp(f, parts)
    by_column = jax.tree.map(functools.partial(_columns_first, w), c)
    ((table, a, b, by_heat),) = jax.vmap(back)(by_column)
    if branch is None:
        return Gradient(table, a, b, a, a)
    listed = jnp.asarray(rx.pair_array())[pairs.one.species, pairs.two.species]
    (by_ea, by_cut), d = edge
    size = rx.n_reactions
    ea = _by_reaction(listed, by_ea[..., None] * (per_row(w) * d)[:, None, :], size)
    cut = _by_reaction(listed, by_cut[..., None] * (per_row(w) * d)[:, None, :], size)
    path = _by_reaction(branch.reaction, per_row(w) * heat, size)
    return Gradient(table, a, b, ea, by_heat + cut + path)


def _columns_first(w, c):
    return (per_row(w) * c).T


def _by_reaction(rid, a, size):
    """``f64[R, size]``: rows of ``a [..., R]`` summed by reaction id (-1: dropped)."""
    at = jnp.where(rid >= 0, rid, size).reshape(-1)
    return jnp.zeros((size, a.shape[-1])).at[at].add(a.reshape(-1, a.shape[-1]), mode="drop").T


def to_inputs(data, g: Gradient):
    """The gradient with respect to the numbers of the input files, ``{name: f64[R, ...]}``:
    :data:`INPUTS` of ``SpeciesData``, and ``a``, ``b``, ``ea``, ``heat``, ``ea_tied`` of the
    reactions.  ``g`` summed over everything: this pulls it once through ``build_species``."""
    _, back = jax.vjp(build_species, data)
    (by_data,) = jax.vmap(back)(g.table)
    out = {name: getattr(by_data, name) for name in INPUTS}
    return out | {"a": g.a, "b": g.b, "ea": g.ea, "heat": g.heat, "ea_tied": g.ea - g.heat}
