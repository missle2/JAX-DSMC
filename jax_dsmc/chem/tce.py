"""Total Collision Energy (TCE) reaction probabilities: SPARTA's ``react tce``.

``react_bird.cpp`` (``init``, the coefficients) and ``react_tce.cpp`` (``attempt``).  Everything
is a pure batched function of traced floats; species, reaction ids and the third body are
integers.  The prefactor is formed here from the file's five numbers and the primitive VSS pair
constants, so a gradient reaches all of them.

With ``ecc`` the collision energy that counts and ``z`` the internal degrees of freedom that
count, ``p = z + b + 1/2`` and ``q = z + 3/2 - omega``::

    P = eps sqrt(pi) A / (2 pi d^2) sqrt(mr / (2 k Tref)) Tref^(1 - omega)
        * Gamma(z + 5/2 - omega) / max(1e-6, Gamma(z + b + 3/2))
        * ((ecc - Ea) / k)^p * (ecc / k)^(-q)

which is SPARTA's product with the two powers of ``ecc - Ea`` merged.  ``p`` is therefore the
order of ``P`` at the threshold: zero is a jump, negative an integrable singularity.  Both occur
in ``air.tce``; pathwise differentiation misses the boundary term there (:func:`threshold`).
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import gamma, gammaln

from jax_dsmc.chem.tables import RECOMBINATION
from jax_dsmc.constants import K_BOLTZ

jax.config.update("jax_enable_x64", True)

GAMMA_FLOOR = 1.0e-6
"""SPARTA's floor on ``Gamma(z + b + 3/2)``."""
ROTDOF_MIN = 0.1
"""SPARTA adds rotational energy to ``ecc`` only above this mean rotational dof."""
NEWTON_STEPS = 60


class Threshold(NamedTuple):
    """Where a reaction opens and how: ``P -> amplitude * (ecc - energy)^exponent`` as
    ``ecc`` falls to ``energy``.  All ``f64[B, L]``, zero for absent reactions."""

    energy: jax.Array
    exponent: jax.Array
    amplitude: jax.Array


class _Pair(NamedTuple):
    """The reactions of each colliding pair with their constants, ``[B, L]``."""

    rid: jax.Array
    present: jax.Array
    ea: jax.Array
    cut: jax.Array  # the energy above which the reaction is open
    prefactor: jax.Array
    ecc: jax.Array
    z: jax.Array
    b: jax.Array
    omega: jax.Array


def _mode_temperature(theta, energy_k):
    """``T`` with ``sum_m theta_m / (exp(theta_m / T) - 1) = energy_k`` (K), for
    ``theta f64[B, M]`` padded with zeros and ``energy_k > 0``.

    The sum is convex in ``T`` and at least ``sum(T - theta / 2)``, so Newton from that bound
    descends monotonically.  Its last step is taken from a frozen iterate, which gives the
    derivative of the root by the implicit function theorem."""
    real = theta > 0.0
    th = jnp.where(real, theta, 1.0)
    modes = jnp.maximum(jnp.sum(real, axis=-1), 1)
    start = (energy_k + 0.5 * jnp.sum(jnp.where(real, th, 0.0), axis=-1)) / modes
    temp = lax.stop_gradient(start)
    for _ in range(NEWTON_STEPS):
        temp = lax.stop_gradient(_newton_step(temp, th, real, energy_k))
    return _newton_step(temp, th, real, energy_k)


def _newton_step(temp, th, real, energy_k):
    x = th / temp[..., None]
    occupation = jnp.exp(-x) / -jnp.expm1(-x)
    value = jnp.sum(jnp.where(real, th * occupation, 0.0), axis=-1)
    slope = jnp.sum(jnp.where(real, x * x * occupation * (1.0 + occupation), 0.0), axis=-1)
    return temp - (value - energy_k) / slope


def vibrational_dof(t, s, internal):
    """Instantaneous effective vibrational dof of a molecule with discrete levels, ``f64[B]``.

    One mode at level ``n``: ``2 n ln(1 + 1/n)``.  Several modes: ``2 evib / (k Tvib)`` with
    ``Tvib`` the temperature whose mean harmonic energy is ``evib``.  The level comes from
    ``vlevel``; SPARTA truncates ``evib / (k theta)``, which can lose one level to rounding."""
    modes = jnp.asarray(np.asarray(t.vibdof) // 2)[s]
    n = internal.vlevel[..., 0]
    excited = n > 0
    nf = jnp.where(excited, n, 1).astype(jnp.float64)
    single = jnp.where(excited, 2.0 * nf * jnp.log1p(1.0 / nf), 0.0)
    if max(t.vibdof) <= 2:
        return jnp.where(modes == 1, single, 0.0)
    hot = (modes > 1) & (internal.evib >= 1.0e-26)
    # closed lanes solve a harmless single-mode problem
    theta = jnp.where(
        hot[..., None], t.vibtemp[s], jnp.asarray([1.0] + [0.0] * (t.vibtemp.shape[1] - 1))
    )
    energy_k = jnp.where(hot, internal.evib / K_BOLTZ, 1.0)
    many = jnp.where(hot, 2.0 * energy_k / _mode_temperature(theta, energy_k), 0.0)
    return jnp.where(modes == 1, single, many)


def collision_energy(t, rx, cfg, isp, jsp, etrans, int_i, int_j):
    """``(ecc, z)``, each ``f64[B, L]``: the energy and internal dof that enter TCE."""
    rid = jnp.asarray(rx.pair_array())[isp, jsp]
    rotdof = jnp.asarray(t.rotdof, jnp.float64)
    ave_rot = 0.5 * (rotdof[isp] + rotdof[jsp])
    erot = int_i.erot + int_j.erot
    if cfg.partial_energy:
        z = rx.z[jnp.maximum(rid, 0)]
        rotates = ave_rot > ROTDOF_MIN
        share = jnp.where(rotates, erot / jnp.where(rotates, ave_rot, 1.0), 0.0)
        return etrans[..., None] + share[..., None] * z, z
    z = ave_rot
    if cfg.vibrate == "smooth":
        vibdof = jnp.asarray(t.vibdof, jnp.float64)
        z = z + 0.5 * (vibdof[isp] + vibdof[jsp])
    elif cfg.vibrate == "discrete":
        z = z + 0.5 * (vibrational_dof(t, isp, int_i) + vibrational_dof(t, jsp, int_j))
    ecc = etrans + erot + int_i.evib + int_j.evib
    shape = rid.shape
    return jnp.broadcast_to(ecc[..., None], shape), jnp.broadcast_to(z[..., None], shape)


def _pair(t, rx, cfg, isp, jsp, etrans, int_i, int_j):
    rid = jnp.asarray(rx.pair_array())[isp, jsp]
    r = jnp.maximum(rid, 0)
    diam, omega = t.vss.diam[isp, jsp][..., None], t.vss.omega[isp, jsp][..., None]
    tref, mr = t.vss.tref[isp, jsp][..., None], t.vss.mr[isp, jsp][..., None]
    ecc, z = collision_energy(t, rx, cfg, isp, jsp, etrans, int_i, int_j)
    b = rx.b[r]
    ea = rx.ea[r]
    return _Pair(
        rid=rid,
        present=rid >= 0,
        ea=ea,
        cut=jnp.maximum(ea, -rx.heat[r]),
        prefactor=_prefactor(rx, r, z, b, diam, omega, tref, mr),
        ecc=ecc,
        z=z,
        b=b,
        omega=jnp.broadcast_to(omega, z.shape),
    )


def _prefactor(rx, r, z, b, diam, omega, tref, mr):
    """Of reactions ``r``, energies in kelvin."""
    twice = np.array([2.0 if i == j else 1.0 for i, j in rx.reactants])
    rate = jnp.asarray(twice)[r] * rx.a[r] * jnp.sqrt(jnp.pi) / (2.0 * jnp.pi * diam**2)
    speed = jnp.sqrt(mr / (2.0 * K_BOLTZ * tref)) * tref ** (1.0 - omega)
    return rate * speed * jnp.exp(gammaln(z + 2.5 - omega)) / _gamma_floored(z + b + 1.5)


def _gamma_floored(x):
    """``max(1e-6, Gamma(x))``; ``Gamma(0) = inf`` as in C."""
    pole = x == 0.0
    return jnp.where(pole, jnp.inf, jnp.maximum(GAMMA_FLOOR, gamma(jnp.where(pole, 1.0, x))))


def _recombination_factor(rx, cfg, isp, jsp, rid, third, n_third):
    """``f64[B, L]``: 1 for D/E; ``boost * density`` for the recombination the third body
    maps to; 0 for the others, or without a third body (``third = -1``)."""
    if RECOMBINATION not in rx.kind:
        return jnp.ones(rid.shape)
    is_recomb = jnp.asarray(np.array([k == RECOMBINATION for k in rx.kind]))[jnp.maximum(rid, 0)]
    chosen = jnp.asarray(np.array(rx.recomb_of, np.int32))[isp, jsp, jnp.maximum(third, 0)]
    mine = (third >= 0)[..., None] & (chosen[..., None] == rid)
    density = jnp.broadcast_to(n_third, third.shape)[..., None]
    return jnp.where(is_recomb, jnp.where(mine, cfg.recomb_boost * density, 0.0), 1.0)


def probabilities(t, rx, cfg, isp, jsp, etrans, int_i, int_j, third, n_third):
    """Probability of each of the pair's reactions given a collision, ``f64[B, L]``, file order.

    Args:
        t, rx, cfg: ``SpeciesTable``, ``ReactionData``, ``ChemStatic``.
        isp, jsp: ``i32[B]``.
        etrans: ``f64[B]`` relative translational energy.
        int_i, int_j: ``Internal`` of the two reactants.
        third: ``i32[B]`` species of the third body, ``-1`` when none was chosen.  The caller
            chooses one with probability ``1 / cfg.recomb_boost`` (SPARTA).
        n_third: ``f64`` number density of the cell.

    Closed, absent and unselected reactions are exactly 0 with zero, finite gradients.  Values
    are SPARTA's raw ones and may exceed 1, singly or in sum: :func:`choose` and
    :func:`selection_probabilities` say what happens then."""
    rid = jnp.asarray(rx.pair_array())[isp, jsp]
    factor = _recombination_factor(rx, cfg, isp, jsp, rid, third, n_third)
    if cfg.partial_energy:
        return factor * _tabulated(t, rx, isp, jsp, etrans, int_i.erot + int_j.erot)
    pair = _pair(t, rx, cfg, isp, jsp, etrans, int_i, int_j)
    is_open = pair.present & (pair.ecc > pair.cut) & (pair.ecc > 0.0)
    excess = jnp.where(is_open, pair.ecc - pair.ea, K_BOLTZ) / K_BOLTZ
    total = jnp.where(is_open, pair.ecc, K_BOLTZ) / K_BOLTZ
    power = (pair.z + pair.b + 0.5) * jnp.log(excess)
    power = power - (pair.z + 1.5 - pair.omega) * jnp.log(total)
    return jnp.where(is_open, factor * pair.prefactor * jnp.exp(power), 0.0)


class _Row(NamedTuple):
    """Constants of the reactions of every species pair, ``[S * S, L]``: with
    ``partial_energy`` they do not depend on the collision."""

    log_prefactor: jax.Array  # the powers of k folded in
    share: jax.Array  # z over the pair's mean rotational dof
    p: jax.Array
    q: jax.Array
    ea: jax.Array
    cut: jax.Array  # inf where absent


def _rows(t, rx):
    n, rid = t.n_species, jnp.asarray(rx.pair_array())
    r = jnp.maximum(rid, 0)
    rotdof = np.asarray(t.rotdof, float)
    ave = 0.5 * (rotdof[:, None] + rotdof[None, :])[..., None]
    z, b, ea = rx.z[r], rx.b[r], rx.ea[r]
    share = z * np.where(ave > ROTDOF_MIN, 1.0 / np.maximum(ave, ROTDOF_MIN), 0.0)
    pair = [getattr(t.vss, f)[..., None] for f in ("diam", "omega", "tref", "mr")]
    prefactor = _prefactor(rx, r, z, b, *pair)
    p, q = z + b + 0.5, z + 1.5 - pair[1]
    cut = jnp.where(rid >= 0, jnp.maximum(ea, -rx.heat[r]), jnp.inf)
    row = _Row(jnp.log(prefactor) + (q - p) * jnp.log(K_BOLTZ), share, p, q, ea, cut)
    return jax.tree.map(functools.partial(jnp.reshape, shape=(n * n, rid.shape[-1])), row)


def _tabulated(t, rx, isp, jsp, etrans, erot):
    c = jax.tree.map(functools.partial(_at, isp * t.n_species + jsp), _rows(t, rx))
    ecc = etrans[..., None] + c.share * erot[..., None]
    is_open = (ecc > c.cut) & (ecc > 0.0)
    excess = jnp.where(is_open, ecc - c.ea, 1.0)
    total = jnp.where(is_open, ecc, 1.0)
    power = c.log_prefactor + c.p * jnp.log(excess) - c.q * jnp.log(total)
    return jnp.where(is_open, jnp.exp(jnp.where(is_open, power, 0.0)), 0.0)


def _at(index, a):
    return a[index]


def threshold(t, rx, cfg, isp, jsp, int_i, int_j):
    """:class:`Threshold` of each of the pair's reactions, without the recombination factor.

    The boundary term an adjoint needs when an energy crosses ``energy``: a jump of height
    ``amplitude`` when ``exponent = 0``, unbounded when negative.  Three cases:

    * ``Ea > 0`` and ``Ea >= -heat``: exponent ``z + b + 1/2``;
    * ``Ea = 0 >= -heat``: exponent ``b - 1 + omega``;
    * ``-heat > Ea``: SPARTA cuts the reaction off at ``-heat``, a jump of ``P(-heat)``.

    ``energy`` is a level of ``ecc``, not of ``etrans``.  ``Ea < 0`` has no reachable threshold
    (exponent and amplitude 0)."""
    zero = jnp.zeros(isp.shape)
    pair = _pair(t, rx, cfg, isp, jsp, zero, int_i, int_j)
    p, q = pair.z + pair.b + 0.5, pair.z + 1.5 - pair.omega
    jump = pair.present & (pair.cut > pair.ea) & (pair.cut > 0.0)
    usual = pair.present & ~jump & (pair.ea > 0.0)
    free = pair.present & ~jump & (pair.cut == 0.0)
    safe_ea = jnp.where(usual, pair.ea, K_BOLTZ) / K_BOLTZ
    gap = jnp.where(jump, pair.cut - pair.ea, K_BOLTZ) / K_BOLTZ
    level = jnp.where(jump, pair.cut, K_BOLTZ) / K_BOLTZ
    exponent = jnp.where(usual, p, jnp.where(free, p - q, 0.0))
    height = jnp.where(usual, jnp.exp(-q * jnp.log(safe_ea)), jnp.where(free, 1.0, 0.0))
    height = jnp.where(jump, jnp.exp(p * jnp.log(gap) - q * jnp.log(level)), height)
    amplitude = pair.prefactor * height * jnp.exp(-exponent * jnp.log(K_BOLTZ))
    return Threshold(jnp.where(pair.present, pair.cut, 0.0), exponent, amplitude)


def choose(p, u, cfg):
    """The reaction that happens: column ``i32[B]`` of the pair's list, ``-1`` for none.

    ``"sparta"``: the first column whose running sum exceeds ``u``.  A total above 1 always
    reacts and truncates the later file entries.  ``"normalised"``: the running sum is divided
    by the total when that exceeds 1, so the channels keep their ratios."""
    running = jnp.cumsum(p, axis=-1)
    if cfg.channel_choice == "normalised":
        running = running / jnp.maximum(running[..., -1:], 1.0)
    hit = running > u[..., None]
    if cfg.channel_choice == "normalised":
        # rounding may leave a saturated sum just below 1
        last = p.shape[-1] - 1 - jnp.argmax(p[..., ::-1] > 0.0, axis=-1)
        full = jnp.sum(p, axis=-1) >= 1.0
        hit = hit | (full[..., None] & (jnp.arange(p.shape[-1]) == last[..., None]))
    column = jnp.argmax(hit, axis=-1).astype(jnp.int32)
    return lax.stop_gradient(jnp.where(jnp.any(hit, axis=-1), column, -1))


def selection_probabilities(p, cfg):
    """The probability that :func:`choose` returns each column, ``f64[B, L]``; one minus the
    sum is that of no reaction.  Equal to ``p`` while the total is at most 1."""
    if cfg.channel_choice == "normalised":
        return p / jnp.maximum(jnp.sum(p, axis=-1, keepdims=True), 1.0)
    running = jnp.minimum(jnp.cumsum(p, axis=-1), 1.0)
    return jnp.diff(running, axis=-1, prepend=0.0)
