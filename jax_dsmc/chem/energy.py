"""Internal energy: equilibrium sampling, relaxation numbers, Larsen-Borgnakke exchange.

SPARTA's algorithms (``collide_vss.cpp``, ``particle.cpp``, ``fix_vibmode.cpp``) as pure batched
kernels: uniforms come in, no key is drawn here.  Three representation changes, none of which
changes a distribution:

1. Rejection loops are replaced by exact transforms.  A mode group of ``d`` degrees of freedom
   sharing a pool with a rest of shape ``b`` takes a ``Beta(d/2, b)`` fraction, built by stick
   breaking: each pair of dof leaves ``U^(1/shape)`` of the pool, and an odd dof takes
   ``Beta(1/2, b) = (1 - U^(1/(b - 1/2))) cos^2(2 pi U')`` (:func:`pool_fraction`).
2. Discrete levels ``p_n ~ (1 - n eps / E)^b`` are drawn by inverting their cumulative sum in
   closed form (:mod:`jax_dsmc.chem.levels`), with no highest level.
3. The pool temperature of the reacting disposal is Newton-converged, not stopped at 1e-4.

**Gradients.**  Continuous energies are reparameterised (pathwise).  Decisions -- does a mode
exchange, which level -- carry none: :func:`exchange_scored` / :func:`dispose_scored` return the
log-probability of the decisions taken, whose derivative is the missing score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import gammaln

from jax_dsmc.chem import levels
from jax_dsmc.chem.tables import SpeciesTable
from jax_dsmc.constants import K_BOLTZ

jax.config.update("jax_enable_x64", True)

U_MIN = 1e-300
"""Floor of a uniform before its logarithm (``U = 0`` has probability 2^-53)."""
POOL_ITERATIONS = 12
"""Newton steps of :func:`pool_temperature`; monotone from above, the function is convex."""
_CHOICES = {
    "rotate": ("smooth", "no"),
    "vibrate": ("no", "smooth", "discrete"),
    "relax": ("constant", "variable"),
    "dissociation_scatter": ("sparta", "two_stage"),
    "channel_choice": ("sparta", "normalised"),
}


class Internal(NamedTuple):
    """Internal energy of a batch of particles.  A pytree."""

    erot: jax.Array
    """``f64[B]`` rotational energy, J."""
    evib: jax.Array
    """``f64[B]`` total vibrational energy, J."""
    vlevel: jax.Array | None = None
    """``i32[B, M]`` levels per mode; ``None`` unless ``vibrate = "discrete"``."""


@dataclass(frozen=True)
class ChemStatic:
    """Static options of the chemistry (SPARTA's defaults)."""

    rotate: str = "smooth"
    vibrate: str = "no"
    relax: str = "constant"
    partial_energy: bool = True
    recomb_boost: float = 1000.0
    tally_only: bool = False
    """``react_modify compute_chem_rates yes``: reactions are counted, not performed."""
    dissociation_scatter: str = "sparta"
    channel_choice: str = "sparta"
    cap_margin: float = 1.2
    """Collision cap over the bound from the cell's own particle speeds
    (``collide.collision_cap``).  Tighter means fewer attempts but a noisier accept/reject score."""
    spare_rows: int = 8
    """Rows a cell's member list keeps free for reaction products."""

    def __post_init__(self):
        for name, allowed in _CHOICES.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if self.cap_margin < 1.0 or self.spare_rows < 0 or self.recomb_boost < 1.0:
            raise ValueError("cap_margin >= 1, spare_rows >= 0, recomb_boost >= 1 are required")


# --- static layout ----------------------------------------------------------


def _rot_draws(t, cfg):
    """Uniforms of one rotational energy draw."""
    if cfg.rotate == "no" or max(t.rotdof) == 0:
        return 0
    return 3 if 3 in t.rotdof else 1


def _vib_draws(t, cfg):
    """Uniforms of one draw of all vibrational modes (one per mode)."""
    return 0 if cfg.vibrate == "no" else max(t.vibdof) // 2


def n_uniforms_exchange(t: SpeciesTable, cfg: ChemStatic) -> int:
    """Length of the last axis of ``u`` in :func:`exchange` (static)."""
    rot, vib = _rot_draws(t, cfg), _vib_draws(t, cfg)
    return 2 * (rot + (rot > 0) + vib + (vib > 0))


def decision_columns(t: SpeciesTable, cfg: ChemStatic) -> tuple:
    """Columns of ``u`` in :func:`exchange` that decide whether a mode exchanges, in the order of
    :attr:`Trace.phi`.  A mode exchanges where its uniform is at most its probability, so 0 there
    makes it exchange and 2 prevents it."""
    rot, vib = _rot_draws(t, cfg), _vib_draws(t, cfg)
    half = n_uniforms_exchange(t, cfg) // 2
    one = ((0,) if rot else ()) + ((rot + (rot > 0),) if vib else ())
    return tuple(start + k for start in (0, half) for k in one)


def n_uniforms_dispose(t: SpeciesTable, cfg: ChemStatic) -> int:
    """Length of the last axis of ``u`` in :func:`dispose` (static)."""
    return 3 * n_uniforms_sample(t, cfg)


def n_uniforms_sample(t: SpeciesTable, cfg: ChemStatic) -> int:
    """Length of the last axis of ``u`` in :func:`sample_internal` (static)."""
    return _rot_draws(t, cfg) + _vib_draws(t, cfg)


def check(t: SpeciesTable, cfg: ChemStatic):
    """Host-side input check; raises on data the chosen styles cannot run with."""
    modes = np.asarray(t.vibtemp).shape[1]
    for s, name in enumerate(t.names):
        n = t.vibdof[s] // 2
        if t.rotdof[s] not in (0, 2, 3) or t.vibdof[s] % 2:
            raise ValueError(f"{name}: rotdof must be 0, 2 or 3 and vibdof even")
        cold = n > modes or np.any(np.asarray(t.vibtemp)[s, :n] <= 0.0)
        if cfg.vibrate == "discrete" and n and cold:
            raise ValueError(f"{name}: {n} vibrational temperatures > 0 are needed")
        if cfg.relax == "variable":
            if cfg.rotate != "no" and t.rotdof[s] and float(t.zrot_inf[s]) <= 0.0:
                raise ValueError(f"{name}: variable rotational relaxation needs Zrot_inf > 0")
            if cfg.vibrate != "no" and n and float(t.vibc1[s]) <= 0.0:
                raise ValueError(f"{name}: variable vibrational relaxation needs C1 > 0")


def no_internal(t: SpeciesTable, cfg: ChemStatic, shape) -> Internal:
    """Zero internal energy for a batch ``shape``."""
    zero = jnp.zeros(shape, jnp.float64)
    level = None
    if cfg.vibrate == "discrete":
        level = jnp.zeros((*shape, t.vibtemp.shape[1]), jnp.int32)
    return Internal(zero, zero, level)


# --- distributions ----------------------------------------------------------


def pool_fraction(dof, b, u):
    """Fraction a group of ``dof`` (0, 2 or 3) classical dof takes: ``Beta(dof/2, b)``.

    ``b`` is the shape of everything the group shares the pool with (translation alone:
    ``5/2 - omega``; SPARTA's exponent plus one).  ``u`` is ``[B, 1]`` if no group has 3 dof,
    else ``[B, 3]``.  For two dof this is SPARTA's ``1 - U^(1/b)``.  Exact, and differentiable
    in ``b``.
    """
    log_u = jnp.log(jnp.maximum(u, U_MIN))
    if u.shape[-1] == 1:
        return jnp.where(dof == 2, -jnp.expm1(log_u[..., 0] / b), 0.0)
    three = dof == 3
    pair = -jnp.expm1(log_u[..., 0] / jnp.where(three, b + 0.5, b))
    odd = -jnp.expm1(log_u[..., 1] / (b - 0.5)) * jnp.cos(2.0 * jnp.pi * u[..., 2]) ** 2
    # fractions of what is left add up without cancelling: x = p + (1 - p) q
    return jnp.where(dof >= 2, pair + jnp.where(three, (1.0 - pair) * odd, 0.0), 0.0)


def log_fraction_density(x, dof, b):
    """``log`` density of :func:`pool_fraction` at ``0 < x < 1``: ``Beta(dof/2, b)``."""
    a = 0.5 * dof
    norm = gammaln(a + b) - gammaln(a) - gammaln(b)
    return norm + (a - 1.0) * jnp.log(x) + (b - 1.0) * jnp.log1p(-x)


def level_log_probabilities(energy, theta, exponent, max_level):
    """``f64[B, max_level + 1]``: ``log p_n``, ``p_n ~ (1 - n k theta / energy)^exponent``.

    ``-inf`` for levels above ``energy``.  Bird (1994) eq. 5.61, SPARTA's ``State_prob``.  With
    ``exponent > 0`` a level's probability vanishes as it opens, so differentiating these is the
    whole derivative: there is no boundary term.
    """
    n = jnp.arange(max_level + 1)
    safe = jnp.where(energy > 0.0, energy, 1.0)[..., None]
    left = 1.0 - n * K_BOLTZ * theta[..., None] / safe
    open_ = (left > 0.0) & (energy[..., None] > 0.0)
    log_w = jnp.where(open_, exponent[..., None] * jnp.log(jnp.where(open_, left, 1.0)), -jnp.inf)
    # no energy: the ground level
    log_w = jnp.where((energy[..., None] <= 0.0) & (n == 0), 0.0, log_w)
    top = lax.stop_gradient(jnp.max(log_w, axis=-1, keepdims=True))
    weight = jnp.where(jnp.isfinite(log_w), jnp.exp(jnp.where(open_, log_w - top, 0.0)), 0.0)
    return log_w - top - jnp.log(jnp.sum(weight, axis=-1, keepdims=True))


def draw_level(log_p, u):
    """``i32[B]``: inverse-CDF draw of a level, and its (differentiable) ``log p``."""
    cdf = jnp.cumsum(jnp.exp(lax.stop_gradient(log_p)), axis=-1)
    n = jnp.sum(cdf <= (u * cdf[..., -1])[..., None], axis=-1).astype(jnp.int32)
    return n, jnp.take_along_axis(log_p, n[..., None], axis=-1)[..., 0]


def _draw(go, pool, theta, exponent, u):
    """``(n, log p_n)`` of a level at energy ``pool`` in the lanes ``go``; else the ground level."""
    x = jnp.where(go, jnp.maximum(pool, 0.0) / (K_BOLTZ * theta), 0.0)
    a = jnp.where(go, exponent, 1.0)
    n = lax.stop_gradient(levels.level_invert(x, a, u))
    return n, levels.log_p_level(n, x, a)


def _modes(t, s):
    """``(active, theta)`` ``[B, M]`` of species ``s``; ``theta`` is 1 where inactive."""
    theta = t.vibtemp[s]
    count = jnp.asarray(t.vibdof)[s] // 2
    on = (jnp.arange(theta.shape[-1]) < count[..., None]) & (theta > 0.0)
    return on, jnp.where(on, theta, 1.0)


# --- equilibrium ------------------------------------------------------------


def sample_internal(t: SpeciesTable, cfg: ChemStatic, s, temp, u, temp_vib=None) -> Internal:
    """Equilibrium internal energy of species ``s`` at ``temp`` (vibration at ``temp_vib``).

    ``Particle::erot`` / ``evib`` and ``FixVibmode::update_custom``.  ``u`` is
    ``[B, n_uniforms_sample]``.  Pathwise in the temperatures except the discrete levels, whose
    score is in :func:`log_internal_density`.
    """
    temp_vib = temp if temp_vib is None else temp_vib
    rot, vib = _rot_draws(t, cfg), _vib_draws(t, cfg)
    e = -jnp.log(jnp.maximum(u, U_MIN))
    out = no_internal(t, cfg, jnp.shape(s))
    erot, evib, level = out
    if rot:
        dof = jnp.asarray(t.rotdof)[s]
        x = jnp.where(dof >= 2, e[..., 0], 0.0)
        if rot == 3:
            x = x + jnp.where(dof == 3, e[..., 1] * jnp.cos(2.0 * jnp.pi * u[..., 2]) ** 2, 0.0)
        erot = x * K_BOLTZ * temp
    if vib:
        e = e[..., rot:]
        if cfg.vibrate == "smooth":
            on = jnp.arange(vib) < (jnp.asarray(t.vibdof)[s] // 2)[..., None]
            evib = jnp.sum(jnp.where(on, e, 0.0), axis=-1) * K_BOLTZ * temp_vib
        else:
            on, theta = _modes(t, s)
            on, theta = on[..., :vib], theta[..., :vib]
            scaled = lax.stop_gradient(e * jnp.expand_dims(temp_vib, -1) / theta)
            n = jnp.where(on, jnp.floor(scaled), 0.0).astype(jnp.int32)
            evib = K_BOLTZ * jnp.sum(n * jnp.where(on, theta, 0.0), axis=-1)
            level = level.at[..., :vib].set(n)
    return Internal(erot, evib, level)


def log_internal_density(t: SpeciesTable, cfg: ChemStatic, s, internal, temp, temp_vib=None):
    """``log`` density (levels: probability) of :func:`sample_internal`'s distribution.

    Its derivative in the temperatures is the score of a birth or a diffuse re-emission.
    """
    temp_vib = temp if temp_vib is None else temp_vib
    out = jnp.zeros(jnp.shape(s))
    if _rot_draws(t, cfg):
        out = out + _log_gamma_energy(internal.erot, jnp.asarray(t.rotdof)[s], temp)
    if cfg.vibrate == "smooth" and _vib_draws(t, cfg):
        out = out + _log_gamma_energy(internal.evib, jnp.asarray(t.vibdof)[s], temp_vib)
    elif cfg.vibrate == "discrete" and _vib_draws(t, cfg):
        on, theta = _modes(t, s)
        x = theta / jnp.expand_dims(temp_vib, -1)
        log_p = jnp.log(-jnp.expm1(-x)) - internal.vlevel * x
        out = out + jnp.sum(jnp.where(on, log_p, 0.0), axis=-1)
    return out


def _log_gamma_energy(e, dof, temp):
    a = jnp.where(dof > 0, 0.5 * dof, 1.0)
    kt = K_BOLTZ * temp
    # a = 1 has no x^(a-1) factor, so e = 0 is fine there
    power = jnp.where(a == 1.0, 0.0, (a - 1.0) * jnp.log(jnp.maximum(e / kt, U_MIN)))
    return jnp.where(dof > 0, power - e / kt - gammaln(a) - jnp.log(kt), 0.0)


# --- relaxation numbers -----------------------------------------------------


def rotation_probability(t: SpeciesTable, cfg: ChemStatic, s, ec):
    """Probability that a particle's rotation exchanges; ``ec = etrans + erot``.

    ``rotrel``: Parker's formula with the like-pair ``omega`` of ``s``; the species file's
    constant otherwise.  Clipped to 1 (SPARTA compares the unclipped value with a uniform).
    """
    dof = jnp.asarray(t.rotdof)[s]
    if cfg.rotate == "no":
        return jnp.zeros(jnp.shape(ec))
    if cfg.relax == "constant":
        phi = t.rotrel[s]
    else:
        temp = ec / (K_BOLTZ * (2.5 - t.vss.omega[s, s] + 0.5 * dof))
        temp = jnp.maximum(temp, 1e-3)
        z = jnp.where(dof > 0, t.zrot_inf[s], 1.0)
        star = jnp.where(t.tstar[s] > 0.0, t.tstar[s], 1.0)
        c2 = jnp.where(t.tstar[s] > 0.0, 0.5 * jnp.pi**1.5 * jnp.sqrt(star), 0.0)
        c3 = (jnp.pi + 0.25 * jnp.pi**2) * t.tstar[s]
        phi = (1.0 + c2 / jnp.sqrt(temp) + c3 / temp) / z
    return jnp.where(dof > 0, jnp.clip(phi, 0.0, 1.0), 0.0)


def vibration_probability(t: SpeciesTable, cfg: ChemStatic, s, ec):
    """Probability that a particle's vibration exchanges; ``ec = etrans + evib``.

    ``vibrel``: ``Tr^omega / C1 * exp(-C2 / Tr^(1/3))``.  One decision covers all modes of a
    polyatomic, with the first mode's constant (SPARTA).
    """
    dof = jnp.asarray(t.vibdof)[s]
    if cfg.vibrate == "no":
        return jnp.zeros(jnp.shape(ec))
    if cfg.relax == "constant":
        phi = t.vibrel[s, 0]
    else:
        omega = t.vss.omega[s, s]
        temp = jnp.maximum(ec / (K_BOLTZ * (3.5 - omega)), 1e-3)
        c1 = jnp.where(dof > 0, t.vibc1[s], 1.0)
        phi = temp**omega / c1 * jnp.exp(-t.vibc2[s] * temp ** (-1.0 / 3.0))
    return jnp.where(dof > 0, jnp.clip(phi, 0.0, 1.0), 0.0)


def exchange_probabilities(t: SpeciesTable, cfg: ChemStatic, s, etrans, internal: Internal):
    """``(p_rot, p_vib)`` of a particle meeting a translational pool ``etrans``.

    Inside :func:`exchange` the pool changes from mode to mode; the scored form accumulates the
    probabilities actually used.
    """
    return (
        rotation_probability(t, cfg, s, etrans + internal.erot),
        vibration_probability(t, cfg, s, etrans + internal.evib),
    )


# --- exchange without reaction ----------------------------------------------


def exchange(t: SpeciesTable, cfg: ChemStatic, isp, jsp, etrans, int_i, int_j, u):
    """Larsen-Borgnakke exchange of a non-reacting pair.

    ``EEXCHANGE_NonReactingEDisposal``: ``i`` then ``j``, rotation then vibration, each mode
    trading its own energy with translation alone.  ``u`` is ``[B, n_uniforms_exchange]``.
    Returns ``etrans', int_i', int_j'``.
    """
    return exchange_scored(t, cfg, isp, jsp, etrans, int_i, int_j, u)[:3]


def exchange_scored(t: SpeciesTable, cfg: ChemStatic, isp, jsp, etrans, int_i, int_j, u):
    """:func:`exchange` plus ``f64[B]`` ``log`` probability of its discrete decisions."""
    pool, out_i, out_j, trace = exchange_traced(t, cfg, isp, jsp, etrans, int_i, int_j, u)
    return pool, out_i, out_j, trace.log_decisions + trace.log_draws


class Trace(NamedTuple):
    """What an estimator needs of the decisions and draws of :func:`exchange_traced`."""

    log_decisions: jax.Array  # f64[B], log probability of which modes exchanged
    log_draws: jax.Array  # f64[B], of the levels; with shapes_scored also of the fractions
    phi: jax.Array  # f64[B, D], exchange probability of each mode when its turn came
    on: jax.Array  # bool[B, D], whether it exchanged
    weight: jax.Array  # f64[B], true over drawn probability of the decisions; 1 without floor


def exchange_traced(
    t, cfg, isp, jsp, etrans, int_i, int_j, u, floor=None, shapes_scored=False
):  # fmt: skip
    """:func:`exchange` with its :class:`Trace`: ``(etrans', int_i', int_j', trace)``.

    ``floor``: modes exchange with probability ``max(phi, floor)`` instead, and ``trace.weight``
    corrects for it.  ``shapes_scored``: the Beta fractions do not move with their shape (hence
    ``omega``); ``log_draws`` gets their log density, whose derivative replaces that motion."""
    b = 2.5 - t.vss.omega[isp, jsp]
    half = n_uniforms_exchange(t, cfg) // 2
    zero = jnp.zeros(jnp.shape(etrans))
    state = (etrans, zero, zero, zero + 1.0, (), ())
    state, out_i = _relax_one(
        t, cfg, isp, state, int_i, b, u[..., :half], floor, shapes_scored
    )  # fmt: skip
    state, out_j = _relax_one(
        t, cfg, jsp, state, int_j, b, u[..., half:], floor, shapes_scored
    )  # fmt: skip
    pool, log_decisions, log_draws, weight, phi, on = state
    phi = jnp.stack(phi, axis=-1) if phi else jnp.zeros((*zero.shape, 0))
    on = jnp.stack(on, axis=-1) if on else jnp.zeros((*zero.shape, 0), bool)
    return pool, out_i, out_j, Trace(log_decisions, log_draws, phi, on, weight)


def _decide(p, u, log_p, weight, floor):
    """``p >= u``, the decision's ``log`` probability added to ``log_p``, and the weight."""
    drawn = p if floor is None else jnp.where(p > 0.0, jnp.maximum(p, floor), 0.0)
    on = drawn >= u
    # both logs are finite where they are read: p > 0 if on (or p = 0 = u), p < 1 if not
    yes = jnp.where(p > 0.0, p, 1.0)
    no = jnp.where(p < 1.0, 1.0 - p, 1.0)
    if floor is not None:
        off = jnp.where(drawn < 1.0, 1.0 - drawn, 1.0)
        weight = weight * jnp.where(on, yes / jnp.where(p > 0.0, drawn, 1.0), no / off)
    return on, log_p + jnp.log(jnp.where(on, yes, no)), weight


def _score_fraction(x, dof, b):
    """``log`` density of a fraction ``x`` drawn by :func:`pool_fraction`, 0 without dof."""
    ok = (dof > 0) & (x > 0.0) & (x < 1.0)
    density = log_fraction_density(jnp.where(ok, x, 0.5), jnp.where(ok, dof, 2), b)
    return jnp.where(ok, density, 0.0)


def _fraction(draw, dof, b, u, scored):
    """``draw(dof, b, u)`` and, if ``scored``, its ``log`` density with the fraction held."""
    if not scored:
        return draw(dof, b, u), 0.0
    x = draw(dof, lax.stop_gradient(b), u)
    return x, _score_fraction(x, dof, b)


def _relax_one(t, cfg, s, state, old, b, u, floor=None, shapes_scored=False):
    pool, log_p, log_x, weight, phis, ons = state
    rot, vib = _rot_draws(t, cfg), _vib_draws(t, cfg)
    erot, evib, level = old
    if rot:
        dof = jnp.asarray(t.rotdof)[s]
        ec = pool + erot
        phi = rotation_probability(t, cfg, s, ec)
        on, log_p, weight = _decide(phi, u[..., 0], log_p, weight, floor)
        on = on & (dof > 0)
        part, log_f = _fraction(pool_fraction, dof, b, u[..., 1 : 1 + rot], shapes_scored)
        log_x = log_x + jnp.where(on, log_f, 0.0)
        new = jnp.where(on, part * ec, erot)
        pool, erot = jnp.where(on, ec - new, pool), new
        u, phis, ons = u[..., 1 + rot :], (*phis, phi), (*ons, on)
    if vib:
        dof = jnp.asarray(t.vibdof)[s]
        phi = vibration_probability(t, cfg, s, pool + evib)
        on, log_p, weight = _decide(phi, u[..., 0], log_p, weight, floor)
        on = on & (dof > 0)
        phis, ons = (*phis, phi), (*ons, on)
        if cfg.vibrate == "smooth":
            ec = pool + evib
            part, log_f = _fraction(_pairs_fraction, dof, b, u[..., 1:], shapes_scored)
            log_x = log_x + jnp.where(on, log_f, 0.0)
            new = jnp.where(on, part * ec, evib)
            pool, evib = jnp.where(on, ec - new, pool), new
        else:
            pool, evib, level, log_x = _relax_levels(
                t, cfg, s, pool, evib, level, b, on, u[..., 1:], log_x
            )
    return (pool, log_p, log_x, weight, phis, ons), Internal(erot, evib, level)


def _pairs_fraction(dof, b, u):
    """:func:`pool_fraction` for any even dof: one column of ``u`` per pair."""
    log_left = 0.0
    for k in range(u.shape[-1]):
        on = dof >= 2 * (k + 1)
        shape = jnp.where(on, b + 0.5 * dof - (k + 1.0), 1.0)
        log_left = log_left + jnp.where(on, jnp.log(jnp.maximum(u[..., k], U_MIN)) / shape, 0.0)
    return -jnp.expm1(log_left)


def _relax_levels(t, cfg, s, pool, evib, level, b, on, u, log_p):
    active, theta = _modes(t, s)
    total = jnp.zeros(jnp.shape(pool))
    for m in range(u.shape[-1]):
        go = on & active[..., m]
        quantum = K_BOLTZ * theta[..., m]
        ec = pool + level[..., m] * quantum
        n, log_n = _draw(go, ec, theta[..., m], b - 1.0, u[..., m])
        n = jnp.where(go, n, level[..., m])
        pool = jnp.where(go, ec - n * quantum, pool)
        log_p = log_p + jnp.where(go, jnp.where(go, log_n, 0.0), 0.0)
        level = level.at[..., m].set(n)
        total = total + jnp.where(active[..., m], n * quantum, 0.0)
    return pool, jnp.where(on, total, evib), level, log_p


# --- energy disposal after a reaction ---------------------------------------


def effective_dof(theta, temp):
    """``eff_vib_dof``: dof of a harmonic mode at ``temp``, ``2 x / (e^x - 1)``."""
    ok = (theta > 0.0) & (temp > 0.0)
    x = jnp.where(ok, theta, 1.0) / jnp.where(ok, temp, 1.0)
    x = jnp.minimum(x, 300.0)
    return jnp.where(ok, 2.0 * x / jnp.expm1(x), 0.0)


def _pool_energy(temp, shape, theta, on):
    """``(E / k, d(E/k)/dT)`` of a classical pool of ``shape`` plus harmonic modes."""
    x = jnp.minimum(theta / temp[..., None], 300.0)
    em1 = jnp.expm1(x)
    e = jnp.where(on, theta / em1, 0.0)
    c = jnp.where(on, x * x * jnp.exp(x) / (em1 * em1), 0.0)
    return shape * temp + jnp.sum(e, axis=-1), shape + jnp.sum(c, axis=-1)


def pool_temperature(shape, theta, on, energy):
    """``vib_pool_temp``: ``T`` with ``energy = k T shape + sum_m k theta_m / (e^(theta_m/T) - 1)``.

    ``theta``, ``on`` are ``[B, m]``.  The pool energy is convex in ``T`` and the classical guess
    lies above the root, so Newton descends monotonically; the last step is outside the
    ``stop_gradient`` and gives the implicit derivative.
    """
    ok = energy > 0.0
    target = jnp.where(ok, energy, K_BOLTZ) / K_BOLTZ
    frozen = lax.stop_gradient((shape, theta, target))
    temp = frozen[2] / frozen[0]
    for _ in range(POOL_ITERATIONS):
        e, slope = _pool_energy(temp, frozen[0], frozen[1], on)
        temp = temp - (e - frozen[2]) / slope
    temp = lax.stop_gradient(temp)
    e, slope = _pool_energy(temp, shape, theta, on)
    return jnp.where(ok, temp - (e - target) / lax.stop_gradient(slope), 0.0)


def dispose(t: SpeciesTable, cfg: ChemStatic, isp, jsp, ksp, etotal, u):
    """Energies of the 2 or 3 products of a reaction from the pool ``etotal``.

    ``EEXCHANGE_ReactingEDisposal``: ``ksp = -1`` where there is no third product (then the
    pair ``omega``; with three products the mean of their like-pair ``omega``).  Products in
    order, rotation then vibration, each from what is left, the exponent corrected for the dof
    still to draw.  ``u`` is ``[B, n_uniforms_dispose]``.  Returns
    ``etrans', int_i', int_j', int_k'`` (zeros for an absent ``k``).
    """
    return dispose_scored(t, cfg, isp, jsp, ksp, etotal, u)[:4]


def dispose_scored(
    t: SpeciesTable, cfg: ChemStatic, isp, jsp, ksp, etotal, u, shapes_scored=False
):  # fmt: skip
    """:func:`dispose` plus ``f64[B]`` ``log`` probability of the levels drawn, and with
    ``shapes_scored`` of the fractions, as in :func:`exchange_traced`."""
    species = (isp, jsp, jnp.maximum(ksp, 0))
    here = (True, True, ksp >= 0)
    omega = t.vss.omega
    three = (omega[isp, isp] + omega[jsp, jsp] + omega[species[2], species[2]]) / 3.0
    b_trans = 2.5 - jnp.where(ksp >= 0, three, omega[isp, jsp])
    rot, vib = _rot_draws(t, cfg), _vib_draws(t, cfg)
    zero = jnp.zeros(jnp.shape(etotal), jnp.int32)
    rotdof = [jnp.where(h, jnp.asarray(t.rotdof)[s], 0) if rot else zero
              for s, h in zip(species, here, strict=True)]  # fmt: skip
    vibdof = [jnp.where(h, jnp.asarray(t.vibdof)[s], 0) if vib else zero
              for s, h in zip(species, here, strict=True)]  # fmt: skip
    rest = 0.5 * sum(rotdof)  # shape (dof / 2) of the modes still to draw
    zeta = None
    if vib and cfg.vibrate == "smooth":
        rest = rest + 0.5 * sum(vibdof)
    elif vib:
        zeta, theta = _pool_modes(t, species, here, vib, b_trans + rest, etotal)
        rest = rest + 0.5 * sum(jnp.sum(z, axis=-1) for z in zeta)

    pool, log_p, out = etotal, jnp.zeros(jnp.shape(etotal)), []
    for q in range(3):
        draws = u[..., q * (rot + vib) : (q + 1) * (rot + vib)]
        erot, evib, level = no_internal(t, cfg, jnp.shape(etotal))
        if rot:
            rest = rest - 0.5 * rotdof[q]
            part, log_f = _fraction(
                pool_fraction, rotdof[q], b_trans + rest, draws[..., :rot], shapes_scored
            )
            log_p, erot = log_p + log_f, part * pool
            pool = pool - erot
        if vib and cfg.vibrate == "smooth":
            rest = rest - 0.5 * vibdof[q]
            part, log_f = _fraction(
                _pairs_fraction, vibdof[q], b_trans + rest, draws[..., rot:], shapes_scored
            )
            log_p, evib = log_p + log_f, part * pool
            pool = pool - evib
        elif vib:
            for m in range(vib):
                rest = rest - 0.5 * zeta[q][..., m]
                go = vibdof[q] >= 2 * (m + 1)
                quantum = K_BOLTZ * theta[q][..., m]
                n, log_n = _draw(
                    go, pool, theta[q][..., m], b_trans + rest - 1.0, draws[..., rot + m]
                )
                n = jnp.where(go, n, 0)
                log_p = log_p + jnp.where(go, log_n, 0.0)
                level = level.at[..., m].set(n)
                evib, pool = evib + n * quantum, pool - n * quantum
        out.append(Internal(erot, evib, level))
    return pool, *out, log_p


def _pool_modes(t, species, here, vib, shape, etotal):
    """Effective dof and temperatures of the products' modes at the pool temperature."""
    modes = [_modes(t, s) for s in species]
    on = [m[0][..., :vib] & jnp.expand_dims(h, -1) for m, h in zip(modes, here, strict=True)]
    theta = [m[1][..., :vib] for m in modes]
    temp = pool_temperature(
        shape, jnp.concatenate(theta, axis=-1), jnp.concatenate(on, axis=-1), etotal
    )
    zeta = [
        jnp.where(o, effective_dof(th, temp[..., None]), 0.0)
        for o, th in zip(on, theta, strict=True)
    ]
    return zeta, theta
