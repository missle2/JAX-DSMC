"""Discrete vibration in the adjoint: weak derivatives of the level choice.

Interface (``t_dot``: a tangent of the :class:`~jax_dsmc.chem.tables.SpeciesTable`, one direction;
:func:`vibtemp_direction` makes the usual one)::

    level_jump(x, dx, a, da, u[B, 2])          -> (n, weight)
    level_derivative(x, dx, a, da, max_level)  -> f64[B, max_level + 1]
    exchange_derivative(t, t_dot, cfg, isp, jsp, etrans, etrans_dot, int_i, int_j, u, w, value, base)
    dispose_derivative(t, t_dot, cfg, isp, jsp, ksp, etotal, etotal_dot, u, w, value)
    equilibrium_derivative(t, t_dot, cfg, s, temp, temp_dot, u, w, value)      all -> f64[B, R]
    level_energy_dot(t_dot, s, vlevel)         -> f64[B]
    level_features(level, theta, temp, n_low)  -> f64[B, n_low + 3]
    pair_vibtemp(field, t, rx, cfg, pairs, u, w, key, directions, temp=None)   -> f64[R, D]

The last does everything for the virtual pairs of ``chem/increments.py``.

**The state is the level**, not the energy ``n k theta``: ``value`` callbacks receive ``evib`` without
a tangent.  A reward that tallies vibrational energy adds its own ``level_energy_dot``.

**The derivative of a level choice.**  ``p_n(x, a) = (x - n)^a / S(x)``, ``x = E / (k theta)``,
``n <= floor x``.  With ``T_n = P(level > n) = S(x - n - 1) / S(x)``, summing by parts,

    sum_n dp_n G(n) = sum_{n >= 1} dT_{n-1} [G(n) - G(n - 1)],

so one draws ``n`` from some ``q_n`` and evaluates neighbouring levels with common later uniforms:
``weight = dT_{n-1} / q_n``.  ``q`` is half the level law given ``n >= 1`` and half the top level,
because ``dT`` of the top level goes as ``(x - N)^(a - 1)``, which the law itself does not cover:
the plain score ``dp_n / p_n`` has infinite variance for ``a <= 1`` (every air pair, where
``a = 3/2 - omega``), this estimator only for ``a <= 1/2`` (``omega >= 1``).

**No boundary term** arises while ``a > 0`` at every draw: a level opens with probability 0.  For an
exchange ``a = 3/2 - omega`` for every mode, also of a polyatomic; in a disposal
``a = 3/2 - omega + (dof still to draw) / 2``, so only the last draw can reach ``3/2 - omega``.
:func:`check_levels` refuses ``omega >= 3/2``.

Levels are forced on the forward's own kernels (``energy.exchange``, ``energy.dispose``) by giving
them the uniform that draws the wanted level, so no distribution is written twice.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from jax_dsmc.chem import collide, energy, increments, levels, pair_params, threshold
from jax_dsmc.chem.energy import Internal
from jax_dsmc.constants import K_BOLTZ

jax.config.update("jax_enable_x64", True)

FORCE_ON, FORCE_OFF = 0.0, 2.0
"""Uniforms with which ``energy.exchange`` always / never exchanges a mode."""


class Stages(NamedTuple):
    """The level draws of one event, ``Q`` of them in the order they are made."""

    x: jax.Array  # f64[B, Q], energy to share over k theta
    a: jax.Array  # f64[B, Q], exponent
    on: jax.Array  # bool[B, Q], drawn at all


class Leaf(NamedTuple):
    """An exchange with both vibration decisions imposed."""

    p: jax.Array  # f64[B], probability of the two decisions
    value: jax.Array  # f64[B, R]
    log_rot: jax.Array  # f64[B], log probability of the two rotation decisions
    stages: Stages


# --- one level ----------------------------------------------------------------


def _tail(x, a, n):
    """``P(level >= n)`` for ``n >= 0``."""
    return levels.power_sum(x - n, a) / levels.power_sum(x, a)


def level_jump(x, dx, a, da, u):
    """``(n, weight)`` with ``sum_n dp_n G(n) = E[weight (G(n) - G(n - 1))]``, ``n >= 1``.

    ``dx``, ``da``: tangents of ``x`` and ``a``.  Weight 0 where only the ground level is open."""
    top = jnp.floor(x)
    open_ = top >= 1.0
    xs = jnp.where(open_, x, 1.5)
    ground_off = _tail(xs, a, 1.0)
    n = levels.level_invert(xs, a, 1.0 - (1.0 - u[..., 0]) * ground_off)
    n = jnp.maximum(n, 1).astype(jnp.float64)
    n = jnp.where(u[..., 1] < 0.5, jnp.floor(xs), n)
    law = jnp.exp(levels.log_p_level(n, xs, a)) / ground_off
    q = 0.5 * law + 0.5 * (n == jnp.floor(xs))
    d_tail = jax.jvp(functools.partial(_tail, n=n), (xs, a), (dx, da))[1]
    n = jnp.where(open_, n, 1.0).astype(jnp.int32)
    return n, jnp.where(open_, d_tail / q, 0.0)


def _tail_table(x, a, max_level):
    n = jnp.arange(max_level + 2, dtype=jnp.float64)
    return _tail(x[..., None], a[..., None], n)


def level_derivative(x, dx, a, da, max_level):
    """``f64[B, max_level + 1]``: ``dp_n`` itself, summing to 0; for explicit sums and tests."""
    table = functools.partial(_tail_table, max_level=max_level)
    d = jax.jvp(table, (x, a), (dx, da))[1]
    return d[..., :-1] - d[..., 1:]


def forced_uniform(x, a, n):
    """The uniform in the middle of those for which ``levels.level_invert`` returns ``n``."""
    n = n.astype(jnp.float64)
    return 1.0 - 0.5 * (_tail(x, a, n) + _tail(x, a, n + 1.0))


# --- helpers ------------------------------------------------------------------


def check_levels(t):
    """Raise where a level opens with positive probability (``omega >= 3/2``): the boundary term
    this would need is not implemented.  Returns the largest pair ``omega``."""
    top = float(np.max(np.asarray(t.vss.omega)))
    if top >= 1.5:
        raise ValueError(f"omega = {top} >= 3/2: discrete levels would need a boundary term")
    return top


def vibtemp_direction(t, s, mode):
    """The tangent of ``t`` for the characteristic temperature of one mode of species ``s``."""
    zero = jax.tree.map(jnp.zeros_like, t)
    return dataclasses.replace(zero, vibtemp=zero.vibtemp.at[s, mode].set(1.0))


def level_energy(t, s, vlevel):
    """``k sum_m n_m theta_m``; with a tangent ``t_dot`` for ``t`` it is its own derivative."""
    on = jnp.arange(t.vibtemp.shape[1]) < (jnp.asarray(t.vibdof)[s] // 2)[..., None]
    return K_BOLTZ * jnp.sum(jnp.where(on, vlevel * t.vibtemp[s], 0.0), axis=-1)


def level_energy_dot(t_dot, s, vlevel):
    """``f64[B]``: the change of the vibrational energy of particles that keep their levels."""
    return level_energy(t_dot, s, vlevel)


def _as_state(internal: Internal) -> Internal:
    """The internal state as the value sees it: the level is the state, its energy has no tangent."""
    return internal._replace(evib=jax.lax.stop_gradient(internal.evib))


def _mode_stages(t, s, pool, old, new, a, modes):
    """:class:`Stages` of one particle's modes and the pool after them; ``pool`` is what
    translation holds before the first, ``old`` and ``new`` the levels ``[B, M]``."""
    on, theta = energy._modes(t, s)
    on, quantum = on[..., :modes], K_BOLTZ * theta[..., :modes]
    given = jnp.where(on, (old[..., :modes] - new[..., :modes]) * quantum, 0.0)
    before = pool[..., None] + jnp.cumsum(given, axis=-1) - given
    x = jnp.where(on, (before + old[..., :modes] * quantum) / quantum, 0.5)
    return Stages(x, jnp.broadcast_to(a, x.shape), on), pool + jnp.sum(given, axis=-1)


def _join(*parts):
    return jnp.concatenate(parts, axis=-1)


def _with_level(u, column, x, a, n):
    return u.at[..., column].set(forced_uniform(x, a, n))


def n_jump_uniforms(t, cfg, particles):
    """Length of the last axis of ``w``: two per mode of each of ``particles`` (exchange 2,
    disposal 3, equilibrium 1)."""
    return 2 * particles * energy._vib_draws(t, cfg)


# --- exchange without reaction --------------------------------------------------


def _decision_log(p, u, there):
    on = p >= u
    chosen = jnp.where(on, jnp.where(p > 0.0, p, 1.0), jnp.where(p < 1.0, 1.0 - p, 1.0))
    return jnp.where(there, jnp.log(chosen), 0.0)


def _exchange_leaf(t, etrans, cfg, isp, jsp, int_i, int_j, u, on_i, on_j, value) -> Leaf:
    """The forward's exchange with ``i``'s and ``j``'s vibration decisions set to ``on_i, on_j``
    (``bool`` scalars)."""
    half = energy.n_uniforms_exchange(t, cfg) // 2
    rot, modes = energy._rot_draws(t, cfg), energy._vib_draws(t, cfg)
    vib_at = rot + (rot > 0)
    u = u.at[..., vib_at].set(jnp.where(on_i, FORCE_ON, FORCE_OFF))
    u = u.at[..., half + vib_at].set(jnp.where(on_j, FORCE_ON, FORCE_OFF))
    int_i = int_i._replace(evib=level_energy(t, isp, int_i.vlevel))
    int_j = int_j._replace(evib=level_energy(t, jsp, int_j.vlevel))
    e, out_i, out_j = energy.exchange(t, cfg, isp, jsp, etrans, int_i, int_j, u)

    a = (1.5 - t.vss.omega[isp, jsp])[..., None]
    pool, p, log_rot, stages = etrans, 1.0, 0.0, []
    sides = ((isp, int_i, out_i, on_i, u), (jsp, int_j, out_j, on_j, u[..., half:]))
    for s, old, new, wanted, draws in sides:
        if rot:
            phi = energy.rotation_probability(t, cfg, s, pool + old.erot)
            log_rot = log_rot + _decision_log(phi, draws[..., 0], jnp.asarray(t.rotdof)[s] > 0)
            pool = pool + old.erot - new.erot
        phi = energy.vibration_probability(t, cfg, s, pool + old.evib)
        p = p * jnp.where(wanted, phi, 1.0 - phi)
        part, pool = _mode_stages(t, s, pool, old.vlevel, new.vlevel, a, modes)
        stages.append(part._replace(on=part.on & wanted))
    log_rot = jnp.broadcast_to(log_rot, etrans.shape)
    out = value(e, _as_state(out_i), _as_state(out_j))
    return Leaf(p, out, log_rot, jax.tree.map(_join, *stages))


def _leaf_floats(t, etrans, leaf):
    out = leaf(t, etrans)
    return (out.p, out.value, out.log_rot, out.stages.x, out.stages.a), out.stages.on


LEAVES = np.array([[True, True], [True, False], [False, True], [False, False]])
"""``(i exchanges vibration, j does)``."""


def _leaf_derivative(on, t, t_dot, etrans, etrans_dot, leaf, base):
    """One leaf's part that needs no other level: ``(f64[B, R], (x, dx, a, da, on) [B, Q])``."""
    run = functools.partial(_leaf_floats, leaf=functools.partial(leaf, on_i=on[0], on_j=on[1]))
    (p, val, _, x, a), dots, drawn = jax.jvp(
        run, (t, etrans), (t_dot, etrans_dot), has_aux=True
    )  # fmt: skip
    dp, dval, dlog, dx, da = dots
    gain = val - base
    out = dp[:, None] * gain + p[:, None] * (dval + dlog[:, None] * gain)
    return out, (x, dx, a, da, drawn)


def _pick_stage(stages, w, at, q):
    """The jump of draw ``q`` of leaf (or batch) ``at``: ``(x, a, n, weight)``."""
    x, dx, a, da, on = (s[at, :, q] for s in stages)
    draws = jnp.stack([w[:, 2 * q], w[:, 2 * q + 1]], axis=-1)
    n, weight = level_jump(x, dx, a, da, draws)
    return x, a, n, jnp.where(on, weight, 0.0)


def _exchange_end(level, t, etrans, leaf, on, u, column, x, a, base):
    end = leaf(t, etrans, u=_with_level(u, column, x, a, level), on_i=on[0], on_j=on[1])
    return end.p[:, None] * (end.value - base)


def _exchange_jump(which, t, etrans, leaf, u, w, stages, columns, base):
    at, q = which
    x, a, n, weight = _pick_stage(stages, w, at, q)
    end = functools.partial(
        _exchange_end, t=t, etrans=etrans, leaf=leaf, on=jnp.asarray(LEAVES)[at], u=u,
        column=columns[q], x=x, a=a, base=base,
    )  # fmt: skip
    ends = jax.vmap(end)(jnp.stack([n, n - 1]))
    return weight[:, None] * (ends[0] - ends[1])


def exchange_derivative(
    t, t_dot, cfg, isp, jsp, etrans, etrans_dot, int_i, int_j, u, w, value, base
):
    """``f64[B, R]``: one sample per row of the derivative of the non-reacting pair's mean value
    ``E[value(etrans', int_i', int_j')]`` along ``t_dot`` (and ``etrans_dot``).

    ``u`` are the uniforms of ``energy.exchange`` and ``w`` ``f64[B, n_jump_uniforms(t, cfg, 2)]``.
    Both vibration decisions are summed over, not drawn (their probability is of order 1e-5 to
    1e-2), rotation is drawn.  ``value`` scatters with fixed angles and must be differentiable in
    its energies.  ``base`` ``f64[B, R]`` does not change the mean (the pair's value before)."""
    rot, modes = energy._rot_draws(t, cfg), energy._vib_draws(t, cfg)
    half, first = energy.n_uniforms_exchange(t, cfg) // 2, rot + (rot > 0) + 1
    leaf = functools.partial(
        _exchange_leaf, cfg=cfg, isp=isp, jsp=jsp, int_i=int_i, int_j=int_j, value=value
    )
    direct = functools.partial(
        _leaf_derivative, t=t, t_dot=t_dot, etrans=etrans, etrans_dot=etrans_dot,
        leaf=functools.partial(leaf, u=u), base=base,
    )  # fmt: skip
    parts, stages = jax.vmap(direct)(jnp.asarray(LEAVES))
    # the draws that happen: those of a particle whose vibration exchanges
    which = [(at, q) for at in range(4) for q in range(2 * modes) if LEAVES[at, q // modes]]
    jump = functools.partial(
        _exchange_jump, t=t, etrans=etrans, leaf=leaf, u=u, w=w, stages=stages,
        columns=jnp.array([(q // modes) * half + first + q % modes for q in range(2 * modes)]),
        base=base,
    )  # fmt: skip
    return jnp.sum(parts, axis=0) + _sum_map(jump, jnp.array(which))


def _add(run, total, item):
    return total + run(item), None


def _sum_map(run, items):
    """``sum_k run(items[k])``, one after another: memory of one."""
    like = jax.eval_shape(run, items[0])
    total = jnp.zeros(like.shape, like.dtype)
    return jax.lax.scan(functools.partial(_add, run), total, items)[0]


# --- disposal after a reaction ----------------------------------------------------


def _dispose_stages(t, etotal, out, cfg, species, here) -> Stages:
    """The level draws of ``energy.dispose`` that gave the products ``out``."""
    rot, modes = energy._rot_draws(t, cfg), energy._vib_draws(t, cfg)
    omega, (i, j, k) = t.vss.omega, species
    three = (omega[i, i] + omega[j, j] + omega[k, k]) / 3.0
    b_trans = 2.5 - jnp.where(here[2], three, omega[i, j])
    rotdof = [jnp.where(h, jnp.asarray(t.rotdof)[s], 0) if rot else 0.0 * etotal
              for s, h in zip(species, here, strict=True)]  # fmt: skip
    rest = 0.5 * sum(rotdof)
    zeta, _ = energy._pool_modes(t, species, here, modes, b_trans + rest, etotal)
    rest = rest + 0.5 * sum(jnp.sum(z, axis=-1) for z in zeta)
    pool, stages = etotal, []
    for q, s in enumerate(species):
        rest = rest - 0.5 * rotdof[q]
        pool = pool - out[q].erot
        after = rest[..., None] - 0.5 * jnp.cumsum(zeta[q], axis=-1)
        none = jnp.zeros_like(out[q].vlevel)
        a = b_trans[..., None] + after - 1.0
        part, pool = _mode_stages(t, s, pool, none, out[q].vlevel, a, modes)
        stages.append(part._replace(on=part.on & jnp.expand_dims(here[q], -1)))
        rest = after[..., -1]
    return jax.tree.map(_join, *stages)


def _dispose_value(t, etotal, cfg, species, here, u, value):
    ksp = jnp.where(here[2], species[2], -1)
    e, *out = energy.dispose(t, cfg, species[0], species[1], ksp, etotal, u)
    stages = _dispose_stages(t, etotal, out, cfg, species, here)
    return (value(e, *map(_as_state, out)), stages.x, stages.a), stages.on


def _dispose_end(level, t, etotal, run, u, column, x, a):
    return run(t, etotal, u=_with_level(u, column, x, a, level))[0][0]


def _dispose_jump(q, t, etotal, run, u, w, stages, columns):
    x, a, n, weight = _pick_stage(stages, w, 0, q)
    end = functools.partial(
        _dispose_end, t=t, etotal=etotal, run=run, u=u, column=columns[q], x=x, a=a
    )
    ends = jax.vmap(end)(jnp.stack([n, n - 1]))
    return weight[:, None] * (ends[0] - ends[1])


def dispose_derivative(t, t_dot, cfg, isp, jsp, ksp, etotal, etotal_dot, u, w, value):
    """``f64[B, R]``: one sample per row of the derivative of the products' mean value
    ``E[value(etrans', int_i', int_j', int_k')]`` along ``t_dot`` and ``etotal_dot``.

    ``etotal_dot`` holds the heat's tangent plus :func:`level_energy_dot` of the reactants.  ``u``
    as ``energy.dispose``; ``w`` ``f64[B, n_jump_uniforms(t, cfg, 3)]``."""
    rot, modes = energy._rot_draws(t, cfg), energy._vib_draws(t, cfg)
    yes = jnp.ones(jnp.shape(etotal), bool)
    run = functools.partial(
        _dispose_value, cfg=cfg, species=(isp, jsp, jnp.maximum(ksp, 0)),
        here=(yes, yes, ksp >= 0), value=value,
    )  # fmt: skip
    (_, x, a), (total, dx, da), on = jax.jvp(
        functools.partial(run, u=u), (t, etotal), (t_dot, etotal_dot), has_aux=True
    )
    stages = tuple(s[None] for s in (x, dx, a, da, on))
    columns = [(q // modes) * (rot + modes) + rot + q % modes for q in range(3 * modes)]
    jump = functools.partial(
        _dispose_jump, t=t, etotal=etotal, run=run, u=u, w=w, stages=stages,
        columns=jnp.array(columns),
    )  # fmt: skip
    return total + _sum_map(jump, jnp.arange(3 * modes))


# --- equilibrium: walls, inflow, start -----------------------------------------------


def _equilibrium_value(t, temp, cfg, s, u, value):
    return value(_as_state(energy.sample_internal(t, cfg, s, temp, u)))


def _theta_over_t(t, temp, s, modes):
    return energy._modes(t, s)[1][..., :modes] / jnp.expand_dims(temp, -1)


def equilibrium_derivative(t, t_dot, cfg, s, temp, temp_dot, u, w, value):
    """``f64[B, R]``: one sample per row of the derivative of ``E[value(internal)]`` with
    ``internal`` drawn by ``energy.sample_internal(t, cfg, s, temp, u)``.

    Continuous energies are pathwise.  For ``p_n ~ exp(-n X)``, ``X = theta / T``, the sum by parts
    is ``-dX / (4 sinh^2(X / 2)) E[G(n + 1) - G(n)]`` with ``n`` the sum of two draws from ``p``:
    ``w`` ``f64[B, n_jump_uniforms(t, cfg, 1)]`` gives the two, the other modes keep their level."""
    run = functools.partial(_equilibrium_value, cfg=cfg, s=s, u=u, value=value)
    total = jax.jvp(run, (t, temp), (t_dot, temp_dot))[1]
    if cfg.vibrate != "discrete":
        return total
    modes = energy._vib_draws(t, cfg)
    internal = energy.sample_internal(t, cfg, s, temp, u)
    on = energy._modes(t, s)[0]
    ratio = functools.partial(_theta_over_t, s=s, modes=modes)
    x, dx = jax.jvp(ratio, (t, temp), (t_dot, temp_dot))
    for m in range(modes):
        draws = -jnp.log(jnp.maximum(w[:, 2 * m : 2 * m + 2], energy.U_MIN))
        n = jnp.sum(jnp.floor(draws / x[:, m, None]), axis=-1).astype(jnp.int32)
        ends = []
        for level in (n + 1, n):
            vlevel = internal.vlevel.at[:, m].set(level)
            moved = internal._replace(vlevel=vlevel, evib=level_energy(t, s, vlevel))
            ends.append(value(_as_state(moved)))
        weight = -dx[:, m] / (4.0 * jnp.sinh(0.5 * jnp.minimum(x[:, m], 600.0)) ** 2)
        total = total + jnp.where(on[:, m], weight, 0.0)[:, None] * (ends[0] - ends[1])
    return total


# --- the virtual pairs of chem/increments.py ------------------------------------------


def _elastic_value(etrans, int_1, int_2, field, t, pairs, vr, vcm, u):
    one, two = pairs.one, pairs.two
    v1, v2 = collide.scatter_two(t, one.species, two.species, vr, vcm, etrans, u.chi, u.eps)
    after = [one._replace(v=v1, internal=int_1), two._replace(v=v2, internal=int_2)]
    return sum(increments.ask(field, after))


def _reacted_value(etrans, int_a, int_b, int_c, field, t, cfg, pairs, frame, bodies, u):
    """Sum over the products, given their energies: the scattering of ``collide.collide_pair``."""
    (vr, vcm), (a, b, c, merges) = frame, bodies
    splits, third = c >= 0, jnp.maximum(c, 0)
    v = (*collide.scatter_two(t, a, b, vr, vcm, etrans, u.chi, u.eps), jnp.zeros_like(vcm))
    apart = collide.scatter_three(t, cfg, a, b, third, vr, vcm, etrans, u.chi, u.eps, u.split)
    v = collide._where(splits, apart, v)
    at_b = collide._where(merges, pairs.third, pairs.two)
    after = [
        pairs.one._replace(species=a, v=v[0], internal=int_a),
        at_b._replace(species=b, v=v[1], internal=int_b),
        pairs.one._replace(species=c, v=v[2], internal=int_c),
    ]
    return sum(increments.ask(field, after))


def _level_energies(t, pairs):
    """``pairs`` with the energies of their levels at the temperatures of ``t``."""
    moved = [p._replace(internal=p.internal._replace(
        evib=level_energy(t, p.species, p.internal.vlevel))) for p in pairs[:2]]  # fmt: skip
    return pairs._replace(one=moved[0], two=moved[1])


def _pointwise(t, etrans, rx, cfg, pairs):
    raw = increments.raw_probabilities(t, rx, cfg, _level_energies(t, pairs), etrans)
    return increments.total_chance(cfg, *raw)


def _chance_dot(t, t_dot, rx, cfg, pairs, slopes, e_dot):
    """``f64[B, L]``: derivative of the effective reaction probabilities when level energies count
    (``partial_energy`` no).  ``slopes``: ``threshold.energy_slopes``, with the boundary term; the
    rest is the vibrational dof of a polyatomic, which follow its temperatures at fixed levels."""
    run = functools.partial(_pointwise, rx=rx, cfg=cfg, pairs=pairs)
    etrans = increments.relative_energy(t, pairs)
    whole = jax.jvp(run, (t, etrans), (t_dot, jnp.zeros_like(etrans)))[1]
    through_energy = jax.jvp(functools.partial(run, t), (etrans,), (e_dot,))[1]
    return slopes * e_dot[:, None] + whole - through_energy


def _displaced(field, t, rx, cfg, pairs, u, branch):
    """``f64[B, R]``: value of the drawn reaction's products over the elastic branch's."""
    _, drawn, merges = branch
    elastic, _ = increments.elastic_products(t, cfg, pairs, u)
    new = increments.reacting_products(t, rx, cfg, pairs, drawn.reaction, u)
    third = pairs.third._replace(species=jnp.where(merges, pairs.third.species, -1))
    v = increments.ask(field, [*elastic, *new, third])
    return jnp.where((drawn.reaction >= 0)[:, None], sum(v[2:5]) - v[0] - v[1] - v[5], 0.0)


def _one_direction(at, field, t, rx, cfg, pairs, u, w, jumps, branch, rates):
    """``f64[R]``: :func:`pair_vibtemp` for the mode ``at = (species, mode)``."""
    t_dot, (one, two, third, _) = vibtemp_direction(t, at[0], at[1]), pairs
    etrans = increments.relative_energy(t, pairs)
    vr, vcm = one.v - two.v, collide._centre(t, one.species, two.species, one.v, two.v)
    value = functools.partial(
        _elastic_value, field=field, t=t, pairs=pairs, vr=vr, vcm=vcm, u=u
    )  # fmt: skip
    width = energy.n_uniforms_exchange(t, cfg)
    before = sum(increments.ask(field, [one, two]))
    out = exchange_derivative(
        t, t_dot, cfg, one.species, two.species, etrans, jnp.zeros_like(etrans), one.internal,
        two.internal, u.energy[:, :width], jumps[0], value, before,
    )  # fmt: skip
    if branch is None:
        return w @ out
    p, drawn, _ = branch
    reaction = drawn.reaction
    bodies = pair_params._bodies(rx, pairs, reaction)
    a, b, c, merges = bodies
    pool = pair_params._pool(t, rx, pairs, reaction, a, merges)
    pool_dot = sum(level_energy_dot(t_dot, q.species, q.internal.vlevel) for q in (one, two))
    more = level_energy_dot(t_dot, third.species, third.internal.vlevel)
    pool_dot = pool_dot + jnp.where(merges, more, 0.0)
    frame = (
        collide._where(merges, vcm - third.v, vr),
        collide._where(merges, collide._centre(t, a, third.species, vcm, third.v), vcm),
    )
    value = functools.partial(
        _reacted_value, field=field, t=t, cfg=cfg, pairs=pairs, frame=frame, bodies=bodies, u=u
    )  # fmt: skip
    width = energy.n_uniforms_dispose(t, cfg)
    react = dispose_derivative(
        t, t_dot, cfg, a, b, c, pool, pool_dot, u.energy[:, :width], jumps[1], value
    )  # fmt: skip
    total = p.total
    share = increments.at_column(total, drawn.column) / drawn.pi
    stays = 1.0 - jnp.sum(total, axis=-1)
    react = jnp.where((reaction >= 0)[:, None], react, 0.0)
    moved = 0.0
    if rates is not None:
        slopes, gain = rates
        e_dot = sum(level_energy_dot(t_dot, q.species, q.internal.vlevel) for q in (one, two))
        dp = _chance_dot(t, t_dot, rx, cfg, pairs, slopes, e_dot)
        moved = (w * increments.at_column(dp, drawn.column) / drawn.pi) @ gain
    return (w * stays) @ out + (w * share) @ react + moved


def pair_vibtemp(field, t, rx, cfg, pairs, u, w, key, directions, temp=None):
    """``f64[R, D]``: the collisions' part of ``dJ / d theta`` for ``D`` modes.

    ``directions`` ``i32[D, 2]``: ``(species, mode)``.  The other arguments as in
    ``pair_params.gradient`` (``w`` is half the reactant weight); ``key`` for the levels' own
    draws.  Reaction probabilities move with ``theta`` only when level energies count towards the
    threshold (``cfg.partial_energy=False``); this needs ``temp`` ``f64[B]``, a temperature of the
    pairs of the row's cell, as in ``chem/threshold.py``.  One direction costs
    about 20 (diatoms, inert) to 50 field queries per row and is done after another."""
    if cfg.vibrate != "discrete":
        raise ValueError("characteristic temperatures act through discrete levels only")
    pairs, reacts = increments.ordered(pairs, u), increments.has_reactions(rx, cfg)
    if reacts and not cfg.partial_energy and temp is None:
        raise ValueError("partial_energy=False: the threshold term needs the cells' temperature")
    here = (pairs.one.species >= 0) & (pairs.two.species >= 0)
    keys, rows = jax.random.split(key), w.shape[0]
    jumps = [jax.random.uniform(k, (rows, n_jump_uniforms(t, cfg, q)), jnp.float64)
             for k, q in zip(keys, (2, 3), strict=True)]  # fmt: skip
    branch = increments.branches(t, rx, cfg, pairs, u) if reacts else None
    rates = None
    if reacts and not cfg.partial_energy:
        slopes = threshold.energy_slopes(t, rx, cfg, pairs, temp)
        rates = (slopes, _displaced(field, t, rx, cfg, pairs, u, branch))
    run = functools.partial(
        _one_direction, field=field, t=t, rx=rx, cfg=cfg, pairs=pairs, u=u,
        w=jnp.where(here, w, 0.0), jumps=jumps, branch=branch, rates=rates,
    )  # fmt: skip
    return jax.lax.map(run, jnp.asarray(directions)).T


# --- the values' fit ------------------------------------------------------------------


def level_features(level, theta, temp, n_low):
    """``f64[B, n_low + 3]``: columns for fitting a value to one mode's level: one per level below
    ``n_low``, and ``1, z, z^2`` with ``z = y / (1 + y)``, ``y = (n - n_low) theta / temp`` above.

    The columns of the low levels and the first of the upper ones sum to 1.  A level no particle
    of the cell occupies leaves its column empty: the fit must be regularised."""
    n = level[..., None]
    low = (n == jnp.arange(n_low)).astype(jnp.float64)
    high = level >= n_low
    y = jnp.where(high, (level - n_low) * theta / temp, 0.0)
    z = y / (1.0 + y)
    upper = jnp.stack([jnp.where(high, 1.0, 0.0), z, z * z], axis=-1)
    return jnp.concatenate([low, upper], axis=-1)
