"""The reacting no-time-counter step: SPARTA's ``collisions_one`` with ``react tce``.

:func:`collide` runs the attempts one after another, as SPARTA does.  It is the reference:
:mod:`jax_dsmc.chem.rounds` gives the same result in a few wide batches, from the same draws and
the kernels of this file, and is the one to use.

The attempt count of a cell is fixed at the start of the step; its member list is not.  A
dissociation product joins the list at once and can collide again in the same step, a consumed
particle is swapped out of it, and the loop ends when fewer than two are left.  The lists live
in one flat array with ``ChemStatic.spare_rows`` free rows per cell, carried by the scan over
attempt slots, which is vectorised over cells.  All random numbers are drawn before the scan.

New particles take the dead slots of the start of the step, lowest first, cells in order.  Slots
freed by a recombination are reused from the next step on.  Nothing is dropped silently
(:class:`ChemDiagnostics`): without a free slot the pair collides without reacting; without a
free list row the product exists but waits for the next step to collide.

Not SPARTA: the majorant is fixed during the step and comes from the cell's own particle speeds
(:func:`collision_cap`), where SPARTA's only ever grows from an initial guess; the VSS
frame threshold is relative; a pair at rest scatters isotropically instead of dividing by zero.

**Gradients.**  ``logh_acc`` is left alone here: differentiating *through* this step gives the
pathwise part only.  :class:`ReactPairs` is what the pull-back works from.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

from jax_dsmc.chem import energy, tce
from jax_dsmc.chem.energy import Internal
from jax_dsmc.chem.tables import DISSOCIATION, NONE, RECOMBINATION
from jax_dsmc.collide.ntc import (
    PHI_INV,
    attempt_count,
    remainder_count,
)
from jax_dsmc.collide.vss import collision_rate
from jax_dsmc.compaction import prefix_count
from jax_dsmc.constants import EPS_D, EPS_U
from jax_dsmc.grid import cell_volume
from jax_dsmc.rng import (
    STAGE_NTC_ROUND,
    STAGE_PAIR,
    STAGE_SCATTER,
    key_for,
)
from jax_dsmc.safe import safe_norm, safe_pow, safe_sqrt
from jax_dsmc.state import CollideState, Diagnostics

jax.config.update("jax_enable_x64", True)

N_SPLIT = 5
"""Extra uniforms of the ``two_stage`` scatter: 3 for the energy split, 2 for a direction."""


class ChemDiagnostics(NamedTuple):
    """Counters of one step.  The overflow counters must stay zero in a valid run
    (:func:`jax_dsmc.validation.require_valid`)."""

    reactions: jax.Array
    """``i32[R]`` reactions performed, by reaction index."""
    collisions: jax.Array
    """``i32`` accepted collisions, reacting ones included."""
    slot_overflow: jax.Array
    """``i32`` dissociations turned into plain collisions for want of a dead particle slot."""
    list_overflow: jax.Array
    """``i32`` products that could not join their cell's list in this step."""
    above_one: jax.Array
    """``i32`` collisions whose total reaction probability exceeded 1 (rates biased low)."""
    max_probability: jax.Array
    """``f64`` largest total reaction probability met."""
    pool_overflow: jax.Array
    """``i32`` reactions that needed more energy than the pair had: the pool was set to zero.  Possible only
    with ``partial_energy`` and a file ``z`` above the pair's mean rotational dof."""


class ReactPairs(NamedTuple):
    """Every attempt slot of a step, ``[A_max, C]``: all an adjoint needs to replay it.

    ``I`` is slot ``pi``.  ``J`` is slot ``pj`` before and, unless destroyed, after.  ``K`` is
    the third particle: the *new* slot of a dissociation, or the *third body* of a recombination
    (an existing slot, whose state before is ``v_k``, ``int_k``).  Slot ``N`` means none.
    Where ``accept`` is false nothing was written and the ``*_post`` fields are meaningless."""

    pi: jax.Array
    pj: jax.Array
    pk: jax.Array
    accept: jax.Array
    reaction: jax.Array  # index into ReactionData, -1 for none
    total: jax.Array  # sum of the pair's raw TCE probabilities (may exceed 1); 0 if rejected
    count: jax.Array  # members of the cell when the pair was picked
    third: jax.Array  # species of the third body offered to TCE, -1 for none
    species: jax.Array  # i32[A, C, 3] before; K: the third body's, -1 for a new particle
    species_post: jax.Array  # i32[A, C, 3] after; -1 where destroyed or absent
    vi: jax.Array
    vj: jax.Array
    vk: jax.Array
    vi_post: jax.Array
    vj_post: jax.Array
    vk_post: jax.Array
    int_i: Internal
    int_j: Internal
    int_k: Internal
    int_i_post: Internal
    int_j_post: Internal
    int_k_post: Internal


class Particles(NamedTuple):
    """The particle arrays the scan carries."""

    x: jax.Array
    v: jax.Array
    species: jax.Array
    alive: jax.Array
    logh: jax.Array
    internal: Internal


class Draws(NamedTuple):
    """Uniforms of all attempt slots, ``[A_max, C]`` (``energy``, ``split``: one more axis)."""

    i: jax.Array
    j: jax.Array
    accept: jax.Array
    react: jax.Array
    third: jax.Array
    chi: jax.Array
    eps: jax.Array
    energy: jax.Array
    split: jax.Array


class Carry(NamedTuple):
    p: Particles
    member: jax.Array  # i32[N + C * spare]
    count: jax.Array  # i32[C]
    used: jax.Array  # dead slots handed out so far
    qmax: jax.Array
    violations: jax.Array
    margin: jax.Array
    checksum: jax.Array
    diag: ChemDiagnostics


# --- scatter ----------------------------------------------------------------


def deflect(vr, alpha, u_chi, u_eps):
    """Unit vector at the VSS angle ``cos X = 2 U^(1/alpha) - 1`` about ``vr``, ``f64[B, 3]``.

    The frame of ``SCATTER_TwoBodyScattering``; about the ``x`` axis where ``vr`` is zero."""
    cos_x = 2.0 * safe_pow(u_chi, 1.0 / alpha, EPS_U) - 1.0
    sin_x = safe_sqrt(1.0 - cos_x * cos_x)
    azimuth = 2.0 * jnp.pi * u_eps
    sin_e, cos_e = jnp.sin(azimuth), jnp.cos(azimuth)
    speed = safe_norm(vr)
    moving = speed > 0.0
    axis = jnp.where(moving[..., None], vr, jnp.array([1.0, 0.0, 0.0]))
    axis = axis / jnp.where(moving, speed, 1.0)[..., None]
    a, b, c = axis[..., 0], axis[..., 1], axis[..., 2]
    d = safe_norm(axis[..., 1:3])
    ok = d > EPS_D
    d_safe = jnp.where(ok, d, 1.0)
    general = (
        cos_x * a + sin_x * d * sin_e,
        cos_x * b + sin_x * (c * cos_e - a * b * sin_e) / d_safe,
        cos_x * c - sin_x * (b * cos_e + a * c * sin_e) / d_safe,
    )
    along_x = (cos_x * a, sin_x * a * cos_e, sin_x * a * sin_e)
    return jnp.stack([jnp.where(ok, g, x) for g, x in zip(general, along_x, strict=True)], axis=-1)


def scatter_two(t, s1, s2, vr, vcm, etrans, u_chi, u_eps):
    """Velocities of products ``s1, s2`` with relative energy ``etrans``, ``(v1, v2)``.

    ``vr`` is the pre-collision relative velocity (it only sets the frame), ``vcm`` the centre
    of mass velocity of the *reactants*.  Product masses enter here, so momentum changes by
    ``(product mass - reactant mass) vcm``: zero but for the rounding of a species file."""
    m1, m2 = t.vss.mass[s1], t.vss.mass[s2]
    speed = safe_sqrt(2.0 * etrans / t.vss.mr[s1, s2], 0.0)
    rel = speed[..., None] * deflect(vr, t.vss.alpha[s1, s2], u_chi, u_eps)
    total = m1 + m2
    return vcm + (m2 / total)[..., None] * rel, vcm - (m1 / total)[..., None] * rel


def scatter_three(t, cfg, s1, s2, s3, vr, vcm, etrans, u_chi, u_eps, u_split):
    """Velocities of the three products of a dissociation, ``(v1, v2, v3)``.

    ``"sparta"`` (``SCATTER_ThreeBodyScattering``): products 1 and 2 leave together, opposite to
    3; the angle uses the exponent of the pair ``(s1, s2)``.  ``"two_stage"``: the pair 1-2 then
    separates isotropically in its own frame, with the share ``Beta(3/2, 5/2 - omega)`` of
    ``etrans`` (Larsen-Borgnakke for three dof, ``omega`` the mean of the three)."""
    mass, omega = t.vss.mass, t.vss.omega
    m1, m2, m3 = mass[s1], mass[s2], mass[s3]
    m12 = m1 + m2
    total = m12 + m3
    apart = jnp.zeros((*jnp.shape(etrans), 3))
    if cfg.dissociation_scatter == "two_stage":
        shape = 2.5 - (omega[s1, s1] + omega[s2, s2] + omega[s3, s3]) / 3.0
        dof = np.full(jnp.shape(etrans), 3)
        inner = energy.pool_fraction(dof, shape, u_split[..., :3]) * etrans
        etrans = etrans - inner
        cos_x = 2.0 * u_split[..., 3] - 1.0
        sin_x, az = safe_sqrt(1.0 - cos_x**2), 2.0 * jnp.pi * u_split[..., 4]
        speed = safe_sqrt(2.0 * inner * m12 / (m1 * m2), 0.0)
        apart = speed[..., None] * jnp.stack(
            [cos_x, sin_x * jnp.cos(az), sin_x * jnp.sin(az)], axis=-1
        )
    speed = safe_sqrt(2.0 * etrans * total / (m12 * m3), 0.0)
    rel = speed[..., None] * deflect(vr, t.vss.alpha[s1, s2], u_chi, u_eps)
    pair = vcm + (m3 / total)[..., None] * rel
    v3 = vcm - (m12 / total)[..., None] * rel
    return pair + (m2 / m12)[..., None] * apart, pair - (m1 / m12)[..., None] * apart, v3


# --- member lists and free slots --------------------------------------------


def member_lists(table, n_part, spare):
    """``(member, base)``: the cells' particles in one ``i32[N + C spare]`` array, cell ``c``
    in ``member[base[c] : base[c] + counts[c] + spare]``; ``N`` where empty."""
    n_cells = table.counts.shape[0]
    base = table.starts + spare * jnp.arange(n_cells, dtype=jnp.int32)
    size = n_part + n_cells * spare
    cell = table.cell[table.order]
    at = jnp.where(cell < n_cells, jnp.arange(n_part) + spare * cell, size)
    member = jnp.full(size, n_part, jnp.int32)
    return member.at[at].set(table.order.astype(jnp.int32), mode="drop"), base


def update_members(member, base, count, room, j, leaves, joins, new):
    """Membership after one attempt per cell: ``(member, count, waits)``.

    ``leaves``: member ``j`` is replaced by the last one.  ``joins``: slot ``new`` is appended
    where ``count < room``; ``waits`` marks those that did not fit."""
    fits = joins & (count < room)
    last = member[base + jnp.maximum(count - 1, 0)]
    drop = member.shape[0]
    at = jnp.where(leaves, base + j, jnp.where(fits, base + count, drop))
    member = member.at[at].set(jnp.where(leaves, last, new), mode="drop")
    return member, count - leaves.astype(jnp.int32) + fits.astype(jnp.int32), joins & ~fits


def claim(wants, used, free, n_free, n_part):
    """Dead slots for the cells that want one, ``(slot, granted)``: the next unused entries of
    ``free``, cells in order.  ``slot`` is ``n_part`` where none is granted."""
    rank = used + prefix_count(wants) - 1
    granted = wants & (rank < n_free)
    slot = free[jnp.clip(rank, 0, free.shape[0] - 1)]
    return jnp.where(granted, slot, n_part).astype(jnp.int32), granted


def pick(u_i, u_j, u_k, count):
    """Distinct uniform list positions ``i, j, k`` below ``count`` (``k`` needs 3 members)."""
    i = _below(u_i, count)
    j = _below(u_j, count - 1)
    j = j + (j >= i)
    k = _below(u_k, count - 2)
    low, high = jnp.minimum(i, j), jnp.maximum(i, j)
    k = k + (k >= low)
    return i, j, k + (k >= high)


def _below(u, n):
    n = jnp.maximum(n, 1)
    return jnp.minimum((u * n).astype(jnp.int32), n - 1)


# --- one collision ----------------------------------------------------------


class _Outcome(NamedTuple):
    """Products of one collision per cell; ``k`` as in :class:`ReactPairs`."""

    species: tuple
    v: tuple
    internal: tuple


def _where(cond, a, b):
    return jax.tree.map(functools.partial(_where_leaf, cond), a, b)


def _where_leaf(cond, a, b):
    return jnp.where(cond.reshape(cond.shape + (1,) * (a.ndim - cond.ndim)), a, b)


def _energy_of(internal):
    return internal.erot + internal.evib


def _relative_energy(t, s1, s2, v1, v2):
    return 0.5 * t.vss.mr[s1, s2] * jnp.sum((v1 - v2) ** 2, axis=-1)


def _centre(t, s1, s2, v1, v2):
    m1, m2 = t.vss.mass[s1][..., None], t.vss.mass[s2][..., None]
    return (m1 * v1 + m2 * v2) / (m1 + m2)


def collide_pair(t, rx, cfg, reaction, species, v, internal, d):
    """Outcome of one accepted collision per lane for a *given* ``reaction`` (``-1``: none).

    ``species``, ``v``, ``internal`` are triples for I, J and the third body (read only for a
    recombination).  Energies, then velocities, in SPARTA's order.  A recombination first merges
    I and J at their centre of mass; product and third body then share the whole energy."""
    s1, s2, s3 = species
    v1, v2, v3 = v
    int_1, int_2, int_3 = internal
    vcm = _centre(t, s1, s2, v1, v2)
    vr = v1 - v2
    etrans = _relative_energy(t, s1, s2, v1, v2)
    e_plain, plain_1, plain_2 = energy.exchange(
        t, cfg, s1, s2, etrans, int_1, int_2, d.energy[..., : energy.n_uniforms_exchange(t, cfg)]
    )
    none = jnp.full(s1.shape, NONE, jnp.int32)
    if rx is None or rx.n_reactions == 0:
        w1, w2 = scatter_two(t, s1, s2, vr, vcm, e_plain, d.chi, d.eps)
        return _Outcome((s1, s2, none), (w1, w2, v3), (plain_1, plain_2, int_3))

    reacts = reaction >= 0
    r = jnp.maximum(reaction, 0)
    kind = np.array(rx.kind)
    product = jnp.asarray(np.array(rx.products, np.int32))[r]
    merges = reacts & jnp.asarray(kind == RECOMBINATION)[r]
    splits = reacts & jnp.asarray(kind == DISSOCIATION)[r]
    pool = etrans + _energy_of(int_1) + _energy_of(int_2) + rx.heat[r]
    # the two bodies that scatter: I and J, or the merged particle and the third body
    a = jnp.where(reacts, product[..., 0], s1)
    b = jnp.where(merges, s3, jnp.where(reacts, product[..., 1], s2))
    c = jnp.where(splits, product[..., 2], NONE)
    if RECOMBINATION in rx.kind:
        merged = pool + _energy_of(int_3) + _relative_energy(t, a, s3, vcm, v3)
        pool = jnp.where(merges, merged, pool)
        vr = _where(merges, vcm - v3, vr)
        vcm = _where(merges, _centre(t, a, s3, vcm, v3), vcm)
    pool = jnp.maximum(pool, 0.0)
    u = d.energy[..., : energy.n_uniforms_dispose(t, cfg)]
    e_react, new_1, new_2, new_3 = energy.dispose(t, cfg, a, b, c, pool, u)
    e_out = jnp.where(reacts, e_react, e_plain)
    w1, w2 = scatter_two(t, a, b, vr, vcm, e_out, d.chi, d.eps)
    w3 = v3
    if DISSOCIATION in rx.kind:
        third = jnp.maximum(c, 0)
        w = scatter_three(t, cfg, a, b, third, vr, vcm, e_out, d.chi, d.eps, d.split)
        w1, w2, w3 = _where(splits, w, (w1, w2, w3))
    int_a = _where(reacts, new_1, plain_1)
    int_b = _where(reacts, new_2, plain_2)
    # b is J, except after a merge, where it is the third body and J is gone
    return _Outcome(
        (a, jnp.where(merges, NONE, b), jnp.where(merges, s3, c)),
        (w1, w2, _where(merges, w2, w3)),
        (int_a, int_b, _where(merges, int_b, _where(splits, new_3, int_3))),
    )


def performed(cfg, reaction):
    """The reaction the collision carries out: none with ``tally_only``."""
    return jnp.full_like(reaction, NONE) if cfg.tally_only else reaction


# --- the slot scan ----------------------------------------------------------


def _read(p: Particles, idx):
    """``(species, v, internal)`` of slots ``idx``; zeros at the scratch slot ``N``."""
    get = functools.partial(_fill, idx=idx)
    return get(p.species), get(p.v), jax.tree.map(get, p.internal)


def _fill(a, idx):
    return a.at[idx].get(mode="fill", fill_value=0)


def _write(p: Particles, idx, species, v, internal):
    put = functools.partial(_put, idx=idx)
    return p._replace(
        species=put(p.species, species),
        v=put(p.v, v),
        internal=jax.tree.map(put, p.internal, internal),
    )


def _put(a, value, idx):
    return a.at[idx].set(value.astype(a.dtype), mode="drop")


def _third_body(rx, cfg, si, sj, take, count, u):
    """Whether a third body is offered (SPARTA: probability ``1 / recomb_boost``, only to pairs
    that can recombine, and only with a third member), and the uniform left to pick it."""
    if rx is None or RECOMBINATION not in rx.kind:
        return jnp.zeros(take.shape, bool), u
    possible = jnp.asarray(np.any(np.array(rx.recomb_of) >= 0, axis=-1))[si, sj]
    offered = take & possible & (count > 2) & (u * cfg.recomb_boost < 1.0)
    return offered, jnp.where(offered, u * cfg.recomb_boost, 0.0)


class _Pick(NamedTuple):
    """The pair of one attempt per cell, and the third body offered to it."""

    active: jax.Array
    j: jax.Array  # list position of J
    slots: tuple  # particle slots of I, J, third body; N where none
    species: tuple
    v: tuple
    internal: tuple
    q: jax.Array
    accept: jax.Array
    offered: jax.Array


def _select(carry: Carry, a, d, n, base, sigma, t, rx, cfg):
    """Pick a pair per cell, test it against the majorant, and maybe offer a third body."""
    p, count = carry.p, carry.count
    n_part = p.v.shape[0]
    active = (a < n) & (count >= 2)
    i, j, _ = pick(d.i, d.j, d.third, count)
    pi = jnp.where(active, carry.member[base + i], n_part)
    pj = jnp.where(active, carry.member[base + j], n_part)
    si, vi, int_i = _read(p, pi)
    sj, vj, int_j = _read(p, pj)
    q = collision_rate(vi, vj, si, sj, t.vss)
    accept = active & (d.accept * sigma < q)
    offered, u_third = _third_body(rx, cfg, si, sj, accept, count, d.third)
    k = pick(d.i, d.j, u_third, count)[2]
    pk = jnp.where(offered, carry.member[base + k], n_part)
    sk, vk, int_k = _read(p, pk)
    return _Pick(
        active, j, (pi, pj, pk), (si, sj, sk), (vi, vj, vk), (int_i, int_j, int_k), q, accept, offered
    )  # fmt: skip


def _react(s: _Pick, count, per_volume, d, t, rx, cfg):
    """``(reaction, total probability, dissociates, recombines)`` of the picked pairs."""
    no = jnp.zeros(s.accept.shape, bool)
    if rx is None or rx.n_reactions == 0:
        return jnp.full(no.shape, NONE, jnp.int32), jnp.zeros(no.shape), no, no
    pair = s.species[:2]
    third = jnp.where(s.offered, s.species[2], NONE)
    p = tce.probabilities(
        t, rx, cfg, *pair, _relative_energy(t, *pair, *s.v[:2]), *s.internal[:2], third,
        count * per_volume,
    )  # fmt: skip
    column = tce.choose(p, d.react, cfg)
    listed = jnp.asarray(rx.pair_array())[pair]
    chosen = jnp.take_along_axis(listed, jnp.maximum(column, 0)[..., None], axis=-1)[..., 0]
    reaction = jnp.where(s.accept & (column >= 0), chosen, NONE)
    kind = np.array(rx.kind)
    happens = (reaction >= 0) & (not cfg.tally_only)
    return (
        reaction,
        jnp.where(s.accept, jnp.sum(p, axis=-1), 0.0),
        happens & jnp.asarray(kind == DISSOCIATION)[reaction],
        happens & jnp.asarray(kind == RECOMBINATION)[reaction],
    )


def _commit(p: Particles, s: _Pick, out: _Outcome, merges, new):
    """Write one collision per cell; ``new`` is the slot of a third product (``N``: none)."""
    n_part = p.v.shape[0]
    pi, pj, pt = s.slots
    slots = (
        jnp.where(s.accept, pi, n_part),
        jnp.where(s.accept & ~merges, pj, n_part),
        jnp.where(merges, pt, new),
    )
    for idx, *what in zip(slots, *out, strict=True):
        p = _write(p, idx, *what)
    gone = jnp.where(merges, pj, n_part)
    p = p._replace(
        x=p.x.at[new].set(_fill(p.x, pi), mode="drop"),
        alive=p.alive.at[gone].set(False, mode="drop").at[new].set(True, mode="drop"),
        logh=p.logh.at[new].set(0.0, mode="drop"),
    )
    return p, slots[2]


def _slot(carry: Carry, xs, n, base, room, sigma, per_volume, free, n_free, t, rx, cfg, capture):
    """One attempt slot, vectorised over cells: the body of the scan.  Draws nothing."""
    a, d = xs
    s = _select(carry, a, d, n, base, sigma, t, rx, cfg)
    reaction, total, wants, merges = _react(s, carry.count, per_volume, d, t, rx, cfg)
    new, granted = claim(wants, carry.used, free, n_free, carry.p.v.shape[0])
    reaction = jnp.where(wants & ~granted, NONE, reaction)
    out = collide_pair(t, rx, cfg, performed(cfg, reaction), s.species, s.v, s.internal, d)
    p, pk = _commit(carry.p, s, out, merges, new)
    member, count, waits = update_members(
        carry.member, base, carry.count, room, s.j, merges, granted, new
    )
    tested = s.active & (s.q > 0.0)
    ratio = jnp.where(tested, sigma / jnp.where(tested, s.q, 1.0), jnp.inf)
    deficit = _deficit(t, s, rx, reaction)
    events = (s.accept, wants & ~granted, waits, total > 1.0, deficit)
    code = row_code(*s.slots[:2], pk) + outcome_code(s.accept, reaction)
    weight = attempt_weight(jnp.arange(n.shape[0]), a) * s.active
    after = Carry(
        p=p,
        member=member,
        count=count,
        used=carry.used + jnp.sum(granted, dtype=jnp.int32),
        qmax=jnp.where(s.active, jnp.maximum(carry.qmax, s.q), carry.qmax),
        violations=carry.violations + jnp.sum(s.active & (s.q > sigma), dtype=jnp.int32),
        margin=jnp.minimum(carry.margin, jnp.min(ratio)),
        checksum=carry.checksum + jnp.sum(weight * code),
        diag=_tally(carry.diag, reaction, total, events),
    )
    if not capture:
        return after, None
    third = jnp.where(s.offered, s.species[2], NONE)
    before = jnp.stack([*s.species[:2], jnp.where(merges, third, NONE)], axis=-1)
    record = ReactPairs(
        s.slots[0], s.slots[1], pk, s.accept, reaction, total, carry.count, third,
        before, jnp.stack(out.species, axis=-1), *s.v, *out.v, *s.internal, *out.internal,
    )  # fmt: skip
    return after, lax.stop_gradient(record)


def _idle(carry: Carry, _xs):
    return carry, None


def _slot_if_any(carry: Carry, xs, slot, last):
    """``slot``, skipped once every cell has used its attempts: such a slot changes nothing.
    (Under ``vmap`` the condition becomes a selection and nothing is saved.)"""
    return lax.cond(xs[0] < last, slot, _idle, carry, xs)


def _tally(diag, reaction, total, events):
    accept, no_slot, waits, above, deficit = (jnp.sum(e, dtype=jnp.int32) for e in events)
    size = diag.reactions.shape[0]
    at = jnp.where(reaction >= 0, reaction, size)
    return ChemDiagnostics(
        reactions=diag.reactions.at[at].add(1, mode="drop"),
        collisions=diag.collisions + accept,
        slot_overflow=diag.slot_overflow + no_slot,
        list_overflow=diag.list_overflow + waits,
        above_one=diag.above_one + above,
        max_probability=jnp.maximum(diag.max_probability, lax.stop_gradient(jnp.max(total))),
        pool_overflow=diag.pool_overflow + deficit,
    )


def _deficit(t, s: _Pick, rx, reaction):
    """Reactions without the energy for it."""
    if rx is None or rx.n_reactions == 0:
        return jnp.zeros(s.accept.shape, bool)
    total = _relative_energy(t, *s.species[:2], *s.v[:2])
    total = total + _energy_of(s.internal[0]) + _energy_of(s.internal[1])
    return s.accept & (reaction >= 0) & (total + rx.heat[jnp.maximum(reaction, 0)] < 0.0)


# --- the step ---------------------------------------------------------------


def collision_cap(state, table, t, cfg, reacts):
    """``f64[C]``: a bound on ``q = sigma g`` of every pair of the cell, times ``cfg.cap_margin``.

    With ``d_a`` the largest speed of species ``a`` relative to the cell's mean velocity, no pair
    is faster than ``d_a + d_b``.  The margin covers velocities made within the step; what
    exceeds it is counted (``majorant_violations``).  A species the cell lacks can be made by a
    reaction: it gets the largest ``d`` of the others when ``reacts``."""
    sp, n_s = t.vss, t.n_species
    n_cells = table.counts.shape[0]
    v = lax.stop_gradient(state.v)
    m = jnp.where(table.cell < n_cells, sp.mass[state.species], 0.0)[:, None]
    # dead slots are dropped, not summed in a spare cell: on a GPU, thousands of updates of one
    # address wait for each other (4.1 ms of a 17.7 ms step on an A100)
    at = jnp.where(table.cell < n_cells, table.cell, n_cells + 1)
    sums = jnp.zeros((n_cells + 1, 4))
    sums = sums.at[at].add(jnp.concatenate([m, m * v], axis=1), mode="drop")
    mean = sums[:, 1:] / jnp.where(sums[:, :1] > 0.0, sums[:, :1], 1.0)
    speed = jnp.sqrt(jnp.sum((v - mean[table.cell]) ** 2, axis=1))
    # the bits of a non-negative double order as an integer, whose atomic maximum is in hardware
    bits = lax.bitcast_convert_type(speed, jnp.int64)
    at = jnp.where(table.cell < n_cells, table.cell * n_s + state.species, n_cells * n_s)
    d = jnp.zeros(n_cells * n_s, jnp.int64).at[at].max(bits, mode="drop")
    d = lax.bitcast_convert_type(d, jnp.float64).reshape(n_cells, n_s)
    if reacts:
        d = jnp.where(d > 0.0, d, jnp.max(d, axis=1, keepdims=True))
    there = (d[:, :, None] > 0.0) & (d[:, None, :] > 0.0)
    reach = jnp.where(there, d[:, :, None] + d[:, None, :], 1.0)
    q = jnp.where(there, sp.prefactor * jnp.exp((2.0 - 2.0 * sp.omega) * jnp.log(reach)), 0.0)
    return lax.stop_gradient(cfg.cap_margin * jnp.max(q, axis=(1, 2)))


# --- draws ------------------------------------------------------------------


class Keyed(NamedTuple):
    """Uniforms of attempt ``k`` of a cell, made where they are used: they depend on
    ``(key, k, cell)`` only, not on a lane order or a capacity."""

    pick: jax.Array  # key of i, j, accept, third
    event: jax.Array  # key of what only an accepted attempt needs
    width: int
    split: int


def keyed(t, rx, cfg, step, base_key):
    """:class:`Keyed` of one step."""
    chem = rx is not None and rx.n_reactions > 0
    width = energy.n_uniforms_exchange(t, cfg)
    if chem:  # a collision either exchanges or disposes, so one set serves both
        width = max(width, energy.n_uniforms_dispose(t, cfg))
    split = N_SPLIT if chem and cfg.dissociation_scatter == "two_stage" else 0
    pick_key, event_key = (key_for(base_key, step, s) for s in (STAGE_PAIR, STAGE_SCATTER))
    return Keyed(pick_key, event_key, width, split)


def _uniforms(key, k, cell, n):
    return random.uniform(random.fold_in(random.fold_in(key, k), cell), (n,), jnp.float64)


_uniform_rows = jax.vmap(_uniforms, in_axes=(None, 0, 0, None))


def pick_draws(d: Keyed, k, cell):
    """``(u_i, u_j, u_accept, u_third)`` of the attempts ``(k, cell)``."""
    u = _uniform_rows(d.pick, k, cell, 4)
    return u[:, 0], u[:, 1], u[:, 2], u[:, 3]


def draws_at(d: Keyed, k, cell):
    """:class:`Draws` of the attempts ``(k, cell)``."""
    i, j, accept, third = pick_draws(d, k, cell)
    u = _uniform_rows(d.event, k, cell, 3 + d.width + d.split)
    end = 3 + d.width
    return Draws(i, j, accept, u[:, 0], third, u[:, 1], u[:, 2], u[:, 3:end], u[:, end:])


def draw(t, rx, cfg, a_max, n_cells, step, base_key):
    """:class:`Draws` ``[a_max, C]`` of one step."""
    k = jnp.repeat(jnp.arange(a_max), n_cells)
    cell = jnp.tile(jnp.arange(n_cells), a_max)
    flat = draws_at(keyed(t, rx, cfg, step, base_key), k, cell)
    return jax.tree.map(functools.partial(_unflatten, a_max, n_cells), flat)


def _unflatten(a_max, n_cells, a):
    return a.reshape(a_max, n_cells, *a.shape[1:])


def attempt_weight(cell, k):
    """``i64`` weight of the attempt ``(k, cell)`` in the decision checksum.  The chemistry steps
    sum it in integers modulo 2^64, so the order of the sum, which their schedules and a GPU's
    scatters do not fix, cannot change it."""
    w = (jnp.mod((cell + 1) * PHI_INV, 1.0) + 0.5) * (jnp.mod(k * PHI_INV, 1.0) + 0.5)
    return jnp.round(w * 2.0**30).astype(jnp.int64)


def row_code(pi, pj, pk):
    """The part of an attempt's code that names its particles, linear in each."""
    pi, pj, pk = (x.astype(jnp.int64) for x in (pi, pj, pk))
    return 16 * pi + 4 * pj + 2 * pk


def outcome_code(accept, reaction):
    return 8 * accept.astype(jnp.int64) + reaction


def checksum(attempts, state, table, n):
    """``Diagnostics.decision_checksum``: ``attempts`` (the sum over them), the particles' cells
    and the attempt counts.  The low bits go, so that what ``simulate`` adds is not rounded off."""
    placed = jnp.where(state.alive, table.cell, -1)
    total = attempts + jnp.sum(attempt_weight(jnp.arange(placed.shape[0]), 1) * placed)
    total = total + jnp.sum(attempt_weight(jnp.arange(n.shape[0]), 2) * n.astype(jnp.int64))
    return lax.stop_gradient((total >> 20).astype(jnp.float64))


def dead_slots(table):
    """``(free, n_free)``: dead slots, from the tail of the cell-sorted order."""
    n = table.order.shape[0]
    n_live = jnp.sum(table.counts)
    at = jnp.minimum(n_live + jnp.arange(n, dtype=jnp.int32), n - 1)
    return table.order[at].astype(jnp.int32), (n - n_live).astype(jnp.int32)


def load(state, t, cfg):
    """:class:`Particles` of a state; absent internal energies are zero."""
    empty = energy.no_internal(t, cfg, state.alive.shape)
    kept = [getattr(state, f) for f in Internal._fields]
    internal = [e if k is None or e is None else k for k, e in zip(kept, empty, strict=True)]
    return Particles(
        state.x, state.v, state.species, state.alive, state.logh_acc, Internal(*internal)
    )


def store(state, p: Particles):
    """``state`` with the arrays of ``p``; fields it does not carry stay ``None``."""
    present = {f: getattr(p.internal, f) for f in Internal._fields if getattr(state, f) is not None}
    return dataclasses.replace(
        state, x=p.x, v=p.v, species=p.species, alive=p.alive, logh_acc=p.logh, **present
    )


def _attempts(counts, sigma, volume, cstate, params, static, step, base_key):
    """``(n, remainder)``: attempts per cell, fixed for the step."""
    if static.count_scheme == "remainder":
        mean = 0.5 * counts * (counts - 1.0) * sigma * params.dt * params.fnum / volume
        remain, n = remainder_count(mean, cstate.remainder[:, 0, 0])
        return n, remain[:, None, None]
    key = key_for(base_key, step, STAGE_NTC_ROUND)
    n, _ = attempt_count(counts, sigma, volume, params.dt, params.fnum, key)
    return n, cstate.remainder


def _check(static, t, cfg):
    if static.G != 1 or static.majorant_mode == "certified":
        raise ValueError("the reacting step needs one collision group and the thermal majorant")
    if t.n_species != static.S:
        raise ValueError(f"static.S = {static.S} but the table has {t.n_species} species")
    if cfg.spare_rows < 0:
        raise ValueError("spare_rows must not be negative")


def collide(
    state,
    table,
    cstate,
    grid,
    sp,
    params,
    static,
    cell_temp,
    step,
    base_key,
    chem,
    cfg,
    capture=False,
):
    """One reacting collision step: ``simulate.run(collide_fn=partial(collide, cfg=cfg),
    collision_params=chem)``.

    ``chem`` is ``(SpeciesTable, ReactionData)``, the second ``None`` for an inert mixture with
    internal energy exchange; ``cfg`` a ``ChemStatic``.  ``sp`` is **not read**: the pair tables
    are ``chem[0].vss``, so differentiate with respect to ``chem``.  Nor are ``cell_temp`` and
    ``cstate.vremax`` (:func:`collision_cap`).  The rest is as in
    :func:`jax_dsmc.collide.ntc.collide`.

    Returns ``(state, cstate, Diagnostics)`` with :class:`ChemDiagnostics` as the dictionary
    ``Diagnostics.chem``, plus ``(ReactPairs, sigma)`` when ``capture``.  ``table`` is stale
    afterwards where a reaction changed the population."""
    t, rx = chem
    _check(static, t, cfg)
    n_cells = table.counts.shape[0]
    volume = cell_volume(grid)
    reacts = rx is not None and rx.n_reactions > 0
    sigma = collision_cap(state, table, t, cfg, reacts)
    n, remainder = _attempts(table.counts, sigma, volume, cstate, params, static, step, base_key)
    member, base = member_lists(table, static.N, cfg.spare_rows)
    free, n_free = dead_slots(table)
    size = max(1, rx.n_reactions if rx is not None else 0)
    zero = jnp.int32(0)
    init = Carry(
        p=load(state, t, cfg),
        member=member,
        count=table.counts.astype(jnp.int32),
        used=zero,
        qmax=sigma,
        violations=zero,
        margin=jnp.float64(jnp.inf),
        checksum=jnp.int64(0),
        diag=ChemDiagnostics(
            jnp.zeros(size, jnp.int32), zero, zero, zero, zero, jnp.float64(0.0), zero
        ),
    )
    has_volume = volume > 0.0
    per_volume = jnp.where(has_volume, params.fnum / jnp.where(has_volume, volume, 1.0), 0.0)
    body = functools.partial(
        _slot,
        n=n,
        base=base,
        room=table.counts + cfg.spare_rows,
        sigma=sigma,
        per_volume=per_volume,
        free=free,
        n_free=n_free,
        t=t,
        rx=rx,
        cfg=cfg,
        capture=capture,
    )
    if not capture:
        body = functools.partial(_slot_if_any, slot=body, last=jnp.max(n))
    draws = draw(t, rx, cfg, static.A_max, n_cells, step, base_key)
    end, pairs = lax.scan(body, init, (jnp.arange(static.A_max), draws))
    bad = ~jnp.isfinite(params.fnum) | (params.fnum <= 0) | ~jnp.isfinite(sigma)
    diag = Diagnostics(
        attempts_clipped=jnp.sum(jnp.maximum(n - static.A_max, 0)),
        max_attempts=jnp.max(n),
        majorant_violations=end.violations,
        min_majorant_margin=end.margin,
        decision_checksum=checksum(end.checksum, state, table, n),
        wall_recrossed=zero,
        inflow_injected=zero,
        inflow_shortfall=jnp.float64(0.0),
        configuration_invalid=jnp.any(bad).astype(jnp.int32),
        chem=end.diag._asdict(),
    )
    vremax = jnp.maximum(cstate.vremax, end.qmax[:, None, None])
    result = (store(state, end.p), CollideState(vremax, remainder), diag)
    return (*result, pairs, sigma) if capture else result
