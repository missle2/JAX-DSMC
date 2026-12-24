"""No Time Counter collision driver (spec section 8).

Three things in this file are load-bearing and were each established by
measurement rather than by reading a reference code:

* **stochastic rounding** of the attempt count (8.1).  ``n = floor(f)`` freezes
  ``dt``, ``fnum`` and ``cell_volume`` out of the gradient *entirely* -- measured
  as exactly ``[0.0, 0.0, 0.0]``.  The fix makes the count a scored random
  decision, which is where those three sensitivities live.
* **the scratch slot** at index ``N`` and the clamped ``npc`` (8.4.1).  Without
  them an empty cell's attempt writes stale velocities over a neighbouring
  cell's particles -- silently, and in 176/300 runs.
* **the a-priori thermal majorant** (7.2.3).  A pure ratchet lags a transient and
  permits majorant violations, each of which contributes a zero score and biases
  the gradient.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

from jax_dsmc.collide.vss import (
    acceptance_prob,
    collision_rate,
    frame_is_well_defined,
    log_h,
    scatter,
    vr2_clamp,
)
from jax_dsmc.compaction import prefix_count
from jax_dsmc.constants import EPS, K_BOLTZ
from jax_dsmc.fusion import materialise
from jax_dsmc.grid import cell_volume
from jax_dsmc.rng import (
    STAGE_ACCEPT,
    STAGE_NTC_ROUND,
    STAGE_PAIR,
    STAGE_SCATTER,
    indexed_randint,
    indexed_uniform,
    key_for,
)
from jax_dsmc.safe import safe_log, safe_pow
from jax_dsmc.state import CollideState, Diagnostics, ParticleState

jax.config.update("jax_enable_x64", True)  # section 0.3: f64 throughout

K_EV = 5.0
"""Extreme-value multiplier for the a-priori majorant (section 7.2.3).

``P(|vr| > K_EV * v_ref) * npc^2 / 2 ~ 1.6e-4`` per cell per step.  Raising it
widens the margin at a linear cost in attempts.
"""

F_UP = 2.0
"""Safety factor on the majorant -- the 2-5x band required by section 7.2.1.

Measured (U3, section 17.5): ``F_UP = 2`` holds a minimum margin of 2.15 with
**zero** violations across equilibrium, cold and counter-streaming-beam ICs, each
with and without a heating transient.
"""


def thermal_majorant(temp, omega, tref, mr, prefactor, k_ev=K_EV, f_up=F_UP):
    """A-priori upper bound on ``q`` from the cell temperature.  ``f64[C]``.

    ``q(vr) = prefactor * (vr2)^(1-omega)`` is monotone in ``|vr|``, so over the
    reachable interval its supremum sits at an endpoint: the top one for
    ``omega < 1``, the clamp for ``omega > 1``.  ``temp`` is known at the **start**
    of the step (``sample.py`` computes it anyway), so unlike a ratchet on the
    observed maximum this does not lag a transient.

    This is the U3 gate's answer (section 7.2.3 / 17.5).  A pure stale-max ratchet
    seeded SPARTA's way measured a ``1.0e-2`` violation rate on a beam IC with a
    minimum margin of 0.62 -- i.e. ``Sigma`` sat *below* the true maximum.
    """
    vref2 = 2.0 * K_BOLTZ * temp / mr
    eps_abs = 1e-8 * (2.0 * K_BOLTZ * tref / mr)  # EPS_REL_VR2 * v_ref^2
    hi = prefactor * safe_pow(k_ev * k_ev * vref2, 1.0 - omega, EPS)
    lo = prefactor * safe_pow(eps_abs, 1.0 - omega, EPS)
    return f_up * jnp.maximum(hi, lo)


def vremax_init(temp0, omega, tref, mr, prefactor, n_cells, g_groups, k_ev=K_EV, f_up=F_UP):
    """Seed for ``CollideState.vremax``.  ``f64[C, G, G]``.

    **Not** SPARTA's ``vremax = 2 * cxs * vscale`` (``collide_vss.cpp:107-133``).
    That seed fails the U3 gate: with the stale-max rule it permits a ``1.1e-3``
    violation rate in equilibrium and ``1.0e-2`` under beams.  The a-priori
    thermal majorant is used instead, for both the seed and the per-step floor.
    """
    sigma = thermal_majorant(temp0, omega, tref, mr, prefactor, k_ev, f_up)
    return jnp.broadcast_to(jnp.reshape(sigma, (n_cells, 1, 1)), (n_cells, g_groups, g_groups))


def species_counts(species, table, n_species):
    """``i32[C, S]`` live particles of each species in each cell."""
    cells = table.counts.shape[0]
    # a dead slot carries the sentinel cell C: its row is cut off
    key = table.cell * n_species + species
    n = jax.ops.segment_sum(jnp.ones_like(species), key, num_segments=(cells + 1) * n_species)
    return n.reshape(cells + 1, n_species)[:cells]


def mixture_majorant(species, table, sp, temp):
    """:func:`thermal_majorant` of a mixture: the largest over the species pairs that can
    collide in the cell (over every pair where none can), ``f64[C]``.

    One collision group: a single majorant covers all pairs, as in SPARTA.  A pair is
    counted only where its species are present, so a species that is absent from a cell
    does not inflate its attempts."""
    n_species = sp.mass.shape[0]
    i, j = np.triu_indices(n_species)
    n = species_counts(species, table, n_species)
    present = (n[:, i] > 0) & (n[:, j] > (i == j))
    bound = thermal_majorant(
        temp[:, None], sp.omega[i, j], sp.tref[i, j], sp.mr[i, j], sp.prefactor[i, j]
    )
    largest = jnp.max(jnp.where(present, bound, 0.0), axis=1)
    return jnp.where(jnp.any(present, axis=1), largest, jnp.max(bound, axis=1))


def mixture_vremax_init(temp, fraction, sp, n_cells):
    """:func:`vremax_init` of a mixture at temperature ``temp``: the largest thermal majorant
    over the pairs of species with a nonzero ``fraction`` (``None``: every pair).  The carried
    majorant never decays, so an absent species must not enter its seed."""
    i, j = np.triu_indices(sp.mass.shape[0])
    bound = thermal_majorant(temp, sp.omega[i, j], sp.tref[i, j], sp.mr[i, j], sp.prefactor[i, j])
    if fraction is not None:
        bound = jnp.where((fraction[i] > 0) & (fraction[j] > 0), bound, 0.0)
    return jnp.full((n_cells, 1, 1), jnp.max(bound))


def remainder_count(mean, remainder):
    """Forward NTC carry law. Returns (new remainder, integer count)."""
    total = mean + remainder
    count = jnp.floor(total)
    return lax.stop_gradient(total - count), lax.stop_gradient(count).astype(jnp.int32)


def rounded_weak_derivative(mean, continuation, side="right"):
    """Coupled count-law derivative holding the pre-event state fixed.

    continuation(n) must replay the COMPLETE scalar downstream objective using
    shared randomness. This is only the derivative through the count mean;
    direct derivatives of the continuation must be added separately.
    """
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    n = jnp.floor(mean).astype(jnp.int32)
    if side == "left":
        n = n - jnp.asarray(mean == n, jnp.int32)
    return continuation(n + 1) - continuation(n)


def certified_majorant(state, table, sp):
    """Closed equal-mass cell energy bound, including the VSS speed clamp.

    Requires 0.5 <= omega <= 1 and finite positive physical coefficients.
    No geometry or random matching assumptions beyond fixed collision cells.
    """
    cells = table.counts.shape[0]
    weight = state.alive.astype(jnp.float64)
    mean = jax.ops.segment_sum(weight[:, None] * state.v, table.cell, cells) / jnp.maximum(
        table.counts[:, None], 1
    )
    energy = jax.ops.segment_sum(
        weight * jnp.sum((state.v - mean[table.cell]) ** 2, axis=1), table.cell, cells
    )
    upper2 = jnp.maximum(2 * energy, vr2_clamp(sp, 0, 0))
    bound = sp.prefactor[0, 0] * upper2 ** (1 - sp.omega[0, 0])
    valid = (sp.omega[0, 0] >= 0.5) & (sp.omega[0, 0] <= 1.0)
    return jnp.where(valid, bound * (1 + 1e-12), jnp.nan)


def attempt_count(counts, vremax, volume, dt, fnum, key):
    """Number of candidate pairs per cell, by **stochastic rounding**.

    Args:
        counts: ``i32[C]`` particles per cell.
        vremax: ``f64[C]`` the majorant actually used this step (already floored
            by :func:`thermal_majorant`; pass ``Sigma``, not the raw carry).
        volume: ``f64[C]`` cell volumes.
        dt, fnum: TRACED scalars / ``f64[C]``.
        key: ``STAGE_NTC_ROUND`` key.

    Returns:
        ``(n, logP)`` -- ``i32[C]`` frozen counts and the ``f64[C]`` score.

    ``n = floor(f + U)``, SPARTA's `remain no` path (``collide_vss.cpp:147-149``),
    not the ``remainflag`` carry.  The carry version has no probability to score --
    ``P(n | f, remain)`` is degenerate -- so ``dt``, ``fnum`` and ``cell_volume``
    have **no gradient path at all** under it, measured as exactly ``0.0`` while
    the velocity path was healthy at ``9.5``.  ``logP`` is that missing path.

    The returned ``logP`` must be added to ``logh_acc`` for *every particle in the
    cell* -- it is a per-cell decision, not a per-pair one (section 7.3, ``j=1``).
    """
    npc = counts.astype(jnp.float64)
    # a cut-cell grid has zero-volume (body) cells: no attempts there, and no 0/0
    has_volume = volume > 0.0
    f = 0.5 * npc * (npc - 1.0) * vremax * dt * fnum / jnp.where(has_volume, volume, 1.0)
    f = jnp.where(has_volume, f, 0.0)
    u = random.uniform(key, npc.shape, dtype=jnp.float64)
    lower = jnp.floor(f)
    frac = f - lower
    up = u < frac  # FROZEN (bool)
    n = lax.stop_gradient(lower + up).astype(jnp.int32)  # FROZEN
    logP = jnp.where(up, safe_log(frac), safe_log(1.0 - frac))
    # At a support boundary there is no ordinary two-sided likelihood derivative.
    # Freeze this invalid interior formula; diagnostics require a weak/one-sided check.
    logP = jnp.where(frac == 0, lax.stop_gradient(logP), logP)
    return n, logP


def pair_ntc(key, npc):
    """Pair selection **with replacement** -- SPARTA / [DF] ``noTimeCounter``.

    The production default, and the correct scheme for inhomogeneous flow where the
    attempt count must be set by the physical rate rather than the particle count.

    SPARTA resamples until ``i != j`` (``collide.cpp:530-533``): a ``while_loop``
    with a data-dependent trip count, neither reverse-differentiable nor statically
    shaped.  ``j = (i + 1 + r) mod npc`` with ``r`` on ``npc-1`` values covers every
    index except ``i`` exactly once, so ``j`` is uniform on the complement of
    ``{i}`` -- verified by chi-square (section 17).

    ``npc`` is **clamped to >= 2**: ``jax.random.randint(k, shape, 0, 0)`` silently
    returns 0 rather than erroring (2000/2000 seeds, JAX 0.6.2), and ``x % 0``
    returns 0 too, so an empty cell would produce ``i == j == 0`` and index into a
    neighbouring cell's particles.  See section 8.4.1.
    """
    k1, k2 = random.split(key)
    npc_safe = jnp.maximum(npc, 2)
    return pair_from_draws(
        random.randint(k1, npc.shape, 0, npc_safe),
        random.randint(k2, npc.shape, 0, npc_safe - 1),
        npc,
    )


def pair_from_draws(u_i, u_r, npc):
    """:func:`pair_ntc` from pre-drawn integers -- the form the scan uses.

    ``u_i`` must be uniform on ``[0, npc_safe)`` and ``u_r`` on
    ``[0, npc_safe - 1)``.  Split out so the attempt-slot scan can draw every
    slot's integers in one batched call (section 1 rule 3) rather than paying a
    kernel launch per slot.  Measured effect of the hoist: compile 17.0 s -> 2.4 s
    and per-slot cost 102 us -> 53 us (section 8.6).

    The ``npc_safe`` clamp is applied here too, and is load-bearing for exactly
    the reason given in :func:`pair_ntc`.
    """
    npc_safe = jnp.maximum(npc, 2)
    j = (u_i + 1 + u_r) % npc_safe
    return u_i, j  # FROZEN (ints)


def pair_perm(key, npc):
    """Disjoint pairing -- [DF] ``noRepeatCollisions``, and what both papers assume.

    [P2] eq. ``factorizationEa`` writes ``E_a^k = Prod_{i=1}^{N/2} E_ai^k``, a
    product over ``N/2`` *disjoint* pairs; [P1] Algorithm 1 says "without
    replacement".  The section-13 oracles run under this so they are faithful
    implementations of Algorithms 2 and 3 rather than approximations of them
    applied to a different pairing scheme.

    Not the production default: it fixes the collision count at ``npc/2`` per cell
    per step, decoupling it from ``sigma_T c_r dt`` -- correct only for a carefully
    tuned ``dt``.
    """
    perm = random.permutation(key, npc)
    return perm[0::2], perm[1::2]


#: Golden-ratio low-discrepancy weights for :func:`decision_weights`.  Any fixed
#: sequence of distinct irrational-ish multipliers works; this one needs no RNG,
#: is reproducible across devices, and makes a compensating cancellation between
#: two flipped decisions a measure-zero coincidence rather than a plausible one.
PHI_INV = 0.6180339887498949


def decision_weights(k):
    """``f64[k]`` distinct, **strictly positive** weights for a decision checksum.

    A plain ``sum`` of decision indices is not a fingerprint: swapping two
    particles' cells leaves it unchanged.  Weighting each slot by an irrational
    rotation makes that cancellation vanishingly unlikely while costing one
    ``mod``.

    **The ``+ 1`` and the ``+ 0.5`` are both load-bearing.**  An earlier version
    used ``mod(arange(k) * PHI_INV, 1.0)``, whose first entry is exactly ``0.0`` --
    so every decision taken in **cell 0** was multiplied by zero and vanished from
    the fingerprint.  In a 1-D reflected shock cell 0 is the cell against the wall,
    which is precisely where accept bits flip, and the guard reported "no flips"
    across a finite-difference estimate that was wrong by a factor of three
    (``346`` against a true ``127``).  A checksum with a zero weight is not a
    checksum; the offset keeps every weight in ``[0.5, 1.5)``.
    """
    return jnp.asarray(_decision_weights(k))


@functools.lru_cache(maxsize=16)
def _decision_weights(k):
    """:func:`decision_weights` as a host constant: ``np.mod`` and ``jnp.mod`` are both the
    exact ``fmod`` here (positive operands), so the weights are bitwise the traced ones
    -- which XLA did not fold, evaluating an ``fmod`` per slot every step (0.6 ms per
    step at ``N = 6e4`` on one CPU core, measured 2026-10-01)."""
    w = np.mod((np.arange(k, dtype=np.float64) + 1.0) * PHI_INV, 1.0) + 0.5
    w.setflags(write=False)
    return w


class PairRecord(NamedTuple):
    """What an attempt slot decided, for the ensemble adjoint's realized-pair quadrature.

    Shapes ``(A_max, C)`` (``(A_max, C, 3)`` for the velocities).  ``pi``/``pj`` are
    particle slots (``N`` = the scratch slot on inactive attempts), ``accept`` the frozen
    decision, ``vi``/``vj`` the **pre**-collision velocities the pair was drawn with --
    the post-collision ones are the next state's.  The velocities are the partner
    "ghosts" of section 5.1 of the branch review: the field is interpolated there.
    """

    pi: jax.Array
    pj: jax.Array
    accept: jax.Array
    vi: jax.Array
    vj: jax.Array
    vi_post: jax.Array
    vj_post: jax.Array
    isp: jax.Array | None = None
    """``i32`` species of ``pi`` / ``pj`` at the attempt; ``None`` with one species."""
    jsp: jax.Array | None = None


class CompactPairs(NamedTuple):
    """A step's :class:`PairRecord` reduced to what the virtual pull-back reads (2026-11-03,
    the lean record's default, :func:`compact_pairs`): the attempts made per cell and the
    ACCEPTED attempts in the slot scan's slot-major order -- a few thousand entries a step
    where the dense record pads every cell to ``A_max`` (the diffuse M 10 circle: 300 steps
    x 1 200 cells x ~700 slots, ~14 GB).  The rejected attempts enter the virtual pull-back
    only through ``n_att`` (its expected-attempts weight and the staged slot fractions); the
    realized-pair pull-backs need them one by one and a dense record (``record="lean_dense"``
    or ``"full"``).

    ``n_att`` ``i32[C]`` (``sum_a pi[a, c] < N``); ``slot`` / ``cell`` ``i32[P]`` the attempt's
    position (``-1`` on unused entries); ``pi`` / ``pj`` ``i32[P]`` (``N``, the scratch slot,
    on unused entries); ``vi_post`` / ``vj_post`` ``f64[P, 3]``; ``lost`` ``i32`` accepted
    attempts that did not fit ``P`` (must be zero: ``Diagnostics.pair_overflow``)."""

    n_att: jax.Array
    slot: jax.Array
    cell: jax.Array
    pi: jax.Array
    pj: jax.Array
    vi_post: jax.Array
    vj_post: jax.Array
    lost: jax.Array
    isp: jax.Array | None = None
    jsp: jax.Array | None = None


def pair_capacity(n_part: int) -> int:
    """Default room of a :class:`CompactPairs` step: ``N / 4`` accepted attempts (a mean
    collision probability of 0.5 per particle per step; the diffuse M 10 circle's is ~0.01)."""
    return max(256, int(n_part) // 4)


def _put_entries(values, target, capacity, fill, dtype):
    """``values`` (``A, C, ...``) flattened slot-major and written to entries ``target``
    (``capacity`` = dropped); unused entries hold ``fill``."""
    a, c = values.shape[:2]
    flat = values.reshape((a * c, *values.shape[2:]))
    empty = jnp.full((capacity, *values.shape[2:]), fill, dtype)
    return empty.at[target].set(flat.astype(dtype), mode="drop")


def compact_pairs(pairs: PairRecord, n_part: int, capacity: int) -> CompactPairs:
    """One step's dense :class:`PairRecord` (``(A_max, C)``) as :class:`CompactPairs` with
    room for ``capacity`` accepted attempts, kept in slot-major order (a particle's writes
    all come from its own cell's column, so their order is the scan's)."""
    a_max, c = pairs.pi.shape
    active = pairs.pi < n_part
    take = (pairs.accept & active).reshape(-1)
    pos = prefix_count(take) - 1
    fits = take & (pos < capacity)
    target = jnp.where(fits, pos, capacity)
    slot = jnp.broadcast_to(jnp.arange(a_max, dtype=jnp.int32)[:, None], (a_max, c))
    cell = jnp.broadcast_to(jnp.arange(c, dtype=jnp.int32)[None, :], (a_max, c))
    put = functools.partial(_put_entries, target=target, capacity=capacity)
    return CompactPairs(
        n_att=jnp.sum(active, axis=0, dtype=jnp.int32),
        slot=put(slot, fill=-1, dtype=jnp.int32),
        cell=put(cell, fill=-1, dtype=jnp.int32),
        pi=put(pairs.pi, fill=n_part, dtype=jnp.int32),
        pj=put(pairs.pj, fill=n_part, dtype=jnp.int32),
        vi_post=put(pairs.vi_post, fill=0.0, dtype=jnp.float64),
        vj_post=put(pairs.vj_post, fill=0.0, dtype=jnp.float64),
        lost=jnp.sum(take, dtype=jnp.int32) - jnp.sum(fits, dtype=jnp.int32),
        isp=None if pairs.isp is None else put(pairs.isp, fill=0, dtype=jnp.int32),
        jsp=None if pairs.jsp is None else put(pairs.jsp, fill=0, dtype=jnp.int32),
    )


def attempts_per_cell(pairs, n_part):
    """``i32[C]`` attempts made per cell in one step: a compact record's ``n_att`` or the
    dense record's active slots (the same integers)."""
    if isinstance(pairs, CompactPairs):
        return pairs.n_att
    return jnp.sum(pairs.pi < n_part, axis=0, dtype=jnp.int32)


def _gather_rows(v, idx):
    """``v[idx]`` with the scratch slot ``idx == N`` reading zeros (section 8.4.1).  The
    scratch slot used to be a physical zero row appended to ``v``; reading it as an
    out-of-bounds fill (and dropping writes to it) gives the same values bit for bit
    without copying the ``(N + 1, 3)`` array in and out of the slot scan every step."""
    return v.at[idx].get(mode="fill", fill_value=0.0)


def _replay_writes(v, xs):
    """One attempt slot's velocity writes of :func:`_slot`, from its record (scan body)."""
    pi, pj, accept, vi_post, vj_post = xs
    vi, vj = _gather_rows(v, pi), _gather_rows(v, pj)
    v = v.at[pi].set(jnp.where(accept[..., None], vi_post, vi), mode="drop")
    v = v.at[pj].set(jnp.where(accept[..., None], vj_post, vj), mode="drop")
    return v, (vi, vj)


def post_collision_velocities(v, pairs: PairRecord):
    """The post-collision velocities of a step from its pre-collision velocities ``v``
    (``f64[N, 3]``) and its :class:`PairRecord`: **bitwise** the ``v`` the forward returned
    (``EventRecord.v_post``, which a lean record does not store).

    The slot scan of :func:`collide` writes, in slot order and ``pi`` before ``pj``, a
    pair's stored post-collision velocity where the attempt is accepted and the row's own
    current value where not (a no-op); the scratch slot ``N`` is dropped.  So a particle
    ends with the stored velocity of its LAST accepted write, or its ``v``: found here in
    one scatter-max of the writes' order over the particles, not by replaying the
    ``A_max`` slots one after another (each a few kernels: ~1 750 launches a step at
    ``A_max = 256``, 2026-10-22).  A particle's writes all come from its own cell's
    column, so the slot-major position orders them as the scan does.  A
    :class:`CompactPairs` record holds the accepted attempts in that order: the same writes,
    the same last one, bitwise."""
    n = v.shape[0]
    order = 2 * jnp.arange(pairs.pi.size, dtype=jnp.int32).reshape(pairs.pi.shape)
    accept = pairs.slot >= 0 if isinstance(pairs, CompactPairs) else pairs.accept
    last = jnp.full(n, -1, jnp.int32)
    last = last.at[pairs.pi].max(jnp.where(accept, order, -1), mode="drop")
    last = last.at[pairs.pj].max(jnp.where(accept, order + 1, -1), mode="drop")
    flat = jnp.maximum(last, 0) // 2
    vel = jnp.where(
        (last % 2 == 0)[:, None],
        pairs.vi_post.reshape(-1, 3)[flat],
        pairs.vj_post.reshape(-1, 3)[flat],
    )
    return jnp.where((last >= 0)[:, None], vel, v)


def pair_velocities(v, pairs: PairRecord):
    """``(vi, vj)`` of a :class:`PairRecord` whose pre-collision partner velocities were
    dropped (a lean record): the gathers of :func:`post_collision_velocities`'s replay,
    which read the same pre-slot state the forward's slot scan did -- **bitwise** the
    stored ``vi`` / ``vj``, scratch-slot attempts included."""
    xs = (pairs.pi, pairs.pj, pairs.accept, pairs.vi_post, pairs.vj_post)
    _, (vi, vj) = lax.scan(_replay_writes, v, xs)
    return vi, vj


def step_pairs(rec_k):
    """One captured step's :class:`PairRecord` with ``vi`` / ``vj`` present (rebuilt by
    :func:`pair_velocities` for a lean record).  The realized-pair pull-backs' accessor: a
    :class:`CompactPairs` record has no rejected attempts and raises."""
    p = rec_k.pairs
    if isinstance(p, CompactPairs):
        raise ValueError(
            "the realized-pair pull-back needs every attempt: capture with "
            'record="lean_dense" or "full" (the compact lean record keeps the accepted ones)'
        )
    if p.vi is not None:
        return p
    vi, vj = pair_velocities(rec_k.v, p)
    return p._replace(vi=vi, vj=vj)


def step_v_post(rec_k):
    """One captured step's post-collision velocities: ``rec_k.v_post``, or, for a lean
    record (``v_post is None``), :func:`post_collision_velocities` of ``rec_k.v`` and
    ``rec_k.pairs``."""
    if rec_k.v_post is not None:
        return rec_k.v_post
    return post_collision_velocities(rec_k.v, rec_k.pairs)


def _slot(carry, xs, n, table, sigma, species, sp, n_part, score_mode="paper", capture=False):
    """One attempt slot, vectorised across all cells.  Body of the section-8.4 scan.

    **Draws nothing.**  Every random number it needs arrives through ``xs``, drawn
    in one batched call per stage before the scan (section 1 rule 3).  An earlier
    version called ``fold_in`` + ``randint``/``uniform`` inside this body -- about
    nine tiny kernels per slot -- which halved throughput and cost 7x in compile
    time.  What remains after the hoist is a ~40 us per-slot floor that is flat in
    ``A_max``; it is amortised across cells, so it only hurts when ``C`` is small
    (section 8.6).

    Module-level and bound with ``functools.partial`` rather than nested, per
    decision 14: the captured state is explicit and the body is independently
    testable.

    ``species``: ``i32[N]``, or ``None`` with one species (static table lookups).
    """
    v, logh, qmax, nviol, margin, chk = carry
    a, u_i, u_r, u_acc, u_chi, u_eps = xs
    active = (a < n) & (table.counts >= 2)  # bool[C]

    i, j = pair_from_draws(u_i, u_r, table.counts)
    # inactive cells address the SCRATCH SLOT n_part (zero reads, dropped writes), never
    # a neighbour's particles.  Both `where`s are essential: see 8.4.1.
    pi = jnp.where(active, table.order[table.starts + i], n_part)
    pj = jnp.where(active, table.order[table.starts + j], n_part)
    vi, vj = _gather_rows(v, pi), _gather_rows(v, pj)
    if species is None:
        isp = jsp = 0
    else:  # the scratch slot reads as species 0
        isp = species.at[pi].get(mode="fill", fill_value=0)
        jsp = species.at[pj].get(mode="fill", fill_value=0)

    q = collision_rate(vi, vj, isp, jsp, sp)
    p = acceptance_prob(q, sigma)  # FIXED Sigma -- stale-max rule
    accept = active & (u_acc < p)  # FROZEN (bool)

    vi_n, vj_n = scatter(vi, vj, isp, jsp, sp, u_chi, u_eps)
    if capture and species is not None:
        # stored once: XLA:CPU otherwise evaluates a mixture's scattering in the state's
        # fusion and again in the record's, with other roundings, and the record no longer
        # rebuilds the state bitwise (`post_collision_velocities`)
        vi_n, vj_n = materialise(vi_n), materialise(vj_n)
    # `vi` and `vj` are both gathered from the SAME pre-scatter `v`, so for an
    # inactive slot where pi == pj the second `.set` would write stale data over
    # the first.  The scratch slot (dropped writes) is what makes that harmless.
    v = v.at[pi].set(jnp.where(accept[..., None], vi_n, vi), mode="drop")
    v = v.at[pj].set(jnp.where(accept[..., None], vj_n, vj), mode="drop")

    # BOTH partners get the SAME log h, and BOTH branches contribute (section 7.3).
    lh = jnp.where(active, log_h(q, sigma, accept), 0.0)
    if score_mode == "trajectory":
        logh = logh + jnp.sum(lh)
    else:
        logh = logh.at[pi].add(lh, mode="drop").at[pj].add(lh, mode="drop")

    # masked so an untested slot's meaningless q cannot inflate the next majorant
    qmax = jnp.where(active, jnp.maximum(qmax, q), qmax)
    nviol = nviol + jnp.sum(active & (q > sigma)).astype(jnp.int32)
    # margin = min over TESTED pairs of Sigma/q.  Target >= 2 (7.2.2/7.2.3).  q == 0
    # only below the safe_pow clamp, where the pair is degenerate and the ratio is
    # meaningless, so those slots are excluded rather than producing an inf.
    tested = active & (q > 0.0)
    q_safe = jnp.where(tested, q, 1.0)
    margin = jnp.minimum(margin, jnp.min(jnp.where(tested, sigma / q_safe, jnp.inf)))

    # Fingerprint of this slot's frozen decisions (pair choice and accept bit),
    # weighted per cell and per slot so a flip cannot cancel against another.
    # `stop_gradient` is belt-and-braces -- every input is already integer or
    # boolean -- and states the intent: this is bookkeeping, not physics.
    wc = decision_weights(table.counts.shape[0])
    wa = jnp.mod(a.astype(jnp.float64) * PHI_INV, 1.0) + 0.5
    chk = chk + wa * jnp.sum(
        wc
        * (
            pi.astype(jnp.float64)
            + 0.25 * pj.astype(jnp.float64)
            + 0.5 * accept
            + 0.125 * frame_is_well_defined(vi, vj)
        )
    )
    record = PairRecord(
        pi,
        pj,
        accept,
        lax.stop_gradient(vi),
        lax.stop_gradient(vj),
        lax.stop_gradient(vi_n),
        lax.stop_gradient(vj_n),
        None if species is None else isp,
        None if species is None else jsp,
    )
    return (v, logh, qmax, nviol, margin, lax.stop_gradient(chk)), record


def collide(  # noqa: PLR0915 -- collision stages stay together for deterministic replay
    state: ParticleState,
    table,
    cstate: CollideState,
    grid,
    sp,
    params,
    static,
    cell_temp,
    step,
    base_key,
    score_mode="paper",
    capture=False,
):
    """One collision step.  Returns ``(state, cstate, diag)``, plus the
    :class:`PairRecord` of every attempt slot when ``capture`` is true.

    Sequential within a cell -- slot ``a+1`` sees the velocities written by slot
    ``a``, so a particle can collide twice in a step, matching both reference codes
    -- while fully parallel across cells.  It is a ``scan``, so it is
    reverse-differentiable and rematerialisable.

    Spec: section 8.4.
    """
    if score_mode not in ("paper", "trajectory"):
        raise ValueError("score_mode must be paper or trajectory")
    n_part = static.N
    volume = cell_volume(grid)
    if static.G != 1 or sp.mass.shape[0] != static.S:
        raise ValueError("One collision group and tables of S species are required")
    species = None if static.S == 1 else state.species

    # Stale-max rule (7.2): Sigma is read ONCE and held fixed for the whole loop.
    # The carried vremax is only a floored ratchet -- on its own it lags a
    # transient and fails the U3 gate (7.2.3).  The a-priori thermal majorant is
    # what supplies the 2-5x margin.
    if species is None:
        floor = thermal_majorant(
            cell_temp, sp.omega[0, 0], sp.tref[0, 0], sp.mr[0, 0], sp.prefactor[0, 0]
        )
    else:
        floor = mixture_majorant(species, table, sp, cell_temp)
    sigma = lax.stop_gradient(jnp.maximum(cstate.vremax[:, 0, 0], floor))

    if static.majorant_mode == "certified":
        if species is not None:
            raise ValueError("The certified majorant assumes one species")
        sigma = lax.stop_gradient(certified_majorant(state, table, sp))

    k_cnt = key_for(base_key, step, STAGE_NTC_ROUND)
    remainder = cstate.remainder
    if static.count_scheme == "remainder":
        if score_mode == "trajectory":
            raise ValueError("Remainder carry has no implemented expectation-gradient correction")
        mean = 0.5 * table.counts * (table.counts - 1) * sigma * params.dt * params.fnum / volume
        remain, n = remainder_count(mean, remainder[:, 0, 0])
        remainder = remain[:, None, None]
        logP = jnp.zeros_like(mean)
    else:
        n, logP = attempt_count(table.counts, sigma, volume, params.dt, params.fnum, k_cnt)

    # Section 1 rule 3: each stage draws ALL its randomness in ONE batched call,
    # shaped (A_max, C), consumed by the scan as `xs`.  This is a performance
    # requirement, not a style preference -- see `_slot`.
    A, C = static.A_max, table.counts.shape[0]
    npc_safe = jnp.maximum(table.counts, 2)
    k_pi, k_pr = random.split(key_for(base_key, step, STAGE_PAIR))
    k_chi, k_eps = random.split(key_for(base_key, step, STAGE_SCATTER))
    # Slot-addressed streams preserve all earlier attempts when A_max grows.
    u_i = indexed_randint(k_pi, A, (C,), npc_safe)
    u_r = indexed_randint(k_pr, A, (C,), npc_safe - 1)
    u_acc = indexed_uniform(key_for(base_key, step, STAGE_ACCEPT), A, (C,))
    u_chi = indexed_uniform(k_chi, A, (C,))
    u_eps = indexed_uniform(k_eps, A, (C,))

    # Slot N is the SCRATCH slot of v and logh (8.4.1): reads of it are zero and writes
    # to it are dropped (`_gather_rows`, `mode="drop"`).
    v0 = state.v
    # The trajectory prefix is scalar inside the attempt scan. Broadcasting it
    # only at the state boundary avoids an N-vector addition for every attempt.
    logh0 = state.logh_acc[:1] if score_mode == "trajectory" else state.logh_acc

    body = functools.partial(
        _slot,
        n=n,
        table=table,
        sigma=sigma,
        species=species,
        sp=sp,
        n_part=n_part,
        score_mode=score_mode,
        capture=capture,
    )
    init = (v0, logh0, sigma, jnp.int32(0), jnp.float64(jnp.inf), jnp.float64(0.0))
    xs = (jnp.arange(A), u_i, u_r, u_acc, u_chi, u_eps)
    (v, logh, qmax, nviol, margin, chk), pairs = lax.scan(body, init, xs)

    # --- the COUNT score (8.1) ------------------------------------------------
    # logP is a PER-CELL term: the decision "how many pairs to attempt" applies to
    # every particle in that cell, so each of them carries it.  This is the j=1
    # branch of 7.3, and it is where the entire dt / fnum / cell_volume
    # sensitivity enters.  Omitting this line reproduces the revision-2 defect
    # exactly -- those three gradients read 0.0.
    if score_mode == "trajectory":
        logh = logh + jnp.sum(logP)
    else:
        # materialised: fused into the per-particle gather, logP's logarithms would be
        # evaluated once per particle instead of once per cell (1 ms per step, N = 6e4)
        logh = logh + jnp.where(state.alive, materialise(logP)[table.cell], 0.0)

    # Cell membership and the attempt count are decided once per step, outside the
    # slot scan, so they are folded in here rather than per slot.
    chk = chk + jnp.sum(decision_weights(n_part) * jnp.where(state.alive, table.cell, -1))
    chk = chk + jnp.sum(decision_weights(n.shape[0]) * n)
    diag = Diagnostics(
        attempts_clipped=jnp.sum(jnp.maximum(n - static.A_max, 0)),
        max_attempts=jnp.max(n),
        majorant_violations=nviol,
        min_majorant_margin=margin,
        decision_checksum=lax.stop_gradient(chk),
        wall_recrossed=jnp.array(0, jnp.int32),
        inflow_injected=jnp.array(0, jnp.int32),
        inflow_shortfall=jnp.array(0.0, jnp.float64),
        count_support_boundary=jnp.sum(
            (table.counts > 1)
            & (
                (0.5 * table.counts * (table.counts - 1) * sigma * params.dt * params.fnum / volume)
                > 0
            )
            & (
                jnp.mod(
                    0.5
                    * table.counts
                    * (table.counts - 1)
                    * sigma
                    * params.dt
                    * params.fnum
                    / volume,
                    1.0,
                )
                == 0
            ),
            dtype=jnp.int32,
        ),
        configuration_invalid=jnp.asarray(
            jnp.any(
                ~jnp.isfinite(params.fnum) | (params.fnum <= 0) | (params.fnum != params.fnum[0])
            )
            | jnp.any(~jnp.isfinite(sigma)),
            jnp.int32,
        ),
    )
    new_state = dataclasses.replace(
        state,
        v=v,
        logh_acc=jnp.broadcast_to(logh, (n_part,)) if score_mode == "trajectory" else logh,
    )
    vremax_next = jnp.maximum(cstate.vremax, qmax[:, None, None])
    result = (new_state, CollideState(vremax=vremax_next, remainder=remainder), diag)
    # the per-cell majorant is what turns a virtual pair's rate into its NTC acceptance
    return (*result, pairs, lax.stop_gradient(sigma)) if capture else result
