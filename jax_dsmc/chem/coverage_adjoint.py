"""Adjoint of the adsorbing wall (:mod:`.adsorb_wall`): the value of an adsorbed particle.

``Lam[e, s]`` is the change of the objective ``J`` with one more adsorbate of species ``s`` on mesh
element ``e``.  ``R`` objectives are carried at once.  ``E`` elements (mesh numbering, not surface
ids), ``A`` adsorbed species, ``P`` pure-surface (PS) reactions, ``L`` reactions of a gas species.

**Use**, in the reverse of step ``k`` (all pure functions; ``g`` are :class:`Rates` to be summed)::

    carry = start(params, last_wall_state, R)  # once, after the last step
    carry, g = back_sync(model, params, carry, k, wall_state_next, field, grid, key)  # first
    ...  # collisions
    gas = branch_values(model, params, rows, field, grid, key, n_slots, reward)
    carry, extra, g = back_hits(model, params, carry, rows, count, gas, n_slots)  # count: of step k
    lam0, curve0 = at_start(carry)  # after the first step

``wall_state_next``: the wall state after the step's ``finish``.  ``extra[b]`` is added to the value of
the particle that made hit ``b``.

**One window** (between two syncs) with counts ``n``: the hits' probabilities depend on ``n``, their
changes add up to ``total = n + sum d``, the sync makes ``max(0, total)`` of it, then the PS reactions
happen at rates ``nu`` of that and the result is clamped again.  With branch ``r`` of a hit worth
``gas_r`` plus the value of its change ``d_r``, and ``R`` the branch that happened,

    dJ/dq = sum_hits sum_r dp_r/dq [gas_r + J(total + d_r - d_R) - J(total)]
          + sum_syncs sum_r gain_r dnu_r/dq [gas_r + J(settled + d_r) - J(settled)]

for a parameter ``q`` and also for ``n`` itself, which gives the recursion of ``Lam``.  The clamps are
applied to the finite change, so they are exact, not a derivative that is 0 or 1.

**Second order.**  A count changes by whole particles, so ``J(n + d) - J(n) = d Lam + d^2 Lam' / 2``.
With ``Lam`` alone the gradients have an error of relative order 1 / (particles that fill the
element).  The curvature ``Lam'`` (``[E, A, A, R]``) is therefore carried too and removes it.  The
response of the *gas* to a count is not in the curvature.
Derivatives in ``n`` are central differences of one particle; the kinks at full coverage and at
probability sum 1 are then averaged as the integer counts see them.

**PS events.**  With ``AdsorbWall.clocks = "poisson"`` a sync has ``Poisson(rate nsync dt)`` events and
the above is exact.  SPARTA's clocks (the default) multiply the time since the last event by the
rate of *now*; since an event changes the rate by 1 / count, treating them as Poisson has a
relative error of that order.  Their first event, which comes without chance when ``rate x time``
reaches 1, is treated exactly (``LastSync.gain``).

**Not here**: motion of the element (the shape part contracts ``sites.area`` and moves the
emission points); the accommodation of a ``diffuse`` scatter model (NaN in :func:`scatter_gradient`).
Reaction heat is 0, as in SPARTA.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from jax_dsmc.chem import adsorb as ads
from jax_dsmc.chem.adsorb_wall import _n_faces, _three
from jax_dsmc.chem.surface import NONE, reaction_array
from jax_dsmc.chem.value import Points
from jax_dsmc.grid import collision_cell

jax.config.update("jax_enable_x64", True)


class Rates(NamedTuple):
    """The parameters of the probabilities and rates; as a gradient every leaf has a leading R.

    ``sites.area``: at fixed counts.  ``sites.temp``: of the rate constants only.  ``scatter`` of the
    reactions is 0 here (:func:`scatter_gradient`)."""

    gs: ads.AdsorbReactions
    ps: ads.AdsorbReactions | None
    sites: ads.Sites


class Carry(NamedTuple):
    """The state of the reverse sweep inside a window."""

    lam: jax.Array  # f64[E, A, R], value of a count that has just been clamped at the window's end
    curve: jax.Array  # f64[E, A, A, R], its derivative
    total: jax.Array  # i32[E, A], the count there, before the clamp
    seen: jax.Array  # f64[E, A, R], dJ/dn through the probabilities of the hits so far
    bend: jax.Array  # f64[E, A, A, R], d2J/dn2 through them
    drift: jax.Array  # f64[E, A, A], d total[t] / d n[s] - identity, as [s, t]


class HitReward(NamedTuple):
    """Reward per hit: ``force . (momentum in - out) + energy (energy in - out)``."""

    force: jax.Array  # f64[R, 3] or f64[B, R, 3]
    energy: jax.Array  # f64[R] or f64[B, R]


def rates_of(params) -> Rates:
    return Rates(params.gs, params.ps, params.sites)


# --- small pieces ---------------------------------------------------------------------


def _worth(lam, curve, total, d, floor=0):
    """``J(max(0, total + d)) - J(max(0, total))`` to second order.

    ``lam [B, A, R]``, ``curve [B, A, A, R]``, ``total [B, A]``, ``d [B, C, A]`` -> ``[B, C, R]``.
    ``floor``: of :func:`_floor`."""
    base = jnp.maximum(total, 0)[:, None]
    step = (jnp.maximum(total[:, None] + d, floor) - base).astype(jnp.float64)
    first = jnp.einsum("bca,bar->bcr", step, lam)
    return first + 0.5 * jnp.einsum("bca,bcz,bazr->bcr", step, step, curve)


def _floor(count, take):
    """Where the clamp acts on a branch that changes ``count [B, A]`` by ``take [B, C, A]``: 0, or
    lower for a branch that needs more than there is.  That one has probability 0 and only enters
    through its difference to a count where it is possible, and there nothing is clamped."""
    return jnp.minimum(count[:, None] + take, 0)


def _kept(lam, curve, total):
    """The value before the clamp at 0: one more does nothing where the clamp took more than one."""
    keeps = (total >= 0).astype(jnp.float64)
    return keeps[..., None] * lam, (keeps[:, :, None] * keeps[:, None])[..., None] * curve


def _offsets(n):
    """Count offsets of the difference stencil: 0, then +s, then -s, then +s+t for s < t."""
    eye = np.eye(n, dtype=int)
    pairs = [eye[s] + eye[t] for s in range(n) for t in range(s + 1, n)]
    return np.array([np.zeros(n, int), *eye, *-eye, *pairs], float).reshape(-1, n)


def _differences(f, count):
    """``(df, d2f)`` of ``f(count [B, A]) -> [B, ...]`` by differences of one adsorbate:
    ``[B, A, ...]`` and ``[B, A, A, ...]``."""
    n = count.shape[1]
    at = jnp.asarray(_offsets(n))
    values = lax.map(partial(_shifted, f, count.astype(jnp.float64)), at)
    base, up, down = values[0], values[1 : n + 1], values[n + 1 : 2 * n + 1]
    empty = jnp.reshape(count.T == 0, (*count.T.shape, *[1] * (base.ndim - 1)))
    first = jnp.where(empty, 2.0 * up - 1.5 * base - 0.5 * down, 0.5 * (up - down))
    own = jnp.where(empty, base - 2.0 * up + down, up + down - 2.0 * base)
    second = jnp.zeros((n, *up.shape)).at[jnp.arange(n), jnp.arange(n)].set(own)
    k = 2 * n + 1
    for s in range(n):
        for t in range(s + 1, n):
            mixed = values[k] - up[s] - up[t] + base
            second = second.at[s, t].set(mixed).at[t, s].set(mixed)
            k += 1
    return jnp.moveaxis(first, 0, 1), jnp.moveaxis(second, 2, 0)


def _shifted(f, count, offset):
    """At a count of 0 the point -1 is replaced by +2."""
    return f(count + jnp.where((offset < 0) & (count == 0), 2.0, offset))


def _pull(f, theta):
    """Gradient of every ``f(theta)[r]``: leaves with a leading ``R``."""
    value, back = jax.vjp(f, theta)
    return jax.vmap(back)(jnp.eye(value.size))[0]


def _weighted(f, weight, theta):
    return jnp.einsum("bc,bcr->r", f(theta), weight)


def _spread(curve, lead):
    """``lead curve lead^T`` per element: ``lead [E, s, t]``, ``curve [E, t, u, R]``."""
    return jnp.einsum("est,etur,ezu->eszr", lead, curve, lead)


# --- gas-surface reactions ---------------------------------------------------------------


def _branch_p(theta: Rates, count, t, s, element, v, normal):
    """``f64[B, 1 + L]``: the probabilities used, no reaction first."""
    raw = ads.gs_probabilities(
        theta.gs, theta.sites, t, s, count, theta.sites.area[element], v, normal
    )
    p, none = ads.gs_branches(raw)
    return jnp.concatenate([none[:, None], p], axis=1)


def _p_of_count(count, theta, **fixed):
    return _branch_p(theta, count, **fixed)


def branch_reactions(rx: ads.AdsorbReactions, s):
    """``i32[B, 1 + L]``: the reaction of each branch, -1 for none and where there is no branch."""
    if rx.n_reactions == 0:
        return jnp.full((*s.shape, 2), NONE, jnp.int32)
    ids = jnp.asarray(reaction_array(rx.of_species))[s]
    return jnp.concatenate([jnp.full((s.shape[0], 1), NONE, jnp.int32), ids], axis=1)


def _hit_rows(params, rows):
    """``(on, element, species)`` of the rows that hit a mesh element."""
    first, n = _n_faces(params), params.corners.shape[0]
    on = (rows.species_in >= 0) & (rows.surface >= first) & (rows.surface < first + n)
    on = on & (rows.kind == 0) & (rows.slot >= 0)
    return on, jnp.where(on, rows.surface - first, 0), jnp.where(on, rows.species_in, 0)


def back_hits(model, params, carry: Carry, rows, count, gas, n_slots):
    """The hits of one step: ``(carry, extra f64[B, R], Rates)``.

    ``rows``: ``capture.WallRows``; rows with ``slot >= n_slots`` are unused.  ``count`` ``i32[E, A]``:
    the counts the hits saw.  ``gas`` ``f64[B, 1 + L, R]``: :func:`branch_values`."""
    on, element, s = _hit_rows(params, rows)
    on = on & (rows.slot < n_slots)
    theta, rx = rates_of(params), params.gs
    change = jnp.asarray(ads.delta_table(rx), jnp.int32)
    real = jnp.where(on, rows.reaction, NONE)
    ids = branch_reactions(rx, s)
    take = change[ids]
    d = take - change[real][:, None]
    lam, curve, total = carry.lam[element], carry.curve[element], carry.total[element]
    worth = gas + _worth(lam, curve, total, d, _floor(count[element], take))
    worth = jnp.where(on[:, None, None], worth - worth[:, :1], 0.0)
    extra = -_worth(lam, curve, total, -change[real][:, None])[:, 0]
    extra = jnp.where(on[:, None], extra, 0.0)
    fixed = {"t": params.species, "s": s, "element": element, "v": rows.v_in}
    fixed["normal"] = _three(params.normals[element])
    n = count[element].astype(jnp.float64)
    grads = _pull(partial(_weighted, partial(_branch_p, count=n, **fixed), worth), theta)
    first, second = _differences(partial(_p_of_count, theta=theta, **fixed), n)
    curve = _kept(lam, curve, total)[1]
    carry = _add_hits(carry, element, on, first, second, worth, d, curve)
    return carry, extra, grads


def _add_hits(carry, element, on, first, second, worth, d, curve):
    n_elements = carry.lam.shape[0]
    at = jnp.where(on, element, n_elements)
    seen = jnp.einsum("bsc,bcr->bsr", first, worth)
    drift = jnp.einsum("bsc,bct->bst", first, d.astype(jnp.float64))
    # the pairs of different hits come from drift curve drift^T at the window's start; a hit is
    # no pair with itself
    bend = jnp.einsum("bstc,bcr->bstr", second, worth) - _spread(curve, drift)
    return carry._replace(
        seen=carry.seen.at[at].add(seen, mode="drop"),
        bend=carry.bend.at[at].add(bend, mode="drop"),
        drift=carry.drift.at[at].add(drift, mode="drop"),
    )


# --- the sync ---------------------------------------------------------------------------


def start(params, wall_state, n_objectives, lam=None) -> Carry:
    """The carry after the last captured step.

    ``lam`` ``f64[E, A, R]``: reward per adsorbate left at the end (default 0)."""
    total = wall_state.coverage.count + wall_state.coverage.delta
    e, a = total.shape
    lam = jnp.zeros((e, a, n_objectives)) if lam is None else lam
    square = jnp.zeros((e, a, a, n_objectives))
    return Carry(lam, square, total, 0.0 * lam, square, jnp.zeros((e, a, a)))


def _open(carry: Carry):
    """``(lam, curve)`` of the counts at the window's start."""
    lam, curve = _kept(carry.lam, carry.curve, carry.total)
    lead = jnp.eye(carry.total.shape[1]) + carry.drift
    return lam + carry.seen, _spread(curve, lead) + carry.bend


def at_start(carry: Carry):
    """``(lam, curve)`` at the first captured step: ``dJ / d count`` and its derivative.  One whole
    adsorbate more changes ``J`` by ``lam + curve / 2``."""
    return _open(carry)


def back_sync(
    model, params, carry: Carry, step, wall_state, field, grid, key,
    samples=4, events=None,
):  # fmt: skip
    """The sync at the end of ``step``, if there was one: ``(carry, Rates)``.

    ``wall_state``: after it.  ``field``: value of a particle at the start of the next step.
    ``events`` ``f64[P, R]``: reward per PS event."""
    released = partial(_released, model, params, field, grid, key, samples, events)
    work = partial(_sync, params, wall_state, released)
    if params.sites.nsync == 1:
        return work(carry)
    due = (step + 1) % params.sites.nsync == 0
    return lax.cond(due, work, partial(_no_sync, params), carry)


def _no_sync(params, carry):
    r = carry.lam.shape[2]
    zero = jax.tree.map(partial(_zeros_with, r), rates_of(params))
    return carry, zero


def _zeros_with(r, a):
    return jnp.zeros((r, *jnp.shape(a)))


def _released(model, params, field, grid, key, samples, events):
    value = desorbed_values(model, params, field, grid, key, samples)
    return value if events is None else value + events


def _sync(params, wall_state, released, carry):
    lam, curve = _open(carry)
    last, theta = wall_state.last, rates_of(params)
    fresh = carry._replace(
        lam=lam, curve=curve, total=last.total, seen=0.0 * lam, bend=0.0 * curve,
        drift=0.0 * carry.drift,
    )  # fmt: skip
    if params.ps is None:
        return fresh, _no_sync(params, carry)[1]
    count = jnp.maximum(last.total, 0)
    change = jnp.asarray(ads.delta_table(params.ps)[:-1], jnp.int32)
    worth = released() + _worth(lam, curve, last.settled, change[None], _floor(count, change[None]))
    worth = last.gain[..., None] * worth
    n = count.astype(jnp.float64)
    grads = _pull(partial(_weighted, partial(_ps_rates, count=n), worth), theta)
    first, second = _differences(partial(_ps_of_count, theta=theta), n)
    drift = jnp.einsum("esp,ep,pt->est", first, last.gain, change.astype(jnp.float64))
    lam, curve = _kept(lam, curve, last.settled)
    lam = lam + jnp.einsum("esp,epr->esr", first, worth)
    curve = _spread(curve, jnp.eye(count.shape[1]) + drift)
    curve = curve + jnp.einsum("estp,epr->estr", second, worth)
    return fresh._replace(lam=lam, curve=curve), grads


def _ps_rates(theta: Rates, count):
    return ads.ps_rates(theta.ps, theta.sites, count)


def _ps_of_count(count, theta):
    return _ps_rates(theta, count)


# --- values of what leaves the surface -----------------------------------------------------


def _points(grid, out, x, normal):
    inside = x + 1e-9 * jnp.max(grid.hi - grid.lo) * normal[:, : x.shape[1]]
    return Points(collision_cell(inside, grid), out.species, x, out.v, out.internal, normal)


def _tile(a, n):
    return jnp.repeat(a, n, axis=0)


def _branch_rows(coeffs, model, params, rows, field, grid, key, reward, n_slots):
    """``gas`` of :func:`branch_values` as a function of the scatter coefficients."""
    surface, scatter = coeffs
    params = params._replace(surface=surface, gs=_with_scatter(params.gs, scatter))
    on, element, s = _hit_rows(params, rows)
    on = on & (rows.slot < n_slots)
    ids = branch_reactions(params.gs, s)
    b, c = ids.shape
    s, v, internal, element = jax.tree.map(
        partial(_tile, n=c), (s, rows.v_in, rows.int_in, element)
    )
    normal = _three(params.normals[element])
    u = jax.random.uniform(key, (b * c, 2, ads.n_uniforms_scatter(params.species, model.cfg)))
    out_i, out_j = ads.gs_scatter(
        params.species, model.cfg, params.gs, model._surface(params), s, v, internal, normal,
        ids.reshape(-1), u,
    )  # fmt: skip
    x = _tile(rows.x, c)
    value = sum(field.value(_points(grid, out, x, normal)) for out in (out_i, out_j))
    if reward is not None:
        reward = jax.tree.map(partial(_per_row, rows=b, copies=c), reward, HitReward(3, 2))
        mass = params.species.vss.mass
        value = value + _tallied(mass, reward, s, v, internal, out_i, out_j)
    exists = (ids >= 0) | (jnp.arange(c) == 0)
    keep = exists & on[:, None]
    return jnp.where(keep[..., None], value.reshape(b, c, -1), 0.0)


def _per_row(a, full, rows, copies):
    return _tile(a, copies) if a.ndim == full else jnp.broadcast_to(a, (rows * copies, *a.shape))


def _tallied(mass, reward, s, v, internal, out_i, out_j):
    p, e = _carried(mass, s, v, internal)
    for out in (out_i, out_j):
        dp, de = _carried(mass, out.species, out.v, out.internal)
        p, e = p - dp, e - de
    return jnp.einsum("brd,bd->br", reward.force, p) + reward.energy * e[:, None]


def _carried(mass, s, v, internal):
    m = jnp.where(s >= 0, mass[jnp.maximum(s, 0)], 0.0)
    inner = jnp.where(s >= 0, internal.erot + internal.evib, 0.0)
    return m[:, None] * v, 0.5 * m * jnp.sum(v * v, axis=1) + inner


def _with_scatter(rx, scatter):
    return None if rx is None else _replace(rx, scatter=scatter)


def _replace(obj, **kw):
    leaves = {f: getattr(obj, f) for f in obj.__dataclass_fields__}
    return type(obj)(**(leaves | kw))


def branch_values(model, params, rows, field, grid, key, n_slots, reward=None, events=None):
    """``gas`` ``f64[B, 1 + L, R]``: reward plus value of the gas products of every branch of every
    hit, one draw of the scattering each.  ``events`` ``f64[R_gs, R]``: reward per reaction."""
    coeffs = params.surface, params.gs.scatter
    gas = _branch_rows(coeffs, model, params, rows, field, grid, key, reward, n_slots)
    if events is None:
        return gas
    ids = branch_reactions(params.gs, _hit_rows(params, rows)[2])
    return gas + jnp.where((ids >= 0)[..., None], events[ids], 0.0)


def hit_value(
    model, params, carry: Carry, rows, count, field, grid, key, n_slots, reward=None, events=None
):
    """``f64[B, R]``: value of a particle arriving as ``rows`` describe (``slot``, ``kind`` 0,
    ``surface``, ``x``, ``species_in``, ``v_in``, ``int_in``), whether or not the forward had it:
    the sum over the branches, adsorbed products included.  ``count``: what the hit sees."""
    on, element, s = _hit_rows(params, rows)
    on = on & (rows.slot < n_slots)
    p = _branch_p(
        rates_of(params), count[element].astype(jnp.float64), params.species, s, element,
        rows.v_in, _three(params.normals[element]),
    )  # fmt: skip
    change = jnp.asarray(ads.delta_table(params.gs), jnp.int32)
    d = change[branch_reactions(params.gs, s)]
    worth = _worth(carry.lam[element], carry.curve[element], carry.total[element], d)
    gas = branch_values(model, params, rows, field, grid, key, n_slots, reward, events)
    return jnp.where(on[:, None], jnp.einsum("bc,bcr->br", p, gas + worth), 0.0)


def _emitted(coeffs, model, params, field, grid, key, samples):
    surface, scatter = coeffs
    params = params._replace(surface=surface, ps=_with_scatter(params.ps, scatter))
    e, p = params.corners.shape[0], params.ps.n_reactions
    reactions = jnp.repeat(jnp.tile(jnp.arange(p, dtype=jnp.int32), samples), e).reshape(-1, e)
    u = jax.random.uniform(
        key, (reactions.size, ads.n_uniforms_emit(params.species, model.cfg)), jnp.float64
    )
    normal = _three(params.normals)
    out, x, _ = ads.ps_emit(
        params.species, model.cfg, params.ps, model._surface(params), reactions, params.corners,
        normal, params.dt, u,
    )  # fmt: skip
    value = field.value(_points(grid, out, x, jnp.tile(normal, (reactions.shape[0], 1))))
    return jnp.mean(value.reshape(samples, p, e, -1), axis=0).swapaxes(0, 1)


def desorbed_values(model, params, field, grid, key, samples=4):
    """``f64[E, P, R]``: mean value of the gas particle each PS reaction releases, 0 without one.

    Differentiable in ``params.corners`` and ``params.normals`` for the shape gradient."""
    coeffs = params.surface, params.ps.scatter
    return _emitted(coeffs, model, params, field, grid, key, samples)


# --- the scatter coefficients ---------------------------------------------------------------


def scatter_gradient(model, params, rows, count, field, grid, key, n_slots, reward=None):
    """``(surface f64[R, N_COEFF], scatter f64[R, R_gs, 2, N_COEFF])`` of one step's hits.

    Pathwise through the ``cll`` and ``td`` kernels and the slopes of ``field``.  Accommodation of a
    ``diffuse`` model is a choice, not a path: NaN."""
    _smooth_only(model)
    _, element, s = _hit_rows(params, rows)
    p = _branch_p(
        rates_of(params), count[element].astype(jnp.float64), params.species, s, element,
        rows.v_in, _three(params.normals[element]),
    )  # fmt: skip
    f = partial(
        _branch_rows, model=model, params=params, rows=rows, field=field, grid=grid, key=key,
        reward=reward, n_slots=n_slots,
    )  # fmt: skip
    surface, scatter = _path_gradient(f, (params.surface, params.gs.scatter), p)
    return _no_diffuse(model, params.gs, surface, scatter)


def ps_scatter_gradient(model, params, wall_state, field, grid, key, samples=4):
    """The same of one sync's desorbed particles (expected events)."""
    _smooth_only(model)
    n = jnp.maximum(wall_state.last.total, 0).astype(jnp.float64)
    events = ads.ps_rates(params.ps, params.sites, n) * wall_state.last.gain
    f = partial(
        _emitted, model=model, params=params, field=field, grid=grid, key=key, samples=samples
    )
    surface, scatter = _path_gradient(f, (params.surface, params.ps.scatter), events)
    return _no_diffuse(model, params.ps, surface, scatter)


def _path_gradient(f, coeffs, weight):
    values, back = jax.vjp(f, coeffs)
    r = values.shape[-1]
    seeds = jnp.eye(r)[:, None, None, :] * weight[None, :, :, None]
    return jax.vmap(back)(seeds)[0]


def _smooth_only(model):
    if model.cfg.vibrate == "discrete":
        raise NotImplementedError("temperatures of discrete levels need level differences")


def _no_diffuse(model, rx, surface, scatter):
    if model.surface_model == ads.DIFFUSE:
        surface = surface.at[:, 1].set(jnp.nan)
    for r, row in enumerate(rx.model):
        for m, code in enumerate(row):
            if code == ads.DIFFUSE:
                scatter = scatter.at[:, r, m, 1].set(jnp.nan)
    return surface, scatter
