"""Device (JIT) implementation of the particle-carried ensemble adjoint's backward sweep.

The algorithm is :mod:`jax_dsmc.ensemble_backward` (route b, full quadratic ghost
basis) with either collision pull-back, as nested scans under one reverse scan over the
captured steps:

* ``sequential`` -- a reverse scan over the attempt slots that mirrors the forward's
  ``ntc._slot`` scan, every cell handling its slot's accepted pair in parallel (the
  exact discrete adjoint of the NTC step);
* ``virtual`` -- :func:`backward_virtual`: the substepped operator ``exp(dt L*)`` with
  ``K`` virtual partners per particle and NTC weights, every field value from the
  smooth per-cell fit (the host's ``_collision_pullback_virtual``, ``"post"`` or
  ``"staged"`` nodes), the partner loop a scan so the query memory is ``O(N)`` per pass
  and the queries themselves chunked through ``lax.map``.

The one primitive everything else is built on is :func:`field_query`: the value **and
the velocity gradient** of the carried adjoint at arbitrary ``(x, v)`` from the current
particle nodes of the same cell.  The pathwise terms (``grad_v λ · ∂_θ v'``) and the shape
terms (``grad_x λ`` at reflected states) consume the same primitive; this module emits
only ``λ`` on the slots per step and the four-term of every accepted attempt, so the
parameter scoring stays outside it.

Value columns: the virtual backward carries ``R`` value fields at once when its rewards
have a trailing axis -- ``λ`` is ``f64[N, R]``, every fit factorised once for all columns
(:func:`field_query`, :func:`_spd_solve`).  The sweep decides nothing from the values, so
column ``r`` is the backward of reward ``r``; a shape seed's two value backwards run as
one (PSEUDOCODE section 9.7.1).

Memory: the whole ``EventRecord`` stack is resident (``O(M·N)``); block re-capture of
the forward is the known fix for long horizons and is not done here.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from jax_dsmc import cell_fit, sampling, sort, step_axis
from jax_dsmc.collide.ntc import CompactPairs, attempts_per_cell, step_pairs, step_v_post
from jax_dsmc.collide.vss import collision_rate, scatter
from jax_dsmc.grid import cell_neighbourhood as grid_neighbourhood
from jax_dsmc.grid import collision_cell, spacing
from jax_dsmc.mesh import analytic, flight
from jax_dsmc.state import ParticleState

jax.config.update("jax_enable_x64", True)

RIDGE_REL = 1e-8
FIT_PAIRS = 1 << 20
"""(query, node) pairs one :func:`cell_query` chunk may gather: a chunk materialises
~70-100 bytes per pair (the scaled node block, distances, masks, top-k), so the fit's
working set stays ~100 MB whatever the node table width ``P`` (which grows with the
particles per cell -- ~17 k candidates for a pooled fit at the fine circle's density)."""


class Backward(NamedTuple):
    """The backward's outputs.  Under :func:`backward_virtual` with value columns (rewards
    with a trailing axis ``R``) every value carries it: ``lambda0`` ``f64[N, R]``, ``lam``
    ``f64[M, N, R]``, ``kernel`` ``f64[M, R]`` -- column ``r`` the backward of reward
    column ``r``."""

    lambda0: jax.Array
    """``f64[N]`` adjoint at the initial state, on the initially alive slots (else 0)."""
    lam: jax.Array
    """``f64[M, N]`` adjoint at each step's post-move state (what sources and walls weight)."""
    four_term: jax.Array | None
    """``f64[M, A, C]`` ``Lam(v_i')+Lam(v_j')-Lam(v_i)-Lam(v_j)`` per accepted attempt (0
    elsewhere); ``None`` under the virtual pull-back, whose pairs are not the record's."""
    kernel: jax.Array
    """``f64[M]`` per-step ``sum 1/2 w * four_term * pair_score(v_i, v_j)`` over the virtual
    pairs -- the kernel-parameter gradient's collision term when ``pair_score`` is
    ``d/dtheta log q``; zeros under the sequential pull-back (score the record's pairs)."""
    collision: jax.Array | None = None
    """``f32[M, N]`` (``backward_virtual(collision_out=True)``) each slot's collision
    increment of the step (value column 0), ``sum_substeps sum_kappa w four`` =
    ``dt (L* lam)(x, v)`` at its post-move state: the along-flight identity's collision
    term (``shape.gradient_variants(collision=)``).  ``None`` otherwise."""
    cell_collision: jax.Array | None = None
    """``f64[M, C]`` (``collision_out=True``) half the sum of :attr:`collision` over each
    collision cell: the expected change of the objective by the cell's collisions in the
    step, ``C_kc`` of the cut-volume term (``shape.volume_weights``)."""


def cell_nodes(x, alive, grid, npc_max):
    """Padded per-cell node table: ``ids i32[C, P]`` (slot of node), ``valid bool[C, P]``,
    the cell of every particle (sentinel ``C`` when dead), its rank within the cell and
    the cell occupancies ``count i32[C]``."""
    n = x.shape[0]
    table = sort.build_table(
        ParticleState(x, jnp.zeros((n, 3)), jnp.zeros(n, jnp.int32), alive, jnp.zeros(n)), grid
    )
    rank = jnp.arange(npc_max)[None, :]
    ids = table.order[jnp.minimum(table.starts[:, None] + rank, n - 1)]
    valid = rank < table.counts[:, None]
    position = jnp.zeros(n, jnp.int32).at[table.order].set(jnp.arange(n, dtype=jnp.int32))
    c = jnp.minimum(table.cell, table.starts.shape[0] - 1)
    particle_rank = position - table.starts[c]
    return ids, valid, table.cell, particle_rank, table.counts


def _design(offsets, basis):
    """Local polynomial design over ``(Q, k, D+3)`` scaled offsets; column 0 is the intercept."""
    cols = [jnp.ones((*offsets.shape[:2], 1)), offsets]
    if basis in ("quadratic", "quadratic_full"):
        dv = offsets[..., -3:]
        if basis == "quadratic":
            cols.append(jnp.sum(dv**2, axis=-1, keepdims=True))
        else:
            iu = jnp.triu_indices(3)
            cols.append((dv[..., :, None] * dv[..., None, :])[..., iu[0], iu[1]])
        cols.append(offsets[..., :-3] ** 2)
    return jnp.concatenate(cols, axis=-1)


def _spd_solve(m, rhs):
    """``m^-1 rhs`` for a batch of small symmetric positive-definite matrices: ``m``
    ``f64[Q, p, p]``, ``rhs`` ``f64[Q, p, R]`` -> ``f64[Q, p, R]``.

    The Cholesky factor ``m = L L^T`` written out over the (static, small) dimension, then
    the forward and back substitutions for all ``R`` columns: every operation is
    elementwise over the ``Q`` queries, which XLA fuses into a few kernels -- where
    ``jnp.linalg.solve``'s batched LU of 14 x 14 matrices costs 2.3x as much on the GPU
    (`scratch/adjoint_fit/`, 2026-10-02) and refactorises per right-hand side.  The
    normal matrices of :func:`field_query` are positive definite (a weighted Gram matrix
    plus the relative ridge on the slopes); a pivot that rounding drives to zero or below
    -- a fit with fewer nodes than columns at the ridge's 1e-8 -- is floored at the
    smallest normal float rather than turned into a NaN.  Agrees with the LU solve to
    ~1e-13 relative on the fits' values and slopes."""
    p = m.shape[-1]
    tiny = jnp.finfo(m.dtype).tiny
    low = [[None] * p for _ in range(p)]  # low[i][j], j <= i: the entries of L, f64[Q, 1]
    for j in range(p):
        pivot = m[:, j, j, None] - sum(low[j][t] ** 2 for t in range(j))
        low[j][j] = jnp.sqrt(jnp.maximum(pivot, tiny))
        for i in range(j + 1, p):
            dot = sum(low[i][t] * low[j][t] for t in range(j))
            low[i][j] = (m[:, i, j, None] - dot) / low[j][j]
    y = []  # forward substitution, L y = rhs
    for i in range(p):
        y.append((rhs[:, i] - sum(low[i][t] * y[t] for t in range(i))) / low[i][i])
    x = [None] * p  # back substitution, L^T x = y
    for i in reversed(range(p)):
        x[i] = (y[i] - sum(low[t][i] * x[t] for t in range(i + 1, p))) / low[i][i]
    return jnp.stack(x, axis=1)


BOUNDED = ":bounded"
"""Suffix of a :func:`field_query` basis: the value's weights have norm at most one."""


def _bounded_weights(a, w):
    """The intercept weights ``a`` (``Q, k``) moved toward the weighted mean's ``b = w / sum w``
    (``|b| <= 1``) just far enough that ``|b + t (a - b)| <= 1``; unchanged when ``|a| <= 1``.
    Both reproduce constants, so every mixture does; the bound is on the weights, never on
    the fitted value."""
    b = w / jnp.maximum(jnp.sum(w, axis=1, keepdims=True), 1e-30)
    d = a - b
    bd, dd, bb = (jnp.sum(p * q, axis=1) for p, q in ((b, d), (d, d), (b, b)))
    root = jnp.sqrt(jnp.maximum(bd * bd + dd * (1.0 - bb), 0.0))
    t = jnp.clip((root - bd) / jnp.maximum(dd, 1e-30), 0.0, 1.0)
    over = jnp.sum(a * a, axis=1) > 1.0
    return jnp.where(over[:, None], b + t[:, None] * d, a)


def field_query(node_x, node_v, node_valid, node_val, q_x, q_v, scale, k, basis="quadratic_full"):
    """Weighted local-polynomial fit of ``node_val`` at each query; returns
    ``(value, grad_x, grad_v)`` -- the intercept and the linear slopes of the fit at the
    query, per unscaled coordinate (``grad_x`` is ``f64[Q, D]``, ``grad_v`` ``f64[Q, 3]``).

    Shapes: nodes ``(Q, P, ·)`` gathered per query, queries ``(Q, ·)``.  Exactly the
    host :class:`ensemble_backward.LocalFit`: the ``k`` nearest valid nodes in the scaled
    ``(x, v)`` metric, weights ``1/(1+(d/d_k)^2)``, ridge ``1e-8`` (relative) on the slopes.
    The shape adjoint consumes ``grad_x`` (the position cotangent of the replayed wall
    map); the pathwise and collision terms consume the value and ``grad_v``.

    **Value columns.**  ``node_val`` may carry trailing value columns, ``f64[Q, P, R]``:
    ``R`` fields of the same nodes (the two value backwards of a shape seed,
    :func:`backward_virtual`).  The nearest nodes, the weights, the design and the normal
    matrix depend on the node and query states only, so they are formed and factorised
    once and every column is a right-hand side of the same solve: ``value`` is then
    ``f64[Q, R]``, ``grad_x`` ``f64[Q, D, R]``, ``grad_v`` ``f64[Q, 3, R]`` -- column ``r``
    exactly the single-column fit of ``node_val[..., r]`` (the same arithmetic per column).

    A ``":bounded"`` suffix on ``basis`` limits the noise gain of the *value* (the slopes are
    unchanged): the value is ``sum_j a_j y_j``, and weights with ``|a| > 1`` are moved toward
    the weighted mean's just far enough that ``|a| = 1`` (:func:`_bounded_weights`).
    """
    bounded = basis.endswith(BOUNDED)
    basis = basis.removesuffix(BOUNDED)
    columns = node_val.ndim == 3
    vals = node_val if columns else node_val[..., None]
    dim = q_x.shape[-1]
    pts = jnp.concatenate((node_x, node_v), axis=-1) / scale
    q = jnp.concatenate((q_x, q_v), axis=-1) / scale
    d2 = jnp.sum((pts - q[:, None, :]) ** 2, axis=-1)
    d2 = jnp.where(node_valid, d2, jnp.inf)
    neg, ids = lax.top_k(-d2, k)
    dist = jnp.sqrt(jnp.maximum(-neg, 0.0))
    good = jnp.isfinite(dist)
    dk = jnp.max(jnp.where(good, dist, 0.0), axis=1, keepdims=True)
    weights = jnp.where(good, 1.0 / (1.0 + (dist / jnp.maximum(dk, 1e-12)) ** 2), 0.0)
    chosen = jnp.take_along_axis(pts, ids[..., None], axis=1)
    values = jnp.take_along_axis(vals, ids[..., None], axis=1)  # (Q, k, R)
    design = _design(chosen - q[:, None, :], basis)
    design = jnp.where(good[..., None], design, 0.0)
    matrix = jnp.einsum("qki,qk,qkj->qij", design, weights, design)
    ridge = jnp.full(design.shape[-1], RIDGE_REL).at[0].set(0.0)
    diag_scale = jnp.trace(matrix, axis1=1, axis2=2) / design.shape[-1]
    matrix = matrix + ridge[None] * diag_scale[:, None, None] * jnp.eye(design.shape[-1])
    # a query with no valid node at all gets value 0 rather than a singular solve
    empty = ~jnp.any(good, axis=1)
    matrix = matrix.at[:, 0, 0].add(empty.astype(jnp.float64))
    # the right-hand sides as a weighted sum over the k nodes (Q, p, R); the named scopes
    # label these ops in a profile (scratch/perf/profile_report.py)
    with jax.named_scope("fit_rhs"):
        weighted = design * weights[..., None]
        rhs = jnp.sum(
            weighted[..., None] * jnp.where(good[..., None], values, 0.0)[:, :, None, :], axis=1
        )
    with jax.named_scope("spd_solve"):
        beta = _spd_solve(matrix, rhs)  # (Q, p, R)
    value = beta[:, 0]
    if bounded:
        first = jnp.zeros((*design.shape[::2], 1)).at[:, 0].set(1.0)
        gain = jnp.einsum("qki,qi->qk", weighted, _spd_solve(matrix, first)[..., 0])
        gain = _bounded_weights(gain, weights)
        value = jnp.einsum("qk,qkr->qr", gain, jnp.where(good[..., None], values, 0.0))
    value = jnp.where(empty[:, None], 0.0, value)
    grad_x = beta[:, 1 : 1 + dim] / scale[:dim, None]
    grad_v = beta[:, 1 + dim : 1 + dim + 3] / scale[-3:, None]
    if not columns:
        return value[:, 0], grad_x[..., 0], grad_v[..., 0]
    return value, grad_x, grad_v


def _slot_pullback(carry, xs, x, ids, valid, scale, k, basis):
    """One attempt slot, all cells in parallel, in reverse order.  ``scan`` body.

    A slot in which no cell accepted an attempt (most slots: the attempt count per
    cell is far below ``A_max``) is skipped through a ``lax.cond`` -- the same measured
    trick as the wall tracker's empty passes.
    """
    _, _, accept, _, _ = xs
    body = functools.partial(_slot_events, x=x, ids=ids, valid=valid, scale=scale, k=k, basis=basis)
    return lax.cond(jnp.any(accept), body, _slot_skip, carry, xs)


def _slot_skip(carry, xs):
    return carry, jnp.zeros(xs[2].shape[0])


def _slot_events(carry, xs, x, ids, valid, scale, k, basis):
    lam, v_cur = carry
    pi, pj, accept, vi, vj = xs  # (C,), (C,), (C,) bool, (C, 3), (C, 3)
    # the partner ghosts: (x_j, v_j^pre) queried from cell c's current nodes, and (x_i, v_i^pre)
    node_x = x[ids]  # (C, P, D)
    node_v = v_cur[ids]
    node_val = lam[ids]
    q_x = jnp.concatenate((x[pj], x[pi]))
    q_v = jnp.concatenate((vj, vi))
    nx = jnp.concatenate((node_x, node_x))
    nv = jnp.concatenate((node_v, node_v))
    nval = jnp.concatenate((node_val, node_val))
    nvalid = jnp.concatenate((valid, valid))
    ghost, _, _ = field_query(nx, nv, nvalid, nval, q_x, q_v, scale, k, basis)
    ghost_j, ghost_i = ghost[: pi.shape[0]], ghost[pi.shape[0] :]
    li, lj = lam[pi], lam[pj]
    new_i = jnp.where(accept, li + lj - ghost_j, li)
    new_j = jnp.where(accept, lj + li - ghost_i, lj)
    four = jnp.where(accept, li + lj - ghost_i - ghost_j, 0.0)
    # inactive attempts address the scratch row n_part, which is never read back
    lam = lam.at[pi].set(new_i).at[pj].set(new_j)
    v_cur = v_cur.at[pi].set(jnp.where(accept[:, None], vi, v_cur[pi]))
    v_cur = v_cur.at[pj].set(jnp.where(accept[:, None], vj, v_cur[pj]))
    return (lam, v_cur), four


def _per_slot(a, lam):
    """A per-slot array ``a`` (``(N,)``, a mask or a weight) shaped to multiply or select
    ``lam``, which may carry trailing value columns ``(N, R)``."""
    return a.reshape(a.shape + (1,) * (lam.ndim - a.ndim))


def _add_step_reward(mu, rec_k, phi_k):
    """Value form of a per-step reward: the carried value at step ``k``'s post-collision
    state includes the reward collected there, so ``phi_k`` (``f64[N]``, per slot, already
    divided by the normalization) joins ``mu`` BEFORE the step's pull-back."""
    if phi_k is None:
        return mu
    return jnp.where(_per_slot(rec_k.alive, mu), mu + phi_k, mu)


def _move_pullback(lam, rec_k, r_k):
    """The move pull-back: survivors carry their post-move value back to the pre-move state,
    plus the rewards of the hits they took during the move (``r_k`` ``f64[K, N]``, one per
    tracker pass, zero where there was no hit).  Newborns (``born_face >= 0``) have no
    pre-move state; their value and birth-step hit rewards weight the source score."""
    born = rec_k.born_face >= 0
    lam = jnp.where(_per_slot(rec_k.alive, lam), lam, 0.0)
    total = lam if r_k is None else lam + jnp.sum(r_k, axis=0)
    return jnp.where(_per_slot(rec_k.alive & ~born, lam), total, 0.0), lam


def _step_pullback(mu, xs, grid, npc_max, scale, k, basis):
    """One captured step backward: sequential collision pull-back, then the move pull-back."""
    rec_k, phi_k, r_k = xs
    mu = _add_step_reward(mu, rec_k, phi_k)
    n = rec_k.x.shape[0]
    ids, valid, cell, _, _ = cell_nodes(rec_k.x, rec_k.alive, grid, npc_max)
    # scratch row for inactive attempts, as in the forward slot scan
    lam0 = jnp.concatenate((mu, jnp.zeros(1)))
    v0 = jnp.concatenate((step_v_post(rec_k), jnp.zeros((1, 3))))
    x = jnp.concatenate((rec_k.x, jnp.zeros((1, rec_k.x.shape[1]))))
    del cell
    body = functools.partial(
        _slot_pullback, x=x, ids=ids, valid=valid, scale=scale, k=k, basis=basis
    )
    p = step_pairs(rec_k)
    slots = (p.pi, p.pj, p.accept, p.vi, p.vj)
    (lam, _), four_rev = lax.scan(body, (lam0, v0), slots, reverse=True)
    mu_prev, lam = _move_pullback(lam[:n], rec_k, r_k)
    return mu_prev, (lam, four_rev)


def _scan_body(mu, xs, grid, npc_max, scale, k, basis):
    return _step_pullback(mu, xs, grid, npc_max, scale, k, basis)


@functools.partial(jax.jit, static_argnames=("npc_max", "k", "basis"))
def backward(
    records,
    initial_alive,
    final_state,
    phi_final,
    grid,
    scale,
    npc_max,
    k=32,
    basis="quadratic_full",
    phi_step=None,
    hit_reward=None,
):
    """Reverse scan over the captured steps.  ``phi_final`` is ``f64[N]`` = reward / normalization.

    Value-form rewards (plan section 2): ``phi_step`` ``f64[M, N]`` is a per-step reward at
    each step's post-collision state (the state ``simulate.run``'s ``reward`` hook sees),
    added to the carried value before that step's pull-back; ``hit_reward`` ``f64[M, K, N]``
    is a per-hit reward (one slot per tracker pass, as ``EventRecord.walls``), added on the
    move pull-back -- only its sum over the pass axis is used, so a lane replay passes its
    per-step totals ``shape.HitRewards.totals()[:, None]`` (``f64[M, 1, N]``).  Both are per slot and already divided by the normalization; a windowed
    objective is nonzero only on its window.  The returned ``lam`` stays the value at the
    post-move state; :func:`ensemble_backward.from_device` forms the per-hit weights
    ``lam + (rewards of the later hits of the step)`` from ``hit_reward``.
    """
    mu = jnp.where(final_state.alive, phi_final, 0.0)
    body = functools.partial(_scan_body, grid=grid, npc_max=npc_max, scale=scale, k=k, basis=basis)
    mu0, (lam, four) = lax.scan(body, mu, (records, phi_step, hit_reward), reverse=True)
    return Backward(jnp.where(initial_alive, mu0, 0.0), lam, four, jnp.zeros(lam.shape[0]))


# --- virtual-partner pull-back ------------------------------------------------------


def _complex_load(carry, xs, grid, npc_max, basis):
    """Alive slots in the complex cells of one step (:func:`fallback_capacity`)."""
    x, alive, normals = xs
    ids, valid, cell, _, count = cell_nodes(x, alive, grid, npc_max)
    _, _, complex_ = _split_context(normals, ids, valid, basis)
    c = jnp.minimum(cell, count.shape[0] - 1)
    return carry, jnp.sum(alive & complex_[c] & (cell < count.shape[0]))


@functools.partial(jax.jit, static_argnames=("npc_max", "basis"))
def complex_load(records, normals, grid, npc_max, basis):
    """``i32[M]``: per captured step, the alive slots in the complex cells of a split
    per-cell fit (``basis`` ``"cell:...:align<r>"``) -- the queries per field evaluation
    that its per-query fallback answers."""
    body = functools.partial(_complex_load, grid=grid, npc_max=npc_max, basis=basis)
    _, load = lax.scan(body, None, (records.x, records.alive, normals))
    return load


FALLBACK_BUCKET = 256


def fallback_capacity(records, normals, grid, npc_max, basis):
    """The static ``fallback_capacity`` of :func:`backward_virtual` for ``basis`` (host):
    the largest :func:`complex_load` over the steps rounded up to
    :data:`FALLBACK_BUCKET` (one compilation for similar loads); 0 when the basis is not a
    split per-cell fit with a fallback (no normals, ``align`` 0, ``nofallback``)."""
    if normals is None or not cell_fit.is_cell(basis):
        return 0
    spec = cell_fit.parse(basis)
    if spec.align <= 0.0 or not spec.fallback:
        return 0
    worst = int(jnp.max(complex_load(records, normals, grid, npc_max, basis)))
    return -(-worst // FALLBACK_BUCKET) * FALLBACK_BUCKET if worst else 0


def _chunk_query(
    args, node_x, node_v, node_valid, node_val, node_class, scale, k, basis, gradients, halfspace
):
    """Field values (and slopes) at one chunk of queries, each from its own cell's nodes;
    ``direction`` (``f64[chunk, 3]``, zero = no restriction) keeps only the nodes with
    ``v . direction > 0`` -- the one-sided fit of the shape adjoint -- and, with
    ``halfspace`` (a length), only those with ``(x_node - x_q) . plane_direction >= -halfspace``
    (not behind the surface's tangent plane: a thin body's far side); ``node_class`` /
    ``q_class`` (``bool``) keep only the nodes of the query's class."""
    c, q_x, q_v, direction, q_class, plane_direction = args
    valid = node_valid[c]
    one_sided = jnp.any(direction != 0.0, axis=1)
    same_side = jnp.einsum("qpk,qk->qp", node_v[c], direction) > 0.0
    if halfspace is not None:
        d = q_x.shape[1]
        ahead = jnp.einsum("qpk,qk->qp", node_x[c] - q_x[:, None, :], plane_direction[:, :d])
        same_side = same_side & (ahead >= -halfspace)
    valid = valid & (same_side | ~one_sided[:, None])
    if node_class is not None:
        valid = valid & (node_class[c] == q_class[:, None])
    if cell_fit.is_cell(basis):
        out = _polynomial_query(node_x[c], node_v[c], valid, node_val[c], q_x, q_v, scale, basis)
        return out if gradients else out[0]
    value, grad_x, grad_v = field_query(
        node_x[c], node_v[c], valid, node_val[c], q_x, q_v, scale, k, basis
    )
    return (value, grad_x, grad_v) if gradients else value


def _polynomial_query(node_x, node_v, valid, node_val, q_x, q_v, scale, basis):
    """``(value, grad_x, grad_v)`` at each query from the per-cell polynomial of a
    ``"cell:..."`` ``basis`` (:mod:`cell_fit`) fitted to that query's own selected nodes
    ``(Q, P, .)`` -- every valid node, unweighted, with the basis' order cap and leverage
    guard -- and differentiated analytically (:func:`cell_fit.evaluate`): the collision
    field's polynomial as a slope estimator (2026-10-29).  A ``pool<r>`` basis weights the
    pooled block by its tricube around the query's own position."""
    own = {}
    if cell_fit.parse(basis).pool:
        own = {"own_x": q_x[:, None, :], "own_valid": jnp.ones((q_x.shape[0], 1), bool)}
    field = cell_fit.fit(node_x, node_v, valid, node_val, scale, basis, **own)
    rows = jnp.arange(q_x.shape[0])
    return cell_fit.evaluate(field, rows, q_x, q_v, scale, basis, gradients=True)


def fit_chunk(q, width, chunk):
    """Queries per :func:`cell_query` pass: at most ``chunk``, at most ``FIT_PAIRS / width``
    (at least 64) for a node table ``width`` wide, and the ``Q`` queries split into equal
    passes so the padding stays below one pass.  Each query's fit reads only the tables
    and its own state, so the chunking changes nothing but XLA's batching."""
    cap = max(1, min(chunk, max(64, FIT_PAIRS // max(width, 1)), q))
    passes = -(-q // cap)
    return -(-q // passes)


def cell_query(
    tables,
    q_c,
    q_x,
    q_v,
    scale,
    k,
    basis,
    chunk,
    gradients=False,
    direction=None,
    q_class=None,
    halfspace=None,
    active=None,
    plane_direction=None,
):
    """Field value at ``Q`` queries in cells ``q_c`` from per-cell node tables ``(C, P, .)``,
    at most ``chunk`` queries at a time (the per-query node gather is ``P x (D+3)``
    floats; :func:`fit_chunk` bounds the pass by ``FIT_PAIRS``).
    ``gradients=True`` returns ``(value, grad_x, grad_v)`` instead; ``direction``
    ``f64[Q, 3]`` restricts a query's nodes to those with ``v . direction > 0`` (rows of
    zeros: no restriction) and, with ``halfspace``, to the nodes not more than that far
    behind the query's plane normal to ``plane_direction`` (defaults to ``direction``).
    The plane stays in position coordinates even with rotated velocities.
    A fifth table ``node_class`` (``bool[C, P]``) with ``q_class``
    ``bool[Q]`` restricts them to the query's class -- the stratified fit of the shape
    adjoint (:func:`node_gradients`).  A node-value table with trailing columns
    ``(C, P, R)`` gives ``R`` columns per query (:func:`field_query`).

    ``active`` ``bool[Q]`` (2026-11-02): only those queries are fitted -- moved to the front,
    and only the passes that hold one run (a dynamic trip count; forward use only, not
    reverse-differentiable) -- the rest read zero.  The silhouette band term's queries are
    every survivor but its band holds a few of them: fitting all of them made the diffuse
    shape VJP ~100x the specular one."""
    if active is not None:
        return _active_query(
            tables, q_c, q_x, q_v, scale, k, basis, chunk, gradients, direction, q_class,
            halfspace, active, plane_direction,
        )  # fmt: skip
    node_x, node_v, node_valid, node_val, *rest = tables
    node_class = rest[0] if rest else None
    q = q_c.shape[0]
    chunk = fit_chunk(q, node_valid.shape[1], chunk)
    pad = (-q) % chunk
    c = jnp.pad(q_c, (0, pad)).reshape(-1, chunk)
    x = jnp.pad(q_x, ((0, pad), (0, 0))).reshape(-1, chunk, q_x.shape[1])
    v = jnp.pad(q_v, ((0, pad), (0, 0))).reshape(-1, chunk, 3)
    if direction is None:
        direction = jnp.zeros((q, 3))
    d = jnp.pad(direction, ((0, pad), (0, 0))).reshape(-1, chunk, 3)
    if q_class is None:
        q_class = jnp.zeros(q, dtype=bool)
    qc = jnp.pad(q_class, (0, pad)).reshape(-1, chunk)
    body = functools.partial(
        _chunk_query,
        node_x=node_x,
        node_v=node_v,
        node_valid=node_valid,
        node_val=node_val,
        node_class=node_class,
        scale=scale,
        k=k,
        basis=basis,
        gradients=gradients,
        halfspace=halfspace,
    )
    plane = d if plane_direction is None else jnp.pad(
        plane_direction, ((0, pad), (0, 0))
    ).reshape(-1, chunk, 3)
    out = lax.map(body, (c, x, v, d, qc, plane))
    return jax.tree.map(functools.partial(_unchunk, q=q), out)


def _active_query(
    tables, q_c, q_x, q_v, scale, k, basis, chunk, gradients, direction, q_class, halfspace, active,
    plane_direction,
):
    """:func:`cell_query` on the ``active`` queries only (zeros elsewhere)."""
    node_x, node_v, node_valid, node_val, *rest = tables
    q = q_c.shape[0]
    order = jnp.argsort(~active, stable=True)  # the active queries first, in slot order
    chunk = fit_chunk(q, node_valid.shape[1], chunk)
    pad = (-q) % chunk
    if direction is None:
        direction = jnp.zeros((q, 3))
    if q_class is None:
        q_class = jnp.zeros(q, dtype=bool)
    if plane_direction is None:
        plane_direction = direction
    chunks = tuple(
        jnp.pad(a[order], ((0, pad),) + ((0, 0),) * (a.ndim - 1)).reshape(-1, chunk, *a.shape[1:])
        for a in (q_c, q_x, q_v, direction, q_class, plane_direction)
    )
    body = functools.partial(
        _chunk_query,
        node_x=node_x,
        node_v=node_v,
        node_valid=node_valid,
        node_val=node_val,
        node_class=rest[0] if rest else None,
        scale=scale,
        k=k,
        basis=basis,
        gradients=gradients,
        halfspace=halfspace,
    )
    first = tuple(a[0] for a in chunks)
    out = jax.tree.map(
        functools.partial(_pass_zeros, passes=chunks[0].shape[0]), jax.eval_shape(body, first)
    )
    passes = (jnp.sum(active, dtype=jnp.int32) + chunk - 1) // chunk
    out = lax.fori_loop(0, passes, functools.partial(_active_pass, body=body, chunks=chunks), out)
    flat = jax.tree.map(functools.partial(_unchunk, q=q), out)
    return jax.tree.map(functools.partial(_scatter_rows, order=order, active=active), flat)


def _active_pass(i, out, body, chunks):
    """One pass of :func:`_active_query`: chunk ``i``'s fits written into ``out``."""
    res = body(tuple(a[i] for a in chunks))
    return jax.tree.map(functools.partial(_set_row, i=i), out, res)


def _pass_zeros(t, passes):
    return jnp.zeros((passes, *t.shape), t.dtype)


def _set_row(o, r, i):
    return o.at[i].set(r)


def _scatter_rows(a, order, active):
    """Rows of ``a`` (in ``order``) back to slot order, zero where not ``active``."""
    back = jnp.zeros_like(a).at[order].set(a)
    mask = active.reshape(active.shape + (1,) * (a.ndim - 1))
    return jnp.where(mask, back, jnp.zeros_like(back))


def _unchunk(a, q):
    """``(passes, chunk, ...)`` -> the first ``q`` rows of ``(passes * chunk, ...)``."""
    return a.reshape(-1, *a.shape[2:])[:q]


def pooled_tables(tables, grid, pool, cells=None):
    """Per-cell node tables ``(C, P, .)`` widened to the ``(2 pool + 1)^D`` block of cells
    around each cell, ``(C, B P, .)``: the pooled fit draws its ``k`` nearest nodes from the
    neighbourhood instead of the cell alone (more nodes and a wider position range for the
    slope, at the cost of a farther, less local kernel).  Block positions outside the box
    contribute no valid nodes.  ``cells`` ``i32[K]`` widens only those cells (row ``j`` of the
    result is ``cells[j]``'s block)."""
    node_x, node_v, node_valid, node_val, *rest = tables
    nbr, exists = grid_neighbourhood(grid, pool)  # (C, B)
    if cells is not None:
        nbr, exists = nbr[cells], exists[cells]
    c, b = nbr.shape

    def widen(t):
        out = t[nbr]  # (C, B, P, ...)
        return out.reshape(c, b * out.shape[2], *out.shape[3:])

    valid = (node_valid[nbr] & exists[:, :, None]).reshape(c, -1)
    return (widen(node_x), widen(node_v), valid, widen(node_val), *[widen(t) for t in rest])


def node_gradients(
    x,
    v,
    alive,
    lam,
    grid,
    npc_max,
    scale,
    k,
    basis="quadratic_full",
    chunk=4096,
    direction=None,
    pool=0,
    klass=None,
    queries=None,
    halfspace=None,
):
    """``(grad_x f64[N, D], grad_v f64[N, 3])`` of the carried adjoint at every alive slot's
    own state, from the per-cell fit of ``lam`` over the slot's cell (the slot is one of
    its own nodes).  Zero on dead slots.  These are the cotangents the shape adjoint
    (:mod:`jax_dsmc.shape`) puts on the replayed wall map's post-move state.

    ``direction`` ``f64[N, 3]`` (the normal of the slot's last hit; zero rows = none) makes
    the fit **one-sided**: only nodes moving away from that surface (``v . n > 0``) are
    used.  Next to a wall the post-move population splits into particles about to hit
    (value of the hit's reward) and particles that just left (value of what follows),
    an O(reward) contrast that a polynomial in ``v`` cannot represent and that is
    correlated with the distance to the wall (within one flight of it the approaching
    side is depleted) -- the x-slope of a two-sided fit then reads the population mix,
    not ``grad_x lambda`` (gate G3: the sign of the plane's shear gradient came out
    wrong).  ``pool = 1`` draws the ``k`` nearest nodes from the ``3^D`` block of cells
    around the slot's cell (:func:`pooled_tables`) instead of the cell alone.
    ``halfspace`` (in cells; one-sided queries only) also drops the nodes farther than
    that behind the plane through the query normal to ``direction``: a pooled block around
    a body thinner than the block reaches the body's far side, whose particles have their
    own, unrelated values (the squash ellipse at ``s = 0.35``: ``one_pool`` -15 %).

    ``klass`` ``bool[N]`` **stratifies** the fit: a slot's nodes are the slots of its own
    class.  **Diagnostic only** when the class depends on the particle's future (the shape
    adjoint's hit-ahead class): the fit then drops ``grad P (lam_1 - lam_0)`` and is biased
    by construction (``shape.gradient``, ``value_class``).  The shape adjoint passes "has a body hit ahead in the window": a particle's
    value jumps by its next hit's reward across the hit / no-hit boundary in phase space,
    and next to a curved surface the velocity half-space of ``direction`` does not
    separate the two (particles leaving a cap's tangent plane still hit the flat face
    below it) -- the fitted ``grad_v lambda`` of a reflected particle then reads the
    approaching population's ``d(2 m v_x)/dv``, a -27 % bias on the specular capsule
    whose true post-hit value gradient is zero (review section 7.8).

    ``queries`` ``i32[Q]`` (slot ids, ``-1`` = unused entry) fits only at those slots and
    returns zeros elsewhere; the nodes are still every alive slot.  Each query's fit reads
    only the node tables and its own state, so the fitted values at the queried slots are
    those of the full call (up to the last bit, if XLA batches a different query count
    differently) -- the shape adjoint uses it for the slots whose post-move state depends
    on the geometry (:func:`jax_dsmc.shape.gradient`, ``hit_fits``).
    """
    ids, valid, cell, _, count = cell_nodes(x, alive, grid, npc_max)
    c = jnp.minimum(cell, count.shape[0] - 1)
    halfspace = _halfspace_length(halfspace, grid)
    tables = (x[ids], v[ids], valid, lam[ids])
    if klass is not None:
        tables = (*tables, klass[ids])
    if pool and queries is not None:
        return _pooled_query_gradients(
            tables, grid, pool, c, x, v, alive, scale, k, basis, chunk, direction, klass,
            queries, halfspace,
        )  # fmt: skip
    if pool:
        tables = pooled_tables(tables, grid, pool)
    if queries is None:
        _, grad_x, grad_v = cell_query(
            tables, c, x, v, scale, k, basis, chunk, gradients=True, direction=direction,
            q_class=klass, halfspace=halfspace,
        )  # fmt: skip
        return jnp.where(alive[:, None], grad_x, 0.0), jnp.where(alive[:, None], grad_v, 0.0)
    return _query_gradients(tables, c, x, v, alive, scale, k, basis, chunk, direction, klass,
                            queries, halfspace)  # fmt: skip


POOL_QUERY_CELLS = 256
"""Cells widened per step by the pooled slope fits at the hit queries (the cells next to the
body; a step with more distinct query cells widens every cell instead, exactly)."""


def _query_gradients(tables, c, x, v, alive, scale, k, basis, chunk, direction, klass, queries,
                     halfspace):  # fmt: skip
    """:func:`node_gradients`' query branch on prepared ``tables`` indexed by ``c``."""
    n = x.shape[0]
    used = queries >= 0
    q = jnp.where(used, queries, 0)
    _, qx, qv = cell_query(
        tables, c[q], x[q], v[q], scale, k, basis, chunk, gradients=True,
        direction=None if direction is None else direction[q],
        q_class=None if klass is None else klass[q], halfspace=halfspace,
    )  # fmt: skip
    keep = (used & alive[q])[:, None]
    target = jnp.where(used, queries, n)
    grad_x = jnp.zeros((n, x.shape[1])).at[target].set(jnp.where(keep, qx, 0.0), mode="drop")
    grad_v = jnp.zeros((n, 3)).at[target].set(jnp.where(keep, qv, 0.0), mode="drop")
    return grad_x, grad_v


def _pooled_query_gradients(tables, grid, pool, c, x, v, alive, scale, k, basis, chunk,
                            direction, klass, queries, halfspace):  # fmt: skip
    """The pooled fits at the queries with only the queried cells widened (at most
    :data:`POOL_QUERY_CELLS` of them; more, and every cell is widened): the same fits, without
    widening the whole grid every step."""
    n_cells = tables[0].shape[0]
    used = queries >= 0
    cq = jnp.where(used, c[jnp.where(used, queries, 0)], n_cells)
    cap = min(POOL_QUERY_CELLS, n_cells)
    cells = jnp.unique(cq, size=cap, fill_value=n_cells)  # sorted; n_cells = none
    pos = jnp.clip(jnp.searchsorted(cells, c), 0, cap - 1)  # every slot's row (queries' exact)
    fits = cells[jnp.clip(jnp.searchsorted(cells, cq), 0, cap - 1)] == cq
    common = (x, v, alive, scale, k, basis, chunk, direction, klass, queries, halfspace)

    def compact(_):
        wide = pooled_tables(tables, grid, pool, jnp.minimum(cells, n_cells - 1))
        return _query_gradients(wide, pos, *common)

    def full(_):
        return _query_gradients(pooled_tables(tables, grid, pool), c, *common)

    return lax.cond(step_axis.all_(fits | ~used), compact, full, None)


def value_query(
    x,
    v,
    alive,
    lam,
    grid,
    q_x,
    q_v,
    npc_max,
    scale,
    k,
    basis="quadratic_full",
    chunk=4096,
    direction=None,
    pool=0,
    halfspace=None,
    active=None,
):
    """``f64[Q]``: the carried adjoint at arbitrary query states ``(q_x, q_v)`` from the
    per-cell fit of ``lam`` over the population ``(x, v, alive)`` -- the value of a
    *virtual* post-move state (the silhouette term of :mod:`jax_dsmc.shape` asks for the
    value a particle would carry had its hit / miss gone the other way).  Queries outside
    the box are clipped to it.  ``direction`` / ``pool`` / ``halfspace`` as
    :func:`node_gradients`; ``active`` as :func:`cell_query` (zeros elsewhere)."""
    ids, valid, _cell, _, count = cell_nodes(x, alive, grid, npc_max)
    tables = (x[ids], v[ids], valid, lam[ids])
    if pool:
        tables = pooled_tables(tables, grid, pool)
    lo, hi = grid.lo, grid.hi
    q_x = jnp.clip(q_x, lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo))
    q_c = jnp.minimum(collision_cell(q_x, grid), count.shape[0] - 1)
    return cell_query(
        tables, q_c, q_x, q_v, scale, k, basis, chunk, direction=direction,
        halfspace=_halfspace_length(halfspace, grid), active=active,
    )  # fmt: skip


def _halfspace_length(halfspace, grid):
    """``halfspace`` (in cells: the smallest cell spacing) as a length, or ``None``."""
    return None if halfspace is None else halfspace * jnp.min(spacing(grid))


def staged_velocities(pairs_k, v_pre, v_post, cell, substeps):
    """Velocities at the ``substeps + 1`` slot boundaries of a step (host
    ``_staged_velocities``): ``v_pre`` overwritten by the post-collision velocity of each
    particle's last accepted slot before the boundary.  ``f64[substeps + 1, N, 3]``.  A
    :class:`CompactPairs` record gives the same stages bitwise (:func:`_staged_compact`)."""
    n = v_pre.shape[0]
    if isinstance(pairs_k, CompactPairs):
        return _staged_compact(pairs_k, v_pre, v_post, substeps)
    pi, pj = pairs_k.pi, pairs_k.pj
    active = pi < n
    accept = pairs_k.accept & active
    n_att = jnp.sum(active, axis=0)
    a = jnp.arange(pi.shape[0], dtype=jnp.int32)[:, None]
    frac = a / jnp.maximum(n_att, 1)[None, :]
    c = jnp.minimum(cell, pi.shape[1] - 1)
    own = jnp.arange(n, dtype=jnp.int32)
    stages = [v_pre]
    for b in range(1, substeps):
        slot = jnp.where(accept & (frac < b / substeps), a, -1)
        last_i = jax.ops.segment_max(slot.ravel(), pi.ravel(), num_segments=n + 1)
        last_j = jax.ops.segment_max(slot.ravel(), pj.ravel(), num_segments=n + 1)
        last = jnp.maximum(last_i, last_j)[:n]
        la = jnp.maximum(last, 0)
        was_i = pi[la, c] == own
        vel = jnp.where(was_i[:, None], pairs_k.vi_post[la, c], pairs_k.vj_post[la, c])
        stages.append(jnp.where((last >= 0)[:, None], vel, v_pre))
    stages.append(v_post)
    return jnp.stack(stages)


def _staged_compact(pairs_k, v_pre, v_post, substeps):
    """:func:`staged_velocities` from a :class:`CompactPairs` record: the accepted attempts
    in slot-major order, each at its slot fraction ``slot / n_att`` of its cell -- a
    particle's accepted attempts are all in its own cell, so the latest entry before a
    boundary is the dense record's latest slot."""
    n = v_pre.shape[0]
    pi, pj = pairs_k.pi, pairs_k.pj
    used = pairs_k.slot >= 0
    n_att = pairs_k.n_att[jnp.maximum(pairs_k.cell, 0)]
    frac = pairs_k.slot / jnp.maximum(n_att, 1)
    entry = jnp.arange(pi.shape[0], dtype=jnp.int32)
    own = jnp.arange(n, dtype=jnp.int32)
    stages = [v_pre]
    for b in range(1, substeps):
        key = jnp.where(used & (frac < b / substeps), entry, -1)
        last_i = jax.ops.segment_max(key, pi, num_segments=n + 1)
        last_j = jax.ops.segment_max(key, pj, num_segments=n + 1)
        last = jnp.maximum(last_i, last_j)[:n]
        le = jnp.maximum(last, 0)
        was_i = pi[le] == own
        vel = jnp.where(was_i[:, None], pairs_k.vi_post[le], pairs_k.vj_post[le])
        stages.append(jnp.where((last >= 0)[:, None], vel, v_pre))
    stages.append(v_post)
    return jnp.stack(stages)


class _Hybrid(NamedTuple):
    """A split per-cell field whose complex cells' queries are answered by the per-query
    one-sided fit from the own-cell ``tables``, at most ``capacity`` queries per call."""

    split: cell_fit.StackedSplit
    tables: tuple
    capacity: int


class _ResidualField(NamedTuple):
    field: object
    reference: object
    zero_after_hit: bool = False


POOL_FIT_NODES = 1 << 21
"""Padded nodes one pass of :func:`_pooled_field` may hold.  A block is ``3^D`` times the
fullest cell's occupancy wide in EVERY cell, and the fit's design matrix holds ~40 doubles per
node: all cells at once needed 82 GiB around a cold diffuse sphere (2026-12-24)."""


POOL_FIT_CELLS = 512
"""Cells one pass of :func:`_pooled_field` may hold, and a 32nd of the grid's on small grids
(at least 64).  A width's last pass runs full however few of its cells are left, so this
bounds what each width wastes."""


def _packed_nodes(valid, width):
    """Positions ``i32[K, width]`` of each row's true entries, in order, and their mask; rows
    with more than ``width`` lose the rest."""
    rows, wide = valid.shape
    place = jnp.where(valid, jnp.cumsum(valid, axis=1, dtype=jnp.int32) - 1, width)
    at = jnp.zeros((rows, width), jnp.int32)
    at = at.at[jnp.arange(rows)[:, None], place].set(
        jnp.arange(wide, dtype=jnp.int32)[None, :], mode="drop"
    )
    return at, jnp.arange(width)[None, :] < jnp.sum(valid, axis=1, keepdims=True)


def _pooled_cells(cells, tables, scale, basis, grid, split, width, sides):
    """The pooled fits of the cells ``cells`` ``i32[K]`` alone, rows in their order, on tables
    of ``width`` nodes: :func:`pooled_tables`' block without its empty places.  With ``split``,
    ``sides`` chooses :func:`cell_fit.fit_sides` instead of the fit of every node."""
    node_x, node_v, node_valid, node_val = tables
    nbr, exists = grid_neighbourhood(grid, cell_fit.parse(basis).pool)
    nbr, exists = nbr[cells], exists[cells]
    valid = (node_valid[nbr] & exists[:, :, None]).reshape(len(cells), -1)
    at, valid = _packed_nodes(valid, width)
    occupancy = node_valid.shape[1]
    row = (jnp.take_along_axis(nbr, at // occupancy, axis=1), at % occupancy)
    wide = (node_x[row], node_v[row], valid, node_val[row])
    own = {"own_x": node_x[cells], "own_valid": node_valid[cells]}
    if not sides:
        return cell_fit.fit(*wide, scale, basis, **own)
    return cell_fit.fit_sides(*wide, split[0][row], split[1][cells], scale, basis, **own)


def _pool_widths(block, occupancy):
    """The table widths of the pooled fit's passes: the full ``block * occupancy``, then
    halves of it."""
    widths = [block * occupancy]
    while widths[-1] > 2 * block:
        widths.append(-(-widths[-1] // 2))
    return tuple(widths)


def _pooled_batch(i, out, fit, order, start, end, batch):
    """Pass ``i`` of ``batch`` cells over the ranks ``[start, end)`` of ``order``: their fits
    written into their rows of ``out``."""
    ranks = start + i * batch + jnp.arange(batch)
    n_cells = order.shape[0]
    target = jnp.where(ranks < end, order[jnp.minimum(ranks, n_cells - 1)], n_cells)
    res = fit(jnp.minimum(target, n_cells - 1))
    return jax.tree.map(functools.partial(_set_cells, target=target), out, res)


def _set_cells(out, res, target):
    return out.at[target].set(res, mode="drop")


def _pooled_passes(out, key, fit, block, occupancy):
    """``fit(cells, width=)`` over the cells with ``key >= 0`` (the valid nodes of their
    block) into ``out``'s rows, the others left.  A cell goes into the narrowest of the
    :func:`_pool_widths` that holds its nodes, at most :data:`POOL_FIT_NODES` padded nodes
    per pass; the numbers of cells and passes follow the gas, the shapes do not."""
    n_cells = key.shape[0]
    order = jnp.argsort(-key).astype(jnp.int32)
    widths = _pool_widths(block, occupancy)
    above = [jnp.sum(key > w, dtype=jnp.int32) for w in widths[1:]]
    starts, ends = (0, *above), (*above, jnp.sum(key >= 0, dtype=jnp.int32))
    for width, start, end in zip(widths, starts, ends, strict=True):
        cells = min(n_cells, POOL_FIT_CELLS, max(64, n_cells // 32))
        batch = min(cells, max(1, POOL_FIT_NODES // width))
        body = functools.partial(
            _pooled_batch, fit=functools.partial(fit, width=width), order=order, start=start,
            end=end, batch=batch,
        )  # fmt: skip
        out = lax.fori_loop(0, (end - start + batch - 1) // batch, body, out)
    return out


def _cell_zeros(leaf, n_cells):
    return jnp.zeros((n_cells, *leaf.shape[1:]), leaf.dtype)


def _pooled_field(tables, scale, basis, grid, split, need=None):
    """Every cell's pooled fit (a :class:`cell_fit.SplitField` with ``split``), in passes of
    packed tables (:func:`_pooled_passes`).  A cell's fit depends on its own block's nodes
    only, so neither the passes nor the widths change it.  The side fits run in the cells
    with a surface normal only (:func:`cell_fit.split_cells`).  ``need bool[C]`` restricts
    the fits to those cells (the others' rows are not to be read)."""
    n_cells, occupancy = tables[2].shape
    nbr, exists = grid_neighbourhood(grid, cell_fit.parse(basis).pool)
    count = jnp.sum(tables[2], axis=1, dtype=jnp.int32)
    key = jnp.sum(jnp.where(exists, count[nbr], 0), axis=1)
    if need is None:
        need = jnp.ones(n_cells, bool)
    fit = functools.partial(
        _pooled_cells, tables=tables, scale=scale, basis=basis, grid=grid, split=split
    )
    first = jnp.arange(1, dtype=jnp.int32)
    zeros = functools.partial(_cell_zeros, n_cells=n_cells)
    shape = functools.partial(fit, width=nbr.shape[1], sides=False)
    both = jax.tree.map(zeros, jax.eval_shape(shape, first))
    both = _pooled_passes(
        both, jnp.where(need, key, -1), functools.partial(fit, sides=False), nbr.shape[1],
        occupancy,
    )  # fmt: skip
    if split is None:
        return both
    sides = (cell_fit.no_nodes(both), both, jnp.ones(n_cells, bool), key == 0)
    sides = _pooled_passes(
        sides, jnp.where(need & cell_fit.split_cells(split[1], basis), key, -1),
        functools.partial(fit, sides=True), nbr.shape[1], occupancy,
    )  # fmt: skip
    ahead, behind, ahead_empty, behind_empty = sides
    return cell_fit.SplitField(ahead, behind, both, split[1], split[2], ahead_empty, behind_empty)


def _field(
    tables, scale, basis, grid, split=None, fallback=0, reference=None, slots=None, need=None
):
    """The fitted field of node tables ``(x, v, valid, lam)`` ``(C, P, .)``: the tables
    themselves for the per-query fit (:func:`cell_query`), or a per-cell
    :class:`cell_fit.CellField` for a ``"cell:..."`` basis (a pooled one over the
    :func:`pooled_tables` block of ``grid``).  With surface normals, ``split`` is
    :func:`_split_context`'s ``(node_normal, cell normal, complex)``: the
    :class:`cell_fit.StackedSplit`, and with ``fallback`` (a query capacity) the per-query
    fit in the complex cells (:class:`_Hybrid`).  ``slots = (x, v, alive, ids)``, the arrays
    the tables were gathered from, lets a ballistic reference trace each slot once.  A
    pooled fit is formed in the ``need`` cells only (``None``: all)."""
    if reference is not None:
        # Fit the residual on the very same nodes and with the same guards.
        # Restore at the actual query (including mapped and boundary velocities).
        x, v, valid, value = tables
        ref = reference.fit(tables, scale, split)
        if not isinstance(ref, flight.Flight):
            predicted = ref(x, v)
        elif slots is None:
            predicted = ref.nodes(x, v, valid)
        else:
            predicted = ref.slot_nodes(*slots[:4], valid, *slots[4:])
        residual = value - predicted
        return _ResidualField(
            _field((x, v, valid, residual), scale, basis, grid, split, fallback, need=need),
            ref,
            getattr(reference, "zero_after_hit", False),
        )
    if not cell_fit.is_cell(basis):
        return tables
    if cell_fit.parse(basis).pool:
        field = _pooled_field(tables, scale, basis, grid, split, need)
    elif split is None:
        return cell_fit.fit(*tables, scale, basis)
    else:
        field = cell_fit.fit_split(*tables, *split, scale, basis)
    if split is None:
        return field
    field = cell_fit.stack(field)
    return _Hybrid(field, tables, fallback) if fallback else field


def _split_context(normals, ids, valid, basis):
    """``(node_normal f64[C, P, 3], normal f64[C, 3], complex bool[C])`` of a step's slot
    normals for a split per-cell fit (:func:`cell_fit.cell_normals`); ``None`` without
    normals or for the per-query fit."""
    if normals is None or not cell_fit.is_cell(basis):
        return None
    node_normal = jnp.where(valid[..., None], normals[ids].astype(jnp.float64), 0.0)
    normal, complex_ = cell_fit.cell_normals(node_normal, valid, cell_fit.parse(basis).align)
    return node_normal, normal, complex_


def _n_cells(field):
    if isinstance(field, _Hybrid):
        return field.tables[2].shape[0]
    if isinstance(field, cell_fit.SplitField | cell_fit.StackedSplit):
        return field.normal.shape[0]
    if isinstance(field, cell_fit.CellField):
        return field.centre.shape[0]
    return field[2].shape[0]


def _query(field, cell, q_x, q_v, q_normal, scale, k, basis, chunk, layout=None):
    """Field values at queries in cells ``cell`` (the sentinel ``C`` for dead slots) with
    their surface normals ``q_normal`` (``None``: two-sided) from :func:`_field`'s output.
    ``layout = (ids, rank)``: the queries are slot-aligned (:func:`cell_fit.evaluate`)."""
    if isinstance(field, _ResidualField):
        residual = _query(field.field, cell, q_x, q_v, q_normal, scale, k, basis, chunk, layout)
        return residual + field.reference(q_x, q_v)
    n_cells = _n_cells(field)
    c = jnp.minimum(cell, n_cells - 1)
    direction = _side(q_v, q_normal)
    if not cell_fit.is_cell(basis):
        return cell_query(field, c, q_x, q_v, scale, k, basis, chunk, direction=direction)
    live = cell < n_cells
    if not isinstance(field, _Hybrid):
        return cell_fit.evaluate(
            field, c, q_x, q_v, scale, basis, q_normal=q_normal, q_valid=live, layout=layout
        )
    value = cell_fit.evaluate(
        field.split, c, q_x, q_v, scale, basis, q_normal=q_normal, q_valid=live, layout=layout
    )
    q = q_x.shape[0]
    need = field.split.complex[c] & live
    idx = jnp.nonzero(need, size=field.capacity, fill_value=q)[0]
    safe = jnp.minimum(idx, q - 1)
    sub = cell_query(
        field.tables, c[safe], q_x[safe], q_v[safe], scale, k, "quadratic_full", chunk,
        direction=direction[safe],
    )  # fmt: skip
    return value.at[idx].set(sub, mode="drop")


class HitMap(NamedTuple):
    """The forward's wall map inside the virtual pull-back (``backward_virtual(hit_map=)``,
    2026-12-04).  A post-collision state ``(x, u)`` within one flight of a surface and moving
    towards it -- ``u . n < 0`` and ``d < |u . n| dt`` with ``d`` the slot's distance to its
    nearest surface -- hits during the next move.  The forward then fixes its value: the
    hit's reward plus the value of the re-emitted particle, which ends the move where a
    leaving particle that started at ``x_w - v_re tau`` with ``v_re`` ends (``tau = d /
    |u . n|``, ``x_w = x + u tau``; the mirror point ``x - 2 d n`` on a specular wall).  The
    split field's approaching side cannot hold that jump at ``d = |u . n| dt`` (2026-12-03,
    scratch/fitgate/props_xv.py: its residuals there are basis-independent); with the map,
    such queries take the forward's value from the leaving side and those nodes leave the
    fit.

    ``dist`` ``f32[M, N]``: each slot's distance to the surface of its ``normals`` row;
    ``cot`` ``f64[M, 3]`` (``f64[M, 3, R]`` with value columns): per value column the reward
    of a body hit per unit momentum transfer ``m (u - v_re)`` in the move that FOLLOWS step
    ``k``'s collision (the objective's momentum cotangent times the window weight of step
    ``k + 1``); ``dt`` the step; ``wall`` / ``mass`` the body's wall model
    (:func:`virtual_hit`). For an objective/timing pair, ``timing_after`` restricts
    the timing reward to hits after that time within the move."""

    dist: jax.Array
    cot: jax.Array
    dt: float
    wall: object
    mass: float
    timing_after: float | None = None
    # Optional analytic circle or a level-set flight.Surface (historical field name).
    circle: object = None


def virtual_hit(x_star, n_star, v, key, wall, mass, dim):
    """The re-emitted velocity of a virtual hit at ``x_star`` with normal ``n_star``
    (``N, D``) under the body's wall model (row ``2D``): specular, or diffuse with the
    accommodation probability, from fresh draws.  ``f64[N, 3]``."""
    n = x_star.shape[0]
    normal = jnp.zeros((n, 3)).at[:, :dim].set(n_star)
    vn = jnp.sum(v * normal, axis=1, keepdims=True)
    v_spec = v - 2.0 * vn * normal
    temp_rows = wall.temp if wall.temp.ndim == 1 else wall.temp[:, 0]
    temp = temp_rows[2 * dim]
    acc = wall.acc[2 * dim]
    vwall = wall.vwall[2 * dim]
    k_draw, k_acc = jax.random.split(key)
    u = jax.random.uniform(k_acc, (n,), dtype=jnp.float64)
    diffuse = u <= acc
    return lax.cond(
        jnp.any(diffuse),
        functools.partial(_re_emit, v=v, normal=normal, temp=temp, mass=mass, vwall=vwall),
        _stay_specular,
        k_draw,
        diffuse,
        v_spec,
    )


def _re_emit(key, diffuse, v_spec, v, normal, temp, mass, vwall):
    """:func:`virtual_hit`'s velocities where ``diffuse`` takes a fresh wall draw."""
    n = v.shape[0]
    z, r = sampling.standard_diffuse_draws(key, n)
    fresh = sampling.diffuse_velocity_general(
        z, r, normal, jnp.full((n, 1), temp), mass, jnp.broadcast_to(vwall, (n, 3)), v
    )
    return jnp.where(diffuse[:, None], fresh, v_spec)


def _stay_specular(key, diffuse, v_spec):
    """:func:`_re_emit` when no slot draws the diffuse branch (specular walls)."""
    del key, diffuse
    return v_spec


def hit_region(v, normals, dist, dt):
    """``bool[N]``: the states the forward sends into their nearest surface during the next
    move (:class:`HitMap`): a surface near (nonzero normal), approaching, within one flight."""
    un = jnp.sum(v * normals, axis=-1)
    return jnp.any(normals != 0.0, axis=-1) & (un < 0.0) & (dist < -un * dt)


def mapped_crossing(x, v, normal, dist, dt, circle=None, start=None, active=True):
    """Common node exclusion and query geometry. A tangent miss has no impulse."""
    if isinstance(circle, flight.Surface):
        return circle.crossing(x, v, normal, start, active)
    if circle is None:
        region = hit_region(v, normal, dist, dt)
        un = jnp.sum(v * normal, axis=-1)
        tau = jnp.where(region, dist / jnp.maximum(-un, 1e-300), 0.0)
        return region, tau, normal
    d = x.shape[1]
    t = analytic.hit_body(x, v, circle, ~jnp.isfinite(dist))
    tau = jnp.where(t < dt, t, 0.0)
    n = analytic.normal(circle, x + tau[:, None] * v[:, :d])
    region = (t < dt) & (jnp.sum(v[:, :d] * n, axis=1) < 0)
    n = jnp.zeros_like(normal).at[:, :d].set(n)
    return region, jnp.where(region, tau, 0.0), jnp.where(region[:, None], n, normal)


def mapped_query(field, cell, q_x, q_v, q_normal, scale, k, basis, chunk, layout, q_dist, hit,
                 key, start=None, active=True):  # fmt: skip
    """:func:`_query` under the forward's wall map (:class:`HitMap` ``hit``; ``None``: the
    field alone): in the :func:`hit_region` the value of the re-emitted particle at its
    equivalent start ``x_w - v_re tau`` plus the hit's reward ``m (u - v_re) . cot``.  The
    start lies behind the surface by at most a flight -- the leaving side's cell polynomial
    evaluated there (the order term's wall value :func:`jax_dsmc.shape.wall_value` is the
    ``d -> 0`` limit).  ``start``: the queries' :class:`flight.Start` if already evaluated;
    ``active``: the queries whose values are used (the others' miss the level-set rays)."""
    physical = isinstance(field, _ResidualField) and isinstance(field.reference, flight.Flight)
    base_field = field.field if physical else field
    base = _query(base_field, cell, q_x, q_v, q_normal, scale, k, basis, chunk, layout)
    if hit is None:
        return base
    d = q_x.shape[1]
    region, tau, at_wall = mapped_crossing(
        q_x, q_v, q_normal, q_dist, hit.dt, hit.circle, start, active
    )
    x_w = q_x + q_v[:, :d] * tau[:, None]
    v_re = virtual_hit(x_w, at_wall[:, :d], q_v, key, hit.wall, hit.mass, d)
    v_re = jnp.where(region[:, None], v_re, q_v)
    x_s = x_w - v_re[:, :d] * tau[:, None]
    # A thermal ghost start may lie OUTSIDE the disk and have a fictitious
    # earlier crossing. After the real hit there is no second ballistic hit
    # on a convex wall. Query just the outgoing residual in this case.
    continuation = field
    if physical or (isinstance(field, _ResidualField) and field.zero_after_hit):
        continuation = field.field
    mapped = _query(continuation, cell, x_s, v_re, at_wall, scale, k, basis, chunk, layout)
    reward = hit.mass * jnp.matmul(q_v - v_re, hit.cot)
    if hit.timing_after is not None:
        timing = jnp.where(tau > hit.timing_after, reward[:, 1], 0.0)
        reward = reward.at[:, 1].set(timing)
    mask = region.reshape(region.shape + (1,) * (base.ndim - 1))
    result = jnp.where(mask, mapped + reward, base)
    if physical:
        # For retained nodes and queries alike, a first-move miss starts the
        # remaining flight at the endpoint. A hit can see a different sheet.
        ahead = jnp.where(region[:,None], x_w, q_x + hit.dt * q_v[:,:d])
        elapsed = jnp.where(region, tau, hit.dt)
        origin = weight = None
        if start is None:
            origin = jnp.where(region[:, None], x_w, q_x)
        else:
            weight = jnp.where(region, 1.0, start.weight)
        inside = active & (cell < _n_cells(field.field))
        result += field.reference.value(ahead, v_re, elapsed, inside, origin, weight)
    return result


def _pair_kernel(vi, vj, u_chi, u_eps, sp):
    q = collision_rate(vi, vj, 0, 0, sp)
    vi_n, vj_n = scatter(vi, vj, 0, 0, sp, u_chi, u_eps)
    return q, vi_n, vj_n


def _partner_pass(
    carry,
    key,
    x,
    v_nodes,
    field,
    f_node,
    ids,
    cell,
    rank,
    count,
    weight,
    sp,
    scale,
    k,
    basis,
    chunk,
    pair_score,
    normals,
    dist=None,
    hit=None,
    start=None,
):
    """One virtual partner per particle: ``(delta lam, kernel term)`` accumulated (the
    field's values under the forward's wall map with ``hit``: :func:`mapped_query`)."""
    delta, kern = carry
    n = x.shape[0]
    if hit is None:  # the draws of the run without the map, bit for bit
        k_j, k_chi, k_eps = jax.random.split(key, 3)
        k_hit = k_eps
    else:
        k_j, k_chi, k_eps, k_hit = jax.random.split(key, 4)
    c = jnp.minimum(cell, count.shape[0] - 1)
    # a partner among the OTHER members of the cell: index shift, never self
    u = jax.random.randint(k_j, (n,), 0, jnp.maximum(count[c] - 1, 1))
    j = ids[c, (rank + 1 + u) % jnp.maximum(count[c], 1)]
    u_chi = jax.random.uniform(k_chi, (n,))
    u_eps = jax.random.uniform(k_eps, (n,))
    if cell_fit.is_cell(basis) and cell_fit.parse(basis).rb:
        q = collision_rate(v_nodes, v_nodes[j], 0, 0, sp)
        vi_pts, vj_pts = _scatter_sigma(v_nodes, v_nodes[j], sp)
    else:
        q, vi_n, vj_n = jax.vmap(functools.partial(_pair_kernel, sp=sp))(
            v_nodes, v_nodes[j], u_chi, u_eps
        )
        vi_pts, vj_pts = (vi_n,), (vj_n,)
    # j shares i's cell (the sentinel for a dead i, whose increment is dropped)
    normal_j = None if normals is None else normals[j]
    dist_j = None if dist is None else (dist if dist.shape[0] == 1 else dist[j])
    query = functools.partial(
        mapped_query, field, scale=scale, k=k, basis=basis, chunk=chunk, layout=(ids, rank),
        hit=hit,
    )  # fmt: skip
    keys = jax.random.split(k_hit, 2 * len(vi_pts))
    start_j = None if start is None else start.at(j)
    f_i = sum(query(cell, x, p, normals, q_dist=dist, key=keys[a], start=start)
              for a, p in enumerate(vi_pts)) / len(vi_pts)  # fmt: skip
    f_j = sum(query(cell, x[j], p, normal_j, q_dist=dist_j, key=keys[len(vi_pts) + a],
                    start=start_j)
              for a, p in enumerate(vj_pts)) / len(vj_pts)  # fmt: skip
    four = f_i + f_j - f_node - f_node[j]
    w = weight * q
    delta = delta + _per_slot(w, four) * four
    if pair_score is not None:
        score = jax.vmap(pair_score)(v_nodes, v_nodes[j])
        kern = kern + jnp.sum(_per_slot(0.5 * w * score, four) * four, axis=0)
    return (delta, kern), None


def _scatter_sigma(vi, vj, sp):
    """Six post-collision velocity pairs of ``(vi, vj)`` (``f64[N, 3]``, species 0) whose
    equal-weight average of any function quadratic in the post-collision velocity is its
    expectation over the VSS scattering angle -- the symmetric sigma points of the
    post-collision relative direction ``n``, whose mean is ``E[cos chi] g_hat`` and
    covariance ``var(cos chi) g_hat g_hat^T + (1 - E[cos^2 chi]) / 2 (I - g_hat g_hat^T)``
    (``cos chi = 2 u^(1/alpha) - 1``: ``E[cos chi] = (alpha - 1)/(alpha + 1)``,
    ``E[cos^2 chi] = 1 - 4 alpha / ((alpha + 1)(alpha + 2))``).  Returns two tuples of six
    ``f64[N, 3]``: the ``i`` and ``j`` velocities (:func:`jax_dsmc.collide.vss.scatter`:
    ``v_cm +- m_other / (m_i + m_j) |v_r| n``)."""
    alpha = sp.alpha[0, 0]
    vr = vi - vj
    g = jnp.sqrt(jnp.sum(vr * vr, axis=1, keepdims=True))
    ghat = vr / jnp.maximum(g, jnp.finfo(vr.dtype).tiny)
    # two unit vectors perpendicular to g_hat (any pair: the law is axisymmetric)
    helper = jnp.where(
        jnp.abs(ghat[:, :1]) < 0.9, jnp.asarray([[1.0, 0.0, 0.0]]), jnp.asarray([[0.0, 1.0, 0.0]])
    )
    e1 = helper - jnp.sum(helper * ghat, axis=1, keepdims=True) * ghat
    e1 = e1 / jnp.sqrt(jnp.sum(e1 * e1, axis=1, keepdims=True))
    e2 = jnp.cross(ghat, e1)
    mean_cos = (alpha - 1.0) / (alpha + 1.0)
    mean_cos2 = 1.0 - 4.0 * alpha / ((alpha + 1.0) * (alpha + 2.0))
    s_par = jnp.sqrt(jnp.maximum(mean_cos2 - mean_cos**2, 0.0))
    s_perp = jnp.sqrt((1.0 - mean_cos2) / 2.0)
    vcm = 0.5 * (vi + vj)  # equal masses (species 0 with itself)
    root3 = jnp.sqrt(3.0)
    vi_pts, vj_pts = [], []
    for axis, spread in ((ghat, s_par), (e1, s_perp), (e2, s_perp)):
        for sign in (1.0, -1.0):
            n = mean_cos * ghat + sign * root3 * spread * axis
            vi_pts.append(vcm + 0.5 * g * n)
            vj_pts.append(vcm - 0.5 * g * n)
    return tuple(vi_pts), tuple(vj_pts)


def _side(v, normals):
    """One-sided fit direction of a query: ``sign(v . n) n`` (zero rows: unrestricted)."""
    if normals is None:
        return None
    return jnp.sign(jnp.sum(v * normals, axis=1))[:, None] * normals


def _unmapped_nodes(valid, ids, x, v, normals, dist, hit, start=None):
    if hit is None:
        return valid
    region, _, _ = mapped_crossing(x, v, normals, dist, hit.dt, hit.circle, start)
    return valid & ~region[ids]


def _boundary_move(
    lam, x, v_prev, v_nodes, ids, valid, cell, rank, moved, normals, scale, k, basis, chunk,
    grid, split, fallback, dist=None, hit=None, key=None, reference=None, start=None,
):  # fmt: skip
    fit_valid = _unmapped_nodes(valid, ids, x, v_nodes, normals, dist, hit, start)
    tables = (x[ids], v_nodes[ids], fit_valid, lam[ids])
    slots = _reference_slots(x, v_nodes, cell < valid.shape[0], ids, start)
    # only the moved slots' values are used, each from its own cell's fit: fit those cells
    n_cells = valid.shape[0]
    need = jnp.zeros(n_cells + 1, bool).at[cell].max(moved)[:n_cells]
    field = _field(tables, scale, basis, grid, split, fallback, reference, slots, need)
    layout = (ids, rank)
    query = functools.partial(
        mapped_query, field, cell, scale=scale, k=k, basis=basis, chunk=chunk, layout=layout,
        q_dist=dist, hit=hit, start=start, active=moved,
    )  # fmt: skip
    k_prev, k_here = (None, None) if key is None else jax.random.split(key)
    f_prev = query(q_x=x, q_v=v_prev, q_normal=normals, key=k_prev)
    f_here = query(q_x=x, q_v=v_nodes, q_normal=normals, key=k_here)
    return jnp.where(_per_slot(moved, lam), lam + f_prev - f_here, lam)


def _reference_slots(x, v, active, ids, start):
    return (x, v, active, ids) if start is None else (x, v, active, ids, start.weight)


def _boundary_skip(lam, *args):
    del args
    return lam


def _substep(
    carry,
    xs,
    x,
    ids,
    valid,
    cell,
    rank,
    count,
    weight,
    alive,
    sp,
    scale,
    k,
    basis,
    chunk,
    partners,
    pair_score,
    normals,
    grid,
    split,
    fallback,
    dist=None,
    hit=None,
    reference=None,
    start=None,
):
    """One backward substep: ``lam += (dt/S) L* lam`` with ``partners`` virtual partners per
    particle, then the value move of particles whose state differs across the boundary.
    With ``hit`` (:class:`HitMap` of the step; ``dist`` the slots' surface distances) the
    field's values follow the forward's wall map (:func:`mapped_query`) and the nodes the
    map answers leave the fit."""
    lam, key = carry
    v_nodes, v_prev = xs
    if hit is None:  # the draws of the run without the map, bit for bit
        key, sub = jax.random.split(key)
        k_node = k_move = None
    else:
        key, sub, k_node, k_move = jax.random.split(key, 4)
    fit_valid = _unmapped_nodes(valid, ids, x, v_nodes, normals, dist, hit, start)
    field = _field((x[ids], v_nodes[ids], fit_valid, lam[ids]), scale, basis, grid, split,
                   fallback, reference, _reference_slots(x, v_nodes, alive, ids, start))  # fmt: skip
    f_node = mapped_query(field, cell, x, v_nodes, normals, scale, k, basis, chunk, (ids, rank),
                          dist, hit, k_node, start)  # fmt: skip
    body = functools.partial(
        _partner_pass,
        x=x,
        v_nodes=v_nodes,
        field=field,
        f_node=f_node,
        ids=ids,
        cell=cell,
        rank=rank,
        count=count,
        weight=weight,
        sp=sp,
        scale=scale,
        k=k,
        basis=basis,
        chunk=chunk,
        pair_score=pair_score,
        normals=normals,
        dist=dist,
        hit=hit,
        start=start,
    )
    (delta, kern), _ = lax.scan(
        body, (jnp.zeros_like(lam), jnp.zeros(lam.shape[1:])), jax.random.split(sub, partners)
    )
    delta = jnp.where(_per_slot(alive, delta), delta, 0.0)
    lam = lam + delta
    moved = alive & jnp.any(v_prev != v_nodes, axis=1)
    lam = lax.cond(
        jnp.any(moved),
        functools.partial(
            _boundary_move,
            scale=scale,
            k=k,
            basis=basis,
            chunk=chunk,
            grid=grid,
            split=split,
            fallback=fallback,
            dist=dist,
            hit=hit,
            key=k_move,
            reference=reference,
            start=start,
        ),
        _boundary_skip,
        lam,
        x,
        v_prev,
        v_nodes,
        ids,
        valid,
        cell,
        rank,
        moved,
        normals,
    )
    return (lam, key), (kern, delta)


def _step_pullback_virtual(
    carry,
    xs,
    grid,
    npc_max,
    scale,
    k,
    basis,
    chunk,
    sp,
    substeps,
    partners,
    nodes,
    pair_score,
    collision_out,
    columns_out,
    fallback_capacity,
    hit_map=None,
):
    """One captured step backward under the virtual pull-back, then the move pull-back.
    ``hit_map`` (:class:`HitMap` without its per-step arrays, which ``xs`` carries as
    ``(dist_k, cot_k)``) puts the forward's wall map in the field's values."""
    mu, key = carry
    rec_k, phi_k, r_k, normals_k, hit_k, reference = xs
    hit, dist_k, start = None, None, None
    if hit_map is not None:
        if normals_k is None:
            raise ValueError("the hit map needs the slots' surface normals")
        dist_k = hit_k[0].astype(jnp.float64)
        hit = hit_map._replace(dist=None, cot=hit_k[1])
        if isinstance(reference, flight.Index):
            reference = reference.bind(hit.circle)
            if hit.circle.ahead is not None:
                start = hit.circle.ahead.start(rec_k.x)
        normals_k = normals_k.astype(jnp.float64)
    mu = _add_step_reward(mu, rec_k, phi_k)
    key, step_key = jax.random.split(key)
    n = rec_k.x.shape[0]
    ids, valid, cell, rank, count = cell_nodes(rec_k.x, rec_k.alive, grid, npc_max)
    c = jnp.minimum(cell, count.shape[0] - 1)
    n_att = attempts_per_cell(rec_k.pairs, n)
    per_particle = jnp.where(count > 0, 2.0 * n_att / jnp.maximum(count, 1), 0.0)
    weight = per_particle[c] / rec_k.sigma[c] / (partners * substeps)
    weight = jnp.where(rec_k.alive & (count[c] >= 2), weight, 0.0)
    if nodes == "staged":
        stages = staged_velocities(rec_k.pairs, rec_k.v, step_v_post(rec_k), cell, substeps)
    else:
        stages = jnp.concatenate(
            (rec_k.v[None], jnp.broadcast_to(step_v_post(rec_k), (substeps, n, 3)))
        )
    body = functools.partial(
        _substep,
        x=rec_k.x,
        ids=ids,
        valid=valid,
        cell=cell,
        rank=rank,
        count=count,
        weight=weight,
        alive=rec_k.alive,
        sp=sp,
        scale=scale,
        k=k,
        basis=basis,
        chunk=chunk,
        partners=partners,
        pair_score=pair_score,
        normals=normals_k,
        grid=grid,
        split=_split_context(normals_k, ids, valid, basis),
        fallback=fallback_capacity,
        dist=dist_k,
        hit=hit,
        reference=reference,
        start=start,
    )
    (lam, _), (kern, delta) = lax.scan(
        body, (mu, step_key), (stages[1:], stages[:-1]), reverse=True
    )
    mu_prev, lam = _move_pullback(lam, rec_k, r_k)
    coll = None
    if collision_out:
        # the first value column (the objective's; the others are auxiliary values), or the
        # first ``collision_out`` columns when it is an int > 1 (several objectives in one
        # sweep, 2026-11-03: a trailing column axis): per slot in float32 (it feeds the
        # along-flight identity's parallel component, a memory peak in f64 at the production
        # occupancy), per collision cell in f64
        per = jnp.sum(delta, axis=0)
        n_coll = int(collision_out)
        if per.ndim > 1:
            per = per[..., 0] if n_coll == 1 else per[..., :n_coll]
        cells = jnp.zeros((count.shape[0] + 1, *per.shape[1:])).at[cell].add(0.5 * per)[:-1]
        coll = (per.astype(jnp.float32), cells)
    if columns_out:
        # one stacked output per value column: the [M, N, R] array is never formed
        lam = tuple(lam[..., r] for r in range(lam.shape[-1]))
    return (mu_prev, key), (lam, jnp.sum(kern, axis=0), coll)


@functools.partial(
    jax.jit,
    static_argnames=(
        "npc_max",
        "k",
        "basis",
        "chunk",
        "substeps",
        "partners",
        "nodes",
        "pair_score",
        "collision_out",
        "columns_out",
        "fallback_capacity",
    ),
)
def backward_virtual(
    records,
    initial_alive,
    final_state,
    phi_final,
    grid,
    scale,
    sp,
    key,
    npc_max,
    k=32,
    basis="quadratic_full",
    chunk=4096,
    substeps=4,
    partners=8,
    nodes="post",
    pair_score=None,
    phi_step=None,
    hit_reward=None,
    normals=None,
    collision_out=False,
    columns_out=False,
    fallback_capacity=0,
    hit_map=None,
    reference=None,
):
    """Reverse scan over the captured steps with the virtual-partner collision pull-back.

    ``sp`` is the species table of the forward (the virtual pairs use its VSS kernel),
    ``key`` seeds the partner and angle draws, ``pair_score(v_i, v_j)`` an optional
    per-pair score whose weighted sum over the virtual pairs is returned per step.
    ``phi_step`` / ``hit_reward`` are the value-form rewards of :func:`backward`.
    ``normals`` ``f64[M, N, 3]`` (the nearest surface normal at each slot's post-move
    position, zero rows away from surfaces: :func:`jax_dsmc.mesh.geometry.nearest_normal`)
    makes every fit query one-sided -- the nodes on the query velocity's side of
    ``v . n = 0`` only; ``None`` keeps the two-sided fit (bitwise the old results).
    ``basis`` ``"cell:..."`` replaces the per-query fit by one fit per cell
    (:mod:`jax_dsmc.cell_fit`; split at ``v . n = 0`` with ``normals``); its complex cells
    (``align``) are answered by the per-query one-sided fit, at most
    ``fallback_capacity`` queries per field evaluation (:func:`fallback_capacity`; 0: none,
    the split fit everywhere).
    ``collision_out=True`` also returns each slot's per-step collision increment of the
    first value column and its cell sums (:attr:`Backward.collision`, ``f32[M, N]``;
    :attr:`Backward.cell_collision`, ``f64[M, C]``); an int ``k > 1`` those of the first
    ``k`` columns (a trailing axis ``k``: several objectives' hit columns in one sweep).  ``columns_out=True`` (value columns
    only) returns ``lam`` as a tuple of the ``R`` columns ``f64[M, N]`` -- the stacked
    ``f64[M, N, R]`` and the copies its slicing makes are never formed (the shape seed's
    memory peak at the production occupancy).

    **Several value fields in one sweep.**  ``phi_final`` ``f64[N, R]``, ``phi_step``
    ``f64[M, N, R]`` and ``hit_reward`` ``f64[M, K, N, R]`` carry ``R`` reward columns;
    ``lam`` is then ``f64[N, R]`` throughout and every output gains the trailing axis
    (:class:`Backward`).  The sweep is linear in the rewards, and nothing it decides --
    the cell tables, the partners and their draws, the scattered velocities, the nodes
    and weights of each fit -- depends on the values, so column ``r`` is the single-column
    backward of reward column ``r`` (to the solve's rounding, ~1e-13).  What the columns
    share is most of the cost: every fit forms its nearest nodes, design and normal
    matrix and its factorisation once and solves for all columns (:func:`field_query`),
    and the partner draws and VSS scatterings are made once.  The shape seed's two value
    backwards (hit rewards, timing rewards: ``examples/ensemble_mesh._backwards``) run
    as one ``R = 2`` sweep, 2.1x faster than two (2026-10-02, PSEUDOCODE section 9.7.1).

    ``hit_map`` (:class:`HitMap`; needs ``normals`` and a ``"cell:..."`` basis): the field's
    values follow the forward's wall map where the next move hits a surface.

    Optional ``reference`` is a time-stacked pytree. Each step's
    ``reference.fit(tables, scale, split)`` returns a function of (x, v) with the
    same columns as the rewards. Both collision and boundary-move fits subtract
    this function and restore it at queries. The caller must supply matching
    references when combining reward columns. A reference representing only
    the first hit on a convex wall can set the static property ``zero_after_hit``
    to omit that reference from the equivalent outgoing start.
    """
    mu = jnp.where(_per_slot(final_state.alive, phi_final), phi_final, 0.0)
    body = functools.partial(
        _step_pullback_virtual,
        grid=grid,
        npc_max=npc_max,
        scale=scale,
        k=k,
        basis=basis,
        chunk=chunk,
        sp=sp,
        substeps=substeps,
        partners=partners,
        nodes=nodes,
        pair_score=pair_score,
        collision_out=collision_out,
        columns_out=columns_out,
        fallback_capacity=fallback_capacity,
        hit_map=None if hit_map is None else hit_map._replace(dist=None, cot=None),
    )
    hit_xs = None if hit_map is None else (hit_map.dist, hit_map.cot)
    (mu0, _), (lam, kern, coll) = lax.scan(
        body, (mu, key), (records, phi_step, hit_reward, normals, hit_xs, reference), reverse=True
    )
    lambda0 = jnp.where(_per_slot(initial_alive, mu0), mu0, 0.0)
    per, cells = (None, None) if coll is None else coll
    # no four_term: the virtual pairs are not the record's (a zeros f64[M, A, C] here was
    # 2 GB on the diffuse M 10 circle at A_max 700 -- the allocation its 24 GB runs died on)
    return Backward(lambda0, lam, None, kern, per, cells)
