"""Main's split, guarded cell fit from the particles of several runs at once.

Independent runs of one flow share the value function, so their particles can share a fit.  Each
run adds its nodes to the cell's normal matrix ``F^T W F`` and right-hand side ``F^T W y``; the sums
over the runs are formed with ``psum`` over a named axis (``vmap`` or one run per device), and every
run solves the same small system.  Per fit this moves ``C (p + p^2 + p R)`` numbers, whatever the
number of particles; collisions, moves and carried values stay each run's own.

:func:`field` stands in for ``ensemble_device._field`` for the per-cell ``guard`` bases (no ``pool``).
With an axis of one run it equals main's fit to rounding (:mod:`weak_checks`).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax

from jax_dsmc import cell_fit


def _fit(pts, valid, vals, basis, dim, axis):
    """:func:`cell_fit.fit` for a ``guard`` basis with the sums taken over ``axis``."""
    spec = cell_fit.parse(basis)
    if spec.pool or not spec.guard or spec.weight_ridge:
        raise ValueError(f"pooled runs need an unpooled guarded cell basis, not {basis!r}")
    total = functools.partial(lax.psum, axis_name=axis)
    weights = valid.astype(pts.dtype)
    count = total(jnp.sum(valid, axis=1))
    centre = total(jnp.einsum("ck,cki->ci", weights, pts)) / jnp.maximum(count, 1)[:, None]
    order = jnp.asarray(cell_fit.orders(spec.poly, dim))
    sizes = cell_fit._prefix_sizes(spec.poly, dim)
    allowed = jnp.sum(jnp.asarray(sizes) * spec.adapt <= count[:, None], axis=1) - 1
    keep = order[None] <= jnp.maximum(allowed, 0)[:, None]
    design = cell_fit.features(pts - centre[:, None], spec.poly)
    design = jnp.where(keep[:, None], design, 0.0)
    m = total(jnp.einsum("cki,ck,ckj->cij", design, weights, design))
    rhs = total(jnp.einsum("cki,ck,ckr->cir", design, weights, vals))
    eye = jnp.eye(len(order))
    size = jnp.trace(m, axis1=1, axis2=2) / jnp.maximum(jnp.sum(keep, axis=1), 1)
    ridge = spec.ridge * eye.at[0, 0].set(0.0)
    m = m + ridge * size[:, None, None] + eye * (~keep)[:, :, None]
    m = jnp.where((count > 0)[:, None, None], m, eye)
    lower = jnp.linalg.cholesky(m)
    whiten = jax.scipy.linalg.solve_triangular(lower, jnp.broadcast_to(eye, m.shape), lower=True)
    u = whiten @ rhs
    levels = []
    for n in sizes:
        beta = jnp.einsum("cji,cjr->cir", whiten[:, :n, :n], u[:, :n])
        levels.append(jnp.pad(beta, ((0, 0), (0, len(order) - n), (0, 0))))
    levels = jnp.stack(levels, axis=1)
    top = jnp.max(jnp.where(keep, order, 0), axis=1)
    return cell_fit.CellField(centre, levels[:, -1], levels, whiten, top), count


def normals_of(split, valid, basis, axis):
    """The cells' mean normal and whether one normal describes the surface, over all runs."""
    n = jnp.where(valid[..., None], split[0], 0.0)
    total = lax.psum(jnp.sum(n, axis=1), axis)
    has = lax.psum(jnp.sum(jnp.any(n != 0.0, axis=-1), axis=1), axis)
    length = jnp.sqrt(jnp.sum(total**2, axis=1))
    unit = jnp.where(length[:, None] > 0, total / jnp.maximum(length, 1e-300)[:, None], 0.0)
    return unit, (has > 0) & (length / jnp.maximum(has, 1) < cell_fit.parse(basis).align)


def field(tables, scale, basis, split, live, axis):
    """The field of ``(x, v, valid, value)`` tables from all runs of ``axis``; ``split`` this run's
    :func:`ensemble_device._split_context`, ``live`` its table mask before the wall map."""
    x, v, valid, value = tables
    if value.ndim == 2:
        out = field((x, v, valid, value[..., None]), scale, basis, split, live, axis)
        return jax.tree.map(functools.partial(_drop_column, p=out_columns(basis, x)), out)
    pts, dim = jnp.concatenate((x, v), axis=-1) / scale, x.shape[-1]
    value = jnp.where(valid[..., None], value, 0.0)
    fit = functools.partial(_fit, pts, vals=value, basis=basis, dim=dim, axis=axis)
    both, _ = fit(valid)
    if split is None:
        return both
    normal, complex_ = normals_of(split, live, basis, axis)
    ahead = jnp.einsum("cpk,ck->cp", v, normal) > 0.0
    front, n_front = fit(valid & ahead)
    back, n_back = fit(valid & ~ahead)
    return cell_fit.stack(
        cell_fit.SplitField(front, back, both, normal, complex_, n_front == 0, n_back == 0)
    )


def out_columns(basis, x):
    return len(cell_fit.monomials(cell_fit.parse(basis).poly, x.shape[-1]))


def _drop_column(a, p):
    """Coefficients ``(..., p, 1)`` without the value column; other arrays as they are."""
    return a[..., 0] if a.ndim >= 3 and a.shape[-1] == 1 and a.shape[-2] == p else a
