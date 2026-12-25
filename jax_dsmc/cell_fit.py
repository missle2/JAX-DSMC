"""Per-cell polynomial fits of the carried adjoint: ONE least-squares fit per collision
cell, evaluated at every query in the cell -- the alternative to
:func:`ensemble_device.field_query`'s weighted fit around each query from its ``k``
nearest nodes.

The virtual pull-back asks ~``(3 + 2 K) N`` field values per substep, every one of which
the per-query fit pays a ``k``-row normal matrix and a Cholesky solve for; here the
``C`` fits are formed once per substep and a query is a polynomial evaluation.  With
``k`` at or above the cell occupancy the per-query fit already uses the whole cell, and
its weights ``1 / (1 + (d / d_k)^2)`` then only range over ``[1/2, 1]`` -- the per-cell
fit drops them (or replaces them by a fixed kernel around the cell, ``pool``).

A fit is named by a ``basis`` string ``"cell:<poly>[:<option>]..."`` (static):

* ``<poly>``: the monomials, in scaled offsets ``o = (z - centre) / scale`` of
  ``z = (x, v)`` from the fit's node-mean centre -- ``mean`` (1), ``lin`` (``1, o``),
  ``quad`` (``lin`` + ``v (x) v`` + ``x_d^2``: the per-query fit's ``quadratic_full``),
  ``quadfull`` (every product ``o_a o_b``), ``cubicv`` (``quad`` + the cubic monomials
  of ``v``), ``cubic`` (``quadfull`` + every cubic monomial);
* ``pool<r>``: fit the ``(2 r + 1)^D`` block of cells around the cell (its value is
  still only evaluated inside the cell), weighted by a tricube in the position offset
  from the cell's node mean (support ``r + 1`` cells);
* ``adapt<a>``: the highest polynomial order whose cumulative column count is at most
  ``count / a`` per cell (the order groups 0, 1, 2, 3), lower orders' columns kept --
  a cell too sparse for its quadratic falls back to a plane or its mean instead of
  leaning on the ridge;
* ``loo``: per cell, the order (0 to the poly's) of least leave-one-out residual sum
  ``sum w (r_i / (1 - h_ii))^2`` -- each order's fit and hat diagonal from the same
  normal matrix with its higher-order columns masked;
* ``guard<h>``: per QUERY, the highest order (1 to the poly's, lower orders' columns kept, the
  ``adapt`` cap still applying) whose leverage ``h = f(o)^T M^-1 f(o)`` at the query is at most
  ``h``, the cell mean (order 0) if none is -- ``h`` is the fitted value's variance in units of
  one node's noise, so a query outside the region the cell's nodes determine (e.g. a
  post-collision velocity in the empty gap between a hypersonic beam and the wall-reflected
  gas, where a cubic's leverage reaches ~10^3) takes a lower order instead of an
  extrapolation the backward would compound every substep (the thin-body M 10 blow-up of
  ``cubicv``, 2026-10-18: scratch/thingate).  Not with ``loo``.  :data:`TRACE` counts the
  orders chosen;
* ``slope<s>``: with ``guard``, also limit the summed derivative leverage in
  scaled coordinates to s. The same degree is used for every component and
  target. This applies to the local polynomial before any frame or transport
  correction. The default leaves the derivative test off.
* ``ridge<e>``: the relative ridge on the non-intercept columns (default ``1e-8``, as
  :data:`ensemble_device.RIDGE_REL`);
* ``weight_ridge``: guarded fits only. Scale the ridge by the sum of the
  node weights instead of the mean diagonal of the normal matrix.
* ``rb``: the virtual partners' four-term values are the field's EXPECTATION over the
  scattering angle instead of its value at one sampled angle (Rao-Blackwellised:
  :func:`ensemble_device._scatter_sigma`) -- exact for a field quadratic in ``v``;
* ``own`` / ``align<r>`` / ``nofallback`` / ``both``: the split fits next to surfaces, below.

**Split fits next to surfaces** (the backward's ``normals``: each slot's nearest surface
normal within a cell width, zero elsewhere; any dimension -- normals and velocities are
3-vectors).  The carried value jumps across ``v . n = 0`` next to a surface (about to
hit / just left), which a polynomial in ``v`` cannot represent, so each cell is fitted
three times (:class:`SplitField`): ``ahead`` (moving away from the surface), ``behind``
(towards it) and ``both`` (every node: the field of a query with no surface near it, as
the per-query one-sided fit leaves such a query unrestricted).  The side of a node:

* default: ``v . n_c > 0`` with ``n_c`` the cell's mean normal (the per-query fit's rule
  ``v_node . n_q > 0`` when one normal describes the cell);
* ``own``: ``v_i . n_i > 0`` with the node's OWN nearest normal -- each particle relative
  to the surface it is about to hit / just left, which stays meaningful at corners, two
  facing surfaces and curvature at the cell scale; a node without a normal enters both
  sides.  A query's side is its own ``v . n_q``.

A cell where one normal does not describe the surface -- the resultant length
``R = |sum n_i| / #(n_i != 0)`` of its nodes' normals below ``align<r>`` (default 0: no
cell is) -- is **complex**: its queries are answered by the per-query one-sided fit
instead (:func:`ensemble_device.backward_virtual`'s ``fallback_capacity``), unless
``nofallback`` keeps the split fit there or ``both`` uses the cell's unsplit fit there
(two-sided: the jump is not represented in those cells -- an accepted error).  The
per-query fit is not exact in such a cell either (it classifies every node by the query's
normal), and its one-sided form is UNSTABLE on complicated geometry at ~40 particles per
cell (optc S1-adam iterate 100, Kn 0.5: lambda grows ~150x, 2026-10-11), so the
per-query fallback inherits that.

Value columns (``node_val`` ``(C, P, R)``) are right-hand sides of the same solve.
"""

from __future__ import annotations

import functools
import itertools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

# For planar problems symmetric under v_z -> -v_z only. The three bases
# retain all even quadratics and velocity cubics. Bound the spatial degree
# of cubic terms to avoid estimating normal curvature on a thin layer.
EVEN_SPATIAL = {"even_v": 0, "even_shear": 1, "even_full": 3}
POLYS = ("mean", "lin", "quad", "quadfull", "cubicv", "cubic", *EVEN_SPATIAL)


class Spec(NamedTuple):
    poly: str
    pool: int = 0
    adapt: float = 0.0
    loo: bool = False
    ridge: float = 1e-8
    rb: bool = False
    own: bool = False
    align: float = 0.0
    fallback: bool = True
    both: bool = False
    guard: float = 0.0
    slope: float = 0.0
    weight_ridge: bool = False


# the orders a ``guard`` fit chose: None (off) or a dict ``{C: int64[C, G]}`` the evaluations
# add their per-cell counts to (a host callback per evaluation: diagnostics only; set it before
# the backward is first traced)
TRACE = None


class CellField(NamedTuple):
    """A fitted per-cell field: ``centre f64[C, D+3]`` (scaled), ``beta f64[C, p]`` (or
    ``f64[C, p, R]`` fitted to value columns).  A ``guard`` fit also carries every order's fit
    ``levels f64[C, G, p(, R)]`` (zero above the order) and the inverse normal matrices
    whitening ``whiten f64[C, p, p]`` (``L^-1`` of the normal matrix: :func:`_fit_guard`), and the
    highest order ``adapt`` lets each cell fit, ``top int[C]``."""

    centre: jax.Array
    beta: jax.Array
    levels: jax.Array | None = None
    whiten: jax.Array | None = None
    top: jax.Array | None = None


class SplitField(NamedTuple):
    """The three per-cell fields of a split fit (module docstring): ``ahead`` / ``behind``
    / ``both``, with the cells' unit mean normals ``normal f64[C, 3]`` (zero rows: no
    surface near), the ``complex bool[C]`` cells and which sides have no node
    (``ahead_empty`` / ``behind_empty`` ``bool[C]``: a query there takes ``both``)."""

    ahead: CellField
    behind: CellField
    both: CellField
    normal: jax.Array
    complex: jax.Array
    ahead_empty: jax.Array
    behind_empty: jax.Array


class StackedSplit(NamedTuple):
    """A :class:`SplitField` with its three fits stacked along the cells (``parts``: ahead,
    behind, both; cell ``c`` of part ``i`` is row ``i C + c``), so a query chooses its
    polynomial first and evaluates that one only."""

    parts: CellField
    normal: jax.Array
    complex: jax.Array
    ahead_empty: jax.Array
    behind_empty: jax.Array


def stack(field):
    """The :class:`StackedSplit` of a :class:`SplitField`."""
    parts = jax.tree.map(_concat, field.ahead, field.behind, field.both)
    return StackedSplit(parts, field.normal, field.complex, field.ahead_empty, field.behind_empty)


def _concat(*arrays):
    return jnp.concatenate(arrays)


def cell_normals(node_normal, node_valid, align):
    """``(normal f64[C, 3], complex bool[C])`` of a node normal table ``(C, P, 3)``: the
    unit mean of the nodes' normals (zero rows without any) and ``R < align``."""
    n = jnp.where(node_valid[..., None], node_normal.astype(jnp.float64), 0.0)
    total = jnp.sum(n, axis=1)
    has = jnp.sum(jnp.any(n != 0.0, axis=-1), axis=1)
    length = jnp.sqrt(jnp.sum(total**2, axis=1))
    normal = jnp.where(length[:, None] > 0.0, total / jnp.maximum(length, 1e-300)[:, None], 0.0)
    resultant = length / jnp.maximum(has, 1)
    return normal, (has > 0) & (resultant < align)


def is_cell(basis: str) -> bool:
    return basis.startswith("cell:")


NUMERIC_OPTIONS = {"pool": int, "adapt": float, "guard": float, "ridge": float, "slope": float}


@functools.cache
def parse(basis: str) -> Spec:
    """The :class:`Spec` of a ``"cell:..."`` basis string."""
    head, poly, *opts = basis.split(":")
    if head != "cell" or poly not in POLYS:
        raise ValueError(f"not a per-cell basis: {basis!r} (polys {POLYS})")
    spec = Spec(poly)
    for o in opts:
        numeric = next((n for n in NUMERIC_OPTIONS if o.startswith(n)), None)
        if numeric:
            spec = spec._replace(**{numeric: NUMERIC_OPTIONS[numeric](o[len(numeric) :])})
        elif o in ("loo", "rb", "own", "weight_ridge"):
            spec = spec._replace(**{o: True})
        elif o.startswith("align"):
            spec = spec._replace(align=float(o[5:]))
        elif o == "nofallback":
            spec = spec._replace(fallback=False)
        elif o == "both":
            spec = spec._replace(fallback=False, both=True)
        else:
            raise ValueError(f"unknown per-cell fit option {o!r} in {basis!r}")
    if spec.guard and spec.loo:
        raise ValueError(f"guard and loo are exclusive: {basis!r}")
    if spec.weight_ridge and not spec.guard:
        raise ValueError(f"weight_ridge requires a guarded fit: {basis!r}")
    if spec.slope and (spec.guard <= 0 or not 0 < spec.slope < float("inf")):
        raise ValueError(f"slope requires a positive leverage guard and slope limit: {basis!r}")
    return spec


@functools.cache
def monomials(poly: str, dim: int) -> tuple[tuple[int, ...], ...]:
    """The monomials of ``poly`` over ``dim + 3`` variables (positions first), each a
    sorted tuple of variable indices (``()`` the intercept), in order of degree."""
    if poly in EVEN_SPATIAL:
        if dim != 2:
            raise ValueError("even velocity fits require a planar domain")
        return tuple(
            t
            for t in monomials("cubic", dim)
            if t.count(dim + 2) % 2 == 0
            and (len(t) < 3 or sum(i < dim for i in t) <= EVEN_SPATIAL[poly])
        )
    nvar = dim + 3
    vel = tuple(range(dim, nvar))
    terms = [()]
    if poly == "mean":
        return tuple(terms)
    terms += [(a,) for a in range(nvar)]
    if poly == "lin":
        return tuple(terms)
    if poly in ("quad", "cubicv"):
        terms += list(itertools.combinations_with_replacement(vel, 2))
        terms += [(a, a) for a in range(dim)]
    else:
        terms += list(itertools.combinations_with_replacement(range(nvar), 2))
    if poly == "cubicv":
        terms += list(itertools.combinations_with_replacement(vel, 3))
    elif poly == "cubic":
        terms += list(itertools.combinations_with_replacement(range(nvar), 3))
    return tuple(terms)


def orders(poly: str, dim: int) -> tuple[int, ...]:
    return tuple(len(t) for t in monomials(poly, dim))


@functools.cache
def _factor_table(poly: str, dim: int) -> np.ndarray:
    """``int[p, d]``: each monomial's variables (``d`` the highest degree), padded with the
    index ``dim + 3`` of a ones column appended to the offsets."""
    terms = monomials(poly, dim)
    width = max(1, *(len(t) for t in terms))
    return np.asarray([list(t) + [dim + 3] * (width - len(t)) for t in terms], dtype=np.int32)


def features(offsets, poly):
    """The design ``(..., p)`` of scaled offsets ``(..., D+3)``: each monomial's factors
    gathered from ``[offsets, 1]`` and multiplied left to right (the padding ones are exact),
    the same products as one column at a time.  Built as whole ``(..., p)`` arrays: a stack of
    ``p`` columns lowers to a minor-axis concatenate with strided writes, 10-27x slower on the
    GPU and a quarter of the virtual backward's time (scratch/shapefast, 2026-10-22)."""
    table = _factor_table(poly, offsets.shape[-1] - 3)
    ones = jnp.ones((*offsets.shape[:-1], 1), offsets.dtype)
    ext = jnp.concatenate((offsets, ones), axis=-1)
    out = ext[..., table[:, 0]]
    for k in range(1, table.shape[1]):
        out = out * ext[..., table[:, k]]
    return out


def _tricube(u):
    return jnp.where(u < 1.0, (1.0 - u**3) ** 3, 0.0)


def _masked_normal(design, weights, keep, ridge, weight_ridge=False):
    """Weighted normal matrix ``(C, p, p)`` with the columns ``~keep`` (``(C, p)``) masked
    to an identity block (their coefficients come out 0) and the relative ridge."""
    d = jnp.where(keep[:, None, :], design, 0.0)
    m = jnp.einsum("cki,ck,ckj->cij", d, weights, d)
    p = design.shape[-1]
    # The coordinates are already nondimensional. Normalizing the loss by
    # total weight keeps a broad velocity tail's sixth moment from setting
    # the penalty on a spatial slope, including in lower-order prefixes.
    diag_scale = (
        jnp.sum(weights, axis=1)
        if weight_ridge
        else jnp.trace(m, axis1=1, axis2=2) / jnp.maximum(jnp.sum(keep, axis=1), 1)
    )
    ridge_vec = jnp.full(p, ridge).at[0].set(0.0)
    m = m + ridge_vec[None] * diag_scale[:, None, None] * jnp.eye(p)
    m = m + jnp.eye(p)[None] * (~keep)[:, :, None].astype(m.dtype)
    # an empty cell (or an empty side of a split one): the identity, coefficients 0
    empty = jnp.sum(weights, axis=1) <= 0.0
    return jnp.where(empty[:, None, None], jnp.eye(p)[None], m), d


def _solve(m, rhs):
    """``m^-1 rhs`` for ``C`` normal matrices: a batched LU (``C`` solves per substep, not
    one per query, so the unrolled Cholesky of the per-query fits buys nothing here and
    would unroll ``p^3`` operations for the cubic bases)."""
    return jnp.linalg.solve(m, rhs)


def _solve_masked(design, weights, vals, keep, ridge):
    m, d = _masked_normal(design, weights, keep, ridge)
    rhs = jnp.einsum("cki,ck,ckr->cir", d, weights, vals)
    return _solve(m, rhs), m, d


def _loo_press(design, weights, vals, beta, m, d):
    """Leave-one-out residual sum per cell and column-summed ``(C,)``."""
    resid = vals - jnp.einsum("cki,cir->ckr", d, beta)
    # h_ii = w_i d_i^T M^-1 d_i: M^-1 d^T with the P nodes as right-hand sides
    minv_d = _solve(m, jnp.swapaxes(d, 1, 2))  # (C, p, P)
    h = weights * jnp.einsum("cki,cik->ck", d, minv_d)
    loo = resid / jnp.maximum(1.0 - h, 1e-3)[..., None]
    return jnp.sum(weights[..., None] * loo**2, axis=(1, 2))


def _fit_guard(design, weights, vals, keep, order, spec, squeeze, centre):
    """A ``guard`` fit's :class:`CellField`.  The monomials are ordered by degree, so every
    lower order's design is a leading block of the full one, and with ``M = L L^T`` (Cholesky)
    the leading block of ``W = L^-1`` whitens it: a query's leverage under order ``g`` is
    ``sum_{i < p_g} (W f)_i^2`` and that order's fit ``W_g^T (W F^T w y)_g`` -- one factorisation
    for every order (the ridge's scale is the full order's: < 1e-8 relative by default)."""
    m, d = _masked_normal(design, weights, keep, spec.ridge, spec.weight_ridge)
    eye = jnp.broadcast_to(jnp.eye(m.shape[-1]), m.shape)
    whiten = jax.scipy.linalg.solve_triangular(jnp.linalg.cholesky(m), eye, lower=True)
    u = jnp.einsum("cij,ckj,ck,ckr->cir", whiten, d, weights, vals)  # (C, p, R)
    levels = []
    for size in _prefix_sizes(spec.poly, centre.shape[-1] - 3):
        w_g = whiten[:, :size, :size]
        beta = jnp.einsum("cji,cjr->cir", w_g, u[:, :size])
        levels.append(jnp.pad(beta, ((0, 0), (0, m.shape[-1] - size), (0, 0))))
    levels = jnp.stack(levels, axis=1)  # (C, G, p, R)
    return CellField(
        centre,
        levels[:, -1, :, 0] if squeeze else levels[:, -1],
        levels[..., 0] if squeeze else levels,
        # double precision although it is only compared with the guard: in single, rounding
        # chose the order of a query near the threshold (6e-4 of a collision term)
        whiten,
        jnp.max(jnp.where(keep, order[None, :], 0), axis=1),
    )


@functools.cache
def _prefix_sizes(poly, dim):
    """The column count of each order ``0 .. max`` (the monomials are ordered by degree)."""
    o = orders(poly, dim)
    return tuple(sum(1 for x in o if x <= g) for g in range(max(o) + 1))


def _fit_centre(weights, pts, spec):
    total = jnp.maximum(jnp.sum(weights, axis=1, keepdims=True), 1e-300)
    centre = jnp.sum(weights[..., None] * pts, axis=1) / total
    if spec.poly in EVEN_SPATIAL:
        # Even powers about a sample mean would still contain odd powers of v_z.
        centre = centre.at[:, -1].set(0.0)
    return centre


def fit(node_x, node_v, node_valid, node_val, scale, basis, own_x=None, own_valid=None, adapt=0.0):
    """:class:`CellField` of the node tables ``(C, P, .)`` (``node_val`` ``(C, P)`` or
    ``(C, P, R)``).  A pooled fit passes the widened tables
    (:func:`ensemble_device.pooled_tables`) and the cell's own ``own_x`` / ``own_valid``
    (the kernel's centre).  ``adapt`` is a floor under the basis' ``adapt<a>``."""
    spec = parse(basis)
    spec = spec._replace(adapt=max(spec.adapt, adapt))
    vals = node_val if node_val.ndim == 3 else node_val[..., None]
    pts = jnp.concatenate((node_x, node_v), axis=-1) / scale
    weights = node_valid.astype(pts.dtype)
    dim = node_x.shape[-1]
    if spec.pool:
        own = own_x / scale[:dim]
        n_own = jnp.maximum(jnp.sum(own_valid, axis=1, keepdims=True), 1)
        anchor = jnp.sum(jnp.where(own_valid[..., None], own, 0.0), axis=1) / n_own
        u = jnp.abs(pts[..., :dim] - anchor[:, None, :]) / (spec.pool + 1.0)
        weights = weights * jnp.prod(_tricube(u), axis=-1)
    centre = _fit_centre(weights, pts, spec)
    design = features(pts - centre[:, None, :], spec.poly)
    vals = jnp.where(node_valid[..., None], vals, 0.0)
    order = jnp.asarray(orders(spec.poly, dim))
    count = jnp.sum(node_valid, axis=1)
    if spec.adapt:
        cum = jnp.asarray([sum(o <= g for o in orders(spec.poly, dim)) for g in range(4)])
        allowed = jnp.sum(cum[None, :] * spec.adapt <= count[:, None], axis=1) - 1
        keep = order[None, :] <= jnp.maximum(allowed, 0)[:, None]
    else:
        keep = jnp.ones((count.shape[0], order.shape[0]), bool)
    squeeze = node_val.ndim == 2
    if spec.guard:
        return _fit_guard(design, weights, vals, keep, order, spec, squeeze, centre)
    if not spec.loo:
        beta, _, _ = _solve_masked(design, weights, vals, keep, spec.ridge)
        return CellField(centre, beta[..., 0] if squeeze else beta)
    best, best_press = None, None
    for g in range(int(max(orders(spec.poly, dim))) + 1):
        keep_g = keep & (order[None, :] <= g)
        beta, m, d = _solve_masked(design, weights, vals, keep_g, spec.ridge)
        press = _loo_press(design, weights, vals, beta, m, d)
        # an order with no more nodes than columns has h_ii -> 1: not eligible
        press = jnp.where(count > jnp.sum(keep_g, axis=1), press, jnp.inf)
        if best is None:
            best, best_press = beta, press
        else:
            better = press < best_press
            best = jnp.where(better[:, None, None], beta, best)
            best_press = jnp.where(better, press, best_press)
    return CellField(centre, best[..., 0] if squeeze else best)


def fit_split(
    node_x,
    node_v,
    node_valid,
    node_val,
    node_normal,
    normal,
    complex_,
    scale,
    basis,
    own_x=None,
    own_valid=None,
):
    """:class:`SplitField` of node tables (as :func:`fit`) with the nodes' normals
    ``node_normal (C, P, 3)`` and the cells' :func:`cell_normals`.  A pooled table's nodes
    take the side of the cell they are pooled INTO under the default rule, their own under
    ``own``.  A side holds about half the cell's nodes, so its polynomial order is capped
    at no more columns than nodes (``adapt`` floor 1: a sparse side fits a plane or its
    mean instead of an underdetermined quadratic); an empty side defers to ``both``."""
    own = {"own_x": own_x, "own_valid": own_valid}
    ahead, behind, ahead_empty, behind_empty = fit_sides(
        node_x, node_v, node_valid, node_val, node_normal, normal, scale, basis, **own
    )
    both = fit(node_x, node_v, node_valid, node_val, scale, basis, **own)
    return SplitField(ahead, behind, both, normal, complex_, ahead_empty, behind_empty)


def fit_sides(
    node_x, node_v, node_valid, node_val, node_normal, normal, scale, basis, own_x=None,
    own_valid=None,
):  # fmt: skip
    """``(ahead, behind, ahead_empty, behind_empty)`` of :func:`fit_split`."""
    if parse(basis).own:
        dot = jnp.sum(node_v * node_normal, axis=-1)
        free = jnp.all(node_normal == 0.0, axis=-1)
        ahead_side, behind_side = (dot > 0.0) | free, (dot <= 0.0) | free
    else:
        ahead_side = jnp.einsum("cpk,ck->cp", node_v, normal) > 0.0
        behind_side = ~ahead_side
    part = functools.partial(fit, node_x, node_v, node_val=node_val, scale=scale, basis=basis,
                             own_x=own_x, own_valid=own_valid)  # fmt: skip
    ahead_valid, behind_valid = node_valid & ahead_side, node_valid & behind_side
    return (
        part(node_valid=ahead_valid, adapt=1.0),
        part(node_valid=behind_valid, adapt=1.0),
        ~jnp.any(ahead_valid, axis=1),
        ~jnp.any(behind_valid, axis=1),
    )


def split_cells(normal, basis):
    """``bool[C]``: the cells whose side fits need computing.  Elsewhere (no surface normal:
    every node is ``behind``) ``behind`` is ``both`` and ``ahead`` is :func:`no_nodes`."""
    spec = parse(basis)
    if spec.own or spec.adapt < 1.0:  # the sides differ from both in every cell
        return jnp.ones(normal.shape[0], bool)
    return jnp.any(normal != 0.0, axis=1)


def no_nodes(field):
    """The :class:`CellField` that :func:`fit` gives cells without nodes, shaped as ``field``."""
    out = jax.tree.map(jnp.zeros_like, field)
    if out.whiten is None:
        return out
    eye = jnp.eye(out.whiten.shape[-1], dtype=out.whiten.dtype)
    return out._replace(whiten=jnp.broadcast_to(eye, out.whiten.shape))


def take_trace():
    """The :data:`TRACE` counts so far, ``int64[C, G]`` summed over the field sizes seen (None
    if no guard fit was evaluated), and an emptied :data:`TRACE` for the next run."""
    jax.effects_barrier()
    if not TRACE:
        return None
    counts = TRACE[max(TRACE)]
    TRACE.clear()
    return counts


def _record(counts):
    counts = jax.device_get(counts)
    total = TRACE.setdefault(counts.shape[0], 0)
    TRACE[counts.shape[0]] = total + counts


GUARD_BATCH = 32768


def _leverage(args, whiten, sizes):
    """Every order's leverage at one query: prefix sums of its whitened design squared."""
    c, f = args
    z2 = jnp.cumsum((whiten[c] @ f.astype(whiten.dtype)) ** 2)
    return z2[jnp.asarray(sizes) - 1]


def _leverage_tables(whiten, f, sizes, layout):
    """Every order's leverage at slot-aligned queries through the cell tables: ``layout =
    (ids, rank)`` (:func:`ensemble_device.cell_nodes`: the slots of each cell, each slot's
    place in its cell) puts the queries' designs in a ``(C, P, p)`` table, so each cell's
    whitening multiplies its own queries at once -- no per-query gather of a ``(p, p)``."""
    ids, rank = layout
    n_cells, per = ids.shape
    table = f.astype(whiten.dtype)[ids]  # (C, P, p)
    z2 = jnp.cumsum(jnp.einsum("cij,cpj->cpi", whiten, table) ** 2, axis=-1)
    h = z2[..., jnp.asarray(sizes) - 1]  # (C, P, G)
    return h, (n_cells, per, rank)


def _guard_level(
    field, c, f, guard, q_valid, sizes, layout=None, jac=None, slope=0.0, n_cells=None
):
    """The order ``int[Q]`` a guard fit uses at each query (design ``f (Q, p)``); ``layout``
    (slot-aligned queries, :func:`_leverage_tables`) avoids the per-query gather."""
    if layout is not None:
        h_tab, (_n_cells, per, rank) = _leverage_tables(field.whiten, f, sizes, layout)
        h = h_tab[c, jnp.clip(rank, 0, per - 1)]  # back to the queries
    else:
        # batched: one gathered (p, p) whitening per query (576 floats for cubicv in 2-D)
        h = jax.lax.map(
            functools.partial(_leverage, whiten=field.whiten, sizes=sizes),
            (c, f),
            batch_size=GUARD_BATCH,
        )  # (Q, G)
    levels = jnp.arange(h.shape[1])
    if slope:
        # In scaled coordinates D is the feature Jacobian. For each nested
        # order, ||L^-1 D||_F² bounds the total gradient variance for unit
        # independent node noise (weights <= 1, nonnegative ridge). A small
        # value leverage alone cannot detect a poorly identified derivative.
        # Use the same order for all components and all target columns.
        wd = field.whiten[c] @ jac.astype(field.whiten.dtype)
        energy = jnp.sum(wd * wd, axis=-1)
        gains = jnp.stack([energy[:, :p].sum(1) for p in sizes], axis=1)
        h = jnp.where(gains <= slope, h, jnp.inf)
    ok = ((h <= guard) & (levels[None, :] <= field.top[c][:, None])) | (levels[None, :] == 0)
    level = jnp.max(jnp.where(ok, levels[None, :], 0), axis=1)
    if TRACE is not None:
        hit = jax.nn.one_hot(level, h.shape[1], dtype=jnp.int64) * q_valid[:, None]
        rows = field.centre.shape[0] if n_cells is None else n_cells  # a split field: 3 C
        counts = jax.ops.segment_sum(hit, c % rows, num_segments=rows)
        jax.debug.callback(_record, counts)
    return level


def evaluate(
    field, c, q_x, q_v, scale, basis, gradients=False, q_normal=None, q_valid=None, layout=None
):  # fmt: skip
    """The fitted value at ``Q`` queries in cells ``c`` -- ``f64[Q]`` (``f64[Q, R]`` for a
    field fitted to value columns) -- and with ``gradients`` its ``(grad_x, grad_v)`` per
    unscaled coordinate (``f64[Q, D]``, ``f64[Q, 3]``, trailing ``R`` likewise).  A
    :class:`SplitField` (or its :class:`StackedSplit`) needs the queries' own surface normals
    ``q_normal (Q, 3)`` (zero rows: no surface near, the ``both`` field); each query evaluates
    the one of the three polynomials it takes.  ``q_valid bool[Q]`` only masks a ``guard``
    fit's :data:`TRACE` counts (dead slots' sentinel queries).  ``layout = (ids, rank)``
    declares the queries slot-aligned (query ``i`` belongs to slot ``i`` of cell ``c[i]``,
    rank ``rank[i]``): an unsplit ``guard`` fit then forms its leverages per cell
    (:func:`_leverage_tables`), the same numbers without the per-query gather.  A split field
    gathers per query: its tables would be ``(C, P)`` wide, ``P`` the fullest cell."""
    if isinstance(field, SplitField):
        field = stack(field)
    spec = parse(basis)
    n_cells = None
    if isinstance(field, StackedSplit):
        near = jnp.any(q_normal != 0.0, axis=1)
        side_normal = q_normal.astype(q_v.dtype) if spec.own else field.normal[c]
        ahead = jnp.sum(q_v * side_normal, axis=1) > 0.0
        empty = jnp.where(ahead, field.ahead_empty[c], field.behind_empty[c])
        use_sided = near & ~empty
        if spec.both:
            use_sided = use_sided & ~field.complex[c]
        part = jnp.where(use_sided, jnp.where(ahead, 0, 1), 2)
        n_cells = field.normal.shape[0]
        c = c + part * n_cells
        field = field.parts
        layout = None  # the queries' rows are no longer their slots' cells
    q = jnp.concatenate((q_x, q_v), axis=-1) / scale
    o = q - field.centre[c]
    jac = None
    if gradients or spec.slope:
        jac = jax.vmap(jax.jacfwd(functools.partial(features, poly=spec.poly)))(o)
    if spec.guard:
        f = features(o, spec.poly)
        valid = jnp.ones(c.shape, bool) if q_valid is None else q_valid
        level = _guard_level(
            field,
            c,
            f,
            spec.guard,
            valid,
            _prefix_sizes(spec.poly, q_x.shape[-1]),
            layout,
            **({"jac": jac, "slope": spec.slope} if spec.slope else {}),
            **({} if n_cells is None else {"n_cells": n_cells}),
        )
        # only the chosen order's coefficients: (C, G, ...) flattened to (C G, ...)
        flat = field.levels.reshape((-1, *field.levels.shape[2:]))
        beta = flat[c * field.levels.shape[1] + level]
    else:
        beta = field.beta[c]  # (Q, p[, R])
    squeeze = beta.ndim == 2
    beta = beta[..., None] if squeeze else beta
    value = jnp.einsum("qi,qir->qr", features(o, spec.poly), beta)
    value = value[:, 0] if squeeze else value
    if not gradients:
        return value
    grad = jnp.einsum("qin,qir->qnr", jac, beta) / scale[None, :, None]
    grad = grad[..., 0] if squeeze else grad
    dim = q_x.shape[-1]
    return value, grad[:, :dim], grad[:, dim:]


def _pick(side, a, b):
    return jnp.where(side.reshape(side.shape + (1,) * (a.ndim - 1)), a, b)
