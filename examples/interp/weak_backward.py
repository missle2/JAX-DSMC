"""Main's virtual pull-back with the collision increments of :mod:`weak_ops`.

    with weak_backward.use(Method(...)):      # replaces ensemble_device._substep while tracing
        ensemble_device.backward_virtual(...)

Main's files are not edited: ``backward_virtual`` looks ``_substep`` up in its module when it is
traced, and :func:`use` swaps it and clears the compiled versions on entry and exit.  The fit, its
nodes, the staged velocities, the wall map, the reference and all outputs stay main's.

Every substep adds ``lam += (dt / S) L* Lam`` and then moves the values of particles whose
velocity changed.  :class:`Method` chooses how:

* ``pairs="sampled"``: main's virtual partners in every cell;
* ``pairs="exact"``: all partners, all angles, in closed form, for the plain polynomial of cells
  without a surface; cells with one use ``near``;
* ``near="cap"``: closed form for the two polynomials ahead / behind the surface;
  ``near="sampled"``: main's sampled increments there; ``near="both"``: the unsplit polynomial;
* ``shared``: sampled pairs are used by both members, all members of a cell take the partner the
  same number of places on in its list, the passes take different ones, and the deflections are
  stratified over the passes; ``False``: main's independent draws, used by one member;
* ``guard``: per particle, the highest degree whose increment has a leverage (variance per unit
  node noise and per collision squared) below this; 0: the cell's degree;
* ``steps="strang"``: half the increment on the nodes after the substep's collisions, the move of
  the values, half on the nodes before them (second order in the substep) instead of main's
  ``"euler"``; ``"heun"``: Euler with a second evaluation;
* ``reset``: a particle that collided takes the field's value instead of carrying the difference
  between its own value and the field's (the residual) to the new velocity;
* ``ensemble``: every fit uses the particles of all runs of a ``vmap`` axis, the collisions and
  the carried values stay each run's own (the limit without fit noise);
* ``rate``: ``Fnum dt / V`` per cell: the expected attempts instead of the realised count.
"""

from __future__ import annotations

import contextlib
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from examples.interp import weak_ops, weak_pool
from jax_dsmc import cell_fit, ensemble_device
from jax_dsmc.collide.vss import collision_rate
from jax_dsmc.mesh import flight

MAIN_SUBSTEP = ensemble_device._substep


class Method(NamedTuple):
    pairs: str = "exact"
    near: str = "cap"
    shared: bool = True
    guard: float = 8.0
    steps: str = "euler"
    reset: bool = False
    rate: float = 0.0
    table: int = 1 << 20
    """entries of the pair tables formed at once (a sixteenth of it next to a surface)"""
    dilate: int = 2
    """with a reference: cells this close to one with a surface count as next to it"""
    ensemble: str = ""
    """name of a ``vmap`` axis over independent runs: every fit pools their particles"""


EXACT = Method()


@contextlib.contextmanager
def use(method):
    """Trace ``backward_virtual`` with ``method`` inside the block (``None``: main)."""
    if method is not None:
        ensemble_device._substep = functools.partial(substep, method=method)
    ensemble_device.backward_virtual.clear_cache()
    try:
        yield
    finally:
        ensemble_device._substep = MAIN_SUBSTEP
        ensemble_device.backward_virtual.clear_cache()


class Cells(NamedTuple):
    """One substep's collision data by cell."""

    ids: jax.Array
    valid: jax.Array
    x: jax.Array  # f64[C, P, D]
    v: jax.Array  # f64[C, P, 3]
    per_pair: jax.Array  # f64[C]: the factor of q in a pair's weight in the substep


def _polynomials(field):
    """``(CellField of the unsplit fits, StackedSplit or None)`` under any wrapping."""
    if isinstance(field, ensemble_device._ResidualField):
        field = field.field
    if isinstance(field, ensemble_device._Hybrid):
        field = field.split
    if isinstance(field, cell_fit.StackedSplit):
        n = field.normal.shape[0]
        return jax.tree.map(functools.partial(_rows, start=2 * n, stop=3 * n), field.parts), field
    return field, None


def _rows(a, start, stop):
    return a[start:stop]


def _levels(poly_field):
    """``f64[C, G, p, R]`` every degree's coefficients and whether columns were added."""
    lev = poly_field.levels
    if lev is None:
        lev = poly_field.beta[:, None]
        return (lev[..., None], True) if poly_field.beta.ndim == 2 else (lev, False)
    return (lev[..., None], True) if lev.ndim == 3 else (lev, False)


def _pair_rates(cells, sp):
    """``f64[C, P, P]``: the expected collisions of each pair in the substep, 0 for itself."""
    v = cells.v
    q = collision_rate(v[:, :, None], v[:, None], 0, 0, sp)
    pair = cells.valid[:, :, None] & cells.valid[:, None] & ~jnp.eye(v.shape[1], dtype=bool)
    return jnp.where(pair, q, 0.0) * cells.per_pair[:, None, None]


def _choose(rows, whiten, top, sizes, rate, guard):
    """Per particle, the highest degree whose increment per collision has a leverage below
    ``guard`` (degrees 0 and 1 have none)."""
    z2 = jnp.cumsum(jnp.einsum("cij,cpj->cpi", whiten, rows) ** 2, axis=-1)
    h = z2[..., jnp.asarray(sizes) - 1] / jnp.maximum(rate, 1e-300)[..., None] ** 2
    degree = jnp.arange(len(sizes))
    ok = (degree <= top[:, None, None]) & ((h <= guard) | (degree < 2))
    return jnp.max(jnp.where(ok, degree, 0), axis=-1)


def _bulk(args, scale, basis, sp, guard):
    """Closed-form increments ``f64[C, P, R]`` of a batch of cells without a surface."""
    cells, centre, levels, whiten, top = args
    dim = cells.x.shape[-1]
    poly = cell_fit.parse(basis).poly
    o = jnp.where(cells.valid[..., None], cells.v / scale[dim:] - centre[:, None, dim:], 0.0)
    w = _pair_rates(cells, sp)
    rows = weak_ops.increment_rows(o, w, weak_ops.kappa(sp.alpha[0, 0]), poly, dim)
    if not guard or levels.shape[1] == 1:
        return jnp.einsum("cpk,ckr->cpr", rows, levels[:, -1])
    sizes = cell_fit._prefix_sizes(poly, dim)
    level = _choose(rows, whiten, top, sizes, jnp.sum(w, axis=-1), guard)
    every = jnp.einsum("cpk,cgkr->cpgr", rows, levels)
    return jnp.take_along_axis(every, level[..., None, None], axis=2)[:, :, 0]


def _part(centre, beta, dim, poly):
    """A cell's polynomial for :func:`weak_ops.split_gain`, with room for the two pair axes."""
    out = (centre[dim:], beta[0], *weak_ops.tensors(beta, poly, dim))
    return jax.tree.map(functools.partial(jnp.asarray), out)


def _position(beta, centre, x, dim, poly):
    """The position part of a cell polynomial at ``x`` (scaled), without the intercept."""
    o = jnp.concatenate((x - centre[:dim], jnp.zeros((x.shape[0], 3))), axis=1)
    return cell_fit.features(o, poly) @ beta - beta[0]


def _near_column(beta_a, beta_b, centre_a, centre_b, normal, x, v, w, dim, poly):
    """One column's increments in one cell next to a surface, isotropic scattering."""
    chi_a, chi_b = (_position(b, c, x, dim, poly) for b, c in ((beta_a, centre_a),
                                                               (beta_b, centre_b)))  # fmt: skip
    z = jnp.concatenate((x, v), axis=1)
    here = jnp.where(
        v @ normal > 0.0, cell_fit.features(z - centre_a, poly) @ beta_a,
        cell_fit.features(z - centre_b, poly) @ beta_b,
    )  # fmt: skip
    gain = weak_ops.split_gain(
        v[:, None], v[None], normal, _part(centre_a, beta_a, dim, poly),
        _part(centre_b, beta_b, dim, poly), (chi_a[:, None] + chi_a, chi_b[:, None] + chi_b),
    )  # fmt: skip
    return jnp.sum(w * (gain - here[:, None] - here), axis=1)


def _near(args, scale, basis, sp):
    """Closed-form increments ``f64[C, P, R]`` of a batch of cells next to a surface."""
    cells, normal, centres, betas = args
    dim, poly = cells.x.shape[-1], cell_fit.parse(basis).poly
    w = _pair_rates(cells, sp)
    column = jax.vmap(_near_column, in_axes=(1, 1, *([None] * 8)), out_axes=1)
    run = jax.vmap(column, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None, None))
    x, v = cells.x / scale[:dim], cells.v / scale[dim:]
    out = run(betas[0], betas[1], centres[0], centres[1], normal, x, v, w, dim, poly)
    return jnp.where(cells.valid[..., None], out, 0.0)


def _by_width(body, args, count, need, pairs):
    """``body`` over the cells with ``need``, zeros elsewhere.  The leading axes of ``args`` are
    cells; :class:`Cells` tables hold a cell's particles first, so a cell with ``n`` of them runs
    in the narrowest of the widths P, P/2, P/4, ... that holds them, ``pairs`` table entries at a
    time.  Shapes are static, the number of passes follows the gas."""
    n_cells, full = args[0].valid.shape
    order = jnp.argsort(jnp.where(need, -count, 1), stable=True)
    widths = [full]
    while widths[-1] > 8:
        widths.append(-(-widths[-1] // 2))
    above = [jnp.sum(need & (count > w), dtype=jnp.int32) for w in widths[1:]]
    starts, ends = (0, *above), (*above, jnp.sum(need, dtype=jnp.int32))
    probe = jax.eval_shape(body, _narrow(args, slice(0, 1), full))
    out = jnp.zeros((n_cells, full, probe.shape[-1]))
    for width, start, end in zip(widths, starts, ends, strict=True):
        batch = min(n_cells, max(1, pairs // width**2))
        step = functools.partial(_one_batch, body=body, args=args, order=order, start=start,
                                 end=end, batch=batch, width=width)  # fmt: skip
        out = lax.fori_loop(0, (end - start + batch - 1) // batch, step, out)
    return out


def _narrow(args, rows, width):
    """The cells ``rows`` of the arguments, particle tables cut to ``width`` places."""
    cells = args[0]
    cells = Cells(cells.ids[rows, :width], cells.valid[rows, :width], cells.x[rows, :width],
                  cells.v[rows, :width], cells.per_pair[rows])  # fmt: skip
    return (cells, *jax.tree.map(functools.partial(_take, rows=rows), args[1:]))


def _take(a, rows):
    return a[rows]


def _one_batch(i, out, body, args, order, start, end, batch, width):
    place = start + i * batch + jnp.arange(batch)
    n = order.shape[0]
    rows = order[jnp.minimum(place, n - 1)]
    res = body(_narrow(args, rows, width))
    return out.at[jnp.where(place < end, rows, n), :width].set(res, mode="drop")


def _sides(stacked, both, c_axis):
    """``(centres, betas)`` of the ahead and behind fits; an empty or complex cell's side is
    the unsplit fit."""
    n = stacked.normal.shape[0]
    centres, betas = [], []
    levels, _ = _levels(stacked.parts)
    empty = (stacked.ahead_empty, stacked.behind_empty)
    for k in range(2):
        swap = empty[k] | stacked.complex
        centres.append(jnp.where(swap[:, None], both.centre, stacked.parts.centre[k * n :][:n]))
        own = levels[k * n :][:n, -1]
        betas.append(jnp.where(swap[:, None, None], c_axis[:, -1], own))
    return tuple(centres), tuple(betas)


def near_cells(stacked, n, grid, method, reference):
    """``bool[C]``: a surface within a cell width of some particle, or within reach of the
    reference (which no polynomial holds)."""
    if stacked is None:
        return jnp.zeros(n, bool)
    near = jnp.any(stacked.normal != 0.0, axis=1)
    if reference is None or not method.dilate:
        return near
    block, exists = ensemble_device.grid_neighbourhood(grid, method.dilate)
    return jnp.any(near[block] & exists, axis=1)


def closed_form(field, cells, near, scale, basis, sp, method):
    """Closed-form increments ``f64[C, P, R]``; 0 in the ``near`` cells left to the sampler."""
    both, stacked = _polynomials(field)
    levels, _ = _levels(both)
    n = cells.valid.shape[0]
    some = jnp.sum(cells.valid, axis=1) >= 2
    whiten = both.whiten if both.whiten is not None else jnp.zeros((n, 1, 1))
    top = both.top if both.top is not None else jnp.zeros(n, jnp.int32)
    body = functools.partial(_bulk, scale=scale, basis=basis, sp=sp, guard=method.guard)
    plain = some if method.near == "both" else some & ~near
    count = jnp.sum(cells.valid, axis=1)
    out = _by_width(body, (cells, both.centre, levels, whiten, top), count, plain, method.table)
    if stacked is not None and method.near == "cap":
        centres, betas = _sides(stacked, both, levels)
        body = functools.partial(_near, scale=scale, basis=basis, sp=sp)
        args = (cells, stacked.normal, centres, betas)
        sided = _by_width(body, args, count, some & near, method.table // 16)
        out = jnp.where(near[:, None, None], sided, out)
    return out


def _to_slots(table, cells, n, squeeze):
    target = jnp.where(cells.valid, cells.ids, n)
    out = jnp.zeros((n, table.shape[-1])).at[target].set(table, mode="drop")
    return out[:, 0] if squeeze else out


def _where_slots(by_slot, c):
    """``(pass -> slots, number of passes)`` over the slots ``by_slot``, a chunk at a time."""
    n, chunk = by_slot.shape[0], min(c["chunk"], by_slot.shape[0])
    order, count = jnp.argsort(~by_slot, stable=True), jnp.sum(by_slot, dtype=jnp.int32)
    part = functools.partial(_rows_of, order=order, n=n, chunk=chunk, count=count)
    return part, (count + chunk - 1) // chunk


def _ask_where(key, field, v, by_slot, like, c):
    """Field values at velocity ``v`` of the slots ``by_slot``, 0 elsewhere."""
    part, passes = _where_slots(by_slot, c)
    body = functools.partial(_node_pass, part=part, key=key, field=field, v=v, c=c)
    return lax.fori_loop(0, passes, body, jnp.zeros_like(like))


def _sampled(key, field, v_nodes, by_slot, share, like, c, shared):
    """Main's virtual partners (its kernel, angles and queries) for the slots ``by_slot``."""
    k_node, k_pass, k_start = jax.random.split(key, 3)
    start = jax.random.uniform(k_start, c["count"].shape)
    f_node = _ask_where(k_node, field, v_nodes, by_slot, like, c)
    part, passes = _where_slots(by_slot, c)
    body = functools.partial(_sampled_pass, part=part, key=k_pass, field=field, v=v_nodes,
                             f_node=f_node, share=share, c=c, shared=shared, start=start)  # fmt: skip
    return lax.fori_loop(0, passes, body, jnp.zeros_like(like))


def _rows_of(i, order, n, chunk, count):
    """``(slots to compute, slots to write)`` of pass ``i``; past the end the write is dropped."""
    place = i * chunk + jnp.arange(chunk)
    rows = order[jnp.minimum(place, n - 1)]
    return rows, jnp.where(place < count, rows, n)


def _ask_rows(key, rows, v, at, field, c):
    """Field values at the positions of the slots ``at`` (in the cells of ``rows``) and ``v``."""
    normals = None if c["normals"] is None else c["normals"][at]
    dist = c["dist"]
    dist = dist if dist is None or dist.shape[0] == 1 else dist[at]
    return ensemble_device.mapped_query(field, c["cell"][rows], c["x"][at], v, normals, c["scale"],
                                        c["k"], c["basis"], c["chunk"], None, dist, c["hit"], key)  # fmt: skip


def _node_pass(i, out, part, key, field, v, c):
    rows, target = part(i)
    value = _ask_rows(jax.random.fold_in(key, i), rows, v[rows], rows, field, c)
    return out.at[target].set(value, mode="drop")


def _sampled_pass(i, out, part, key, field, v, f_node, share, c, shared, start):
    rows, target = part(i)
    m, n = rows.shape[0], out.shape[0]
    args = {"rows": rows, "field": field, "v": v, "f_node": f_node, "c": c}
    passes = jnp.arange(c["partners"])
    if not shared:
        keys = jax.random.split(jax.random.fold_in(key, i), c["partners"])
        body = functools.partial(_own_partner, **args)
        total = lax.scan(body, jnp.zeros((m, *out.shape[1:])), keys)[0]
        return out.at[target].set(share * total, mode="drop")
    # both members of a pair take its increment: the rows' partners may lie in another pass
    chi = jax.random.uniform(jax.random.fold_in(key, 2 * i), (m,))
    eps = jax.random.split(jax.random.fold_in(key, 2 * i + 1), c["partners"])
    body = functools.partial(_shared_partner, chi=chi, start=start, target=target, **args)
    total = lax.scan(body, jnp.zeros((n + 1, *out.shape[1:])), (passes, eps))[0]
    return out + share * total[:n]


def _own_partner(total, key, rows, field, v, f_node, c):
    """:func:`ensemble_device._partner_pass` on the slots ``rows``: an independent partner."""
    k = jax.random.split(key, 4)
    count = c["count"][jnp.minimum(c["cell"][rows], c["count"].shape[0] - 1)]
    step = 1 + jax.random.randint(k[0], rows.shape, 0, jnp.maximum(count - 1, 1))
    u = jax.random.uniform(k[1], (2, rows.shape[0]))
    _, value = _pair_increment(k[2], rows, step, u, field, v, f_node, c)
    return total + value, None


def _shared_partner(total, xs, chi, start, rows, target, field, v, f_node, c):
    """Pass ``p`` of ``K``: one shift along the cell's list for all its members, at the fraction
    ``p / K + start`` (mod 1) of 1 .. n - 1, so the passes use different partners and every
    particle is a partner once per pass; the deflection's uniform is ``p / K + chi`` (mod 1).
    Given the pass, partner and deflection are uniform and independent."""
    p, key = xs
    many = c["partners"]
    cell = jnp.minimum(c["cell"][rows], c["count"].shape[0] - 1)
    others = jnp.maximum(c["count"][cell] - 1, 1)
    step = 1 + jnp.floor((p / many + start[cell]) % 1.0 * others).astype(jnp.int32)
    k_eps, k_hit = jax.random.split(key)
    u = jnp.stack(((p / many + chi) % 1.0, jax.random.uniform(k_eps, chi.shape)))
    j, value = _pair_increment(k_hit, rows, step, u, field, v, f_node, c)
    n = total.shape[0] - 1
    value = 0.5 * value
    return total.at[target].add(value).at[jnp.where(target < n, j, n)].add(value), None


def _pair_increment(key, rows, step, u, field, v, f_node, c):
    """``(partner, weight x four values)`` of each slot with the member ``step`` places on."""
    cell = jnp.minimum(c["cell"][rows], c["count"].shape[0] - 1)
    j = c["ids"][cell, (c["rank"][rows] + step) % jnp.maximum(c["count"][cell], 1)]
    kernel = jax.vmap(functools.partial(ensemble_device._pair_kernel, sp=c["sp"]))
    q, vi, vj = kernel(v[rows], v[j], u[0], u[1])
    k = jax.random.split(key)
    four = (_ask_rows(k[0], rows, vi, rows, field, c) + _ask_rows(k[1], rows, vj, j, field, c)
            - f_node[rows] - f_node[j])  # fmt: skip
    return j, ensemble_device._per_slot(c["weight"][rows] * q, four) * four


def _fit(lam, v_nodes, c, method):
    """The field of the values ``lam`` on ``v_nodes`` and the node tables it was made from."""
    fit_valid = ensemble_device._unmapped_nodes(
        c["valid"], c["ids"], c["x"], v_nodes, c["normals"], c["dist"], c["hit"])  # fmt: skip
    tables = (c["x"][c["ids"]], v_nodes[c["ids"]], fit_valid, lam[c["ids"]])
    if not method.ensemble:
        return ensemble_device._field(
            tables, c["scale"], c["basis"], c["grid"], c["split"], c["fallback"], c["reference"],
            (c["x"], v_nodes, c["alive"], c["ids"])), tables  # fmt: skip
    if c["fallback"]:
        raise ValueError("pooled runs have no per-query fallback: use a basis with ':both'")
    pooled = functools.partial(weak_pool.field, scale=c["scale"], basis=c["basis"],
                               split=c["split"], live=c["valid"], axis=method.ensemble)  # fmt: skip
    if c["reference"] is None:
        return pooled(tables), tables
    ref = c["reference"].fit(tables, c["scale"], c["split"])
    if isinstance(ref, flight.Flight):
        known = ref.slot_nodes(c["x"], v_nodes, c["alive"], c["ids"], fit_valid)
    else:
        known = ref(tables[0], tables[1])
    return ensemble_device._ResidualField(
        pooled((*tables[:3], tables[3] - known)), ref,
        getattr(c["reference"], "zero_after_hit", False)), tables  # fmt: skip


def _ask(field, key, v, c):
    """Every slot's field value at velocity ``v`` under the wall map."""
    return ensemble_device.mapped_query(
        field, c["cell"], c["x"], v, c["normals"], c["scale"], c["k"], c["basis"],
        c["chunk"], (c["ids"], c["rank"]), c["dist"], c["hit"], key)  # fmt: skip


def _increment(lam, key, v_nodes, share, common, method):
    """``share`` of the substep's collision increment of the values ``lam`` on ``v_nodes``."""
    c = common
    field, tables = _fit(lam, v_nodes, c, method)
    near = jnp.ones(c["count"].shape[0], bool)
    delta = jnp.zeros_like(lam)
    if method.pairs == "exact":
        near = near_cells(_polynomials(field)[1], near.shape[0], c["grid"], method, c["reference"])
        rate = c["pair_factor"] * share / jnp.maximum(c["count"] - 1, 1)
        cells = Cells(c["ids"], c["valid"], tables[0], tables[1], rate)
        table = closed_form(field, cells, near, c["scale"], c["basis"], c["sp"], method)
        delta = _to_slots(table, cells, lam.shape[0], lam.ndim == 1)
    if method.pairs == "sampled" or method.near == "sampled":
        by_slot = near[jnp.minimum(c["cell"], near.shape[0] - 1)] & c["alive"]
        sampled = _sampled(key, field, v_nodes, by_slot, share, lam, c, method.shared)
        delta = jnp.where(ensemble_device._per_slot(by_slot, delta), sampled, delta)
    return jnp.where(ensemble_device._per_slot(c["alive"], delta), delta, 0.0)


def _move(lam, key, v_prev, v_nodes, common, method):
    """The values of particles whose velocity changed: main's ``+ Lam(before) - Lam(after)``, or
    with ``reset`` just ``Lam(before)``."""
    c = common
    moved = c["alive"] & jnp.any(v_prev != v_nodes, axis=1)
    field, _ = _fit(lam, v_nodes, c, method)
    k_prev, k_here = jax.random.split(key)
    new = _ask_where(k_prev, field, v_prev, moved, lam, c)
    if not method.reset:
        new = lam + new - _ask_where(k_here, field, v_nodes, moved, lam, c)
    return jnp.where(ensemble_device._per_slot(moved, lam), new, lam)


def substep(
    carry, xs, x, ids, valid, cell, rank, count, weight, alive, sp, scale, k, basis, chunk,
    partners, pair_score, normals, grid, split, fallback, dist=None, hit=None, reference=None,
    method=EXACT,
):  # fmt: skip
    """:func:`ensemble_device._substep` with ``method``'s increments (same arguments, same
    returns; the kernel-parameter term is not formed: use ``collision_out``)."""
    lam, key = carry
    v_nodes, v_prev = xs
    key, k_one, k_two, k_move = jax.random.split(key, 4)
    # main's weight is 2 n_att / (N Sigma K S) for each of K partners
    in_cell = jnp.max(jnp.where(valid, (weight * partners)[ids], 0.0), axis=1)
    if method.rate:  # expected attempts: N (N - 1) Sigma rate / 2 -> the pair factor is the rate
        in_cell = jnp.where(count >= 2, method.rate * (count - 1), 0.0)
    common = {
        "x": x, "ids": ids, "valid": valid, "cell": cell, "rank": rank, "count": count,
        "weight": weight, "alive": alive, "sp": sp, "scale": scale, "k": k, "basis": basis,
        "chunk": chunk, "partners": partners, "pair_score": pair_score, "normals": normals,
        "grid": grid, "split": split, "fallback": fallback, "dist": dist, "hit": hit,
        "reference": reference, "pair_factor": in_cell,
    }  # fmt: skip
    if method.steps == "strang":
        first = _increment(lam, k_one, v_nodes, 0.5, common, method)
        lam = _move(lam + first, k_move, v_prev, v_nodes, common, method)
        second = _increment(lam, k_two, v_prev, 0.5, common, method)
        delta = first + second
        lam = lam + second
    else:
        delta = _increment(lam, k_one, v_nodes, 1.0, common, method)
        if method.steps == "heun":
            again = _increment(lam + delta, k_two, v_nodes, 1.0, common, method)
            delta = 0.5 * (delta + again)
        lam = _move(lam + delta, k_move, v_prev, v_nodes, common, method)
    return (lam, key), (jnp.zeros(lam.shape[1:]), delta)
