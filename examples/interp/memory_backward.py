"""The studied changes inside main's real backward, without editing main's files (interp-memory).

Two changes, each optional, both installed by replacing module functions for the duration of a call:

* ``reset``: ``ensemble_device._boundary_move`` gives a particle whose velocity changed the field's
  value before the collision, instead of adding the field's change to what it carries;
* ``gamma > 0``: the collision fit is made on the residual of a polynomial fitted to the sums of
  the last ~1 / (1 - gamma) steps (:mod:`examples.interp.memory_fields`), one per cell and side.
  ``now`` is then the basis of the residual fit; the memory takes the basis of the call.

:func:`backward_virtual` has main's signature and outputs.  :func:`installed` puts it in the place of
``ensemble_device.backward_virtual``, so any driver can be run with it:

    with installed(Setting(reset=True, gamma=0.9)):
        reference_gate.main()

The memory is a per-cell function subtracted after main's own reference (flight), before the fit,
and restored at every query, so the hit map, the flight reference, several value columns and the
collision outputs work as before.  Not supported: ``pool`` bases and the per-query fallback.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from jax_dsmc import cell_fit
from jax_dsmc import ensemble_device as ed
from jax_dsmc.ensemble_backward import step_v_post

LIN = "cell:lin:adapt1.5:guard32:align0.9:both"
MEAN = "cell:mean:adapt1.5:guard32:align0.9:both"


@dataclasses.dataclass(frozen=True)
class Setting:
    reset: bool = True
    gamma: float = 0.0
    now: str = LIN


class Sums(NamedTuple):
    """Normal equations per part (ahead, behind, both) and cell."""

    a: jax.Array  # (3, C, p, p)
    b: jax.Array  # (3, C, p, R)
    count: jax.Array  # (3, C)
    centre: jax.Array  # (C, D + 3), scaled
    normal: jax.Array  # (C, 3)
    known: jax.Array  # bool[C]


class Polynomial(NamedTuple):
    """The memory as main's reference: a function of slot-aligned ``(N, .)`` or tabled
    ``(C, P, .)`` states.  A state belongs to its slot's cell, also behind the wall."""

    field: cell_fit.StackedSplit
    cell: jax.Array
    scale: jax.Array
    basis: str
    squeeze: bool

    def __call__(self, x, v):
        shape = x.shape[:-1]
        c = jnp.arange(shape[0])[:, None] if len(shape) == 2 else self.cell
        c = jnp.broadcast_to(c, shape).ravel()
        n_cells = self.field.normal.shape[0]
        safe = jnp.minimum(c, n_cells - 1)
        value = cell_fit.evaluate(
            self.field, safe, x.reshape(-1, x.shape[-1]), v.reshape(-1, 3), self.scale,
            self.basis, q_normal=self.field.normal[safe], q_valid=c < n_cells,
        )  # fmt: skip
        value = jnp.where((c < n_cells)[:, None], value, 0.0).reshape(*shape, -1)
        return value[..., 0] if self.squeeze else value


# what the replaced module functions read while a backward is traced
_ACTIVE = {"setting": None, "memory": None, "capture": None}
_MAIN = {name: getattr(ed, name) for name in ("_field", "backward_virtual")}
_MAIN_QUERY = ed._query
_SCAN = lax.scan


def _field(tables, scale, basis, grid, split=None, fallback=0, reference=None, slots=None,
           need=None):  # fmt: skip
    """``ensemble_device._field``; the innermost call (no reference left) subtracts the memory."""
    if reference is not None:
        return _MAIN["_field"](
            tables, scale, basis, grid, split, fallback, reference, slots, need
        )  # recurses into this function with the residual
    if _ACTIVE["capture"] is not None:
        _ACTIVE["capture"].append(tables)
        return None
    memory = _ACTIVE["memory"]
    if memory is None:
        return _MAIN["_field"](tables, scale, basis, grid, split, fallback, None, slots, need)
    x, v, valid, value = tables
    rest = (x, v, valid, value - memory(x, v))
    basis = _ACTIVE["setting"].now
    inner = _MAIN["_field"](rest, scale, basis, grid, split, fallback, None, slots, need)
    return ed._ResidualField(inner, Rebased(memory, basis), False)


class Rebased(NamedTuple):
    """The memory together with the basis of the residual fit it belongs to."""

    memory: Polynomial
    now: str

    def __call__(self, x, v):
        return self.memory(x, v)


def _query(field, cell, q_x, q_v, q_normal, scale, k, basis, chunk, layout=None):
    """``ensemble_device._query``; a residual over the memory is evaluated in its own basis."""
    if isinstance(field, ed._ResidualField) and isinstance(field.reference, Rebased):
        now = field.reference.now
        rest = _MAIN_QUERY(field.field, cell, q_x, q_v, q_normal, scale, k, now, chunk, layout)
        return rest + field.reference(q_x, q_v)
    return _MAIN_QUERY(field, cell, q_x, q_v, q_normal, scale, k, basis, chunk, layout)


def _boundary_move(
    lam, x, v_prev, v_nodes, ids, valid, cell, rank, moved, normals, scale, k, basis, chunk,
    grid, split, fallback, dist=None, hit=None, key=None, reference=None,
):  # fmt: skip
    """Main's boundary move without the particle's old residual: ``lam = field(v_prev)``."""
    fit_valid = ed._unmapped_nodes(valid, ids, x, v_nodes, normals, dist, hit)
    tables = (x[ids], v_nodes[ids], fit_valid, lam[ids])
    slots = (x, v_nodes, cell < valid.shape[0], ids)
    n_cells = valid.shape[0]
    need = jnp.zeros(n_cells + 1, bool).at[cell].max(moved)[:n_cells]
    field = ed._field(tables, scale, basis, grid, split, fallback, reference, slots, need)
    k_prev = None if key is None else jax.random.split(key)[0]
    before = ed.mapped_query(field, cell, x, v_prev, normals, scale, k, basis, chunk, (ids, rank),
                             dist, hit, k_prev)  # fmt: skip
    return jnp.where(ed._per_slot(moved, lam), before, lam)


# ---- the memory ---------------------------------------------------------------------------------
def empty_sums(cells, dim, p, columns):
    return Sums(
        jnp.zeros((3, cells, p, p)), jnp.zeros((3, cells, p, columns)), jnp.zeros((3, cells)),
        jnp.zeros((cells, dim + 3)), jnp.zeros((cells, 3)), jnp.zeros(cells, bool),
    )  # fmt: skip


def add_tables(old, tables, normal, scale, poly, gamma):
    """``gamma old`` plus the nodes of the tables ``(x, v, valid, value)``."""
    x, v, valid, value = tables
    value = value if value.ndim == 3 else value[..., None]
    z = jnp.concatenate((x, v), -1) / scale
    n = jnp.maximum(valid.sum(1), 1)[:, None]
    mean = jnp.sum(jnp.where(valid[..., None], z, 0.0), 1) / n
    centre = jnp.where(old.known[:, None], old.centre, mean)
    normal = jnp.where(jnp.any(old.normal != 0, 1, keepdims=True), old.normal, normal)
    design = cell_fit.features(z - centre[:, None], poly)
    ahead = jnp.einsum("cpk,ck->cp", v, normal) > 0
    a, b, count = [], [], []
    for side in (ahead, ~ahead, jnp.ones_like(ahead)):
        d = jnp.where((side & valid)[..., None], design, 0.0)
        a.append(jnp.einsum("cpi,cpj->cij", d, d))
        b.append(jnp.einsum("cpi,cpr->cir", d, jnp.where(valid[..., None], value, 0.0)))
        count.append(jnp.sum(side & valid, 1).astype(float))
    return Sums(gamma * old.a + jnp.stack(a), gamma * old.b + jnp.stack(b),
                gamma * old.count + jnp.stack(count), centre, normal,
                old.known | jnp.any(valid, 1))  # fmt: skip


def solve(a, b, count, centre, spec):
    """The guarded fit of one part (:func:`cell_fit._fit_guard` from sums)."""
    dim, poly = centre.shape[-1] - 3, spec.poly
    order = jnp.asarray(cell_fit.orders(poly, dim))
    sizes = cell_fit._prefix_sizes(poly, dim)
    p, eye = a.shape[-1], jnp.eye(a.shape[-1])
    allowed = jnp.sum(jnp.asarray(sizes)[None] * spec.adapt <= count[:, None], 1) - 1
    top = jnp.clip(allowed, 0, len(sizes) - 1)
    keep = (order[None] <= top[:, None]) & (count > 0)[:, None]
    scale = jnp.trace(a, axis1=1, axis2=2) / p
    m = a + (spec.ridge * scale)[:, None, None] * eye.at[0, 0].set(0.0)
    m = jnp.where(keep[:, :, None] & keep[:, None], m, eye)
    eyes = jnp.broadcast_to(eye, m.shape)
    whiten = jax.scipy.linalg.solve_triangular(jnp.linalg.cholesky(m), eyes, lower=True)
    u = jnp.einsum("cij,cjr->cir", whiten, jnp.where(keep[..., None], b, 0.0))
    levels = []
    for size in sizes:
        beta = jnp.einsum("cji,cjr->cir", whiten[:, :size, :size], u[:, :size])
        levels.append(jnp.pad(beta, ((0, 0), (0, p - size), (0, 0))))
    levels = jnp.stack(levels, 1)
    return cell_fit.CellField(centre, levels[:, -1], levels, whiten, top)


def polynomial(sums, cell, scale, basis, squeeze):
    spec = cell_fit.parse(basis)
    parts = [solve(sums.a[g], sums.b[g], sums.count[g], sums.centre, spec) for g in range(3)]
    split = cell_fit.SplitField(*parts, sums.normal, jnp.zeros(sums.known.shape, bool),
                                sums.count[0] <= 0, sums.count[1] <= 0)  # fmt: skip
    return Polynomial(cell_fit.stack(split), cell, scale, basis, squeeze)


def _step_tables(mu, xs, grid, npc_max, scale, basis, hit_map):
    """The step's first fit tables with main's reference already subtracted, and the cells."""
    rec_k, phi_k, _, normals_k, hit_k, reference = xs
    mu = ed._add_step_reward(mu, rec_k, phi_k)
    ids, valid, cell, _, _ = ed.cell_nodes(rec_k.x, rec_k.alive, grid, npc_max)
    v, hit, dist = step_v_post(rec_k), None, None
    if hit_map is not None:
        dist = hit_k[0].astype(jnp.float64)
        hit = hit_map._replace(dist=None, cot=hit_k[1])
        if isinstance(reference, ed.flight.Index):
            reference = reference.bind(hit.circle)
    normals = None if normals_k is None else normals_k.astype(jnp.float64)
    use = ed._unmapped_nodes(valid, ids, rec_k.x, v, normals, dist, hit)
    split = ed._split_context(normals, ids, valid, basis)
    _ACTIVE["capture"] = found = []
    try:
        tables = (rec_k.x[ids], v[ids], use, mu[ids])
        ed._field(tables, scale, basis, grid, split, 0, reference, (rec_k.x, v, rec_k.alive, ids))
    finally:
        _ACTIVE["capture"] = None
    wall = jnp.zeros((valid.shape[0], 3)) if split is None else split[1]
    return found[0], wall, cell


def _step(carry, xs, step, setting, grid, npc_max, scale, basis, hit_map):
    """One captured step: refresh the memory with the step's nodes, then main's step."""
    inner, sums = carry
    _ACTIVE["memory"] = None
    if setting.gamma > 0:
        tables, wall, cell = _step_tables(inner[0], xs, grid, npc_max, scale, basis, hit_map)
        poly = cell_fit.parse(basis).poly
        sums = add_tables(sums, tables, wall, scale, poly, setting.gamma)
        _ACTIVE["memory"] = polynomial(sums, cell, scale, basis, inner[0].ndim == 1)
    try:
        inner, out = step(inner, xs)
    finally:
        _ACTIVE["memory"] = None
    return (inner, sums), out


def _scan(body, init, xs, *args, setting, **kw):
    """``lax.scan`` for main's scan over the captured steps, with the memory in the carry."""
    if not (isinstance(body, functools.partial) and body.func is ed._step_pullback_virtual):
        return _SCAN(body, init, xs, *args, **kw)
    a = body.keywords
    mu, dim = init[0], xs[0].x.shape[-1]
    columns = 1 if mu.ndim == 1 else mu.shape[1]
    p = len(cell_fit.monomials(cell_fit.parse(a["basis"]).poly, dim))
    cells = jax.eval_shape(functools.partial(_count_cells, grid=a["grid"], npc_max=a["npc_max"]),
                           xs[0].x[0], xs[0].alive[0]).shape[0]  # fmt: skip
    outer = functools.partial(
        _step, step=body, setting=setting,
        **{q: a[q] for q in ("grid", "npc_max", "scale", "basis", "hit_map")},
    )  # fmt: skip
    (inner, _), out = _SCAN(outer, (init, empty_sums(cells, dim, p, columns)), xs, *args, **kw)
    return inner, out


def _count_cells(x, alive, grid, npc_max):
    return ed.cell_nodes(x, alive, grid, npc_max)[1]


class _Lax:
    """``jax.lax`` with :func:`_scan`; handed to ensemble_device while a backward is traced."""

    def __init__(self, setting):
        self.scan = functools.partial(_scan, setting=setting)

    def __getattr__(self, name):
        return getattr(lax, name)


@contextlib.contextmanager
def installed(setting):
    """Main's virtual backward runs with ``setting`` inside this context.  Its compiled versions
    are dropped on entry and exit (the replaced functions are invisible to the jit cache)."""
    old = {n: getattr(ed, n) for n in ("_field", "_query", "_boundary_move", "lax")}
    _MAIN["backward_virtual"].clear_cache()
    _ACTIVE["setting"] = setting
    ed._field, ed._query = _field, _query
    if setting.reset:
        ed._boundary_move = _boundary_move
    if setting.gamma > 0:
        ed.lax = _Lax(setting)
    try:
        yield
    finally:
        for name, value in old.items():
            setattr(ed, name, value)
        _ACTIVE["setting"] = None
        _MAIN["backward_virtual"].clear_cache()


def backward_virtual(*args, setting, **kw):
    with installed(setting):
        return _MAIN["backward_virtual"](*args, **kw)
