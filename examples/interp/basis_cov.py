"""Covariance representations of the carried value for the common test (:mod:`examples.interp.bench`).

Main fits a polynomial per cell and side and then guards it: an order by count, an order per query by
leverage, three fits near a wall, a separate fit per species.  Here the value in a cell is a Gaussian
process whose covariance is a sum of simple parts (:func:`covariance`).  The fit is one solve per cell:

    value(q) = mean + k(q, nodes) (K + I)^-1 (values - mean),

with every variance relative to the noise of one node.  Parts with a large variance are fitted freely
(constant, linear, energy: with them collisions that conserve momentum and energy give no spurious
increment); the others are shrunk as far as the data ask for.  The parts times ``side side'``
(``side = sign(v . n)``) are the difference between the two sides of a wall cell, the parts times
``species == species'`` the difference between species: a scarce species or an almost empty side falls back
to the shared function instead of a lower order.  No order choice, no guard.

The variances are common to all cells of a class (at a wall or not) and are found by one gradient step on
the marginal likelihood per backward step, carried in ``ctx.memory`` (nothing else is remembered).

    cd /tmp/chem/main_snap && python3 -m examples.interp.score --cases slab --module basis_cov \\
        --methods main cov
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from examples.interp import bench
from jax_dsmc.collide.vss import collision_rate

jax.config.update("jax_enable_x64", True)
PARTS = ("lin", "energy", "quad", "cubic", "kernel", "side", "side_lin", "side_quad", "side_kernel",
         "own", "own_lin", "own_quad", "own_kernel", "pop", "pop_lin", "pop_quad", "arrive",
         "arrive_lin", "len_v", "len_x")  # fmt: skip
START = {"lin": 1e3, "energy": 1e3, "quad": 0.3, "cubic": 0.01, "kernel": 0.3, "side": 1.0,
         "side_lin": 0.3, "side_quad": 0.03, "side_kernel": 0.1, "own": 1.0, "own_lin": 0.3,
         "own_quad": 0.03, "own_kernel": 0.1, "pop": 1.0, "pop_lin": 0.3, "pop_quad": 0.03,
         "arrive": 1.0, "arrive_lin": 0.3, "len_v": 1.5, "len_x": 1.0}  # fmt: skip
N_VAR = len(PARTS) - 2
CONSTANT = 1e4  # variance of the value about the cell mean
POPULATIONS = ("pop", "pop_lin", "pop_quad")
ARRIVE = ("arrive", "arrive_lin")
OWN = tuple(p for p in PARTS if p.startswith("own"))
LOW = jnp.log(jnp.asarray([1e-5] * N_VAR + [0.4, 0.4]))
HIGH = jnp.log(jnp.asarray([1e4] * N_VAR + [6.0, 6.0]))


class Kinds(NamedTuple):
    side: jax.Array  # -1, 1; 0 away from walls
    species: jax.Array
    pop: jax.Array  # f64[..., 2], shares of the two velocity populations of the cell (sum 1)
    arrive: jax.Array  # chance to reach the wall without a collision; 0 if the ray misses it


class Variances(NamedTuple):
    """Logarithms ``f64[classes, parts]`` and the state of their ascent."""

    logs: jax.Array
    m: jax.Array
    s: jax.Array
    t: jax.Array


class Gauss(NamedTuple):
    """Two isotropic Gaussians per cell in scaled velocity: e.g. a beam and the wall's gas."""

    share: jax.Array  # f64[C, 2]
    centre: jax.Array  # f64[C, 2, 3]
    var: jax.Array  # f64[C, 2]


class CovField(NamedTuple):
    z: jax.Array  # f64[C, P, D + 3], scaled about the cell mean
    kinds: Kinds  # f64[C, P]
    alpha: jax.Array  # f64[C, P, R], 0 at rows that are not nodes
    centre: jax.Array
    scale: jax.Array  # f64[C, D + 3]
    normal: jax.Array  # f64[C, 3], 0: no wall
    logs: jax.Array  # f64[C, parts]
    mean: jax.Array  # f64[C, R]
    gauss: Gauss


def covariance(a, ka, b, kb, logs, off):
    """Covariance of the values at two scaled states ``(..., D + 3)``."""
    h = jnp.where(off, 0.0, jnp.exp(logs[..., :N_VAR]))
    h = {n: h[..., i] for i, n in enumerate(PARTS[:N_VAR])}
    len_v, len_x = jnp.exp(logs[..., N_VAR]), jnp.exp(logs[..., N_VAR + 1])
    va, vb, xa, xb = a[..., -3:], b[..., -3:], a[..., :-3], b[..., :-3]
    vv, xx = jnp.sum(va * vb, -1), jnp.sum(xa * xb, -1)
    d2 = jnp.sum((va - vb) ** 2, -1) / len_v**2 + jnp.sum((xa - xb) ** 2, -1) / len_x**2
    near = jnp.exp(-0.5 * d2)
    energy = (jnp.sum(va * va, -1) - 3.0) * (jnp.sum(vb * vb, -1) - 3.0)
    line, square = vv + xx, vv * vv + xx * xx
    side = ka.side * kb.side
    same = (ka.species == kb.species).astype(near.dtype)
    out = CONSTANT + h["lin"] * line + h["energy"] * energy + h["quad"] * square
    out = out + h["cubic"] * vv**3 + h["kernel"] * near
    pair = h["side"] + h["side_lin"] * line + h["side_quad"] * square + h["side_kernel"] * near
    own = h["own"] + h["own_lin"] * line + h["own_quad"] * square + h["own_kernel"] * near
    together = jnp.sum(ka.pop * kb.pop, -1)
    pop = h["pop"] + h["pop_lin"] * line + h["pop_quad"] * square
    out = out + ka.arrive * kb.arrive * (h["arrive"] + h["arrive_lin"] * line)
    return out + side * pair + same * own + together * pop


def shares(gauss, v):
    """Shares ``(..., 2)`` of the populations at scaled velocities ``(..., 3)``; the parameters
    broadcast against ``v``'s leading axes."""
    d2 = jnp.sum((v[..., None, :] - gauss.centre) ** 2, -1)
    log = jnp.log(gauss.share) - 0.5 * d2 / gauss.var - 1.5 * jnp.log(gauss.var)
    return jax.nn.softmax(log, axis=-1)


def populations(z, valid, rounds=12):
    """:class:`Gauss` of each cell by expectation maximisation; starts from the two halves of the
    longest axis of its velocities."""
    v, w = z[..., -3:], valid.astype(z.dtype)
    n = jnp.maximum(w.sum(1), 1.0)
    cov = jnp.einsum("cp,cpi,cpj->cij", w, v, v) / n[:, None, None]
    axis = jnp.linalg.eigh(cov)[1][..., -1]
    along = jnp.einsum("cpi,ci->cp", v, axis) > 0.0
    part = jnp.stack((along, ~along), -1).astype(z.dtype)
    return jax.lax.fori_loop(
        0, rounds, functools.partial(_em, v=v, w=w, n=n), _moments(part, v, w, n)
    )


def _em(i, gauss, v, w, n):
    del i
    return _moments(shares(jax.tree.map(_row, gauss), v), v, w, n)


def _row(a):
    return a[:, None]


def _moments(part, v, w, n):
    part = part * w[..., None]
    # a little of a unit Gaussian keeps an empty population defined
    total = jnp.sum(part, 1) + 0.5
    centre = jnp.einsum("cpk,cpi->cki", part, v) / total[..., None]
    d2 = jnp.sum((v[:, :, None] - centre[:, None]) ** 2, -1)
    var = (jnp.sum(part * d2, 1) + 1.5) / (3.0 * total)
    return Gauss(total / (n[:, None] + 1.0), centre, var)


def factor(z, kinds, valid, logs, off):
    """Cholesky factors of ``K + I`` over each cell's nodes, the identity at empty rows."""
    left = jax.tree.map(functools.partial(jnp.expand_dims, axis=2), (z, kinds))
    right = jax.tree.map(functools.partial(jnp.expand_dims, axis=1), (z, kinds))
    k = covariance(*left, *right, logs[:, None, None], off)
    both = valid[:, :, None] & valid[:, None]
    return jnp.linalg.cholesky(jnp.where(both, k, 0.0) + jnp.eye(z.shape[1]))


def evidence(logs, z, kinds, valid, y, group, off):
    """Log marginal likelihood per node; each cell and column has its own noise level."""
    chol = factor(z, kinds, valid, logs[group], off)
    half = jax.scipy.linalg.solve_triangular(chol, y, lower=True)
    n = jnp.sum(valid, 1)[:, None]
    size = jnp.sum(half**2, 1)
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diagonal(chol, axis1=1, axis2=2)), 1)[:, None]
    ok = (n > 2) & (size > 0.0)
    each = -0.5 * logdet - 0.5 * n * jnp.log(jnp.where(ok, size, 1.0))
    return jnp.sum(jnp.where(ok, each, 0.0)) / jnp.maximum(jnp.sum(jnp.where(ok, n, 0)), 1)


def standardise(x, v, valid, width):
    """``(z, centre, scale)``: offsets from the cell mean in cell widths and in the cell's own
    thermal speed (over all its nodes)."""
    raw = jnp.concatenate((x, v), -1)
    w = valid.astype(raw.dtype)
    n = jnp.maximum(w.sum(1), 1.0)
    centre = jnp.einsum("cp,cpk->ck", w, raw) / n[:, None]
    d = (raw - centre[:, None]) * w[..., None]
    speed = jnp.sqrt(jnp.sum(d[..., -3:] ** 2, (1, 2)) / (3.0 * n))
    speed = jnp.where(speed > 0.0, speed, 1.0)
    scale = jnp.concatenate(
        (jnp.broadcast_to(width, (len(n), x.shape[-1])), jnp.repeat(speed[:, None], 3, 1)), 1
    )
    return d / scale[:, None], centre, scale


class Settings(NamedTuple):
    off: tuple = (*OWN, *POPULATIONS, *ARRIVE)  # parts left out
    held: tuple = ("lin", "energy")  # parts kept at their start
    start: tuple = ()  # (part, value) that differ from START
    rate: float = 0.1  # step of the ascent; 0: the variances stay at their start
    sample: int = 256  # cells whose likelihood is used
    batch: int = 8192

    def mask(self, names):
        return jnp.asarray([p in names for p in PARTS])

    def initial(self):
        logs = jnp.log(jnp.asarray([{**START, **dict(self.start)}[p] for p in PARTS]))
        logs = jnp.broadcast_to(logs, (2, len(PARTS)))
        return Variances(logs, jnp.zeros_like(logs), jnp.zeros_like(logs), jnp.zeros(()))


def ascend(state, args, group, off, held, settings, key):
    """One Adam step up the likelihood from a random sample of the cells."""
    c = group.shape[0]
    pick = jax.random.permutation(key, c)[: min(settings.sample, c)]
    z, kinds, valid, y = jax.tree.map(functools.partial(jnp.take, indices=pick, axis=0), args)
    grad = jax.grad(evidence)(state.logs, z, kinds, valid, y, group[pick], off[:N_VAR])
    grad = jnp.where(off | held | ~jnp.isfinite(grad), 0.0, grad)
    t = state.t + 1.0
    m, s = 0.8 * state.m + 0.2 * grad, 0.95 * state.s + 0.05 * grad**2
    up = m / (1 - 0.8**t) / (jnp.sqrt(s / (1 - 0.95**t)) + 1e-8)
    logs = jnp.where(off | held, state.logs, jnp.clip(state.logs + settings.rate * up, LOW, HIGH))
    new = Variances(logs, m, s, t)
    return jax.tree.map(functools.partial(jnp.where, jnp.any(y != 0.0)), new, state)


def fit_cells(x, v, valid, value, species, normal, width, state, settings, key, arrive=None):
    """``(CovField, Variances)`` of node tables ``(C, P, .)``; ``normal f64[C, 3]``."""
    z, centre, scale = standardise(x, v, valid, width)
    side = jnp.sign(jnp.einsum("cpk,ck->cp", v, normal))
    gauss = populations(z, valid)
    pop = shares(jax.tree.map(_row, gauss), z[..., -3:])
    arrive = jnp.zeros(valid.shape) if arrive is None else arrive
    kinds = Kinds(side, species.astype(z.dtype), pop, arrive)
    w = valid.astype(z.dtype)
    mean = jnp.einsum("cp,cpr->cr", w, value) / jnp.maximum(w.sum(1), 1.0)[:, None]
    y = (value - mean[:, None]) * w[..., None]
    group = jnp.any(normal != 0.0, axis=1).astype(int)
    off = settings.mask(settings.off)
    if settings.rate:
        held = settings.mask(settings.held)
        state = ascend(state, (z, kinds, valid, y), group, off, held, settings, key)
    logs = state.logs[group]
    chol = factor(z, kinds, valid, logs, off[:N_VAR])
    alpha = jax.scipy.linalg.cho_solve((chol, True), y)
    return CovField(z, kinds, alpha, centre, scale, normal, logs, mean, gauss), state


def ask(field, cell, x, v, species, settings, arrive=None):
    """Values ``f64[Q, R]`` at the states of ``cell`` (all below C)."""
    one = functools.partial(_ask, field=field, off=settings.mask(settings.off)[:N_VAR])
    arrive = jnp.zeros(cell.shape) if arrive is None else arrive
    queries = (cell, jnp.concatenate((x, v), -1), species, arrive)
    return jax.lax.map(one, queries, batch_size=settings.batch)


def _ask(query, field, off):
    c, z, species, arrive = query
    at = functools.partial(jnp.take, indices=c, axis=0)
    q = (z - field.centre[c]) / field.scale[c]
    pop = shares(jax.tree.map(at, field.gauss), q[-3:])
    kinds = Kinds(jnp.sign(z[-3:] @ field.normal[c]), species.astype(z.dtype), pop, arrive)
    k = covariance(q, kinds, field.z[c], jax.tree.map(at, field.kinds), field.logs[c], off)
    return field.mean[c] + k @ field.alpha[c]


class Inner(NamedTuple):
    """The field of the particles that miss, for :class:`bench.Mapped`."""

    field: CovField
    ctx: bench.Context
    settings: Settings

    def query(self, points, key):
        del key
        last = self.field.centre.shape[0]
        c = jnp.minimum(points.cell, last - 1)
        out = ask(self.field, c, points.x, points.v, points.species, self.settings,
                  arrival(points, self.ctx))  # fmt: skip
        return jnp.where((points.cell < last)[:, None], out, 0.0)


jax.tree_util.register_pytree_node(Inner, lambda f: ((f.field, f.ctx), f.settings),
                                   lambda s, f: Inner(*f, s))  # fmt: skip


def arrival(points, ctx):
    """Chance that a free flight to the wall has no collision, for rays that meet it."""
    t = ctx.wall.hit(points.x, points.v)[0]
    c = jnp.minimum(points.cell, ctx.C - 1)
    speed = jnp.sqrt(jnp.sum(points.v**2, 1) + 3.0 * ctx.law.thermal**2)
    still = jnp.zeros_like(points.v)
    fast = still.at[:, 0].set(speed)
    per_step = ctx.rate[c] * collision_rate(fast, still, 0, 0, ctx.law.sp)
    return jnp.where(jnp.isfinite(t), jnp.exp(-jnp.minimum(t, 1e3) / ctx.dt * per_step), 0.0)


def cell_normals(nodes, ids, valid, align=0.9):
    """Unit mean normal of each cell's nodes; 0 without a wall or where one normal cannot
    describe it (main's rule)."""
    n = jnp.where(valid[..., None], nodes.normal[ids], 0.0)
    total, has = n.sum(1), jnp.sum(jnp.any(n != 0.0, -1), 1)
    size = jnp.linalg.norm(total, axis=1)
    ok = size > align * jnp.maximum(has, 1)
    return jnp.where(ok[:, None], total / jnp.maximum(size, 1e-300)[:, None], 0.0)


class Remembered(NamedTuple):
    """The mapped field and the variances for the next step."""

    mapped: bench.Mapped
    state: Variances

    def query(self, points, key):
        return self.mapped.query(points, key)


@dataclasses.dataclass(frozen=True)
class Covariance(bench.Method):
    name: str = "cov"
    settings: Settings = Settings()  # noqa: RUF009

    def init_memory(self, ctx):
        del ctx
        return self.settings.initial()

    def fit(self, nodes, ctx):
        ids, valid, _, _ = bench.tables(nodes.cell, ctx.C, self.width)
        ref = bench.OneHit(ctx)
        misses = ctx.wall.hit(nodes.x, nodes.v)[0] >= ctx.dt
        value = nodes.value - ref(nodes.points)
        normal = cell_normals(nodes, ids, valid)
        field, state = fit_cells(
            nodes.x[ids], nodes.v[ids], valid & misses[ids], value[ids], nodes.species[ids],
            normal, ctx.cells.width, ctx.memory, self.settings, ctx.key,
            arrival(nodes.points, ctx)[ids],
        )  # fmt: skip
        return Remembered(bench.Mapped(Inner(field, ctx, self.settings), ctx, ref), state)

    def update(self, field, nodes, inc, ctx):
        del nodes, inc, ctx
        return field.state


KERNELS = ("kernel", "side_kernel", "own_kernel")
ALL = Settings()
REST = (*POPULATIONS, *ARRIVE)
POLY = ALL._replace(off=(*OWN, *KERNELS, *REST))
KERNEL = ALL._replace(off=(*OWN, "quad", "cubic", "side_quad", *REST))
SPECIES = ALL._replace(off=REST)
POPS = ALL._replace(off=(*OWN, *ARRIVE))
FLIGHTS = ALL._replace(off=(*OWN, *POPULATIONS))
METHODS = {
    m.name: m
    for m in (
        Covariance(),
        Covariance("cov-poly", settings=POLY),
        Covariance("cov-kernel", settings=KERNEL),
        Covariance("cov-species", settings=SPECIES),
        Covariance("cov-pop", settings=POPS),
        Covariance("cov-arrive", settings=FLIGHTS),
    )
}
