"""The common test for interpolants of the carried value: interface, operator and ``main``.

One backward step k, on the live particles of one captured step (collision k, move k + 1 next):

    B_k(state)  value of a state just AFTER collision k: next comes move k + 1, with its hits
    C_k(state)  increment by the collisions of step k: dt L* B_k (partners from the same cell)
    F_k = B_k + C_k   value of a state after move k, before collision k

The particles carry noisy values of ``B_k`` (``Nodes.value``).  A method turns them into a field,

    class My(bench.Method):                          # frozen dataclass: hashable, static settings
        def init_memory(self, ctx) -> pytree         # optional; fixed shapes
        def fit(self, nodes, ctx) -> field           # jax-traceable; field: any pytree with
                                                     #   .query(points, key) -> f64[Q, R], = B_k
        def increments(self, field, nodes, pairs, ctx) -> f64[N, R]      # optional, = C_k at nodes
        def move(self, field, nodes, before, ctx) -> f64[N, R]  # optional: the value a particle takes
                                                     #   over its realised collision (``keep``)
        def update(self, field, nodes, inc, ctx) -> memory   # optional: what step k - 1 will read
                                                     #   as ctx.memory
        def slopes(self, points, nodes, ctx) -> f64[Q, 2, R]   # optional: dF_k/dx at particles that
                                                     #   just left the wall; nodes.value = F_k here

``query`` must include the wall: a state that hits during move k + 1 has the value of that hit
(:func:`next_hit` does it; :class:`Mapped` wraps a field of the particles that miss, which is
main's hit map with the actual values).  Row b of a query depends on row b of the points only.
Rows with ``cell == C`` (the number of cells) are empty: ignore them, return 0.
Everything in :class:`Context` is available in a real backward.  The truth is not in it.
Species: ``nodes.species`` in 0..S-1, S = ``ctx.law.S``; see :func:`per_species`.
Collision partners of any species, equal masses.

    cd /tmp/chem/main_snap && python3 -m examples.interp.score --cases slab --methods main plain
"""

from __future__ import annotations

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from jax_dsmc import cell_fit, ensemble_device
from jax_dsmc.collide.vss import collision_rate, scatter
from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.ensemble_backward import CELL_BASIS
from jax_dsmc.sampling import diffuse_velocity_general, standard_diffuse_draws

jax.config.update("jax_enable_x64", True)
SLOPE_BASIS = "cell:cubic:adapt1.5:guard32:pool1:slope32:weight_ridge"
BOXES = 9  # cells of a 3 x 3 block


class Points(NamedTuple):
    """States at which a value is wanted."""

    cell: jax.Array  # i32[Q], C: empty row
    x: jax.Array  # f64[Q, 2]
    v: jax.Array  # f64[Q, 3]
    species: jax.Array  # i32[Q]
    normal: jax.Array  # f64[Q, 3], nearest wall's, into the gas; 0 where no wall within a cell
    dist: jax.Array  # f64[Q], to that wall


class Nodes(NamedTuple):
    """The live particles of a step after its collisions, with the values they carry."""

    cell: jax.Array
    x: jax.Array
    v: jax.Array
    species: jax.Array
    normal: jax.Array
    dist: jax.Array
    value: jax.Array  # f64[N, R], noisy B_k (with the outcome of the REALISED next move)
    slot: jax.Array  # i32[N], the same particle's row in step k + 1 (-1: left the region)
    v_before: jax.Array  # f64[N, 3], velocity before the realised collisions of step k
    species_before: jax.Array

    @property
    def points(self):
        return Points(*self[:6])


class Pairs(NamedTuple):
    """Virtual collisions, K partners per node.  C_k = sum_K w (B(i') + B(j') - B(i) - B(j))."""

    j: jax.Array  # i32[K, N], partner node
    vi: jax.Array  # f64[K, N, 3], after
    vj: jax.Array
    si: jax.Array  # i32[K, N], species after
    sj: jax.Array
    w: jax.Array  # f64[K, N], expected collisions with this partner, over K


class Cells(NamedTuple):
    centre: jax.Array  # f64[C, 2]
    width: jax.Array  # f64[2]
    volume: jax.Array  # f64[C], gas volume
    block: jax.Array  # i32[C, 9], the 3 x 3 block, itself included; C where there is no cell


class Disk(NamedTuple):
    centre: jax.Array
    radius: jax.Array

    def near(self, x):
        """``(distance, unit normal into the gas f64[N, 2])``."""
        p = x - self.centre
        r = jnp.sqrt(jnp.sum(p * p, axis=1))
        return r - self.radius, p / r[:, None]

    def hit(self, x, v):
        """``(time to the wall, inf if missed; unit normal there f64[N, 3])``."""
        p, u = x - self.centre, v[:, :2]
        a = jnp.sum(u * u, axis=1)
        b = jnp.sum(p * u, axis=1)
        c = jnp.sum(p * p, axis=1) - self.radius**2
        disc = b * b - a * c
        ok = (b < 0) & (disc > 0) & (c >= -1e-6 * self.radius**2)
        root = jnp.sqrt(jnp.where(ok, disc, 1.0))
        t = jnp.where(ok, jnp.maximum(c, 0.0) / jnp.where(ok, root - b, 1.0), jnp.inf)
        n = (p + jnp.where(ok, t, 0.0)[:, None] * u) / self.radius
        return t, jnp.pad(jnp.where(ok[:, None], n, 0.0), ((0, 0), (0, 1)))


class Plane(NamedTuple):
    """The wall ``x_0 = 0``, gas at ``x_0 > 0``."""

    def near(self, x):
        return x[:, 0], jnp.zeros_like(x).at[:, 0].set(1.0)

    def hit(self, x, v):
        ok = (v[:, 0] < 0) & (x[:, 0] >= 0)
        t = jnp.where(ok, x[:, 0] / jnp.where(ok, -v[:, 0], 1.0), jnp.inf)
        return t, jnp.zeros((x.shape[0], 3)).at[:, 0].set(jnp.where(ok, 1.0, 0.0))


class Law(NamedTuple):
    """Gas and wall.  Species differ in what the wall and the collisions do to them."""

    sp: object  # SpeciesParams (one mass and cross section for all species)
    mass: jax.Array
    temp: jax.Array  # wall temperature
    diffuse: jax.Array  # 1: fully diffuse, 0: specular
    wall: jax.Array  # f64[S, S], probability that a hit turns species a into b
    gas: jax.Array  # f64[S, S], largest probability that a collision turns a into b
    energy: jax.Array  # J: that probability is gas * E / (E + energy), E = m g^2 / 4

    @property
    def S(self):
        return self.wall.shape[0]

    @property
    def thermal(self):
        return jnp.sqrt(K_BOLTZ * self.temp / self.mass)


class Context(NamedTuple):
    cells: Cells
    wall: object  # Disk or Plane: .near(x), .hit(x, v)
    law: Law
    dt: jax.Array
    scale: jax.Array  # f64[5], main's coordinate scales (cell widths, thermal speed at 273 K)
    rate: jax.Array  # f64[C], expected collisions of a node with a random partner / (sigma g)
    push: jax.Array  # f64[M + 1, S, 3, R]: reward per unit momentum m (v_in - v_out) of a hit in
    #                  the m-th next move (row 0: move k + 1); zero after the window
    count: jax.Array  # f64[M + 1, S, R]: reward per hit by species
    left: jax.Array  # moves that remain after collision k
    key: jax.Array
    memory: object = ()  # what the method's ``update`` returned at step k + 1 (later in time)

    @property
    def C(self):
        return self.rate.shape[0]


def make_points(ctx, cell, x, v, species):
    """:class:`Points` with the nearest wall's data (none beyond one cell width)."""
    d, n = ctx.wall.near(x)
    near = d < ctx.cells.width[0]
    n = jnp.pad(jnp.where(near[:, None], n, 0.0), ((0, 0), (0, 1)))
    return Points(cell, x, v, species, n, jnp.where(near, d, jnp.inf))


# ---- the wall -----------------------------------------------------------------------------------
class Hit(NamedTuple):
    now: jax.Array  # bool[Q], hits during move k + 1
    reward: jax.Array  # f64[Q, R]
    after: Points  # the re-emitted particle at its equivalent start x_w - v_out t: moving freely
    #                from there for dt it ends where the real one does (behind the wall by < 1 step)
    time: jax.Array


def re_emit(key, v, normal, species, law):
    """Velocity and species after a hit, ``(f64[Q, 3], i32[Q])``."""
    k_v, k_acc, k_s = jax.random.split(key, 3)
    q = v.shape[0]
    spec = v - 2.0 * jnp.sum(v * normal, axis=1, keepdims=True) * normal
    z, r = standard_diffuse_draws(k_v, q)
    safe = jnp.where(jnp.any(normal != 0, axis=1)[:, None], normal, jnp.array([1.0, 0.0, 0.0]))
    fresh = diffuse_velocity_general(z, r, safe, law.temp, law.mass, jnp.zeros((q, 3)), v)
    out = jnp.where((jax.random.uniform(k_acc, (q,)) < law.diffuse)[:, None], fresh, spec)
    return out, change_species(k_s, species, law.wall[species], 1.0)


def change_species(key, species, to, factor):
    """``species`` replaced by ``b`` with probability ``to[:, b] * factor``."""
    p = jnp.cumsum(to.at[jnp.arange(len(species)), species].set(0.0), axis=1)
    u = jax.random.uniform(key, species.shape) / jnp.maximum(factor, 1e-300)
    new = jnp.sum(u[:, None] >= p, axis=1).astype(species.dtype)
    return jnp.where(new < to.shape[1], new, species)


def next_hit(points, ctx, key):
    """What the forward's next move does with these states."""
    t, n = ctx.wall.hit(points.x, points.v)
    now = (t < ctx.dt) & (points.cell < ctx.C)
    t = jnp.where(now, t, 0.0)
    v_out, s_out = re_emit(key, points.v, n, points.species, ctx.law)
    v_out = jnp.where(now[:, None], v_out, points.v)
    x = points.x + t[:, None] * (points.v - v_out)[:, :2]
    s_out = jnp.where(now, s_out, points.species)
    after = Points(points.cell, x, v_out, s_out, jnp.where(now[:, None], n, points.normal),
                   jnp.where(now, 0.0, points.dist))  # fmt: skip
    pay = hit_reward(points.v - v_out, points.species, ctx, jnp.zeros(len(t), jnp.int32))
    return Hit(now, jnp.where(now[:, None], pay, 0.0), after, t)


def hit_reward(change, species, ctx, move):
    """Reward of a hit in the ``move``-th next move that gives the wall ``m change``."""
    push = ctx.push[move, species]
    return ctx.law.mass * jnp.einsum("qi,qir->qr", change, push) + ctx.count[move, species]


class OneHit(NamedTuple):
    """Main's reference: the mean reward of the first free-flight hit from a state that starts
    at the beginning of move k + 1; fades between one and two cells from the wall."""

    ctx: Context

    def __call__(self, points):
        ctx = self.ctx
        t, n = ctx.wall.hit(points.x, points.v)
        ok = jnp.isfinite(t)
        move = jnp.floor(jnp.where(ok, t, 0.0) / ctx.dt).astype(jnp.int32)
        last = ctx.push.shape[0] - 1
        ok = ok & (move < jnp.minimum(ctx.left, last))
        spec = points.v - 2.0 * jnp.sum(points.v * n, axis=1, keepdims=True) * n
        mean = jnp.sqrt(jnp.pi / 2) * ctx.law.thermal * n
        out = ctx.law.diffuse * mean + (1 - ctx.law.diffuse) * spec
        pay = hit_reward(points.v - out, points.species, ctx, jnp.minimum(move, last))
        dist = ctx.wall.near(points.x)[0]
        fade = jnp.clip(2.0 - dist / ctx.cells.width[0], 0.0, 1.0)
        return jnp.where(ok[:, None], pay * fade[:, None], 0.0)


class Mapped(NamedTuple):
    """The forward's wall map around a field of the particles that miss: a state about to hit takes
    the hit's reward plus the inner field at the re-emitted state.  ``reference`` (or None) is
    added to the inner field, but not after the hit (a convex wall is not met twice)."""

    inner: object
    ctx: Context
    reference: object = None

    def query(self, points, key):
        hit = next_hit(points, self.ctx, key)
        q = jax.tree.map(functools.partial(_where, hit.now), hit.after, points)
        value = self.inner.query(q, key) + hit.reward
        if self.reference is not None:
            value = value + jnp.where(hit.now[:, None], 0.0, self.reference(points))
        return jnp.where((points.cell < self.ctx.C)[:, None], value, 0.0)


def _where(mask, a, b):
    return jnp.where(mask.reshape(mask.shape + (1,) * (a.ndim - 1)), a, b)


# ---- the collision step -------------------------------------------------------------------------
def tables(cell, cells, width):
    """``ids i32[C, P]`` rows of each cell's nodes, ``valid``, every node's ``rank``, ``count``."""
    order = jnp.argsort(cell, stable=True)
    count = jnp.bincount(cell, length=cells + 1)[:cells]
    start = jnp.cumsum(count) - count
    place = jnp.arange(width)[None]
    ids = order[jnp.minimum(start[:, None] + place, len(cell) - 1)]
    position = jnp.zeros_like(order).at[order].set(jnp.arange(len(cell)))
    rank = position - start[jnp.minimum(cell, cells - 1)]
    return ids, place < count[:, None], rank, count


def draw_pairs(key, nodes, ctx, partners, width):
    """Virtual collisions from the cell's own nodes, main's law: a random other member, weight
    rate * sigma g / partners, VSS scattering, species changes."""
    ids, _, rank, count = tables(nodes.cell, ctx.C, width)
    draw = functools.partial(_draw_pair, nodes=nodes, ctx=ctx, ids=ids, rank=rank, count=count)
    pairs = jax.lax.map(draw, jax.random.split(key, partners))
    return pairs._replace(w=pairs.w / partners)


def _draw_pair(key, nodes, ctx, ids, rank, count):
    k = jax.random.split(key, 5)
    n = len(rank)
    c = jnp.minimum(nodes.cell, ctx.C - 1)
    step = jax.random.randint(k[0], (n,), 0, jnp.maximum(count[c] - 1, 1))
    j = ids[c, (rank + 1 + step) % jnp.maximum(count[c], 1)]
    vi, vj, si, sj, q = collide(k[1:], nodes.v, nodes.v[j], nodes.species, nodes.species[j], ctx)
    live = (nodes.cell < ctx.C) & (count[c] >= 2)
    return Pairs(j, vi, vj, si, sj, jnp.where(live, ctx.rate[c] * q, 0.0))


def collide(keys, vi, vj, si, sj, ctx):
    """``(vi', vj', si', sj', sigma g)`` of pairs, main's own VSS kernel."""
    law, n = ctx.law, len(si)
    u = jax.random.uniform(keys[0], (2, n))
    q = collision_rate(vi, vj, 0, 0, law.sp)
    vi_n, vj_n = scatter(vi, vj, 0, 0, law.sp, u[0], u[1])
    energy = 0.25 * law.mass * jnp.sum((vi - vj) ** 2, axis=1)
    part = energy / (energy + law.energy)
    si_n = change_species(keys[1], si, law.gas[si], part)
    sj_n = change_species(keys[2], sj, law.gas[sj], part)
    return vi_n, vj_n, si_n, sj_n, q


def pair_points(nodes, pairs):
    """The states after one virtual collision of every node: ``(Points of i', Points of j')``.
    (``pairs`` without its leading axis.)"""
    p, j = nodes.points, pairs.j
    own = p._replace(v=pairs.vi, species=pairs.si)
    other = Points(p.cell, p.x[j], pairs.vj, pairs.sj, p.normal[j], p.dist[j])
    return own, other


def query_increments(field, nodes, pairs, key):
    """``C_k`` at the nodes with every value read from the field: main's form."""
    here = field.query(nodes.points, key)
    body = functools.partial(_one_partner, field=field, nodes=nodes, here=here)
    keys = jax.random.split(key, pairs.w.shape[0])
    return jax.lax.scan(body, jnp.zeros_like(here), (pairs, keys))[0]


def _one_partner(total, xs, field, nodes, here):
    pairs, key = xs
    own, other = pair_points(nodes, pairs)
    k_i, k_j = jax.random.split(key)
    four = field.query(own, k_i) + field.query(other, k_j) - here - here[pairs.j]
    return total + pairs.w[:, None] * four, None


# ---- methods ------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Method:
    """Base class.  ``width``: nodes per cell the tables hold (set by the harness)."""

    name: str = "method"
    width: int = 256
    keep: float = 1.0

    def init_memory(self, ctx):
        del ctx
        return ()

    def fit(self, nodes, ctx):
        raise NotImplementedError

    def increments(self, field, nodes, pairs, ctx):
        return query_increments(field, nodes, pairs, ctx.key)

    def move(self, field, nodes, before, ctx):
        """The carried value of a particle that collided, at its state before (rows of others are
        not read).  Main keeps the particle's own deviation from the field for ever; ``keep`` < 1
        lets it go at every collision (interp-memory)."""
        k_a, k_b = jax.random.split(ctx.key)
        rest = nodes.value - field.query(nodes.points, k_b) if self.keep else 0.0
        return field.query(before, k_a) + self.keep * rest

    def update(self, field, nodes, inc, ctx):
        del field, nodes, inc
        return ctx.memory

    def slopes(self, points, nodes, ctx):
        return main_slopes(points, nodes, ctx, self.width)


class CellPolynomial(NamedTuple):
    """Main's per-cell split polynomial, one per species (leading axis of ``fields``)."""

    fields: object
    scale: jax.Array
    basis: str

    def query(self, points, key):
        del key
        c = jnp.minimum(points.cell, self.fields.normal.shape[1] - 1)
        out = 0.0
        for s in range(self.fields.normal.shape[0]):
            part = cell_fit.evaluate(
                jax.tree.map(functools.partial(jnp.take, indices=s, axis=0), self.fields),
                c, points.x, points.v, self.scale, self.basis, q_normal=points.normal,
                q_valid=points.species == s,
            )  # fmt: skip
            out = out + jnp.where((points.species == s)[:, None], part, 0.0)
        return out


jax.tree_util.register_pytree_node(
    CellPolynomial, lambda f: ((f.fields, f.scale), f.basis), lambda b, a: CellPolynomial(*a, b)
)


def cell_polynomial(nodes, value, use, ctx, basis, width):
    """Main's fit of ``value f64[N, R]`` over the nodes ``use``, each species alone."""
    ids, valid, _, _ = tables(nodes.cell, ctx.C, width)
    fields = []
    for s in range(ctx.law.S):
        own = valid & (nodes.species[ids] == s)
        split = ensemble_device._split_context(nodes.normal, ids, own, basis)
        fields.append(ensemble_device._field(
            (nodes.x[ids], nodes.v[ids], own & use[ids], value[ids]), ctx.scale, basis, None, split))  # fmt: skip
    return CellPolynomial(jax.tree.map(_stack, *fields), ctx.scale, basis)


def _stack(*a):
    return jnp.stack(a)


@dataclasses.dataclass(frozen=True)
class Main(Method):
    """Main's production configuration, and with switches off its ablations."""

    name: str = "main"
    basis: str = CELL_BASIS
    hit_map: bool = True
    reference: bool = True

    def fit(self, nodes, ctx):
        live = nodes.cell < ctx.C
        ref = OneHit(ctx) if self.reference else None
        value = nodes.value - ref(nodes.points) if self.reference else nodes.value
        if not self.hit_map:
            return Direct(
                cell_polynomial(nodes, value, live, ctx, self.basis, self.width), ctx, ref
            )
        misses = ctx.wall.hit(nodes.x, nodes.v)[0] >= ctx.dt
        field = cell_polynomial(nodes, value, live & misses, ctx, self.basis, self.width)
        return Mapped(field, ctx, ref)


class Direct(NamedTuple):
    """A field that also holds the particles about to hit (no hit map)."""

    inner: object
    ctx: Context
    reference: object = None

    def query(self, points, key):
        value = self.inner.query(points, key)
        if self.reference is not None:
            value = value + self.reference(points)
        return jnp.where((points.cell < self.ctx.C)[:, None], value, 0.0)


def main_slopes(points, nodes, ctx, width):
    """``dF/dx f64[Q, 2, R]`` at particles that just left the wall: main's fit (cubic, 3 x 3 block,
    leaving particles only, velocities turned into the wall frame at the query cell, no node more
    than a quarter cell behind the wall's tangent plane).  Per species."""
    c = jnp.minimum(points.cell, ctx.C - 1)
    ids, valid, _, _ = tables(nodes.cell, ctx.C, width)
    block = ctx.cells.block
    q = len(c)
    ref = _cell_normal(points, ctx)[c]
    near = jnp.pad(ctx.wall.near(nodes.x)[1], ((0, 0), (0, 1)))
    out = 0.0
    for s in range(ctx.law.S):
        fit = functools.partial(
            _slope_chunk, nodes=nodes, near=near, ids=ids, block=block, ctx=ctx,
            valid=valid & (nodes.species[ids] == s),
        )  # fmt: skip
        part = jax.lax.map(fit, (c, points.x, points.v, points.normal, ref), batch_size=64)
        out = out + jnp.where((points.species == s)[:, None, None], part, 0.0)
    return jnp.where((points.cell < ctx.C)[:, None, None], out, jnp.zeros((q, 1, 1)))


def _cell_normal(points, ctx):
    total = jnp.zeros((ctx.C + 1, 3)).at[points.cell].add(points.normal)[:-1]
    return total / jnp.maximum(jnp.linalg.norm(total, axis=1, keepdims=True), 1e-300)


def turn(a, b, v):
    """``v`` under the smallest rotation that takes unit vector ``a`` to ``b`` (as main)."""
    k = jnp.cross(a, b)
    kv = jnp.cross(k, v)
    dot = jnp.sum(a * b, axis=-1, keepdims=True)
    return v + kv + jnp.cross(k, kv) / jnp.maximum(1.0 + dot, 1e-12)


def _slope_chunk(query, nodes, near, ids, block, ctx, valid):
    c, x, v, n, ref = query
    cells = block[c]
    rows = ids[jnp.minimum(cells, ctx.C - 1)].ravel()
    use = (valid[jnp.minimum(cells, ctx.C - 1)] & (cells < ctx.C)[:, None]).ravel()
    behind = (nodes.x[rows] - x) @ n[:2] < -0.25 * jnp.min(ctx.cells.width)
    use = use & (near[rows] @ ref > 0) & ~behind
    turned = turn(near[rows], ref[None], nodes.v[rows])
    use = use & (turned @ ref > 0)
    own = (nodes.x[ids[c]][None], valid[c][None])
    field = cell_fit.fit(nodes.x[rows][None], turned[None], use[None], nodes.value[rows][None],
                         ctx.scale, SLOPE_BASIS, own_x=own[0], own_valid=own[1])  # fmt: skip
    frame = functools.partial(_framed, v=v, ref=ref, wall=ctx.wall)
    w, pull = frame(x), jax.jacfwd(frame)(x)  # (3,), (3, 2)
    _, gx, gv = cell_fit.evaluate(field, jnp.zeros(1, jnp.int32), x[None], w[None], ctx.scale,
                                  SLOPE_BASIS, gradients=True)  # fmt: skip
    return gx[0] + jnp.einsum("id,ir->dr", pull, gv[0])


def _framed(x, v, ref, wall):
    n = jnp.pad(wall.near(x[None])[1][0], (0, 1))
    return turn(n, ref, v)


def along_flight(gx, v, change):
    """Main's correction: the slope along the flight is known, ``v . dF/dx = change`` (per s)."""
    u = v[:, :2]
    part = (jnp.einsum("qd,qdr->qr", u, gx) - change) / jnp.sum(u * u, axis=1, keepdims=True)
    return gx - u[:, :, None] * part[:, None]


PLAIN = Main(name="plain", hit_map=False, reference=False)
NO_REFERENCE = Main(name="main-noref", reference=False)
QUADRATIC = Main(name="main-quad", basis=CELL_BASIS.replace("cubicv", "quad"))
RESET = Main(name="main-reset", keep=0.0)
METHODS = {m.name: m for m in (Main(), PLAIN, NO_REFERENCE, QUADRATIC, RESET)}
