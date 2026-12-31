"""A small test for representations of the carried value: gas between two walls, one space dimension.

    cd /tmp/chem/main_snap && PYTHONPATH=. python3 -m examples.interp.basis_slab

``boxes`` independent copies of a column of ``cells`` cells hold ``per_cell`` particles per cell.
The lower wall re-emits diffusely; the upper boundary re-emits a stream (its drift may be hypersonic),
so the cells hold a beam, wall-emitted gas and collided gas, with the empty gaps between them.
Particle numbers are fixed.  One step: move with wall hits, then at most one collision per particle
(random pairs of a cell; a pair is accepted with probability ``partners * rate``).

``J`` (three objectives) is the lower wall's x impulse, y impulse and energy gain per box.  The adjoint
follows production: values carried on the particles, virtual partners, the wall map (a state that hits in
the next move takes the re-emitted state's value plus the impulse; the fit uses only the states that miss)
and the first-ballistic-hit reference.  Four gradients: logarithm of the cross section (sum of the
collision increments), of the lower wall's temperature, of the stream's temperature (value slopes at
re-emitted states) and the stream's velocity.  Truth: finite differences of the forward with the same
random numbers, which need no fit.  The errors have the same causes as production's.

A representation is any object with ``fit(tables) -> field`` and ``value(field, cell, side, y, v)``
(:mod:`examples.interp.basis_fields`).  Units: thermal speed of the cold gas 1, cell width 1, mass of the
first species 1.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
OBJECTIVES = ("x impulse", "y impulse", "energy")
PARAMETERS = ("cross section", "wall T", "stream T", "stream U")
OMEGA = 0.81


class Slab(NamedTuple):
    """Static description of a case.  ``mass``, ``share``: per species, share by number."""

    boxes: int = 512
    cells: int = 4
    per_cell: int = 40
    steps: int = 40
    warm: int = 120
    dt: float = 0.1
    rate: float = 0.5
    stream: tuple = (0.41, 0.0)
    wall_temp: float = 1.0
    mass: tuple = (1.0,)
    share: tuple = (1.0,)

    @property
    def slots(self):
        return self.cells * self.per_cell


CASES = {
    # low Mach, warm wall: one broad population, small signal
    "c03": Slab(steps=100),
    # Mach 3 at an incidence: beam, wall gas and collided gas
    "m3": Slab(stream=(2.7, 2.7), dt=0.06, rate=0.6, steps=60, warm=240),
    # Mach 10 onto a hot wall: the empty gap
    "hot": Slab(stream=(9.0, 9.0), wall_temp=3.66, dt=0.025, rate=0.8, steps=100, warm=500),
}


class Record(NamedTuple):
    """One step: post-move state before and after its collision, and the hit of its move."""

    y: jax.Array
    v_pre: jax.Array
    v_post: jax.Array
    wall: jax.Array  # 0 none, 1 lower, 2 upper
    v_in: jax.Array
    left: jax.Array  # time from the hit to the end of the move


class Theta(NamedTuple):
    cross: object = 0.0
    wall_temp: object = 0.0
    stream_temp: object = 0.0
    stream: object = 0.0


def species(slab):
    """``int[N]`` species of the slots of a box, fixed by number."""
    share = jnp.cumsum(jnp.asarray(slab.share))
    return jnp.searchsorted(share, (jnp.arange(slab.slots) + 0.5) / slab.slots)


def masses(slab):
    return jnp.asarray(slab.mass)[species(slab)]


def emit(draws, wall, mass, slab, theta):
    """Velocities re-emitted by the lower (``wall == 1``) and upper boundary from ``draws``
    ``(..., 3)``: x and z normal numbers, y uniform."""
    low = jnp.sqrt(slab.wall_temp * jnp.exp(theta.wall_temp) / mass)
    top = jnp.sqrt(jnp.exp(theta.stream_temp) / mass)
    speed = jnp.sqrt(-2.0 * jnp.log(draws[..., 1]))
    ux, uy = slab.stream
    lower = jnp.stack((draws[..., 0], speed, draws[..., 2]), -1) * low[..., None]
    # the drift adds to the half-range speed, so no upward velocity occurs
    grow = 1.0 + theta.stream
    upper = jnp.stack((draws[..., 0], -speed, draws[..., 2]), -1) * top[..., None]
    upper = upper + jnp.asarray([ux, -uy, 0.0]) * grow
    return jnp.where((wall == 1)[..., None], lower, upper)


def draw(key, shape):
    k1, k2 = jax.random.split(key)
    g = jax.random.normal(k1, (*shape, 3), jnp.float64)
    return g.at[..., 1].set(jax.random.uniform(k2, shape, jnp.float64, 1e-300, 1.0))


def crossing(y, v, slab):
    """``(wall, tau)`` of the move from ``y``: which boundary it meets, and when."""
    end = y + v[..., 1] * slab.dt
    wall = jnp.where(end < 0.0, 1, jnp.where(end > slab.cells, 2, 0))
    gap = jnp.where(wall == 1, -y, slab.cells - y)
    tau = jnp.where(wall > 0, gap / jnp.where(wall > 0, v[..., 1], 1.0), slab.dt)
    return wall, jnp.clip(tau, 0.0, slab.dt)


def reward(wall, v_in, v_re, mass):
    """``(..., 3)``: the lower wall's impulse and energy from a hit."""
    d = v_in - v_re
    energy = 0.5 * jnp.sum(v_in**2 - v_re**2, axis=-1)
    r = jnp.stack((d[..., 0], -d[..., 1], energy), -1) * mass[..., None]
    return jnp.where((wall == 1)[..., None], r, 0.0)


def pair_rate(vi, vj, mi, mj, slab, theta):
    """Collision probability of one pair of a cell in one step (variable hard sphere)."""
    del mi, mj
    g2 = jnp.sum((vi - vj) ** 2, axis=-1)
    base = slab.rate * slab.dt / slab.per_cell
    return base * jnp.exp(theta.cross) * (g2 + 1e-30) ** (1.0 - OMEGA)


def scatter(vi, vj, mi, mj, u):
    """Isotropic scattering from two uniform numbers ``u (..., 2)``."""
    g = jnp.sqrt(jnp.sum((vi - vj) ** 2, axis=-1))
    c = 2.0 * u[..., 0] - 1.0
    s, phi = jnp.sqrt(jnp.maximum(1.0 - c * c, 0.0)), 2.0 * jnp.pi * u[..., 1]
    e = jnp.stack((s * jnp.cos(phi), s * jnp.sin(phi), c), -1) * g[..., None]
    total = (mi + mj)[..., None]
    centre = (mi[..., None] * vi + mj[..., None] * vj) / total
    return centre + mj[..., None] / total * e, centre - mi[..., None] / total * e


def move(y, v, key, slab, mass, theta):
    """``(y, v, wall, time after the hit)`` after one move; both walls re-emit at once."""
    wall, tau = crossing(y, v, slab)
    fresh = emit(draw(key, y.shape), wall, mass, slab, theta)
    v_out = jnp.where((wall > 0)[..., None], fresh, v)
    start = jnp.where(wall == 1, 0.0, jnp.where(wall == 2, float(slab.cells), y))
    left = jnp.where(wall > 0, slab.dt - tau, slab.dt)
    # a second hit in one step is not followed (time steps are small enough)
    end = jnp.clip(start + v_out[..., 1] * left, 0.0, slab.cells * (1 - 1e-15))
    return end, v_out, wall, left


def collide(y, v, key, slab, mass, theta):
    """Random pairs within each cell of each box; ``(v, largest acceptance probability)``."""
    k_order, k_acc, k_ang = jax.random.split(key, 3)
    cell = jnp.floor(y).astype(int)
    order = jnp.argsort(cell + jax.random.uniform(k_order, y.shape), axis=1)
    c = jnp.take_along_axis(cell, order, 1)
    count = jax.vmap(functools.partial(jnp.bincount, length=slab.cells))(cell)
    first = jnp.cumsum(count, axis=1) - count
    place = jnp.arange(y.shape[1]) - jnp.take_along_axis(first, c, 1)
    n = jnp.take_along_axis(count, c, 1)
    leads = (place % 2 == 0) & (place + 1 < n)
    i, j = order, jnp.roll(order, -1, axis=1)
    vi = jnp.take_along_axis(v, i[..., None], 1)
    vj = jnp.take_along_axis(v, j[..., None], 1)
    mi, mj = mass[i], mass[j]
    # a given pair is drawn with probability 1 / (n - 1) (n even) or 1 / n (n odd)
    p = pair_rate(vi, vj, mi, mj, slab, theta) * jnp.where(n % 2 == 0, n - 1, n)
    hit = leads & (jax.random.uniform(k_acc, y.shape) < p)
    wi, wj = scatter(vi, vj, mi, mj, jax.random.uniform(k_ang, (*y.shape, 2), jnp.float64))
    new = jnp.where(hit[..., None], wi, vi)
    second = jnp.roll(hit, 1, axis=1)
    new = jnp.where(second[..., None], jnp.roll(wj, 1, axis=1), new)
    rows = jnp.arange(y.shape[0])[:, None]
    return v.at[rows, order].set(new), jnp.max(jnp.where(leads, p, 0.0))


def advance(state, key, slab, mass, theta, keep):
    y, v = state
    k_move, k_coll = jax.random.split(key)
    y1, v1, wall, left = move(y, v, k_move, slab, mass, theta)
    r = reward(wall, v, v1, mass)
    v2, top = collide(y1, v1, k_coll, slab, mass, theta)
    rec = Record(y1, v1, v2, wall, v, left) if keep else None
    return (y1, v2), (rec, jnp.sum(r, axis=1), top)


@functools.partial(jax.jit, static_argnames=("slab", "keep"))
def forward(key, slab, theta, keep=False):
    """``(records or None, J f64[B, 3], largest pair probability)`` after ``warm`` steps."""
    mass = masses(slab)
    k0, k1, k2, k3 = jax.random.split(key, 4)
    shape = (slab.boxes, slab.slots)
    y = jax.random.uniform(k0, shape, jnp.float64) * slab.cells
    side = jnp.where(jax.random.uniform(k3, shape) < 0.5, 1, 2)
    v = emit(draw(k1, shape), side, jnp.broadcast_to(mass, shape), slab, Theta())
    body = functools.partial(advance, slab=slab, mass=mass)
    keys = jax.random.split(k2, slab.warm + slab.steps)
    # the parameters are switched at the start of the capture
    state, _ = jax.lax.scan(
        functools.partial(body, theta=Theta(), keep=False), (y, v), keys[: slab.warm]
    )
    _, (rec, r, top) = jax.lax.scan(
        functools.partial(body, theta=theta, keep=keep), state, keys[slab.warm :]
    )
    return rec, jnp.sum(r, axis=0), jnp.max(top)


def flight_value(y, v, mass, steps_left, slab):
    """The mean reward of the first ballistic hit of the lower wall, faded out at two cells."""
    tau = y / jnp.where(v[..., 1] < 0, -v[..., 1], 1.0)
    ok = (v[..., 1] < 0) & (tau < steps_left * slab.dt)
    temp = slab.wall_temp / mass
    mean = jnp.sqrt(jnp.pi * temp / 2.0)
    r = jnp.stack(
        (v[..., 0], -v[..., 1] + mean, 0.5 * jnp.sum(v * v, axis=-1) - 2.0 * temp), -1
    ) * mass[..., None]  # fmt: skip
    return jnp.where(ok, jnp.clip(2.0 - y, 0.0, 1.0), 0.0)[..., None] * r


class Tables(NamedTuple):
    """Nodes per cell ``(C, P)``: ``ids`` slots, ``valid`` (fit nodes), ``z = (y, v)``, values,
    species, the cells' wall normal's sign ``normal[C]`` (0 away from the walls)."""

    ids: jax.Array
    valid: jax.Array
    z: jax.Array
    val: jax.Array
    species: jax.Array
    normal: jax.Array


def cell_table(cell, n_cells, width):
    """``(ids (C, P), valid, rank, count)`` of the slots by cell; ids beyond the count are 0."""
    order = jnp.argsort(cell)
    count = jnp.bincount(cell, length=n_cells)
    first = jnp.cumsum(count) - count
    place = first[:, None] + jnp.arange(width)
    valid = jnp.arange(width) < count[:, None]
    ids = jnp.where(valid, order[jnp.minimum(place, cell.size - 1)], 0)
    rank = jnp.zeros_like(order).at[order].set(jnp.arange(cell.size) - first[cell[order]])
    return ids, valid, rank, count


class Queries(NamedTuple):
    """What a query needs besides its state: the step's field and constants."""

    field: object
    method: object
    slab: Slab
    steps_left: object
    normal: jax.Array


def raw_value(q, cell, sp, y, v):
    """The fitted residual plus the ballistic reference."""
    out = q.method.value(q.field, cell, sp, y, v)
    return out + flight_value(y, v, jnp.asarray(q.slab.mass)[sp], q.steps_left, q.slab)


def value(q, cell, sp, y, v, key):
    """Value of the states after a collision, under the wall map (one re-emission draw)."""
    mass = jnp.asarray(q.slab.mass)[sp]
    wall, tau = crossing(y, v, q.slab)
    hits = (wall > 0) & (q.steps_left > 0)
    v_re = emit(draw(key, y.shape), wall, mass, q.slab, Theta())
    at = jnp.where(wall == 1, 0.0, float(q.slab.cells))
    v_q = jnp.where(hits[..., None], v_re, v)
    y_q = jnp.where(hits, at - v_re[..., 1] * tau, y)
    out = q.method.value(q.field, cell, sp, y_q, v_q)
    out = out + jnp.where(hits[..., None], 0.0, flight_value(y, v, mass, q.steps_left, q.slab))
    return out + jnp.where(hits[..., None], reward(wall, v, v_re, mass), 0.0)


def make_field(method, y, v, lam, sp, layout, steps_left, slab, state):
    """Fit the carried values less the reference on the states that miss both walls."""
    ids, valid, _, _ = layout
    mass = jnp.asarray(slab.mass)[sp]
    wall, _ = crossing(y, v, slab)
    left = lam - flight_value(y, v, mass, steps_left, slab)
    m = jnp.arange(ids.shape[0]) % slab.cells
    normal = jnp.where(m == 0, 1.0, jnp.where(m == slab.cells - 1, -1.0, 0.0))
    z = jnp.concatenate((y[:, None], v), 1)
    tab = Tables(
        ids, valid & ((wall == 0) | (steps_left == 0))[ids], z[ids], left[ids], sp[ids], normal
    )
    field, state = method.fit(tab, state)
    return Queries(field, method, slab, steps_left, normal), state


def one_partner(carry, key, q, y, v, sp, cell, layout, at_node):
    """One virtual partner of every particle; adds the four-value increment."""
    ids, _, rank, count = layout
    k_j, k_ang, k_a, k_b = jax.random.split(key, 4)
    n = count[cell]
    u = jax.random.randint(k_j, cell.shape, 0, jnp.maximum(n - 1, 1))
    j = ids[cell, (rank + 1 + u) % jnp.maximum(n, 1)]
    mass = jnp.asarray(q.slab.mass)[sp]
    p = pair_rate(v, v[j], mass, mass[j], q.slab, Theta()) * jnp.maximum(n - 1, 0)
    angles = jax.random.uniform(k_ang, (*cell.shape, 2), jnp.float64)
    vi, vj = scatter(v, v[j], mass, mass[j], angles)
    four = value(q, cell, sp, y, vi, k_a) + value(q, cell, sp[j], y[j], vj, k_b)
    return carry + p[:, None] * (four - at_node - at_node[j]), None


def slopes(q, cell, sp, y, v):
    """Value and its derivatives ``(R, Q)`` by ``(y, v)`` along given directions elsewhere."""
    return functools.partial(raw_value, q, cell, sp), (y, v)


def hit_gradients(q, rec, y, v, sp, cell, slab):
    """Sums over boxes ``(B, 3 parameters, R)``: re-emission derivatives through the value."""
    mass = jnp.asarray(slab.mass)[sp]
    wall, left = rec.wall.reshape(-1), rec.left.reshape(-1)
    drift = jnp.asarray([slab.stream[0], -slab.stream[1], 0.0])
    low, top = (wall == 1)[:, None], (wall == 2)[:, None]
    shifts = (
        jnp.where(low, 0.5 * v, 0.0),
        jnp.where(top, 0.5 * (v - drift), 0.0),
        jnp.where(top, drift, 0.0),
    )
    f, at = slopes(q, cell, sp, y, v)
    v_in = rec.v_in.reshape(-1, 3)
    out = []
    for dv in shifts:
        d = jax.jvp(f, at, (dv[:, 1] * left, dv))[1]
        tally = jax.jvp(functools.partial(reward, wall, v_in, mass=mass), (v,), (dv,))[1]
        out.append(jnp.sum((d + tally).reshape(slab.boxes, -1, 3), axis=1))
    return jnp.stack(out, 1)


def back_step(carry, xs, slab, method, partners, sp, width):
    """One step backward: collision, then the gradient terms and rewards of the move."""
    mu, state = carry
    rec, steps_left, key = xs
    box = jnp.repeat(jnp.arange(slab.boxes), slab.slots)
    y = rec.y.reshape(-1)
    pre, post = rec.v_pre.reshape(-1, 3), rec.v_post.reshape(-1, 3)
    cell = box * slab.cells + jnp.floor(y).astype(int)
    layout = cell_table(cell, slab.boxes * slab.cells, width)
    k_a, k_b, k_n, k_p = jax.random.split(key, 4)
    q, state = make_field(method, y, post, mu, sp, layout, steps_left, slab, state)
    collided = jnp.any(pre != post, axis=1)[:, None]
    shift = value(q, cell, sp, y, pre, k_a) - value(q, cell, sp, y, post, k_b)
    at_node = value(q, cell, sp, y, pre, k_n)
    body = functools.partial(
        one_partner, q=q, y=y, v=pre, sp=sp, cell=cell, layout=layout, at_node=at_node
    )
    total, _ = jax.lax.scan(body, jnp.zeros_like(mu), jax.random.split(k_p, partners))
    increment = total / partners
    lam = mu + jnp.where(collided, shift, 0.0) + increment
    q, _ = make_field(method, y, pre, lam, sp, layout, steps_left, slab, state)
    cross = 0.5 * jnp.sum(increment.reshape(slab.boxes, -1, 3), axis=1)
    rest = hit_gradients(q, rec, y, pre, sp, cell, slab)
    mass = jnp.asarray(slab.mass)[sp]
    lam = lam + reward(rec.wall.reshape(-1), rec.v_in.reshape(-1, 3), pre, mass)
    grads = jnp.concatenate((cross[:, None], rest), 1)
    stats = (jnp.sqrt(jnp.mean(lam**2, axis=0)), jnp.max(layout[3]), state)
    return (lam, state), (grads, stats)


@functools.partial(jax.jit, static_argnames=("slab", "method", "partners", "width"))
def backward(rec, key, slab, method, state, partners=8, width=128):
    """``(gradients f64[B, 4, 3], rms value per step, fullest cell, method states)``."""
    sp = jnp.tile(species(slab), slab.boxes)
    mu = jnp.zeros((slab.boxes * slab.slots, 3))
    left = slab.steps - 1 - jnp.arange(slab.steps)
    xs = (rec, left, jax.random.split(key, slab.steps))
    body = functools.partial(
        back_step, slab=slab, method=method, partners=partners, sp=sp, width=width
    )
    _, (grads, (rms, fullest, states)) = jax.lax.scan(body, (mu, state), xs, reverse=True)
    return jnp.sum(grads, axis=0), rms, jnp.max(fullest), states
