"""The integral-form reference on flows far from equilibrium, scored on gradients.

Forward, records and finite differences are :mod:`basis_slab`'s: gas between a diffuse wall and a stream
(Mach 0.3, 3, 10 onto a hot wall), 40 particles per cell, each box with its own tables.  The backward
here is :mod:`reference_gain`'s method in one dimension:

* after collision k the value is ``sum of gains along the flight + survivors * (reward + w)`` with ``w`` the
  mean value of a re-emitted particle of either boundary;
* the gain of each step is fitted per cell from that step's virtual collisions and kept in blocks;
* ``rest``: None (the carried values are not used at all) or a ``cell_fit`` basis fitted to
  carried value - reference on the particles that miss.

    PYTHONPATH=. python3 -m examples.interp.reference_stream --case c03 --boxes 256 --seeds 0 4
"""

from __future__ import annotations

import argparse
import functools
import json
import time
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from examples.interp import basis_fields, basis_slab
from examples.interp.reference_gain import cell_solve, loss_shape, monomials

jax.config.update("jax_enable_x64", True)


class Settings(NamedTuple):
    columns: int = 10  # of the gain: 5 invariants, 10 quadratic, 13 with the heat flux
    tilt: bool = False  # and linear in the place within the cell
    samples: int = 6
    block: int = 4
    emitted: int = 32
    smooth: float = 1.0
    rest: str | None = None
    draws: int = 8  # random numbers per value difference in the wall gradients
    step: float = 0.05  # of the parameter in those differences


class Tables(NamedTuple):
    gain: jax.Array  # f64[L, C, p, 3], sums over the block
    wall: jax.Array  # f64[L, B, 2, 3]
    steps: jax.Array  # f64[L]
    flow: jax.Array  # f64[C, 4], sums over the steps so far
    loss: jax.Array  # f64[C]
    seen: jax.Array


class Field(NamedTuple):
    tables: Tables
    left: jax.Array  # moves left after this collision
    rest: object  # fitted remainder and its settings, or None


def start(slab, s):
    cells, blocks = slab.boxes * slab.cells, slab.steps // s.block + 1
    p = s.columns + s.tilt
    return Tables(
        jnp.zeros((blocks, cells, p, 3)), jnp.zeros((blocks, slab.boxes, 2, 3)),
        jnp.zeros(blocks), jnp.zeros((cells, 4)), jnp.zeros(cells), jnp.zeros(()),
    )  # fmt: skip


def functions(y, v, s):
    """The gain's columns; velocities over 3 thermal speeds keep the products comparable."""
    f = monomials(v / 3.0, s.columns)
    if not s.tilt:
        return f
    return jnp.concatenate((f, (y - jnp.floor(y) - 0.5)[:, None]), axis=1)


def loss_at(t, cell, v):
    seen = jnp.maximum(t.seen, 1.0)
    return jnp.clip(t.loss[cell] / seen * loss_shape(v, t.flow[cell] / seen), 0.0, 0.9)


def gain_at(t, left, cell, y, v, s):
    b = jnp.clip(left // s.block, 0, t.steps.shape[0] - 1)
    f = functions(y, v, s)
    value = jnp.einsum("qp,qpr->qr", f, t.gain[b, cell]) / jnp.maximum(t.steps[b], 1.0)[:, None]
    return jnp.where((left > 0)[:, None], value, 0.0)


def stratum(carry, xs, t, path, slab, s):
    """One sampled collision step of the flight (:meth:`reference_gain.Field._stratum`)."""
    box, y, v, n, left, loss, total = path
    out, alive, begin = carry
    i, (u, shift) = xs[0], xs[1]
    inner = jnp.log1p(-total * (i + 1) / s.samples) / jnp.log1p(-jnp.maximum(loss, 1e-12))
    end = jnp.where(i + 1 == s.samples, n, jnp.ceil(inner - 1e-9).astype(n.dtype))
    end = jnp.clip(end, begin, n)
    size = end - begin
    m = begin + 1 + jnp.minimum((u * size).astype(n.dtype), jnp.maximum(size - 1, 0))
    at = jnp.clip(y + m * slab.dt * v[:, 1], 0.0, slab.cells * (1 - 1e-15))
    near = jnp.clip(jnp.floor(at + (shift - 0.5) * s.smooth), 0, slab.cells - 1).astype(int)
    cell = box * slab.cells + near
    lost = -jnp.expm1(size * jnp.log1p(-loss_at(t, cell, v)))
    g = gain_at(t, left - m, cell, at, v, s)
    out = out + (alive * lost)[:, None] * jnp.where((size > 0)[:, None], g, 0.0)
    return (out, alive * (1.0 - lost), end), None


def reference(field, box, y, v, mass, key, slab, s):
    """``B``: the value of states just after a collision."""
    t, vy = field.tables, v[:, 1]
    gap = jnp.where(vy < 0, y, slab.cells - y)
    time_to = gap / jnp.maximum(jnp.abs(vy), 1e-300)
    # basis_slab: a move that ends exactly on the wall does not hit
    move = jnp.floor(jnp.minimum(time_to / slab.dt, 1e6)).astype(jnp.int32)
    hits = move < field.left
    n = jnp.where(hits, move, field.left).astype(jnp.int32)
    loss = loss_at(t, box * slab.cells + jnp.floor(y).astype(int), v)
    total = -jnp.expm1(n * jnp.log1p(-loss))
    path = (box, y, v, n, field.left, loss, total)
    zero = (jnp.zeros((len(y), 3)), jnp.ones(len(y)), jnp.zeros(len(y), jnp.int32))
    xs = (jnp.arange(s.samples), jax.random.uniform(key, (s.samples, 2, len(y))))
    body = functools.partial(stratum, t=t, path=path, slab=slab, s=s)
    (out, alive, _), _ = jax.lax.scan(body, zero, xs)
    left = field.left - move - 1
    b = jnp.clip(left // s.block, 0, t.steps.shape[0] - 1)
    side = (vy > 0).astype(int)
    later = t.wall[b, box, side] / jnp.maximum(t.steps[b], 1.0)[:, None]
    pay = mean_reward(v, mass, slab) * (vy < 0)[:, None]
    wall = pay + jnp.where((left > 0)[:, None], later, 0.0)
    return out + jnp.where(hits[:, None], alive[:, None] * wall, 0.0)


def mean_reward(v, mass, slab):
    temp = slab.wall_temp / mass
    speed = jnp.sqrt(jnp.pi * temp / 2.0)
    energy = 0.5 * jnp.sum(v * v, axis=1) - 2.0 * temp
    return jnp.stack((v[:, 0], -v[:, 1] + speed, energy), 1) * mass[:, None]


def query(field, box, y, v, mass, key, slab, s):
    out = reference(field, box, y, v, mass, key, slab, s)
    if field.rest is None:
        return out
    fitted, method = field.rest
    cell = box * slab.cells + jnp.clip(jnp.floor(y), 0, slab.cells - 1).astype(int)
    return out + method.value(fitted, cell, jnp.zeros(len(y), int), y, v)


jax.tree_util.register_pytree_node(
    Field,
    lambda f: ((f.tables, f.left, None if f.rest is None else f.rest[0]),
               None if f.rest is None else f.rest[1]),
    lambda m, a: Field(a[0], a[1], None if m is None else (a[2], m)),
)  # fmt: skip


def before(field, box, y, v, mass, key, slab, s):
    """``F``: the value before this step's collision; ``field.tables`` hold its gain already."""
    cell = box * slab.cells + jnp.clip(jnp.floor(y), 0, slab.cells - 1).astype(int)
    loss = loss_at(field.tables, cell, v)[:, None]
    left = jnp.broadcast_to(field.left, y.shape)
    gain = gain_at(field.tables, left, cell, y, v, s)
    return (1 - loss) * query(field, box, y, v, mass, key, slab, s) + loss * gain


def partner(carry, key, field, box, y, v, mass, layout, here, slab, s):
    ids, _, rank, count = layout
    total, rate = carry
    k = jax.random.split(key, 4)
    cell = box * slab.cells + jnp.floor(y).astype(int)
    n = count[cell]
    u = jax.random.randint(k[0], cell.shape, 0, jnp.maximum(n - 1, 1))
    j = ids[cell, (rank + 1 + u) % jnp.maximum(n, 1)]
    p = basis_slab.pair_rate(v, v[j], mass, mass[j], slab, basis_slab.Theta())
    p = p * jnp.maximum(n - 1, 0)
    angles = jax.random.uniform(k[1], (len(y), 2), jnp.float64)
    vi, vj = basis_slab.scatter(v, v[j], mass, mass[j], angles)
    four = query(field, box, y, vi, mass, k[2], slab, s) - here - here[j]
    four = four + query(field, box, y[j], vj, mass[j], k[3], slab, s)
    return (total + p[:, None] * four, rate + p), None


def learn(t, field, box, y, v, change, rate, here, slab, s):
    """The tables with this step's flow, loss and gain."""
    cells = slab.boxes * slab.cells
    cell = box * slab.cells + jnp.floor(y).astype(int)
    count = jnp.maximum(jnp.bincount(cell, length=cells), 1)
    u = jnp.zeros((cells, 3)).at[cell].add(v) / count[:, None]
    temp = jnp.zeros(cells).at[cell].add(jnp.sum((v - u[cell]) ** 2, axis=1)) / (3.0 * count)
    flow = jnp.concatenate((u, temp[:, None]), axis=1)
    shape = loss_shape(v, flow[cell])
    loss = jnp.zeros(cells).at[cell].add(rate) / jnp.zeros(cells).at[cell].add(shape)
    loss = jnp.nan_to_num(loss)
    t = t._replace(flow=t.flow + flow, loss=t.loss + loss, seen=t.seen + 1.0)
    part = loss_at(t, cell, v)
    target = here + change / jnp.maximum(part, 1e-12)[:, None]
    coef = cell_solve(cell, functions(y, v, s), target, part, cells)
    b = field.left // s.block
    return t._replace(gain=t.gain.at[b].add(coef), steps=t.steps.at[b].add(1.0))


def wall_means(field, key, slab, s):
    """Mean ``F`` of a particle leaving either boundary, per box, ``f64[B, 2, 3]``."""
    k = jax.random.split(key, 3)
    n = slab.boxes * 2 * s.emitted
    box = jnp.repeat(jnp.arange(slab.boxes), 2 * s.emitted)
    wall = jnp.tile(jnp.repeat(jnp.array([1, 2]), s.emitted), slab.boxes)
    mass = jnp.full(n, slab.mass[0])
    v = basis_slab.emit(basis_slab.draw(k[0], (n,)), wall, mass, slab, basis_slab.Theta())
    part = jax.random.uniform(k[1], (n,)) * slab.dt
    y = jnp.where(wall == 1, 0.0, float(slab.cells)) + part * v[:, 1]
    y = jnp.clip(y, 0.0, slab.cells * (1 - 1e-15))
    value = before(field, box, y, v, mass, k[2], slab, s)
    return value.reshape(slab.boxes, 2, s.emitted, 3).mean(2)


def wall_gradients(field, rec, box, y, v, mass, key, slab, s):
    """``f64[B, 3 parameters, 3]``: re-emission derivatives (as ``basis_slab.hit_gradients``), the
    value's by central differences along the emitted velocity's own displacement."""
    wall, left = rec.wall.reshape(-1), rec.left.reshape(-1)
    drift = jnp.asarray([slab.stream[0], -slab.stream[1], 0.0])
    low, top = (wall == 1)[:, None], (wall == 2)[:, None]
    shifts = jnp.stack((jnp.where(low, 0.5 * v, 0.0), jnp.where(top, 0.5 * (v - drift), 0.0),
                        jnp.where(top, drift, 0.0)))  # fmt: skip
    v_in = rec.v_in.reshape(-1, 3)
    # only the re-emitted particles contribute: gather them (counted: ``most``)
    most = len(y) // 4
    rows = jnp.nonzero(wall > 0, size=most, fill_value=0)[0]
    used = (jnp.arange(most) < jnp.sum(wall > 0))[:, None]
    at = (box[rows], y[rows], v[rows], mass[rows], left[rows], v_in[rows], wall[rows])
    body = functools.partial(one_shift, field=field, at=at, key=key, slab=slab, s=s)
    each = jax.lax.map(body, shifts[:, rows]) * used
    total = jnp.zeros((slab.boxes, 3, 3)).at[at[0]].add(jnp.swapaxes(each, 0, 1))
    return total, jnp.sum(wall > 0) > most


def one_shift(dv, field, at, key, slab, s):
    box, y, v, mass, left, v_in, wall = at
    h = s.step
    dy = dv[:, 1] * left
    out = 0.0
    for k in jax.random.split(key, s.draws):
        up = before(field, box, y + h * dy, v + h * dv, mass, k, slab, s)
        down = before(field, box, y - h * dy, v - h * dv, mass, k, slab, s)
        out = out + (up - down) / (2.0 * h * s.draws)
    tally = functools.partial(basis_slab.reward, wall, v_in, mass=mass)
    return out + jax.jvp(tally, (v,), (dv,))[1]


def fit_rest(field, mu, box, y, v, mass, layout, key, slab, s):
    """The polynomial of carried value - reference over the particles that miss."""
    if s.rest is None:
        return field
    ids, valid, _, _ = layout
    known = reference(field, box, y, v, mass, key, slab, s)
    miss = basis_slab.crossing(y, v, slab)[0] == 0
    m = jnp.arange(ids.shape[0]) % slab.cells
    normal = jnp.where(m == 0, 1.0, jnp.where(m == slab.cells - 1, -1.0, 0.0))
    z = jnp.concatenate((y[:, None], v), 1)[ids]
    kind = jnp.zeros(ids.shape, int)
    tab = basis_slab.Tables(ids, valid & miss[ids], z, (mu - known)[ids], kind, normal)
    method = basis_fields.Main(s.rest)
    return field._replace(rest=(method.fit(tab, method.start())[0], method))


def back_step(carry, xs, slab, s, partners, width):
    """Collision k, then the gradient terms and the rewards of move k."""
    mu, t = carry
    rec, left, key = xs
    box = jnp.repeat(jnp.arange(slab.boxes), slab.slots)
    y, mass = rec.y.reshape(-1), jnp.tile(basis_slab.masses(slab), slab.boxes)
    pre, post = rec.v_pre.reshape(-1, 3), rec.v_post.reshape(-1, 3)
    cell = box * slab.cells + jnp.floor(y).astype(int)
    layout = basis_slab.cell_table(cell, slab.boxes * slab.cells, width)
    k = jax.random.split(key, 8)
    field = Field(t, left, None)
    field = fit_rest(field, mu, box, y, post, mass, layout, k[0], slab, s)
    here = query(field, box, y, pre, mass, k[1], slab, s)
    body = functools.partial(partner, field=field, box=box, y=y, v=pre, mass=mass, layout=layout,
                             here=here, slab=slab, s=s)  # fmt: skip
    zero = (jnp.zeros_like(mu), jnp.zeros(len(y)))
    (change, rate), _ = jax.lax.scan(body, zero, jax.random.split(k[2], partners))
    change, rate = change / partners, rate / partners
    after = field._replace(tables=learn(t, field, box, y, pre, change, rate, here, slab, s))
    b = left // s.block
    wall = wall_means(after, k[3], slab, s)
    grads, lost = wall_gradients(after, rec, box, y, pre, mass, k[4], slab, s)
    moved = jnp.any(pre != post, axis=1)[:, None]
    jump = here - query(field, box, y, post, mass, k[1], slab, s)
    lam = mu + change + jnp.where(moved, jump, 0.0)
    lam = lam + basis_slab.reward(rec.wall.reshape(-1), rec.v_in.reshape(-1, 3), pre, mass)
    cross = 0.5 * jnp.sum(change.reshape(slab.boxes, -1, 3), axis=1)
    t = after.tables._replace(wall=after.tables.wall.at[b].add(wall))
    stats = (jnp.sqrt(jnp.mean(lam**2, 0)), jnp.sqrt(jnp.mean(here**2, 0)), lost)
    return (lam, t), (jnp.concatenate((cross[:, None], grads), 1), stats)


@functools.partial(jax.jit, static_argnames=("slab", "s", "partners", "width"))
def backward(rec, key, slab, s, partners=8, width=128):
    """``(gradients f64[B, 4, 3], (rms carried, rms field, overflow) per step)``."""
    mu = jnp.zeros((slab.boxes * slab.slots, 3))
    xs = (rec, slab.steps - 1 - jnp.arange(slab.steps), jax.random.split(key, slab.steps))
    body = functools.partial(back_step, slab=slab, s=s, partners=partners, width=width)
    _, (grads, stats) = jax.lax.scan(body, (mu, start(slab, s)), xs, reverse=True)
    return jnp.sum(grads, axis=0), stats


METHODS = {
    "main": None,
    "gain": Settings(),
    "gain-inv": Settings(columns=5),
    "gain-heat": Settings(columns=13),
    "gain-tilt": Settings(tilt=True, smooth=0.0),
    "gain-q12": Settings(samples=12),
    "gain-mean": Settings(rest="cell:mean"),
    "gain-lin": Settings(rest="cell:lin:adapt1.5:guard32:align0.9:both"),
    "gain-main": Settings(rest=basis_fields.MAIN),
}


def gradients(name, rec, key, slab, width):
    if name == "main":
        method = basis_fields.Main()
        out = basis_slab.backward(rec, key, slab, method, method.start(), 8, width)
        return np.asarray(out[0]), np.asarray(out[1])
    out, (carried, _, lost) = backward(rec, key, slab, METHODS[name], 8, width)
    if np.any(lost):
        raise RuntimeError("more re-emitted particles than wall_gradients holds")
    return np.asarray(out), np.asarray(carried)


def report(case, results, truth):
    """Mean - finite difference (s.e. of both) and the standard deviation per box."""
    d = truth[:, -1]
    fd, fd_se = d.mean(0), d.std(0, ddof=1) / len(d) ** 0.5
    print(f"{case}: finite differences\n{fd}\ns.e.\n{fd_se}")
    for name, parts in results.items():
        g = np.concatenate(parts)
        se = np.hypot(g.std(0, ddof=1) / len(g) ** 0.5, fd_se)
        print(f"== {name}: error | s.e. | sd per box")
        for p, label in enumerate(basis_slab.PARAMETERS):
            print(f"{label:14s}", g.mean(0)[p] - fd[p], "|", se[p], "|", g.std(0)[p])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--case", default="c03", choices=list(basis_slab.CASES))
    ap.add_argument("--per-cell", type=int, default=40)
    ap.add_argument("--boxes", type=int, default=128)
    ap.add_argument("--seeds", type=int, nargs=2, default=(0, 2))
    ap.add_argument("--methods", nargs="+", default=["main", "gain"])
    ap.add_argument("--truth", default="/tmp/chem/adj/interp-basis/fd_{case}_{n}.npz")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    np.set_printoptions(precision=2, suppress=True, linewidth=170)
    slab = basis_slab.CASES[a.case]._replace(per_cell=a.per_cell, boxes=a.boxes)
    results = {name: [] for name in a.methods}
    for seed in range(*a.seeds):
        rec = basis_slab.forward(jax.random.key(seed), slab, basis_slab.Theta(), keep=True)[0]
        cells = np.asarray(jnp.floor(rec.y)).astype(int)
        width = -(-int(max((cells == c).sum(-1).max() for c in range(slab.cells))) // 16) * 16
        for name in a.methods:
            t0 = time.time()
            g, rms = gradients(name, rec, jax.random.key(100 + seed), slab, width)
            results[name].append(g)
            print(f"{name} seed {seed}: {time.time() - t0:.0f} s, width {width}, carried rms first",
                  rms[0], "last", rms[-2], flush=True)  # fmt: skip
            if a.out:
                row = {"case": a.case, "method": name, "seed": seed, "boxes": len(g)}
                row |= {"mean": g.mean(0).tolist(), "sd": g.std(0).tolist()}
                with a.out.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
    report(a.case, results, np.load(a.truth.format(case=a.case, n=a.per_cell))["D"])


if __name__ == "__main__":
    main()
