"""Exact values for the interpolant test.

**Slab** (:func:`solve_slab`).  A gas at rest in equilibrium between a wall at ``x = 0`` (diffuse at
the gas temperature, or specular) and a specular wall at ``x = L``.  Its distribution is a known
Maxwellian for all times, so the backward equation of the DSMC step (move, then collide with
partners from the same cell),

    B_k = [hit during move k+1]  reward + E F_(k+1)(re-emitted),   [no hit]  F_(k+1)(x + v dt, v)
    F_k = B_k + C_k,             C_k = dt L* B_k,

is linear with known coefficients.  It is solved on a lattice of (x, v_x, |v_yz|) whose v_x
spacing makes every flight a whole number of x spacings: flights are exact and the jump
``x = -v_x dt`` is never smeared.  L* is main's VSS kernel integrated by quadrature.  Between
lattice points only the smooth gain part of C_k is interpolated; the loss, the flights and the
hits are followed exactly (:meth:`SlabValue.before`).  Species A, B of equal mass may turn into
each other in collisions and at the wall at rates that keep the composition uniform, so scarce
and reacting cases are exact too.

**Network** (:class:`DiskValue`).  Main's known_value.py: next-hit impulse plus a network trained on
the dumps' carried values.  Realistic, but trained on the output of main's own backward.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from examples.interp import bench
from jax_dsmc.collide.vss import collision_rate, scatter

jax.config.update("jax_enable_x64", True)


class Lattice(NamedTuple):
    h: float  # x spacing
    x: jax.Array  # f64[X]
    u: jax.Array  # f64[U], v_x in thermal speeds
    s: jax.Array  # f64[P], |v_yz| in thermal speeds
    c: float  # thermal speed


def lattice(length, dt, thermal, fine, multiple=1):
    """``fine`` points per 0.5 m; the largest velocity index is a multiple of ``multiple``."""
    h = 0.5 / fine
    top = int(np.ceil(5.2 * thermal * dt / h / multiple)) * multiple
    return Lattice(h, jnp.asarray((np.arange(round(length / h)) + 0.5) * h),
                   jnp.asarray(np.arange(-top, top + 1) * h / dt / thermal),
                   jnp.asarray(np.arange(15) * 0.375), thermal)  # fmt: skip


def cubic(t, size, low=0):
    """Rows (none below ``low``) and weights of the 4-point Lagrange interpolation at ``t``."""
    i = jnp.clip(jnp.floor(t).astype(jnp.int32) - 1, low, size - 4)
    d = t - i
    w = jnp.stack([
        -(d - 1) * (d - 2) * (d - 3) / 6, d * (d - 2) * (d - 3) / 2,
        -d * (d - 1) * (d - 3) / 2, d * (d - 1) * (d - 2) / 6,
    ], -1)  # fmt: skip
    return i[..., None] + jnp.arange(4), w


def velocity_weights(lat, u, s, leaving=False):
    """Indices and weights ``[..., 16]`` of the (v_x, |v_yz|) lattice; ``leaving``: from the points
    ``v_x >= 0`` alone (next to the wall the value jumps to those that hit)."""
    nu, ns = len(lat.u), len(lat.s)
    low = nu // 2 if leaving else 0
    iu, wu = cubic(jnp.clip((u - lat.u[0]) / (lat.u[1] - lat.u[0]), 0, nu - 1), nu, low)
    js, ws = cubic(jnp.clip(s / lat.s[1], 0, ns - 1), ns)
    index = iu[..., :, None] * ns + js[..., None, :]
    weight = wu[..., :, None] * ws[..., None, :]
    return index.reshape(*u.shape, 16), weight.reshape(*u.shape, 16)


# ---- the collision operator ---------------------------------------------------------------------
def _partner_nodes():
    """Quadrature of the partner's Maxwellian: ``(f64[W, 3], weight)``, thermal speeds."""
    a, wa = np.polynomial.hermite_e.hermegauss(12)
    e, we = np.polynomial.laguerre.laggauss(6)  # e = |w_yz|^2 / 2
    phi = 2 * np.pi * (np.arange(8) + 0.5) / 8
    g = np.stack(np.meshgrid(a, np.sqrt(2 * e), phi, indexing="ij"), -1).reshape(-1, 3)
    w = np.einsum("i,j,k->ijk", wa / wa.sum(), we / we.sum(), np.full(8, 1 / 8)).ravel()
    return np.stack([g[:, 0], g[:, 1] * np.cos(g[:, 2]), g[:, 1] * np.sin(g[:, 2])], 1), w


def _angle_nodes():
    z, w = np.polynomial.legendre.leggauss(8)
    chi, eps = np.meshgrid(0.5 * (z + 1), (np.arange(8) + 0.5) / 8, indexing="ij")
    return chi.ravel(), eps.ravel(), np.repeat(0.5 * w, 8) / 8


def _operator_row(state, lat, law, nodes):
    """Rows of the matrices for one lattice velocity: own and partner's gain, each plain and
    weighted with the species-change factor ``E / (E + energy)``, and the loss rate."""
    w, ww, chi, eps, wa = nodes
    c = lat.c
    vi = jnp.broadcast_to(jnp.array([state[0], state[1], 0.0]) * c, w.shape)
    vj = w * c
    q = ww * collision_rate(vi, vj, 0, 0, law.sp)
    energy = 0.25 * law.mass * jnp.sum((vi - vj) ** 2, axis=1)
    part = energy / (energy + law.energy)
    angles = functools.partial(scatter, isp=0, jsp=0, sp=law.sp)
    wide = functools.partial(jnp.broadcast_to, shape=(len(chi), *w.shape))
    a = angles(wide(vi), wide(vj), u_chi=chi[:, None], u_eps=eps[:, None])
    size = len(lat.u) * len(lat.s)
    rows = []
    for v in a:
        index, weight = velocity_weights(lat, v[..., 0] / c, jnp.hypot(v[..., 1], v[..., 2]) / c)
        for factor in (q, q * part):
            full = weight * (wa[:, None] * factor)[..., None]
            rows.append(jnp.zeros(size).at[index.ravel()].add(full.ravel()))
    index, weight = velocity_weights(lat, w[:, 0], jnp.hypot(w[:, 1], w[:, 2]))
    rows.append(jnp.zeros(size).at[index.ravel()].add((weight * q[:, None]).ravel()))
    return jnp.stack(rows), jnp.sum(q)


@jax.jit
def operator(lat, law):
    """``(K f64[V, 5, V], nu f64[V])`` per unit of ``Context.rate``."""
    u, s = jnp.meshgrid(lat.u, lat.s, indexing="ij")
    nodes = tuple(jnp.asarray(a) for a in (*_partner_nodes(), *_angle_nodes()))
    row = functools.partial(_operator_row, lat=lat, law=law, nodes=nodes)
    return jax.lax.map(row, jnp.stack([u.ravel(), s.ravel()], 1), batch_size=8)


def gains(value, k, law, share, per_cell):
    """``(own gain f64[S, X, V], partner's gain minus its loss f64[S, C, V])`` of ``value
    f64[S, X, V]``: the first at the particle's own place, the second a mean over its cell."""
    stay = 1.0 - (law.gas.sum(1) - jnp.diagonal(law.gas))
    to = law.gas * (1 - jnp.eye(law.S))
    changed = jnp.einsum("ab,bxv->axv", to, value) - (1 - stay)[:, None, None] * value
    own = value @ k[:, 0].T + changed @ k[:, 1].T
    mean = jnp.einsum("a,axv->xv", share, value).reshape(-1, per_cell, value.shape[-1]).mean(1)
    mean_c = jnp.einsum("a,axv->xv", share, changed).reshape(-1, per_cell, value.shape[-1]).mean(1)
    other = mean @ (k[:, 2] - k[:, 4]).T + mean_c @ k[:, 3].T
    return own, jnp.broadcast_to(other, (law.S, *other.shape))


# ---- the solution -------------------------------------------------------------------------------
class SlabValue(NamedTuple):
    """The solved backward problem: smooth parts of C_k for every step, and the wall's mean."""

    lat: Lattice
    ctx: bench.Context  # step 0's; prices of move k + 1 + m are rows k + m
    rate: jax.Array  # expected collisions per (sigma g)
    nu: jax.Array  # f64[V], loss rate per rate
    own: jax.Array  # f32[M, S, X, V]
    other: jax.Array  # f32[M, S, C, V]
    wall: jax.Array  # f64[M, S, T]: mean F_(k+1) after a re-emission with t/dt = 0..1 left
    length: float
    dt: float

    def smooth(self, k, x, v, species):
        """Gain part of C_k and the loss probability, ``(f64[Q], f64[Q])``."""
        lat = self.lat
        index, w = velocity_weights(lat, v[:, 0] / lat.c, jnp.hypot(v[:, 1], v[:, 2]) / lat.c)
        ix, wx = cubic(x / lat.h - 0.5, len(lat.x))
        own = self.own[k][species[:, None, None], ix[:, :, None], index[:, None]]
        per = self.other.shape[2]
        cell = jnp.clip((x / self.length * per).astype(jnp.int32), 0, per - 1)
        other = self.other[k][species[:, None], cell[:, None], index]
        value = jnp.einsum("qij,qi,qj->q", own.astype(float), wx, w)
        return value + jnp.sum(other * w, 1), self.rate * jnp.sum(self.nu[index] * w, axis=1)

    def before(self, k, x, v, species):
        """``B_k f64[Q]``: every later flight, hit and gain followed exactly."""
        u = v[:, 0]
        price = _mean_pay(self.ctx, -jnp.abs(u), species)  # f64[M + 1, Q]
        loss = self.smooth(0, x, v, species)[1]
        init = (jnp.zeros_like(x), jnp.ones_like(x), x, u)
        step = functools.partial(self._follow, v=v, species=species, price=price, loss=loss)
        return jax.lax.fori_loop(k + 1, self.own.shape[0] + 1, step, init)[0]

    def _follow(self, move, carry, v, species, price, loss):
        total, weight, x, u = carry
        end = x + u * self.dt
        hit = end < 0
        used = jnp.where(hit, x / jnp.where(hit, -u, 1.0), 0.0) / self.dt
        last = self.own.shape[0]
        t = self.wall.shape[2] - 1
        ix, wx = cubic((1 - jnp.clip(used, 0, 1)) * t, t + 1)
        table = self.wall[jnp.minimum(move, last) - 1]
        mean = jnp.sum(table[species[:, None], ix] * wx, axis=1)
        diffuse = self.ctx.law.diffuse  # 1 or 0
        total = total + jnp.where(hit, weight * (price[move - 1] + diffuse * mean), 0.0)
        weight = jnp.where(hit, weight * (1 - diffuse), weight)
        end = jnp.where(end > self.length, 2 * self.length - end, jnp.abs(end))
        u = jnp.where(hit | (x + u * self.dt > self.length), -u, u)
        gain, _ = self.smooth(jnp.minimum(move, last - 1), end, v.at[:, 0].set(u), species)
        inside = move < last
        total = total + jnp.where(inside, weight * gain, 0.0)
        return total, weight * jnp.where(inside, 1 - loss, 1.0), end, u

    def after(self, k, x, v, species):
        """``F_k`` (0 after the last step)."""
        gain, loss = self.smooth(jnp.minimum(k, self.own.shape[0] - 1), x, v, species)
        value = (1 - loss) * self.before(k, x, v, species) + gain
        return jnp.where(k < self.own.shape[0], value, 0.0)

    def increment(self, k, x, v, species):
        """``C_k``."""
        gain, loss = self.smooth(k, x, v, species)
        return gain - loss * self.before(k, x, v, species)


def _mean_pay(ctx, u, species):
    """Mean reward of a hit with normal velocity ``u < 0`` in every later move, ``[M + 1, Q]``."""
    law = ctx.law
    out = law.diffuse * jnp.sqrt(jnp.pi / 2) * law.thermal - (1 - law.diffuse) * u
    push = ctx.push[:, :, 0, 0][:, species]
    return law.mass * (u - out) * push + ctx.count[:, :, 0][:, species]


def _wall_mean(value, lat, law, dt, times):
    """``f64[S, T]``: mean of F after a diffuse re-emission with the time ``times dt`` left."""
    e, we = np.polynomial.laguerre.laggauss(24)
    s2, ws = np.polynomial.laguerre.laggauss(6)
    u, s = (jnp.asarray(a.ravel()) for a in np.meshgrid(np.sqrt(2 * e), np.sqrt(2 * s2)))
    w = jnp.asarray((we[None] * ws[:, None]).ravel())
    index, wv = velocity_weights(lat, u, s, leaving=True)
    x = times[:, None] * dt * u[None] * lat.c
    ix, wx = cubic(x / lat.h - 0.5, len(lat.x))
    part = value[:, ix[:, :, :, None], index[None, :, None]]  # (S, T, W, 4, 16)
    mean = jnp.einsum("stwij,twi,wj,w->st", part, wx, wv, w / w.sum())
    mix = law.wall * (1 - jnp.eye(law.S))
    return (mix + jnp.diag(1 - mix.sum(1))) @ mean


def _back(carry, k, lat, ctx, k_op, nu, rate, share, per_cell, times, price, keep):
    """One backward step on the lattice: F_(k+1) -> F_k and the parts to keep."""
    after = carry  # f64[S, X, U, P]
    law = ctx.law
    n_u, n_s = len(lat.u), len(lat.s)
    shift = jnp.arange(n_u) - n_u // 2
    size = len(lat.x)
    row = jnp.arange(size)[:, None] + shift[None]
    hit, far = row < 0, row >= size
    back = jnp.arange(n_u)[None]
    u_row = jnp.where(far | hit, n_u - 1 - back, back)
    x_row = jnp.where(far, 2 * size - 1 - row, jnp.where(hit, -1 - row, row))
    moved = after[:, x_row, u_row]  # (S, X, U, P)
    mean = _wall_mean(after.reshape(law.S, len(lat.x), -1), lat, law, ctx.dt, times)
    left = 1 - lat.x[:, None] / jnp.where(shift < 0, -shift * lat.h, 1.0)[None]
    ix, wx = cubic(jnp.clip(left, 0, 1) * (len(times) - 1), len(times))
    new = jnp.sum(mean[:, ix] * wx[None], -1)  # (S, X, U)
    pay = price[:, k][:, None, :]
    ahead = law.diffuse * new[..., None] + (1 - law.diffuse) * moved
    before = jnp.where(hit[None, ..., None], ahead + pay[..., None], moved)
    flat = before.reshape(law.S, size, n_u * n_s)
    own, other = gains(flat, k_op, law, share, per_cell)
    f = flat * (1 - rate * nu) + rate * (own + jnp.repeat(other, per_cell, axis=1))
    own = own.reshape(after.shape)[:, keep // 2 :: keep, ::keep]
    other = other.reshape(law.S, -1, n_u, n_s)[:, :, ::keep]
    out = (rate * own.reshape(*own.shape[:2], -1), rate * other.reshape(*other.shape[:2], -1), mean)
    return f.reshape(after.shape), jax.tree.map(_single, out)


def _single(a):
    return a.astype(jnp.float32)


def solve_slab(ctx, rate, share, length, cells, steps, fine=64):
    """:class:`SlabValue` for ``steps`` collision steps, each followed by one move.

    The lattice velocity nearest 0 never hits, while half of the real slow particles do: an
    error of first order in the spacing.  Two solutions, spacings 1 and 1/3, remove it."""
    solve = functools.partial(_solve, ctx=ctx, rate=rate, share=share, length=length, cells=cells,
                              steps=steps, fine=fine)  # fmt: skip
    lat, nu, coarse = solve(keep=1)
    _, _, better = solve(keep=3)
    own, other, wall = jax.tree.map(_extrapolate, coarse, better)
    return SlabValue(lat, ctx, rate, nu, own, other, wall.astype(float), length, float(ctx.dt))


def _extrapolate(coarse, better):
    return 1.5 * better - 0.5 * coarse


def _solve(ctx, rate, share, length, cells, steps, fine, keep):
    """Solution at ``keep`` (odd) times the resolution, stored on the points of ``fine``."""
    out = lattice(length, float(ctx.dt), float(ctx.law.thermal), fine)
    lat = lattice(length, float(ctx.dt), float(ctx.law.thermal), fine * keep, keep)
    k_op, nu = operator(lat, ctx.law)
    price = jnp.stack([_mean_pay(ctx, lat.u * lat.c, jnp.full(len(lat.u), s, jnp.int32))
                       for s in range(ctx.law.S)])  # fmt: skip
    zero = jnp.zeros((ctx.law.S, len(lat.x), len(lat.u), len(lat.s)))
    body = functools.partial(
        _back, lat=lat, ctx=ctx, k_op=k_op, nu=nu, rate=rate, share=share, keep=keep,
        per_cell=len(lat.x) // cells, times=jnp.linspace(0.0, 1.0, 33), price=price,
    )  # fmt: skip
    _, parts = jax.lax.scan(body, zero, jnp.arange(steps), reverse=True)
    return out, nu.reshape(len(lat.u), -1)[::keep].ravel(), parts
