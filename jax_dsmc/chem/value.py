"""How every part of the reacting adjoint asks for the value of a particle state.

The value ``lambda(state)`` is the expected future reward of one more particle in that state, ``R``
reward columns at once.  A *field* is a pytree with one method,

    field.value(points) -> f64[B, R]

whose row ``b`` depends only on row ``b`` of ``points``; a row of species -1 (no particle) is 0.
The estimators (collisions, walls, sources, shape) take any field, so they are tested here against
known ones (:class:`Invariant`, :class:`Smooth`), and use the fitted fields of ``chem/fields.py``
in a run.  :func:`slopes` differentiates any of them.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp

from jax_dsmc.chem.energy import Internal
from jax_dsmc.constants import K_BOLTZ


class Points(NamedTuple):
    """States at which a value is wanted, ``B`` rows."""

    cell: jax.Array  # i32[B], collision cell
    species: jax.Array  # i32[B], -1: no particle
    x: jax.Array  # f64[B, D]
    v: jax.Array  # f64[B, 3]
    internal: Internal
    normal: jax.Array | None = None  # f64[B, 3], nearest surface's, into the gas; 0: none near


class Slopes(NamedTuple):
    """Derivatives of the ``R`` values with respect to a point's continuous state."""

    x: jax.Array  # f64[B, R, D]
    v: jax.Array  # f64[B, R, 3]
    erot: jax.Array  # f64[B, R]
    evib: jax.Array  # f64[B, R], 0 meaning for discrete levels: use level differences there


class Invariant(NamedTuple):
    """``lambda = mu_s + m_s b . v + c (m_s |v|^2 / 2 + erot + evib + h_s)``: a collision invariant
    (every increment of it is 0) when ``mu_s`` counts atoms and ``h_s`` matches the heats."""

    mass: jax.Array  # f64[S]
    mu: jax.Array  # f64[S, R]
    b: jax.Array  # f64[3, R]
    c: jax.Array  # f64[R]
    h: jax.Array  # f64[S]

    def value(self, points):
        s = jnp.maximum(points.species, 0)
        m = self.mass[s]
        energy = 0.5 * m * jnp.sum(points.v**2, axis=1)
        energy = energy + points.internal.erot + points.internal.evib + self.h[s]
        out = self.mu[s] + m[:, None] * (points.v @ self.b) + energy[:, None] * self.c
        return no_particle(points, out)


class Smooth(NamedTuple):
    """A smooth value that is no polynomial and differs between species: with ``w`` the velocity
    over the species' thermal speed at ``temp`` and ``e`` the internal energies over ``k temp``,
    ``a + b sin(k . x + p) + tanh(g . w) + d exp(-|w - w0|^2 / 8) + r e_rot / (1 + e_rot) + q ...``.
    """

    mass: jax.Array  # f64[S]
    temp: jax.Array
    a: jax.Array  # f64[S, R]
    b: jax.Array  # f64[S, R]
    k: jax.Array  # f64[S, D, R]
    p: jax.Array  # f64[S, R]
    g: jax.Array  # f64[S, 3, R]
    d: jax.Array  # f64[S, R]
    w0: jax.Array  # f64[S, 3, R]
    r: jax.Array  # f64[S, R], rotation
    q: jax.Array  # f64[S, R], vibration

    def value(self, points):
        s = jnp.maximum(points.species, 0)
        w = points.v / jnp.sqrt(K_BOLTZ * self.temp / self.mass[s])[:, None]
        er = points.internal.erot / (K_BOLTZ * self.temp)
        ev = points.internal.evib / (K_BOLTZ * self.temp)
        wave = jnp.sin(jnp.einsum("bd,bdr->br", points.x, self.k[s]) + self.p[s])
        turn = jnp.tanh(jnp.einsum("bd,bdr->br", w, self.g[s]))
        bump = jnp.exp(-jnp.sum((w[:, :, None] - self.w0[s]) ** 2, axis=1) / 8.0)
        out = self.a[s] + self.b[s] * wave + turn + self.d[s] * bump
        out = out + self.r[s] * (er / (1.0 + er))[:, None] + self.q[s] * (ev / (1.0 + ev))[:, None]
        return no_particle(points, out)


def smooth_field(key, mass, temp, dim, length, columns=1):
    """A random :class:`Smooth` field varying over ``length`` in space."""
    n, keys = mass.shape[0], jax.random.split(key, 9)
    normal = functools.partial(jax.random.normal, dtype=jnp.float64)
    return Smooth(
        mass=mass, temp=jnp.asarray(temp, jnp.float64),
        a=normal(keys[0], (n, columns)), b=0.5 * normal(keys[1], (n, columns)),
        k=normal(keys[2], (n, dim, columns)) / length,
        p=normal(keys[3], (n, columns)), g=0.3 * normal(keys[4], (n, 3, columns)),
        d=normal(keys[5], (n, columns)), w0=normal(keys[6], (n, 3, columns)),
        r=normal(keys[7], (n, columns)), q=normal(keys[8], (n, columns)),
    )  # fmt: skip


def no_particle(points, value):
    """``value`` with the rows of species -1 set to 0."""
    return jnp.where((points.species >= 0)[:, None], value, 0.0)


def _along(field, points, tangent):
    return jax.jvp(field.value, (points,), (tangent,))[1]


def _tangent(points, **moved):
    """A tangent of ``points`` that is zero except for the arrays in ``moved``."""
    zero = jax.tree.map(_no_change, points)
    internal = zero.internal._replace(**{k: v for k, v in moved.items() if k in ("erot", "evib")})
    return zero._replace(internal=internal, **{k: v for k, v in moved.items() if k in ("x", "v")})


def _no_change(a):
    if jnp.issubdtype(a.dtype, jnp.floating):
        return jnp.zeros_like(a)
    return jnp.zeros(a.shape, jax.dtypes.float0)


def slopes(field, points):
    """:class:`Slopes` of any field: one forward derivative per direction."""
    dim, ones = points.x.shape[1], jnp.ones_like(points.v[:, 0])
    dx = [_along(field, points, _tangent(points, x=jnp.zeros_like(points.x).at[:, d].set(1.0)))
          for d in range(dim)]  # fmt: skip
    dv = [_along(field, points, _tangent(points, v=jnp.zeros_like(points.v).at[:, d].set(1.0)))
          for d in range(3)]  # fmt: skip
    return Slopes(
        x=jnp.stack(dx, axis=-1),
        v=jnp.stack(dv, axis=-1),
        erot=_along(field, points, _tangent(points, erot=ones)),
        evib=_along(field, points, _tangent(points, evib=ones)),
    )
