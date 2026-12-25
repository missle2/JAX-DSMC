"""Level-set rays for virtual wall hits and ballistic residuals in the adjoint."""

import dataclasses
import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from jax_dsmc.mesh import levelset as ls

# ``free = (1 - CULL_SLACK) k h`` where the window of ``k`` cells is positive: a path of up to
# ``k h`` from a start off the cell faces stays in that window.  Comparing the raw length with
# ``free`` traced every path of exactly ``k h`` (the reference's usual ``radius = 4 h``).
WITHIN = 1.0 - ls.CULL_SLACK - 1.0e-12


class Surface(NamedTuple):
    """Shared across the capture. cot[k] prices a hit in move k+1."""

    body: object
    free: object
    lo: object
    hi: object
    dt: object
    cot: object
    mass: object
    timing_after: object
    radius: object
    diffuse_mean: object = None

    def trace(self, x, v, duration, active=True):
        """First forward crossing in the box. Compact before the 4**D stencil gather."""
        d = self.body.dim
        u = v[:, :d]
        speed = jnp.linalg.norm(u, axis=1)
        safe = jnp.where(speed > 0, speed, 1.0)
        length = jnp.minimum(speed * duration, self.body.reach)
        idx = jnp.floor((x - self.body.lo) / self.body.h).astype(jnp.int32)
        idx = jnp.clip(idx, 0, jnp.array(self.body.coef.shape) - 1)
        clear = self.free[tuple(idx.T)]
        inside = jnp.all((x >= self.lo) & (x <= self.hi), axis=1)
        use = (
            active
            & inside
            & (speed > 0)
            & (length > 0)
            & ((length * WITHIN > clear) | ls._cell_edge(self.body, x))
        )
        count = len(x)
        size = min(4096, count)
        ids, num = ls._near_slots(use, count + (-count) % size)

        def run(i, out):
            rows = jax.lax.dynamic_slice_in_dim(ids, i * size, size)
            q = jnp.maximum(rows, 0)
            t = ls._hit_rows(
                self.body, x[q], u[q] / safe[q, None], speed[q], length[q] / self.body.n_sample
            )
            p = x[q] + jnp.where(jnp.isfinite(t), t, 0.0)[:, None] * u[q]
            n = ls.normal(self.body, p)
            valid = jnp.all((p >= self.lo) & (p <= self.hi), axis=1) & ((n * u[q]).sum(1) < 0.0)
            record = jnp.concatenate((jnp.where(valid, t, jnp.inf)[:, None], n), 1)
            return out.at[jnp.where(rows >= 0, rows, count)].set(record, mode="drop")

        out = jax.lax.fori_loop(
            0,
            (num + size - 1) // size,
            run,
            jnp.zeros((count, d + 1), x.dtype).at[:, 0].set(jnp.inf),
        )
        return out[:, 0], jnp.pad(out[:, 1:], ((0, 0), (0, 3 - d)))

    def crossing(self, x, v, normal):
        t, n = self.trace(x, v, self.dt)
        hit = t < self.dt
        return hit, jnp.where(hit, t, 0.0), jnp.where(hit[:, None], n, normal)


def extended(surface, reach):
    """``surface`` tracing ``reach`` metres ahead at its own sample spacing, the impulse fading
    over the second half: the reference of the wall slope, whose next hit can lie farther
    than the collision step looks (:func:`jax_dsmc.shape.flight_frame_gradients`)."""
    samples = max(surface.body.n_sample, math.ceil(2 * reach / surface.body.h))
    body = dataclasses.replace(surface.body, n_sample=samples)
    return surface._replace(body=body, free=ls.free_path(body), radius=reach)


class Index(NamedTuple):
    """Only the index is scanned. The spline coefficients stay loop invariant."""

    step: object

    def bind(self, surface):
        if not isinstance(surface, Surface):
            raise ValueError("level-set flight needs its matching virtual hit map")
        return Reference(surface, self.step)


class Reference(NamedTuple):
    surface: Surface
    step: object

    def fit(self, tables, scale, split):
        del scale, split
        return Flight(self.surface, self.step, tables[-1].ndim == tables[2].ndim)


class Flight(NamedTuple):
    """The next ballistic impulse, with absolute phase measured from the collision.

    A mapped query has already paid its first hit. Continue from that hit
    in physical space, never from the fictitious start used by the polynomial.
    """

    surface: Surface
    step: object
    scalar: bool

    def value(self, x, v, elapsed, active=True):
        s = self.surface
        speed = jnp.linalg.norm(v[:, : x.shape[-1]], axis=1)
        duration = s.radius / jnp.maximum(speed, 1.0e-30)
        left = (len(s.cot) - 1 - self.step) * s.dt - elapsed
        t, n = s.trace(x, v, jnp.minimum(left, duration), active)
        valid = jnp.isfinite(t)
        travel = jnp.where(valid, t, 0.0)
        total = elapsed + travel
        # A root at an exact step edge belongs to the next move (t < dt).
        moves = jnp.floor(total / s.dt).astype(jnp.int32)
        k = self.step + moves
        cot = s.cot[jnp.minimum(k, len(s.cot) - 1)]
        if s.diffuse_mean is None:
            change = 2 * (v * n).sum(1, keepdims=True) * n
        else:
            change = v - s.diffuse_mean * n
        reward = s.mass * jnp.einsum("ni,nir->nr", change, cot)
        timing = total - moves * s.dt > s.timing_after
        reward = reward.at[:, 1].set(jnp.where(timing, reward[:, 1], 0.0))
        taper = jnp.clip(2 * (1 - travel * speed / s.radius), 0.0, 1.0)
        y = jnp.where((valid & (k < len(s.cot)))[:, None], reward * taper[:, None], 0.0)
        return y[:, 0] if self.scalar else y

    def nodes(self, x, v, valid):
        # All retained nodes miss the first move by construction.
        shape = valid.shape
        x = x.reshape(-1, x.shape[-1])
        v = v.reshape(-1, 3)
        y = self.value(
            x + self.surface.dt * v[:, : x.shape[-1]], v, self.surface.dt, valid.reshape(-1)
        )
        return y.reshape((*shape, *y.shape[1:]))

    def slot_nodes(self, x, v, active, ids, valid):
        """:meth:`nodes` of the node tables ``(x[ids], v[ids], valid)`` from slot arrays
        (``active`` covering every slot a valid entry names): each slot is traced once
        instead of every table place."""
        y = self.value(x + self.surface.dt * v[:, : x.shape[-1]], v, self.surface.dt, active)
        return jnp.where(valid.reshape(valid.shape + (1,) * (y.ndim - 1)), y[ids], 0.0)

    def gradients(self, x, v, active=True):
        """``(d value / dx f64[N, D], d value / dv f64[N, 3])`` of a scalar reference at
        ``elapsed = 0``.  Forward mode: the trace's compacted loop has a traced length."""
        d = x.shape[1]
        value = functools.partial(self.value, elapsed=0.0, active=active)
        columns = []
        for row in jnp.eye(d + 3):
            tangent = (jnp.broadcast_to(row[:d], x.shape), jnp.broadcast_to(row[d:], v.shape))
            columns.append(jax.jvp(value, (x, v), tangent)[1])
        g = jnp.stack(columns, 1)
        return g[:, :d], g[:, d:]

    def __call__(self, x, v):
        # Tagged wall values start at the real wall, with an outgoing velocity.
        return self.value(x, v, 0.0)
