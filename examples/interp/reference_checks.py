"""Exact checks of :mod:`reference_gain`; each also fails when the term it tests is dropped.

PYTHONPATH=. python3 -m examples.interp.reference_checks
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from examples.interp import bench, cases, reference_gain


def states(ctx, key, n=2000):
    """Random states within one cell of the wall, where main's one-hit reference is not faded."""
    k = jax.random.split(key, 2)
    x = jax.random.uniform(k[0], (n, 2)) * jnp.array([cases.WIDTH, 2.0])
    v = ctx.law.thermal * jax.random.normal(k[1], (n, 3))
    cell = cases.slab_cell(x, 8)
    return bench.make_points(ctx, cell, x, v, jnp.zeros(n, jnp.int32))


def filled(ctx, method, gain, wall, loss):
    """A field whose gain is one set of coefficients everywhere, and the wall's value constant."""
    t = method.init_memory(ctx)
    flow = jnp.array([0.0, 0.0, 0.0, 1.0]) * ctx.law.thermal**2
    t = t._replace(
        gain=t.gain.at[..., 0].set(jnp.asarray(gain)), wall=t.wall + wall,
        steps=t.steps + 1.0, seen=t.seen + 1.0, flow=t.flow + flow,
        loss=t.loss + loss / reference_gain.loss_shape(jnp.zeros(3), flow),
    )  # fmt: skip
    s, r = ctx.law.S, ctx.count.shape[-1]
    return reference_gain.Field(ctx, t, jnp.zeros((ctx.C, s, r)), method)


def relative(a, b):
    return float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))


def main():
    ctx = cases.slab_context(cases.SLABS["slab_spec"])
    method = dataclasses.replace(reference_gain.METHODS["gain-spec"], width=160)
    p, key = states(ctx, jax.random.key(0)), jax.random.key(1)
    free = ctx._replace(push=0 * ctx.push)
    # the kinetic energy: a collision invariant that a specular wall keeps
    energy = np.zeros(10)
    energy[4] = 1.0
    exact = jnp.sum((p.v / ctx.scale[-1]) ** 2, axis=1)[:, None]
    bounce = filled(free, method, energy, 0.0, 0.1).reference(p, key)
    without = dataclasses.replace(method, specular=False)
    stop = filled(free, without, energy, 0.0, 0.1).reference(p, key)
    print("energy invariant, specular wall: error", relative(bounce, exact),
          "; without the flight after the hit", relative(stop, exact))  # fmt: skip
    # no collisions: the mean reward of the first hit, wherever it is
    hot = cases.slab_context(cases.SLABS["slab"])
    full = hot._replace(push=0 * hot.push + hot.push[-2])
    plain = filled(full, without, 0 * energy, 0.0, 0.0).reference(p, key)
    print("no collisions: difference from main's first-hit reward",
          relative(plain, bench.OneHit(full)(p)))  # fmt: skip
    # a constant carried by gain and wall value alike; dropping w loses it
    one = np.zeros(10)
    one[0] = 1.0
    quiet = hot._replace(push=0 * hot.push)
    both = filled(quiet, without, one, 1.0, 0.1).reference(p, key)
    lost = filled(quiet, without, one, 0.0, 0.1).reference(p, key)
    print("constant: error", relative(both, jnp.ones_like(both)), "; without w",
          relative(lost, jnp.ones_like(lost)))  # fmt: skip


if __name__ == "__main__":
    main()
