"""Deterministic normal-shift and window tests. Run from checkout with PYTHONPATH=."""

from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from examples import ensemble_mesh as em
from jax_dsmc import ensemble_device, shape

jax.config.update("jax_enable_x64", True)


def value(x, v, time=0.0):
    # Local (d,s), (u,w). Angular momentum times tangential speed, plus
    # a translated linear profile. Exactly invariant under (x,t) -> (x+hv,t+h).
    d, s = x.T
    u, w, _ = v.T
    return (s * u - d * w) * w + 0.5 * (d - time * u)


def slopes():
    rng = np.random.default_rng(42)
    x = rng.uniform([0.0, -0.5], [0.5, 0.5], (4096, 2))
    v = rng.normal(size=(len(x), 3))
    v[:, 0] = rng.rayleigh(size=len(x))
    q = jnp.array([[0.25, 1.0, 0.0], [0.25, -1.0, 0.0], [1.5, 0.0, 0.0]])
    p = jnp.tile(jnp.array([0.01, 0.0]), (3, 1))
    n = jnp.tile(jnp.array([1.0, 0.0, 0.0]), (3, 1))
    np.testing.assert_allclose(value(p + 0.4 * q[:, :2], q, 0.4), value(p, q), atol=1e-14)
    fd = (value(p + 0.001 * n[:, :2], q) - value(p, q)) / 0.001
    print("normal FD", fd)
    tables = tuple(jnp.asarray(a)[None] for a in (x, v, np.ones(len(x), bool), value(x, v)))
    for poly in ("cubicv", "quadfull", "cubic"):
        _, gx, _ = ensemble_device.cell_query(
            tables,
            jnp.zeros(3, int),
            p,
            q,
            jnp.ones(5),
            0,
            f"cell:{poly}:adapt1.5:guard32:pool1",
            3,
            gradients=True,
            direction=n,
        )
        timing = -0.5 * q[:, 0]
        split = shape.wall_split(gx, q, n, timing)
        along = shape.along_flight(gx, q, timing)
        print(poly, "split", split[:, 0], "along", along[:, 0])
        for g in (split, along):
            np.testing.assert_allclose((q[:, :2] * g).sum(1), -timing, atol=1e-13)
        if poly == "cubic":
            np.testing.assert_allclose(split[:, 0], fd, atol=1e-4)


def timing():
    steps = jnp.arange(8)
    first, width, dt = 4, 2, 0.25
    cot = SimpleNamespace(momentum=jnp.zeros((5, 3)).at[4, 0].set(1.0))
    event = SimpleNamespace(
        face=jnp.array([4]),
        time=jnp.array([0.2]),
        v_in=jnp.array([[1.0, 0.0, 0.0]]),
        v_out=jnp.array([[-1.0, 0.0, 0.0]]),
    )
    with patch.object(shape, "local_distances", return_value=jnp.zeros((8, 1))):
        hit = em._hit_map(
            dict(timing_band=width), None, None, (), cot, steps, first, dt, None, 1.0, 2
        )
    reward, jump = em.drag_rewards(1.0, 2, first, 7, 1.0, width)

    def replay(k):
        r = reward(event, None, None, k)
        t = shape.timing_cotangent(event, jump(event, None, k), dt, 1.0)
        return jnp.stack([r, t], axis=-1)[0]

    actual = jax.vmap(replay)(steps[1:])
    mapped = jnp.einsum("d,kdr->kr", (event.v_in - event.v_out)[0], hit.cot[:-1])
    np.testing.assert_array_equal(mapped, actual)
    np.testing.assert_array_equal(hit.cot[-1], 0.0)
    print("next-step timing, replay", actual[:, 1], "virtual", mapped[:, 1])


if __name__ == "__main__":
    slopes()
    timing()
