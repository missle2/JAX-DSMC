"""Wall translation changes only the time of a specular plane hit."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from examples.ensemble_mesh import drag_rewards, timing_band_setting
from jax_dsmc.shape import timing_cotangent

jax.config.update("jax_enable_x64", True)


def beam(width, power):
    # Incoming speed 2, unit mass. Positive displacement brings arrival forward by s/2.
    dt = 0.01
    steps = jnp.arange(300)[None, :]
    a, b = 1.0, 3.0
    speed = 2.0
    v = jnp.array([speed, 0.0, 0.0])
    events = SimpleNamespace(
        v_in=v, v_out=-v, face=jnp.full_like(steps, 4), time=jnp.full(steps.shape, dt / 2)
    )
    band, k = timing_band_setting(width)
    _, jump = drag_rewards(1.0, 2, 100, 299, 1.0, k)
    cot = timing_cotangent(events, jump(events, None, steps), dt, band)

    def cumulative(t):
        return t ** (power + 1) / (power + 1)

    count = cumulative((steps + 1) * dt) - cumulative(steps * dt)
    est = float(-jnp.sum(cot * count) / speed)

    def obj(s):
        return 2 * speed * (cumulative(b + s / speed) - cumulative(a + s / speed))

    eps = 1.0e-5
    fd = (obj(eps) - obj(-eps)) / (2 * eps)
    exact = 2 * (b**power - a**power)
    np.testing.assert_allclose(fd, exact, atol=1.0e-8)
    expected = exact - (2 * (b - a) * width * dt if power == 2 else 0.0)
    np.testing.assert_allclose(est, expected, atol=1.0e-10)
    print(width, power, fd, est)


if __name__ == "__main__":
    for p in [0, 1, 2]:
        for w in [1, 10]:
            beam(w, p)
