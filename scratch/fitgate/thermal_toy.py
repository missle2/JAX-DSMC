"""Manufactured diffuse increments with analytic thermal means, in thermal units."""

import jax
import jax.numpy as jnp
import numpy as np
from jax_dsmc import sampling
from jax_dsmc.constants import K_BOLTZ

jax.config.update("jax_enable_x64", True)


def main():
    count = 131072
    keys = jax.random.split(jax.random.key(71), 3)

    def draw(key, theta, sign):
        z, r = sampling.standard_diffuse_draws(key, count)
        n = jnp.broadcast_to(jnp.array([np.cos(theta), np.sin(theta), 0.0]), z.shape)
        t = jnp.stack([-n[:, 1], n[:, 0], n[:, 2]], axis=1)
        b = sampling.diffuse_velocity_general(
            z, r, n, jnp.ones((count, 1)), K_BOLTZ, jnp.zeros_like(n), -n + sign * t
        )
        return np.asarray(b[:, 0])

    # Nonlinear continuation b_x^2, with the random part of the immediate impulse -b_x.
    f = lambda b: b * b - b
    mean = lambda theta: 1 + np.cos(theta) ** 2 - np.sqrt(np.pi / 2) * np.cos(theta)
    theta = 1.1
    pre = f(draw(keys[0], theta, 1))
    for angle in [theta, theta + 0.04]:
        truth = mean(angle) - mean(theta)
        for name, key, sign in [
            ("independent", keys[1], -1),
            ("shared key", keys[0], -1),
            ("wall frame", keys[0], 1),
        ]:
            jump = f(draw(key, angle, sign)) - pre
            se = jump.std() / np.sqrt(count)
            print(angle, name, "error, se, sd", jump.mean() - truth, se, jump.std())
            assert abs(jump.mean() - truth) <= 6 * se + 1e-13
            if angle == theta and name == "wall frame":
                np.testing.assert_array_equal(jump, 0.0)
    # If the pre state misses, two positive post terms have no negative to cancel.
    other = f(draw(keys[2], theta, 1))
    print(
        "miss, two identical posts, shared / independent variance",
        np.var(2 * pre) / np.var(pre + other),
    )
    print(
        "lost second moment at mean velocity", mean(theta) - f(np.sqrt(np.pi / 2) * np.cos(theta))
    )


if __name__ == "__main__":
    main()
