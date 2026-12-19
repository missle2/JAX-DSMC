"""An exact switched FD with a virtual collision bracket and a grid tangent secant."""

import jax
import jax.numpy as jnp
import numpy as np
from jax_dsmc import cell_fit, ensemble_backward

jax.config.update("jax_enable_x64", True)


def lag():
    # Uniform ring of velocities. Each step rotates by alpha with probability p.
    # A switched source injects a signed harmonic at every step. Observe the
    # perpendicular phase of that harmonic over the final 200 steps.
    m = 128
    theta = np.arange(m) * 2 * np.pi / m
    alpha = 2 * np.pi / m
    p = 0.01
    v = jnp.array(np.stack([np.cos(theta), np.sin(theta), np.zeros(m)], 1))
    x = jnp.zeros((1, m, 2))
    basis = ensemble_backward.CELL_BASIS
    field = cell_fit.fit(x, v[None], jnp.ones((1, m), bool), jnp.eye(m)[None], jnp.ones(5), basis)
    fit = np.asarray(cell_fit.evaluate(field, jnp.zeros(m, int), x[0], v, jnp.ones(5), basis))
    np.testing.assert_allclose(fit.sum(1), 1.0, atol=1e-6)
    for k in (2, 4):
        src = np.cos(k * theta) / m
        reward = np.sin(k * theta)

        def forward(h):
            state = np.ones(m) / m
            results = []
            tallies = 0.0
            for i in range(1000):
                state += h * src
                if state.min() < 0:
                    raise AssertionError
                tallies += state @ reward / 200
                results.append(tallies)
                state += (np.roll(state, 1) - state) * p
            return np.array([results[i] - results[i - 200] for i in [299, 999]])

        h = 1e-5
        fd = (forward(h) - forward(-h)) / (2 * h)

        def reverse(proj):
            lam = np.zeros(m)
            total = 0.0
            result = []
            for i in range(1000):
                f = proj @ lam
                lam += (np.roll(f, -1) - f) * p
                if i < 200:
                    lam += reward / 200
                total += src @ lam
                if i in (299, 999):
                    result.append(total)
            return np.array(result)

        np.testing.assert_allclose(reverse(np.eye(m)), fd, atol=1e-7)
        est = reverse(fit)
        print("harmonic", k, "FD", fd, "fitted", est, "lag", np.diff(fd), np.diff(est))
        if k == 2:
            np.testing.assert_allclose(est, fd, rtol=1e-4)
        else:
            assert np.linalg.norm(est) < 1e-4 * np.linalg.norm(fd)


def tangent():
    # Area entering the half plane beyond a fixed tangent as disk radius grows.
    r = 3.0

    def cap(h):
        if h <= 0:
            return 0.0
        return (r + h) ** 2 * np.arccos(r / (r + h)) - r * np.sqrt(h * (2 * r + h))

    d = np.array([(cap(h) - cap(-h)) / (2 * h) for h in [0.1, 0.05, 0.025, 0.0125]])
    print("tangent secants", d, "quadratic extrapolation", (4 * d[1] - d[0]) / 3)
    np.testing.assert_allclose(d[1:] / d[:-1], 2**-0.5, rtol=0.01)


if __name__ == "__main__":
    lag()
    tangent()
