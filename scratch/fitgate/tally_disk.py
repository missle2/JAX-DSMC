"""Independent single-hit check of the specular impulse derivative on oblique beams."""

import dataclasses
import jax
import jax.numpy as jnp
import numpy as np
from jax_dsmc.mesh import levelset as ls

jax.config.update("jax_enable_x64", True)


def test_disk():
    body = ls.from_analytic(
        jnp.array([5.0, 5.0]), 3.0, np.array([0.0, 0.0]), 0.0625, (161, 161), n_sample=16
    )
    # Use fixed rays with an impact 0.04 m from their start. Include incidence down to 0.02.
    p, theta = np.meshgrid(
        np.r_[np.linspace(-0.99, 0.99, 101), -0.9998, 0.9998],
        np.linspace(0, 2 * np.pi, 24, endpoint=False),
    )
    p, theta = p.ravel(), theta.ravel()
    v = np.stack([np.cos(theta), np.sin(theta)], 1)
    e = np.stack([-v[:, 1], v[:, 0]], 1)
    c = np.sqrt(1 - p * p)
    n = p[:, None] * e - c[:, None] * v
    x = 5 + 3 * n - 0.04 * v
    # Exact radius derivative at fixed physical impact parameter, speed and mass one.
    dn = -(p[:, None] * e + (p * p / c)[:, None] * v) / 3
    exact = 2 * (-p * p / c / 3 * n[:, 0] - c * dn[:, 0])

    def drag(s):
        mesh = dataclasses.replace(body, coef=body.coef - s, grazing=0.01)
        time = ls.hit_body(x, v, mesh)
        normal = ls.normal(mesh, x + time[:, None] * v)
        return 2 * jnp.sum(normal * v, axis=1) * normal[:, 0]

    val = drag(0.0)
    assert np.isfinite(val).all()
    ad = np.asarray(jax.jit(jax.jacfwd(drag))(0.0))
    fd = np.asarray((drag(1e-6) - drag(-1e-6)) / 2e-6)
    for mask in [c > 0.1, c < 0.1]:

        def rel(y):
            return np.linalg.norm((ad - y)[mask]) / np.linalg.norm(y[mask])

        print(mask.sum(), rel(fd), rel(exact))
        assert rel(fd) < 1e-4 and rel(exact) < 0.01
    # Individual projection onto drag, without cancellation from beam symmetry.
    weights = jnp.cos(theta) + 0.3 * jnp.sin(theta)
    rev = jax.grad(lambda s: drag(s) @ weights)(0.0)
    np.testing.assert_allclose(rev, ad @ weights, rtol=1e-10)


if __name__ == "__main__":
    test_disk()
