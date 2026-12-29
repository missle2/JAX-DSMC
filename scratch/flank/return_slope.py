"""A tagged thermal particle scatters once with a beam and can return to a planar wall.
The uniform cosine law here is the isotropic equal-mass special case, not Ar's VSS law.
"""

import jax
import jax.numpy as jnp
import numpy as np
from jax_dsmc import ensemble_device as ed, shape

jax.config.update("jax_enable_x64", True)


def return_value(x, v, beam, horizon):
    # Post-collision normal velocity is uniform on [m-r,m+r].
    # A return needs w_n < -x_n/H. Integrate expected normal impulse magnitude.
    r = np.linalg.norm(v - beam, axis=-1) / 2
    m = (v[..., 0] + beam[0]) / 2
    lo = m - r
    cutoff = -x[..., 0] / horizon
    hi = np.clip(cutoff, lo, m + r)
    cw = np.sqrt(np.pi / 2)
    value = (hi - lo) * (cw - (hi + lo) / 2) / (2 * r)
    gn = np.where((lo < cutoff) & (cutoff < m + r), -(cw - cutoff) / (2 * r * horizon), 0.0)
    return value, gn


def run(dim, seed, size=192):
    rng = np.random.default_rng(seed)
    blocks, nq = 48, 32
    x = rng.uniform(-1, 1, (blocks, size, dim))
    x[..., 0] = rng.uniform(0, 1, (blocks, size))
    v = rng.normal(size=(blocks, size, 3))
    v[..., 0] = np.abs(v[..., 0])
    v[:, :nq, 0] = rng.rayleigh(size=(blocks, nq))
    x[:, :nq, 0] = 0.025 * v[:, :nq, 0] * rng.random((blocks, nq))
    q = np.repeat(np.arange(blocks), nq)

    def take(a):
        return a[q, np.tile(np.arange(nq), blocks)]

    u = take(v)[:, :dim]
    normal = np.zeros((len(q), 3))
    normal[:, 0] = 1

    @jax.jit
    def fit(y, width=1.0):
        return ed.cell_query(
            (jnp.asarray(x), jnp.asarray(v), jnp.asarray(x[..., 0]) <= width, y),
            jnp.asarray(q),
            jnp.asarray(take(x)),
            jnp.asarray(take(v)),
            jnp.ones(dim + 3),
            0,
            shape.WEIGHTED_ALONG[7],
            256,
            gradients=True,
            direction=jnp.asarray(normal),
            halfspace=0.25,
        )[1]

    for b in [(-10, 0, 0), (-1, 10, 0)]:
        beam = np.array(b, dtype=float)
        val, gn = return_value(x, v, beam, 0.08)
        truth = normal[:, :dim] * take(gn)[:, None]
        dx = np.zeros(dim)
        dx[0] = 1e-7
        fd = (
            return_value(x + dx, v, beam, 0.08)[0] - return_value(x - dx, v, beam, 0.08)[0]
        ) / 2e-7
        np.testing.assert_allclose(take(fd), truth[:, 0], atol=1e-7)
        raw = np.asarray(fit(jnp.asarray(val)))
        # Split the velocity trace from the distance dependence. The fit
        # weights do not depend on the data, so the two errors add.
        at_wall = return_value(np.zeros_like(x), v, beam, 0.08)[0]
        trace = np.asarray(fit(jnp.asarray(at_wall)))
        move = (u - beam[:dim]) / abs(beam[0])
        ref = np.mean((move * truth).sum(1))
        print(dim, b, "exact", ref)
        for name, grad_error in [
            ("velocity only", trace),
            ("distance", raw - truth - trace),
            ("full", raw - truth),
        ]:
            leak = grad_error - u * ((grad_error * u).sum(1) / (u * u).sum(1))[:, None]
            pieces = leak * move
            print(
                name,
                "raw normal rms, raw tangent rms, projected tangent rms, signed error",
                np.round(
                    [
                        np.mean(grad_error[:, 0] ** 2) ** 0.5,
                        np.mean(grad_error[:, 1:] ** 2) ** 0.5,
                        np.mean(leak[:, 1:] ** 2) ** 0.5,
                        pieces.sum(1).mean() / abs(ref),
                    ],
                    5,
                ),
            )
        # Remove just the finite-return cutoff by continuing the local
        # quadratic in distance through its physical support boundary.
        radius = np.linalg.norm(v - beam, axis=-1) / 2
        d = x[..., 0] / 0.08
        polynomial = at_wall - (np.sqrt(np.pi / 2) * d + 0.5 * d**2) / (2 * radius)
        np.testing.assert_allclose(take(polynomial), take(val), atol=1e-10)
        for label, field, width in [("continued", polynomial, 1.0), ("local", val, 0.30)]:
            assert take(x)[..., 0].max() < width
            alt = np.asarray(fit(jnp.asarray(field), width))
            error = alt - truth
            final = error - u * ((error * u).sum(1) / (u * u).sum(1))[:, None]
            print(
                label,
                "normal rms, projected tangent rms, relative bias",
                np.round(
                    [
                        np.mean(error[:, 0] ** 2) ** 0.5,
                        np.mean(final[:, 1:] ** 2) ** 0.5,
                        (final * move).sum(1).mean() / abs(ref),
                    ],
                    5,
                ),
            )
        for eps in [1, 0.5, 0.25, 0.1, 0]:
            d = u.copy()
            d[:, 1:] *= eps**2
            g = raw + d * (((truth - raw) * u).sum(1) / (d * u).sum(1))[:, None]
            np.testing.assert_allclose((g * u).sum(1), (truth * u).sum(1), atol=1e-10)
            err = (g - truth) * move
            print(
                eps,
                "normal,slide,error / |exact|",
                np.round(
                    [err[:, 0].mean(), err[:, 1:].sum(1).mean(), err.sum(1).mean()] / np.abs(ref), 4
                ),
            )


if __name__ == "__main__":
    for size in (192, 512):
        print("nodes", size)
        for dim in [2, 3]:
            run(dim, 0, size)
