"""Test a three-moment streamwise impulse reference against the VSS angular law."""

import numpy as np
import jax
import jax.numpy as jnp

from return_slope import shape, ed


def vss(x, v, beam, horizon, alpha=1.4, moments=False):
    # Integrate over scattering directions specified in the wall frame.
    # The relative velocity defines the density's polar axis.
    r = np.linalg.norm(v - beam, axis=-1) / 2
    m = (v[..., 0] + beam[0]) / 2
    cost = (v[..., 0] - beam[0]) / (2 * r)
    sint = np.sqrt(np.maximum(0, 1 - cost**2))
    cut = -x[..., 0] / horizon
    high = np.clip((cut - m) / r, -1, 1)
    cphi = np.cos((np.arange(32) + 0.5) * 2 * np.pi / 32)

    axis = beam / np.linalg.norm(beam)
    mean_drag = ((v + beam) * axis).sum(-1) / 2 - axis[0] * np.sqrt(np.pi / 2)
    tangent = ((v - beam)[..., 1:] * axis[1:]).sum(-1) / (2 * r * np.maximum(sint, 1e-14))
    if moments:
        cphi = np.array([-1, 1]) / np.sqrt(2)

    def integrated(t):
        coschi = (cost * t)[..., None] + (sint * np.sqrt(1 - t**2))[..., None] * cphi
        pay = (mean_drag + r * axis[0] * t)[..., None] + (r * tangent * np.sqrt(1 - t * t))[
            ..., None
        ] * cphi
        if moments:
            p1 = (alpha - 1) / (alpha + 1)
            p2 = p1 * (alpha - 2) / (alpha + 2)
            weight = 1 + 3 * p1 * coschi + 2.5 * p2 * (3 * coschi**2 - 1)
        else:
            weight = alpha * np.maximum(0, 0.5 * (1 + coschi)) ** (alpha - 1)
        return 0.5 * np.mean(weight * pay, axis=-1)

    integrand = 0
    for k, w in zip(*np.polynomial.legendre.leggauss(2 if moments else 24)):
        t = (1 + high) * (1 + k) / 2 - 1
        integrand += w * integrated(t)
    val = integrand * (1 + high) / 2
    gn = np.where(abs(high) < 1, -integrated(high) / (horizon * r), 0.0)
    return val, gn


def verify_scatter():
    """Independent angle integration through the forward scatter implementation."""
    from types import SimpleNamespace
    from jax_dsmc.collide.vss import scatter

    sp = SimpleNamespace(mass=jnp.ones(1), alpha=jnp.array([[1.4]]))
    u = (np.arange(512) + 0.5) / 512
    chi, az = np.meshgrid(u, u)
    for b in [(-10.0, 0.0, 0.0), (-1.0, 10.0, 0.0)]:
        beam = np.array(b)
        v = np.array([[1.0, 0.4, -0.2]])
        velocity = scatter(
            jnp.asarray(v),
            jnp.asarray(beam[None]),
            0,
            0,
            sp,
            jnp.asarray(chi.ravel()),
            jnp.asarray(az.ravel()),
        )[0]
        for distance in [0.01, 0.08, 0.15]:
            exact = vss(np.array([[distance, 0.0]]), v, beam, 0.025)[0][0]
            forward = np.mean(
                np.where(
                    distance + 0.025 * velocity[:, 0] < 0,
                    (velocity - np.array([np.sqrt(np.pi / 2), 0, 0]))
                    @ (beam / np.linalg.norm(beam)),
                    0.0,
                )
            )
            print("forward", b, distance, forward, exact)
            np.testing.assert_allclose(exact, forward, atol=0.003)


def test(dim, seed=0, h=0.08, mixed=False):
    rng = np.random.default_rng(seed)
    blocks, size, nq = 24, 512, 32
    x = rng.uniform(-1, 1, (blocks, size, dim))
    x[..., 0] = rng.uniform(0, 1, (blocks, size))
    v = rng.normal(size=(blocks, size, 3))
    v[..., 0] = np.abs(v[..., 0])
    v[:, :nq, 0] = rng.rayleigh(size=(blocks, nq))
    x[:, :nq, 0] = 0.025 * v[:, :nq, 0] * rng.random((blocks, nq))
    measure(x, v, nq, h, [(-10, 0, 0), (-1, 10, 0)], mixed=mixed)


def measure(x, v, nq, h, beams, scale=1.0, mixed=False):
    blocks, _, dim = x.shape
    rows = np.repeat(np.arange(blocks), nq)

    def take(a):
        return a[rows, np.tile(np.arange(nq), blocks)]

    u = take(v)[:, :dim]
    normal = np.zeros((len(rows), 3))
    normal[:, 0] = 1

    @jax.jit
    def fit(y):
        return ed.cell_query(
            (jnp.asarray(x), jnp.asarray(v), jnp.ones(x.shape[:2], bool), y),
            jnp.asarray(rows),
            jnp.asarray(take(x)),
            jnp.asarray(take(v)),
            jnp.array([1.0] * dim + [scale] * 3),
            0,
            shape.WEIGHTED_ALONG[7],
            256,
            gradients=True,
            direction=jnp.asarray(normal),
            halfspace=0.25,
        )[1]

    for b in beams:
        beam = np.array(b, dtype=float)
        print("horizon", h)
        a, da = vss(x, v, beam, h, 1.0, True)
        np.testing.assert_allclose(vss(x[:1], v[:1], beam, h, 1.0), [a[:1], da[:1]], atol=1e-10)
        y, dy = vss(x, v, beam, h)
        if mixed:
            # Equal probability of observing one, two, four or eight more moves.
            y, dy = np.mean([(y, dy)] + [vss(x, v, beam, h * i) for i in (2, 4, 8)], axis=0)
            ref, dr = np.mean([vss(x, v, beam, h * i, moments=True) for i in (1, 2, 4, 8)], axis=0)
        move = (u - beam[:dim]) / abs(beam[0])
        truth = normal[:, :dim] * take(dy)[:, None]
        target = np.mean((move * truth).sum(1))
        options = [
            ("none", 0, 0),
            ("iso", a, da),
            ("moments", *vss(x, v, beam, h, moments=True)),
            ("short", *vss(x, v, beam, h / 2, moments=True)),
            ("long", *vss(x, v, beam, h * 2, moments=True)),
        ]
        if mixed:
            options = [options[0], options[2], ("mixture", ref, dr)]
        for label, ref, dr in options:
            err = np.asarray(fit(jnp.asarray(y - ref))) - normal[:, :dim] * take(dy - dr)[:, None]
            err -= u * ((err * u).sum(1) / (u * u).sum(1))[:, None]
            gain = (move * err).sum(1) / abs(target)
            print(
                dim,
                b,
                label,
                "relative error, rms",
                round(gain.mean(), 4),
                round(np.mean(gain**2) ** 0.5, 4),
                flush=True,
            )


if __name__ == "__main__":
    verify_scatter()
    for dim in (2, 3):
        test(dim)
        test(dim, h=0.025)
