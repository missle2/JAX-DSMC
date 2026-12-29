"""One-sided realised band quadrature on a unit sphere, with known tangent limits.
Velocities in bulk-speed units. No JAX or particle evolution.
"""

import numpy as np


def evaluate(width, beta, tilt2=0.12, length=0.25, root=False, momentum=False, balance=False):
    # Ring of parallel rays. Uniform azimuth in the impact plane.
    u, w = np.polynomial.legendre.leggauss(96)
    u = (0.5 + u / 2)[:, None] ** 2
    w = w[:, None] * np.sqrt(u)
    d = width * u
    k = 9 - 12 * np.sqrt(u) if root else 4 - 6 * u
    np.testing.assert_allclose((k * w).sum(), 1)
    mu = np.sqrt(tilt2) * np.cos(2 * np.pi * np.arange(256) / 256)
    vx = np.sqrt(1 - tilt2)
    cw = np.sqrt(np.pi / 2) / (10 * np.sqrt(5 / 3))
    mh = (1 - d) * mu - np.sqrt(d * (2 - d)) * vx

    def continuation(m, distance, velocity):
        if momentum:
            return velocity
        return np.exp(-distance / length) * (0.25 - 0.45 * m + beta * (1 - 0.6 * m) * velocity)

    reward = vx - cw * mu
    jump = reward + continuation(mu, 0, cw * mu) - continuation(mu, 0, vx)
    hit = continuation(mh, 0, cw * mh)
    miss = continuation(mu, d, vx)
    if balance:
        # Subtract a unit terminal momentum and add its tangent limit.
        hit -= cw * mh
        miss = miss - vx
        reward = reward + cw * mu - vx
    rate = reward + (w * (k * (1 - d) * hit - (4 - 6 * u) * (1 + d) * miss)).sum(0)
    # Calibrate the total tangent derivative to the measured silhouette.
    moments = np.stack([mu**2, 1 - mu**2, mu])
    scale = vx if momentum else jump.mean()
    return 4.6515 * (moments * (jump - rate)).mean(1) / scale


if __name__ == "__main__":
    for width in [0.03, 0.015, 0.003]:
        print("momentum", width, evaluate(width, 0, momentum=True))
        np.testing.assert_allclose(evaluate(width, 0, momentum=True, balance=True), 0, atol=1e-14)
    for beta in [-0.27, 0, 0.27]:
        for width in [0.03, 0.015, 0.003]:
            print(
                beta,
                width,
                "truth minus band",
                evaluate(width, beta),
                "root",
                evaluate(width, beta, root=True),
            )
        np.testing.assert_allclose(evaluate(1e-12, beta), 0, atol=2e-6)
    np.testing.assert_allclose(evaluate(0.03, -0.27, tilt2=0)[[0, 2]], 0, atol=1e-12)
