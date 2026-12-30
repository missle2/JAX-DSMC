"""Direct polar quadrature of the specular drag return and its normal derivative."""

import numpy as np
from return_replay import chain


def check():
    rng = np.random.default_rng(432)
    n = 256
    theta = rng.uniform(-np.pi, np.pi, n)
    normal = np.column_stack((np.cos(theta), np.sin(theta), np.zeros(n)))
    tangent = np.column_stack((-np.sin(theta), np.cos(theta), np.zeros(n)))
    v = rng.rayleigh(size=(n, 1)) * normal + rng.normal(size=(n, 1)) * tangent
    v[:, 2] = rng.normal(size=n)
    partner = -4 * normal + 2 * tangent
    gas = np.zeros((n, 1, 4))
    gas[:, 0, :3] = partner
    gas[:, 0, 3] = 0.1
    dt = 0.025
    d = rng.uniform(0.001, 0.08, n)
    x = 5 + (3 + d[:, None]) * normal[:, :2]

    def solve(p=x, first=1, last=1, acc=0.0, cw=1.3, fine=2):
        return chain(p, v, gas, first, last, dt, cw, fine, acc)

    r = np.linalg.norm(v - partner, axis=1) / 2
    mean = ((v + partner) * normal).sum(1) / 2
    c = ((v - partner) * normal).sum(1) / (2 * r)
    s = np.exp(-0.1 * (2 * r) ** 0.38)
    cutoff = np.clip((-d / dt - mean) / r, -1, 1)
    cosphi = np.cos(np.arange(64) * 2 * np.pi / 64)

    def integrand(z, exact):
        mu = (c * z)[:, None] + np.sqrt((1 - c * c) * (1 - z * z))[:, None] * cosphi
        p = 1.0 / 6
        q = p * (-0.6) / 3.4
        w = 1.4 * ((1 + mu) / 2) ** 0.4 if exact else 1 + 3 * p * mu + 2.5 * q * (3 * mu**2 - 1)
        return w.mean(1) * (mean + r * z) * normal[:, 0]

    def quadrature(exact):
        nodes, weights = np.polynomial.legendre.leggauss(48)
        half = (cutoff + 1) / 2
        val = sum(w * integrand((z + 1) * half - 1, exact) for z, w in zip(nodes, weights))
        slope = np.where(cutoff > -1, -integrand(cutoff, exact) / (r * dt), 0)
        return (1 - s) * half * val, (1 - s) * slope

    val, slope = quadrature(False)
    h = 1e-7
    direction = h * normal[:, :2]
    gradient = (solve(x + direction)[:, 2] - solve(x - direction)[:, 2]) / (2 * h)
    np.testing.assert_allclose(solve()[:, 2], val, atol=1e-12)
    np.testing.assert_allclose(gradient, slope, atol=1e-7)
    actual, deriv = quadrature(True)
    for label, pred, truth in [("value", val, actual), ("gradient", gradient, deriv)]:
        print(
            label,
            "relative error against full VSS",
            np.linalg.norm(pred - truth) / np.linalg.norm(truth),
        )
    for first, last in [(1, 12), (5, 73), (100, 299)]:
        a = solve(first=first, last=last)
        b = solve(first=first, last=last, acc=1)
        np.testing.assert_allclose(a, solve(first=first, last=last, cw=100), atol=1e-12)
        np.testing.assert_allclose(a, solve(first=first, last=last, fine=1), atol=1e-10)
        np.testing.assert_allclose(
            0.7 * a + 0.3 * b, solve(first=first, last=last, acc=0.3), atol=1e-11
        )
        mid = last // 2
        np.testing.assert_allclose(
            a[:, 2],
            solve(first=first, last=mid)[:, 2] + solve(first=mid + 1, last=last)[:, 2],
            atol=1e-11,
        )
    gas[:, :, 3] = 0
    assert not solve(last=299).any()
    print("angular quadrature, wall mixture, time windows and collisionless limit passed")


if __name__ == "__main__":
    check()
