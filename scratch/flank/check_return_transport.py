"""Verify full measured transport against Python features and exact solutions."""

import numpy as np
from return_markov import design
from return_transport import Transport, mirror_average


def check():
    rng = np.random.default_rng(17)
    a = rng.uniform(-np.pi, np.pi, 40)
    n = np.column_stack((np.cos(a), np.sin(a)))
    x = 5 + n * rng.uniform(3, 3.6, (len(a), 1))
    v = rng.normal(size=(len(a), 3)) * 310
    v[:, :2] += n * (2 * abs((n * v[:, :2]).sum(1)))[:, None]
    v[:3, :2] *= 0.001
    v[3:6, :2] *= 20
    dt = 4e-5
    b = rng.normal(size=(30, 308, 2))
    model = Transport(b, dt, 310)
    for last in [0, 1, 4, 12, 25, 130, 299]:
        expected = np.zeros((len(a), 3))
        prev = np.ones(len(a))
        for j in range(last):
            p = x + j * dt * v[:, :2]
            r = np.linalg.norm(p - 5, axis=1)
            f = np.clip((3.58 - r) / 0.18, 0, 1)
            w = f * f * (3 - 2 * f)
            q = 5 + (p - 5) * np.minimum(1, 3.58 / r)[:, None]
            y, c = (design(q, v, 310) @ b[(299 - last + j) // 10]).T
            expected[:, 0] += (j < 12) * w * c
            expected[:, 1] += w * c
            expected[:, 2] += w * c + (prev - w) * y
            prev = w
        np.testing.assert_allclose(model(x, v, last), expected, atol=1e-9, rtol=1e-10)
    even = Transport(mirror_average(b), dt, 310)
    reflected = 5 + (x - 5) * [1, -1]
    np.testing.assert_allclose(even(x, v, 299), even(reflected, v * [1, -1, 1], 299), atol=1e-10)
    # Spatially uniform time-varying source. Its exact continuation must
    # telescope, including immediate exits, partial exits and terminal paths.
    b = np.zeros((300, 308, 2))
    b[:-1, 0, 1] = rng.normal(size=299)
    b[:, 0, 0] = np.cumsum(b[::-1, 0, 1])[::-1]
    model = Transport(b, dt, 310, bin_width=1)
    for last in [0, 1, 12, 13, 299]:
        for h in [0, 1e-5, -1e-5]:
            np.testing.assert_allclose(model(x + h, v, last)[:, 2], b[299 - last, 0, 0], atol=1e-12)
    print("Python equivalence, terminal and strip matching passed")


if __name__ == "__main__":
    check()
