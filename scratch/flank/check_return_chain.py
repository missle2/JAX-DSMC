"""Independent angular and Markov checks for the cumulative return operator."""

import numpy as np
from return_replay import chain
from return_vss import vss


def check():
    rng = np.random.default_rng(42)
    n = 256
    v = rng.normal(size=(n, 3))
    v[:, 0] = rng.rayleigh(size=n)
    x = np.zeros((n, 2))
    x[:, 0] = rng.uniform(0, 0.25, n)
    dt = 0.025
    cw = np.sqrt(np.pi / 2)
    for b in [(-10.0, 0.0, 0.0), (-1.0, 10.0, 0.0)]:
        beam = np.array(b)
        # Rotate local outward normal to -x and beam drag axis to +x.
        theta = np.arctan2(beam[1], beam[0])
        rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        loc = 5 + (x + np.array([3.0, 0.0])) @ rot
        vel = np.column_stack((v[:, :2] @ rot, v[:, 2]))
        gas = np.zeros((n, 1, 4))
        gas[:, 0, 0] = np.linalg.norm(beam)
        gas[:, 0, 3] = 0.04
        rate = 0.04 * np.linalg.norm(v - beam, axis=1) ** 0.38
        s = np.exp(-rate)

        def solve(f, l, fine=True, p=loc):
            return chain(p, vel, gas, f, l, dt, cw, fine)

        single = solve(1, 1)
        np.testing.assert_allclose(
            single[:, 0], (1 - s) * vss(x, v, beam, dt, moments=True)[0], atol=1e-11
        )
        np.testing.assert_allclose(single[:, 0], single[:, 2])
        for f, l in [(1, 8), (5, 16), (1, 60), (15, 120)]:
            q = solve(f, l)
            np.testing.assert_allclose(q, solve(f, l, 2), atol=1e-10, rtol=1e-9)
            later = solve(max(1, f - 1), l - 1, p=loc + dt * v[:, :1] * rot[:1])
            np.testing.assert_allclose(q[:, 2], q[:, 1] + s * later[:, 2], atol=1e-10)
            if f > 1:
                np.testing.assert_allclose(q[:, 0], 0)
                np.testing.assert_allclose(
                    q[:, 2], solve(1, l)[:, 2] - solve(1, f - 1)[:, 2], atol=1e-10
                )
            approx = solve(f, l, False)
            print(
                b,
                f,
                l,
                "relative grouped RMS",
                np.linalg.norm(q[:, 2] - approx[:, 2]) / np.linalg.norm(q[:, 2]),
            )


if __name__ == "__main__":
    check()
