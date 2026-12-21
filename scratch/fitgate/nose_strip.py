import numpy as np


def strip(u, b, dt, d, rate):
    """Uniform phase, a normal ray and constant reward rate until the first cell face."""
    h = d * 1e-5

    def objective(s):
        # Integrate dt * number of kicks, averaging over the uniform first-kick phase.
        t = (d - s) / (b * dt)
        phase = np.array([0.0, t % 1.0, 1.0])
        kicks = np.arange(int(np.ceil(t)))[:, None] + (phase[:-1] + phase[1:]) / 2
        return rate * dt * ((kicks < t).sum(0) @ np.diff(phase))

    fd = (objective(h) - objective(-h)) / (2 * h)
    order = rate / u

    def estimate(source):
        return order - (1 / u + 1 / b) * source

    wall = estimate(rate)
    slot = estimate(rate * min(1, d / (b * dt)))
    np.testing.assert_allclose(wall, fd, rtol=1e-8)
    print("strip", d, "FD, wall, slot", fd, wall, slot)
    return fd, wall, slot
