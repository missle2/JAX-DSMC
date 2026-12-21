"""Separate an exact Markov transition, source quadrature and slot reassignment."""

import numpy as np


def absorption(dt, hazard, rates, amounts, x=0.0, speed=1.0):
    """Absorb at rate hazard. Reward R(x) is given at the first jump.
    The discrete process pays at grid locations, starting with the query.
    """
    rates, amounts = np.asarray(rates), np.asarray(amounts)
    p = -np.expm1(-hazard * dt)
    h = speed * dt
    z = rates * h
    terms = amounts * np.exp(-rates * x)
    value = p * terms / -np.expm1(-hazard * dt - z)
    # Independent FD by geometric summation over the first jump time.
    n = np.arange(1 + int(np.ceil(40 / (hazard * dt))))

    def objective(s):
        rewards = np.exp(-np.outer(x + s + n * h, rates)) @ amounts
        return p * (np.exp(-hazard * dt * n) @ rewards)

    eps = 1e-5
    fd = speed * (objective(eps) - objective(-eps)) / (2 * eps)
    source = p * (terms - value * np.exp(-z)) / dt
    next_source = source * np.exp(-z)
    continuous = terms * hazard / (hazard + speed * rates)
    return dict(
        fd=fd,
        exact=-(speed * rates) @ value,
        slot=-source.sum(),
        hazard=-source.sum() * hazard * dt / p,
        first=-source.sum() + 0.5 * (next_source - source).sum(),
        continuous=-(speed * rates) @ continuous,
        continuous_identity=-hazard * (terms - continuous).sum(),
    )


def staged(stages, p, reward=(1.0, -1.0)):
    """Two velocities flip with probability p per substep.
    Treat the value field and the velocity boundary remap as exact.
    """
    m = np.array([[1 - p, p], [p, 1 - p]])
    f = np.asarray(reward)
    delta = m - np.eye(2)
    exact = np.linalg.matrix_power(m, stages) @ f - f
    # Enumerate all forward histories starting in state zero, evaluating
    # each backward increment at that substep's POST velocity as in _substep.
    post = fixed = 0.0
    values = [np.linalg.matrix_power(m, k) @ f for k in range(stages)]
    for states in np.ndindex(*(2,) * stages):
        history = [0, *states]
        prob = np.prod([m[i, j] for i, j in zip(history[:-1], states, strict=True)])
        for state, future in zip(states, reversed(values), strict=True):
            increment = delta @ future
            post += prob * increment[state]
            fixed += prob * increment[0]
    return dict(exact=exact[0], slot=post, fixed=fixed)


def wall_switch(dt, stages=4, speed=2.0, rates=(1.0, 3.0)):
    """One step can either precede or follow the hit. Both incident and
    reflected velocities have value one absent collisions. Collisions
    absorb the particle with velocity-dependent probability.
    """
    p = np.asarray(rates) * dt / stages
    assert np.all((0 <= p) & (p < 1))
    survival = (1 - p) ** stages

    def objective(s):
        # Signed distance to the step boundary is uniform across a strip
        # of width speed * dt. Positive s moves more hits before collision.
        early = 0.5 + s / (speed * dt)
        return early * survival[1] + (1 - early) * survival[0]

    def jump(inc):
        return (inc[1] - inc[0]) / (speed * dt)

    # The expected sum at POST states is the generator on the pre-step value.
    # The expected sum at PRE states instead counts surviving up to each stage.
    eps = dt * 1.0e-5
    return dict(
        fd=(objective(eps) - objective(-eps)) / (2 * eps),
        discrete=jump(survival - 1),
        slot=jump(-stages * p * survival),
        generator_after=jump(-stages * p),
        midpoint=jump(-stages * p * (1 + survival) / 2),
        trapezoid=jump(-stages * p * ((stages - 1) * survival + (stages + 1)) / (2 * stages)),
    )


if __name__ == "__main__":
    for rates, amounts in [([1], [1]), ([4], [1]), ([1, 4], [1, -0.25])]:
        for dt in [0.2, 0.1, 0.05]:
            print(
                rates,
                dt,
                {k: round(float(v), 7) for k, v in absorption(dt, 2.0, rates, amounts).items()},
            )
    for p in [0.005, 0.025, 0.05, 0.15]:
        print(p, staged(4, p))
    for dt in [0.2, 0.1, 0.05, 0.025]:
        print(dt, wall_switch(dt))
