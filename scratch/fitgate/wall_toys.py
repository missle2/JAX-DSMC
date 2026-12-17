"""Exactly integrable wall-response tests. Unit outbound speed, unit step."""

import numpy as np


def return_value(x, horizon, speed, probability, edge, layer):
    """Reverse once at a collision plane in time, collect 1 for a return by horizon.

    First collision at t=0 and distance x from the wall. Each unsuccessful
    trial advances one unit away. All events but the first are outside the layer.
    """
    x = np.asarray(x)
    if horizon <= 0:
        return np.zeros_like(x)
    p = np.where(x < edge, layer, probability)
    # A reversal on attempt j returns at j + (x+j)/speed.
    count = np.maximum(0, np.ceil((horizon * speed - x) / (1 + speed)))
    return np.where(count > 0, 1 - (1 - p) * (1 - probability) ** (count - 1), 0.0)


def return_probe(horizon, speed=1.37, probability=0.2, edge=0.25, layer=0.65):
    """Compare the discrete phase integral with the two source conventions."""

    def value(x, h=horizon):
        return return_value(x, h, speed, probability, edge, layer)

    # Integrate discontinuities exactly, including the thin collision layer.
    def mean(start):
        edges = np.concatenate(
            ([start, 1 + start, edge], horizon * speed - np.arange(horizon + 1) * (1 + speed))
        )
        edges = np.unique(np.clip(edges, start, 1 + start))
        return np.diff(edges) @ value((edges[1:] + edges[:-1]) / 2)

    x = (np.arange(10000) + 0.5) / 10000
    eps = 1e-6
    fd = (mean(eps) - mean(0)) / eps

    def source(s):
        return value(s) - value(s + 1, horizon - 1)

    def jump(s):
        return value(s, horizon - 1) - value(s)

    # For unit n.v the split enforces slope = -(source + timing).
    return np.array(
        [
            fd,
            -np.mean(source(x) + jump(x)),
            -source(0.0) - np.mean(jump(x)),
            -source(0.0) - jump(1.0),
        ]
    )


def thin_cell(length=0.25, h=1.0e-5):
    """First-flight uniform gas, pair density times inverse collision volume.

    A translating wall at a truncates [0,length]. Endpoint x=s+a, s uniform
    on [0,1]. One further independent uniform particle supplies the partner.
    """

    def rate(a, b, d):
        return (length - a) * (length - b) / (length - d)

    def fd(i, j, k):
        return (rate(h * i, h * j, h * k) - rate(-h * i, -h * j, -h * k)) / (2 * h)

    return np.array([fd(1, 1, 1), fd(1, 1, 0), fd(0, 0, 1), 1 - 2 * length])


def turn_probe(u, layer, h=1e-5):
    """Unit time phases s, endpoints u(s+j) inside a layer of thickness layer.

    Hold tangential speed fixed or change it to preserve speed. Its value
    never enters this source. The velocity change includes the residual flight.
    """

    def integral(speed):
        # Integrate each j's active phase fraction, not a slope formula.
        return np.clip(layer / speed - np.arange(int(layer / (u - h)) + 2), 0.0, 1.0).sum()

    fd = (integral(u + h) - integral(u - h)) / (2 * h)
    # The exact discrete value is piecewise constant in u at fixed x.
    # Using that pathwise slope gives zero for gv. dx/du=s.
    own = -0.5 * min(layer / u, 1) ** 2 / u
    wall = -0.5 / u
    # For comparison use the smooth phase-centred continuation
    # (layer-x)/u + 1/2. Its velocity slope is -(layer-x)/u^2.
    smooth = wall - (layer - 0.5 * u) / u**2
    return np.array([fd, own, wall, smooth])


def ballistic(radius, h, imbalance):
    """Two opposite beams. Integrate 2(1-y²/R²) over impact parameter y."""

    def drag(r, limit):
        return 2 * imbalance * 4 * (limit - limit**3 / (3 * r**2))

    base = drag(radius, radius)
    return np.array(
        [(drag(radius + h, radius + h) - base) / h, (drag(radius + h, radius) - base) / h]
    )


if __name__ == "__main__":
    for l in (0.1, 0.25, 0.75):
        print("thin length, total, wall, rate, own prediction", l, thin_cell(l))
    for l in (0.25, 1.25, 3.25):
        print("turn layer, FD, own, wall, smooth", l, turn_probe(1.0, l))
    for n in (1, 2, 3, 10, 30, 100):
        print("return steps, FD, own, wall, exact split", n, return_probe(n))
    for h in (0.1, 0.05, 0.025):
        print("disk h, true, fixed-hit", h, ballistic(3, h, 0.5))
