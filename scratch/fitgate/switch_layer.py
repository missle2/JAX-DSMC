"""Specular gas after a radius switch. Exact free flight and a first DSMC pair statistic."""

import numpy as np
from scipy.special import erf

# sigma(T_inf) * dt for the argon test at 273.15 K and dt=0.00025 s.
THERMAL = 0.05962460133194362


def folded(y, z, sigma):
    """Mass from z reaching [0,y] after specular free flight."""
    scale = np.sqrt(2) * sigma
    return 0.5 * (erf((y - z) / scale) + erf((y + z) / scale))


def cells(a, b, first=0.014, sigma=THERMAL, mirror=False):
    """Cell lengths and Poisson means for old/new wall offsets a,b.

    Unit density on [a,infinity). After restart the reflecting wall is at b.
    Clip closed cells, keep the last boundary far outside the perturbed layer.
    """
    edges = first + 0.5 * np.arange(-1, 6)
    y = np.maximum(edges - b, 0)
    delta = b - a
    if delta >= 0 and not mirror:
        extra = delta * folded(y, 0, sigma)
    else:
        z, w = np.polynomial.legendre.leggauss(48)
        extra = delta * 0.5 * (folded(y[:, None], abs(delta) * (1 + z) / 2, sigma) @ w)
    return np.diff(y), np.diff(y + extra)


def moment(a, b, **kw):
    length, mean = cells(a, b, **kw)
    active = length > 0
    # For Poisson occupancy the expected ordered pair count is mean**2.
    return -np.sum(mean[active] ** 2 / length[active])


def evaluate(h, **kw):
    def central(i, j):
        return (moment(i * h, j * h, **kw) - moment(-i * h, -j * h, **kw)) / (2 * h)

    e, l, t, o = central(1, 0), central(0, 1), central(1, 1), central(1, -1)
    return np.array([e, l, t, t - e - l, (t - o) / 2])


if __name__ == "__main__":
    for d in [0.014, 0.085, 0.25]:
        for h in [0.05, 0.025, 0.0125, 0.001]:
            p = evaluate(h, first=d)
            m = evaluate(h, first=d, mirror=True)
            print(
                d,
                h,
                "early late full interaction corner late",
                p.round(6),
                "mirror shift",
                (m - p).round(6),
            )
