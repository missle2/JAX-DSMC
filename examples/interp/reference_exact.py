"""Exact carried values of a gas slab, the test problem of the analytical reference.

A hard-sphere gas at rest in equilibrium fills ``0 < x < L``.  The wall ``x = 0`` is diffuse at
the gas temperature, at ``x = L`` the gas continues (a particle that leaves has value 0).  The
rewards are the tangential impulse, the normal impulse and the energy given to the wall by every
hit in the window.  Because the gas is in equilibrium the carried value obeys the linearised
Boltzmann equation, which is solved here on a grid in ``(x, v_x, v_r)`` with the forward's own time
step (collide, then move).  So a particle backward has an answer without statistical error to be
compared with, for any interpolant.

A second, scarce species of another mass collides with the bath only.  At the wall it reacts with
probability ``gamma`` (it disappears and gives the wall the heat ``heat``), otherwise it is
re-emitted.

Units: thermal speed ``sqrt(kT/m) = 1`` and mean free path 1 of the bath, bath mass 1.
Azimuthal modes: ``value = phi_0(x, v_x, v_r) + v_y phi_1(x, v_x, v_r)``; the tangential impulse has
only ``phi_1``, the other two only ``phi_0``.
"""

from typing import NamedTuple

import numpy as np
from scipy.stats import norm, qmc

NSIGMA = 1.0 / np.sqrt(2.0)  # number density times cross-section: mean free path 1
HALF = np.array([0.0, 0.04, 0.1, 0.2, 0.35, 0.55, 0.8, 1.1, 1.5, 2.0, 2.6, 3.3, 4.2, 5.2, 6.5])
RADIAL = np.array([0.2, 0.5, 0.85, 1.2, 1.6, 2.1, 2.7, 3.4, 4.3, 5.3, 6.5])
CHANNELS = ("tangential", "normal", "energy")


class Problem(NamedTuple):
    length: float = 4.0
    dt: float = 0.05
    steps: int = 100
    nx: int = 129
    mass: float = 1.0  # of the second species
    gamma: float = 0.0  # its reaction probability at the wall
    heat: float = 0.0  # the energy its reaction gives to the wall


class Exact(NamedTuple):
    """``value[k, s, channel, x, side, v_x, v_r]``: value at the start of step ``k``."""

    problem: Problem
    x: np.ndarray
    value: np.ndarray


def lagrange(nodes, q):
    """Four-point interpolation: first index ``[n]`` and weights ``[n, 4]`` (clipped at the ends)."""
    q = np.clip(q, 0.0, nodes[-1])
    i = np.clip(np.searchsorted(nodes, q) - 2, 0, len(nodes) - 4)
    t = nodes[i[:, None] + np.arange(4)]
    w = np.ones((len(q), 4))
    for a in range(4):
        for b in range(4):
            if a != b:
                w[:, a] *= (q - t[:, b]) / (t[:, a] - t[:, b])
    return i, w


def velocity_weights(v, scale):
    """Index ``[n, 16]`` into the flattened ``(side, v_x, v_r)`` grid and the weights."""
    side = (v[:, 0] > 0).astype(int)
    i, a = lagrange(HALF, np.abs(v[:, 0]) / scale)
    j, b = lagrange(RADIAL, np.hypot(v[:, 1], v[:, 2]) / scale)
    ii = (i[:, None] + np.arange(4))[:, :, None]
    jj = (j[:, None] + np.arange(4))[:, None, :]
    idx = (side[:, None, None] * len(HALF) + ii) * len(RADIAL) + jj
    return idx.reshape(len(v), 16), (a[:, :, None] * b[:, None, :]).reshape(len(v), 16)


def grid_velocities(scale):
    s, i, j = np.meshgrid(np.arange(2), np.arange(len(HALF)), np.arange(len(RADIAL)), indexing="ij")
    vx = (2 * s - 1) * np.maximum(HALF[i], 1e-9)
    return scale * np.stack((vx.ravel(), RADIAL[j].ravel(), np.zeros(vx.size)), axis=1)


def _samples(power):
    """Bath velocities and scattering directions, mirrored in y (the modes' symmetry)."""
    u = np.clip(qmc.Sobol(5, seed=7).random_base2(power), 1e-12, 1 - 1e-12)
    w = norm.ppf(u[:, :3])
    c, phi = 2 * u[:, 3] - 1, 2 * np.pi * u[:, 4]
    s = np.sqrt(1 - c * c)
    n = np.stack((c, s * np.cos(phi), s * np.sin(phi)), axis=1)
    flip = np.array([1.0, -1.0, 1.0])
    return np.concatenate((w, w * flip)), np.concatenate((n, n * flip))


def _rows(v, mass, w, n):
    """One grid velocity's gain, ``[mode, own/bath, V]``, and its collision frequency."""
    g = np.linalg.norm(v - w, axis=1)
    rate = NSIGMA * g / len(w)
    centre = (mass * v + w) / (1.0 + mass)
    own = centre + g[:, None] * n / (1.0 + mass)
    other = centre - g[:, None] * n * mass / (1.0 + mass)
    size = 2 * len(HALF) * len(RADIAL)
    out = np.zeros((2, 2, size))
    parts = ((own, 1.0, mass**-0.5), (other, 1.0, 1.0), (w, -1.0, 1.0))
    for part, (point, sign, scale) in enumerate(parts):
        idx, weight = velocity_weights(point, scale)
        for mode, f in enumerate((sign * rate, sign * rate * point[:, 1] / v[1])):
            total = np.bincount(idx.ravel(), (weight * f[:, None]).ravel(), minlength=size)
            out[mode, min(part, 1)] += total
    return out, rate.sum()


def kernels(mass, power=11):
    """``gain[mode, own/bath, V, V]`` and ``nu[V]`` of a species of ``mass`` in the bath."""
    v = grid_velocities(mass**-0.5)
    w, n = _samples(power)
    rows = [_rows(row, mass, w, n) for row in v]
    return np.stack([r[0] for r in rows], axis=2), np.array([r[1] for r in rows])


def emission(mass, power=13):
    """Velocities re-emitted by the wall (flux-weighted half Maxwellian), equal weights."""
    u = np.clip(qmc.Sobol(3, seed=3).random_base2(power), 1e-12, 1 - 1e-12)
    vx = np.sqrt(-2 * np.log(u[:, 0]))
    vy, vz = norm.ppf(u[:, 1]), norm.ppf(u[:, 2])
    return np.stack((vx, vy, vz), axis=1) / np.sqrt(mass)


def impulse(v, out_mean, mass, gamma, heat):
    """Expected reward of a hit with ``v`` ``[n, 3]``: the three channels (the tangential one
    divided by ``v_y``, its mode's factor)."""
    stay = 1.0 - gamma
    tangential = np.full(len(v), mass)
    normal = mass * (np.abs(v[:, 0]) + stay * out_mean)
    energy = 0.5 * mass * (v**2).sum(1) - stay * 2.0 + gamma * heat
    return np.stack((tangential, normal, energy))


class _Species(NamedTuple):
    v: np.ndarray
    gain: np.ndarray
    nu: np.ndarray
    reward: np.ndarray
    foot: tuple  # index [X, V, 4], weight, hit, gone
    emit: tuple
    stay: float


def _feet(problem, x, v):
    """Interpolation at ``x + v_x dt`` and where that leaves the slab."""
    q = x[:, None] + v[None, :, 0] * problem.dt
    i, w = lagrange(x, np.clip(q, 0.0, problem.length).ravel())
    return i.reshape(q.shape), w.reshape((*q.shape, 4)), q < 0, q > problem.length


def species(problem, x, mass, gamma, heat, kernel):
    v = grid_velocities(mass**-0.5)
    gain, nu = kernel
    out = emission(mass)
    reward = impulse(v, np.sqrt(np.pi / (2 * mass)), mass, gamma, heat)
    idx, w = velocity_weights(out, mass**-0.5)
    weight = np.bincount(idx.ravel(), w.ravel(), minlength=len(v)) / len(out)
    return _Species(v, gain, nu, reward, _feet(problem, x, v), weight, 1.0 - gamma)


def _collide(value, sp, dt):
    """One explicit step of ``(gain - nu)``: ``value[s, channel, X, V]``."""
    new = np.empty_like(value)
    for s in range(2):
        for ch in range(3):
            g = sp[s].gain[1 if ch == 0 else 0]
            gain = value[s, ch] @ g[0].T + value[0, ch] @ g[1].T
            new[s, ch] = value[s, ch] + dt * (gain - sp[s].nu * value[s, ch])
    return new


def _move(value, sp):
    """Values before the move.  The re-emitted particle continues from the wall, at the start of
    the next collision step (its remaining flight in the step is an O(dt) shift)."""
    i, w, hit, gone = sp.foot
    out = np.zeros_like(value)
    cols = np.arange(value.shape[2])
    for a in range(4):
        out += value[:, i + a, cols] * w[..., a]
    again = value[:, 0] @ (sp.emit * np.ones(len(cols)))
    again[0] = 0.0  # no mean of the odd mode
    bounced = sp.reward + sp.stay * again[:, None]
    out = np.where(hit[None], bounced[:, None, :], out)
    return np.where(gone[None], 0.0, out)


def solve(problem, kernel=None):
    """The exact values at the start of every step (index ``steps``: the end, zero)."""
    x = problem.length * np.linspace(0.0, 1.0, problem.nx) ** 1.3
    kernel = [kernels(1.0), kernels(problem.mass)] if kernel is None else kernel
    second = (problem.mass, problem.gamma, problem.heat)
    sp = [species(problem, x, 1.0, 0.0, 0.0, kernel[0]), species(problem, x, *second, kernel[1])]
    return march(problem, x, sp)


def march(problem, x, sp):
    value = np.zeros((2, 3, problem.nx, len(sp[0].v)))
    stack = np.zeros((problem.steps + 1, *value.shape), np.float32)
    for k in range(problem.steps - 1, -1, -1):
        value = _collide(value, sp, problem.dt)
        value = np.stack([_move(value[s], sp[s]) for s in range(2)])
        stack[k] = value
    return Exact(problem, x, stack)


def evaluate(exact, k, species, x, v):
    """Exact value ``[n, 3]`` of particles of one species at the start of step ``k``."""
    scale = 1.0 if species == 0 else exact.problem.mass**-0.5
    i, a = lagrange(exact.x, x)
    j, b = velocity_weights(v, scale)
    table = exact.value[k, species]
    out = np.zeros((len(x), 3))
    for p in range(4):
        for c in range(3):
            out[:, c] += a[:, p] * (table[c][(i + p)[:, None], j] * b).sum(1)
    out[:, 0] *= v[:, 1]
    return out
