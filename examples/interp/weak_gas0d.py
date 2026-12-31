"""Collision pull-backs in a 0-D gas whose value functions are known exactly.

    python3 -m examples.interp.weak_gas0d --particles 40 --runs 400

Maxwell molecules (every pair collides at the same rate), isotropic scattering, equilibrium, unit
thermal speed.  Then products of Sonine polynomials and harmonics are eigenfunctions of ``L*``: a
terminal reward ``psi`` has the value ``psi exp(-rate tau)``, ``tau`` in collisions per particle,

    psi        v_x v_y    v_x (v^2 - 5)    v^4 - 10 v^2 + 15    v_x v_y (v^2 - 7)
    rate       1/2        1/3              1/3                  see RATES

The first two lie in the cubic fit, the other two do not.  A fifth column starts as pure noise:
its size afterwards tells how long a method remembers the scatter of the carried values.
Every cell starts with zero momentum and unit temperature: a closed cell keeps its own momentum
``u`` for ever, and with it a value ``u_x v_y + u_y v_x`` of relative size ``~ 13 / N`` at
``tau = 4`` that is a property of the small closed gas, not an error of the backward.
Forward: ``steps`` steps of random disjoint pairs.  Backward (numpy, many independent cells):

    main      8 virtual partners, one angle each; values move with their residual
    exact     all partners and angles in closed form
    reset     as exact, and a collided particle takes the fitted value
"""

import argparse
import itertools

import numpy as np


def monomials(degree):
    terms = []
    for d in range(degree + 1):
        terms += list(itertools.combinations_with_replacement(range(3), d))
    return terms


def features(v, terms):
    out = np.ones((*v.shape[:-1], len(terms)))
    for k, t in enumerate(terms):
        for i in t:
            out[..., k] *= v[..., i]
    return out


def rewards(v):
    x, y, s = v[..., 0], v[..., 1], np.sum(v**2, axis=-1)
    return np.stack((x * y, x * (s - 5), s**2 - 10 * s + 15, x * y * (s - 7)), axis=-1)


def own_gain(r, ell, points=20000):
    """``E[psi(v') psi(v)] / E[psi^2]`` of ONE outgoing particle: the mean of
    ``cos(theta)^(2 r + l) P_l(cos theta)``, theta half the scattering angle."""
    c = np.sqrt((np.arange(points) + 0.5) / points)  # (1 + cos chi) / 2 uniform
    legendre = np.polynomial.legendre.Legendre.basis(ell)(c)
    return float(np.mean(c ** (2 * r + ell) * legendre))


KIND = ((0, 2), (1, 1), (2, 0), (1, 2))
OWN = np.array([own_gain(r, ell) for r, ell in KIND])
RATES = 1.0 - 2.0 * OWN  # own and partner's gain are equal for isotropic scattering


def unit(rng, shape):
    n = rng.normal(size=(*shape, 3))
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def forward(rng, runs, n, steps, rate):
    """Velocities ``[steps + 1, runs, n, 3]``: a pair of the random matching collides with
    probability ``rate`` per step."""
    v = rng.normal(size=(runs, n, 3))
    v = v - v.mean(axis=1, keepdims=True)
    v = v / np.sqrt(np.mean(v**2, axis=(1, 2), keepdims=True))
    states = [v]
    for _ in range(steps):
        order = np.argsort(rng.random((runs, n)), axis=1)
        a, b = order[:, : n // 2], order[:, n // 2 : 2 * (n // 2)]
        yes = rng.random(a.shape) < rate
        row = np.arange(runs)[:, None]
        va, vb = v[row, a], v[row, b]
        mid = 0.5 * (va + vb)
        turn = 0.5 * np.linalg.norm(va - vb, axis=-1, keepdims=True) * unit(rng, a.shape)
        v = v.copy()
        v[row, a] = np.where(yes[..., None], mid + turn, va)
        v[row, b] = np.where(yes[..., None], mid - turn, vb)
        states.append(v)
    return np.array(states)


def fit(v, lam, terms):
    """Coefficients ``[runs, p, R]`` of the least-squares polynomial of every run."""
    f = features(v, terms)
    m = np.einsum("cki,ckj->cij", f, f) + 1e-10 * v.shape[1] * np.eye(len(terms))
    return np.linalg.solve(m, np.einsum("cki,ckr->cir", f, lam))


def exact_increment(v, beta, terms):
    """All partners, all angles: with constant ``q`` only the cell's moments up to degree 3."""
    n = v.shape[1]
    out = np.zeros((*v.shape[:2], beta.shape[-1]))
    mean = {t: np.mean(features(v, [t])[..., 0], axis=1)[:, None] for t in monomials(3)}
    for k, t in enumerate(terms):
        if len(t) < 2:
            continue
        row = 0.0
        for a in range(len(t)):
            rest = tuple(t[:a] + t[a + 1 :])
            if len(t) == 2 and a:
                break
            pair, lone = (t, ()) if len(t) == 2 else (rest, (t[a],))
            row = row + _deviator(v, mean, pair, lone)
        out += (row / 6.0)[..., None] * beta[:, None, k]
    return out * n / (n - 1)


def _deviator(v, mean, pair, lone):
    """Mean over partners of ``V_lone (g^2 delta_ab - 3 g_a g_b)``."""
    a, b = pair
    out = -3.0 * _mid_gg(v, mean, a, b, lone)
    if a == b:
        out = out + sum(_mid_gg(v, mean, c, c, lone) for c in range(3))
    return out


def _mid_gg(v, mean, a, b, lone):
    """Mean over partners ``w`` of ``(v + w)/2_lone (v - w)_a (v - w)_b``."""
    va, vb = v[..., a], v[..., b]
    gg = va * vb - va * _m(mean, b) - vb * _m(mean, a) + _m(mean, a, b)
    if not lone:
        return gg
    c = lone[0]
    wgg = (va * vb * _m(mean, c) - va * _m(mean, b, c) - vb * _m(mean, a, c)
           + _m(mean, a, b, c))  # fmt: skip
    return 0.5 * (v[..., c] * gg + wgg)


def _m(mean, *axes):
    return mean[tuple(sorted(axes))]


def sampled_increment(rng, v, beta, terms, partners):
    runs, n, _ = v.shape
    row = np.arange(runs)[:, None]
    here = features(v, terms) @ beta
    total = 0.0
    for _ in range(partners):
        j = (np.arange(n) + rng.integers(1, n, (runs, n))) % n
        mid = 0.5 * (v + v[row, j])
        turn = 0.5 * np.linalg.norm(v - v[row, j], axis=-1, keepdims=True) * unit(rng, (runs, n))
        after = (features(mid + turn, terms) + features(mid - turn, terms)) @ beta
        total = total + after - here - here[row, j]
    return total / partners


def backward(rng, states, method, rate, partners=8, degree=3):
    """Carried values ``[runs, n, 5]`` at the first state."""
    terms = monomials(degree)
    lam = rewards(states[-1])
    lam = np.concatenate((lam, rng.normal(size=(*lam.shape[:2], 1))), axis=-1)
    for here, before in zip(states[:0:-1], states[-2::-1], strict=True):
        beta = fit(here, lam, terms)
        if method == "main":
            lam = lam + rate * sampled_increment(rng, here, beta, terms, partners)
        else:
            lam = lam + rate * exact_increment(here, beta, terms)
        beta = fit(here, lam, terms)
        moved = np.any(here != before, axis=-1)[..., None]
        value = features(before, terms) @ beta
        if method != "reset":
            value = lam + value - features(here, terms) @ beta
        lam = np.where(moved, value, lam)
    return lam


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--particles", type=int, nargs="+", default=[40, 100, 400])
    p.add_argument("--runs", type=int, default=1000, help="cells at 40 particles")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--rate", type=float, default=0.1, help="collisions per particle and step")
    a = p.parse_args()
    tau = a.steps * a.rate
    # one step multiplies an eigenfunction by 1 - rate * RATE
    exact = (1.0 - a.rate * RATES) ** a.steps
    np.set_printoptions(precision=3, suppress=True, linewidth=150)
    print(f"tau = {tau:g}; rates {RATES}; own-particle rates {1 - OWN}")
    print("without the partner's part of the residual:", (1 - a.rate * (1 - OWN)) ** a.steps)
    print("columns: vx vy | heat flux | Sonine 2 | vx vy (v^2 - 7) | noise")
    for n in a.particles:
        rng = np.random.default_rng(0)
        states = forward(rng, max(a.runs * 40 // n, 8), n, a.steps, a.rate)
        psi = rewards(states[0])
        for method in ("main", "exact", "reset"):
            lam = backward(np.random.default_rng(1), states, method, a.rate)
            amp = np.mean(lam[..., :4] * psi, axis=1) / np.mean(psi**2, axis=(0, 1))
            err = np.sqrt(np.mean((lam[..., :4] - exact * psi) ** 2, axis=(0, 1)))
            err = err / np.sqrt(np.mean(psi**2, axis=(0, 1)))
            noise = np.sqrt(np.mean(lam[..., 4] ** 2))
            print(f"N {n:5d} {method:6s} amplitude/exact {amp.mean(0) / exact} +- "
                  f"{amp.std(0, ddof=1) / len(amp) ** 0.5 / exact}"
                  f" rms error {err} noise {noise:.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
