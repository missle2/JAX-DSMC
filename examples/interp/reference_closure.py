"""How much of the exact carried value do kinetic closures reproduce, and what is left to fit?

The slab of :mod:`reference_exact` is solved again with the collision gain replaced by a closure:

    gain(value)(v) = nu(v) sum_i kappa_i chi_i(v) <chi_i nu value>_M

``chi_i`` are orthonormal under ``nu M``: the invariants (kappa = 1), the stress and heat-flux
functions (their exact ratio of gain to loss).  A scarce species in the bath couples to the bath's
moments through the momentum and energy fractions that one collision exchanges.  No particles are
involved, so every number here is an error of the reference itself.

The score: root-mean-square error over a cell under the gas distribution (in units of the exact
value's own standard deviation in the cell), after removing the best fit of constant / linear /
quadratic columns, over all velocities or on each side of ``v_x = 0``.

    PYTHONPATH=. python3 -m examples.interp.reference_closure
"""

import argparse
from typing import NamedTuple

import numpy as np

from examples.interp import reference_exact as exact

MODELS = ("impulse", "damped", "wall", "bgk", "stress", "moment13")


class Weights(NamedTuple):
    v: np.ndarray
    even: np.ndarray  # quadrature of the Maxwellian for functions phi_0
    odd: np.ndarray  # the same for v_y^2 phi_1


def maxwellian(mass, power=15):
    w = exact._samples(power)[0] / np.sqrt(mass)
    idx, a = exact.velocity_weights(w, mass**-0.5)
    size = 2 * len(exact.HALF) * len(exact.RADIAL)
    even = np.bincount(idx.ravel(), a.ravel(), minlength=size) / len(w)
    odd = np.bincount(idx.ravel(), (a * w[:, 1:2] ** 2).ravel(), minlength=size) / len(w)
    return Weights(exact.grid_velocities(mass**-0.5), even, odd)


def orthonormal(columns, weight):
    """Gram-Schmidt under ``weight``: columns f64[V, n]."""
    out = []
    for c in columns.T:
        rest = c
        for _ in range(2):
            for q in out:
                rest = rest - q * (weight * q * rest).sum()
        out.append(rest / np.sqrt((weight * rest * rest).sum()))
    return np.stack(out, axis=1)


def functions(v, mode, mass):
    """The 13 moments' functions of one azimuthal mode and which are invariants: ``v_y`` is taken
    out of the odd ones."""
    w = v * np.sqrt(mass)
    vx, e = w[:, 0], (w**2).sum(1)
    one = np.ones(len(v))
    if mode:
        return np.stack((one, vx, e), axis=1), np.array([0, 1, 2])
    return np.stack((one, vx, e, vx**2 - e / 3, vx * e), axis=1), np.array([0, 0, 0, 1, 2])


def ratios(mass, gain, nu):
    """``(functions, weights nu M, exact gain/loss ratios, kind)`` per mode.  Kind 0: conserved,
    1: stress, 2: heat flux."""
    m = maxwellian(mass)
    out = []
    for mode in range(2):
        weight = nu * (m.odd if mode else m.even)
        f, kind = functions(m.v, mode, mass)
        chi = orthonormal(f, weight)
        total = gain[mode, 0] + (gain[mode, 1] if mass == 1.0 else 0.0)
        kappa = np.einsum("v,vi,vi->i", weight / nu, chi, total @ chi)
        out.append((chi, weight, kappa, kind))
    return out


def model_gain(mass, gain, nu, level, bath=None):
    """The closure's gain matrices ``[mode, own/bath, V, V]``.  ``level`` 0: no gain, 1: invariants,
    2: and the stress, 3: and the heat flux."""
    out = np.zeros_like(gain)
    tables = ratios(mass, gain, nu)
    for mode, (chi, weight, kappa, kind) in enumerate(tables):
        keep = kind < level
        out[mode, 0] = nu[:, None] * ((chi * (kappa * keep)) @ (chi * weight[:, None]).T)
        if bath is None or level == 0:
            continue
        chi_b, weight_b = bath[mode][:2]
        # what the species does not keep of an invariant it takes from the bath
        f, _ = functions(exact.grid_velocities(mass**-0.5), mode, 1.0)
        fb, _ = functions(exact.grid_velocities(1.0), mode, 1.0)
        for i in np.flatnonzero(kind == 0):
            factor = (chi[:, i] * weight * f[:, i] * mass).sum()
            slope = (chi_b[:, i] * weight_b * fb[:, i]).sum()
            if i or mode:
                out[mode, 1] += (nu * (1 - kappa[i]) * factor / slope)[:, None] * np.outer(
                    chi[:, i], chi_b[:, i] * weight_b
                )
    return out


def solve(problem, kernels, level, wall):
    """The slab with a closure.  ``wall``: the re-emitted particle's value is kept."""
    species = []
    bath = ratios(1.0, *kernels[0])
    x = problem.length * np.linspace(0.0, 1.0, problem.nx) ** 1.3
    for s, (mass, gamma, heat) in enumerate(((1.0, 0.0, 0.0), problem[4:7])):
        sp = exact.species(problem, x, mass, gamma, heat, kernels[s])
        gain = model_gain(mass, *kernels[s], level, bath if s else None)
        species.append(sp._replace(gain=gain, stay=sp.stay * wall))
    return exact.march(problem, x, species)


def undamped(problem, kernels):
    x = problem.length * np.linspace(0.0, 1.0, problem.nx) ** 1.3
    species = []
    for s, (mass, gamma, heat) in enumerate(((1.0, 0.0, 0.0), problem[4:7])):
        sp = exact.species(problem, x, mass, gamma, heat, kernels[s])
        species.append(sp._replace(gain=0 * sp.gain, nu=0 * sp.nu, stay=0.0))
    return exact.march(problem, x, species)


def cell_points(solution, lo, hi, mass):
    """Nodes of one cell: the table's rows, position offsets, widths, velocity weights."""
    rows = np.flatnonzero((solution.x >= lo - 1e-12) & (solution.x <= hi + 1e-12))
    m = maxwellian(mass, 13)
    gap = np.gradient(solution.x)[rows]
    return rows, solution.x[rows] - 0.5 * (lo + hi), gap, m


def columns(dx, v, odd, order):
    """Polynomial columns of one azimuthal mode, ``v_y`` taken out of the odd ones."""
    vx, r2, one = v[:, 0], v[:, 1] ** 2, np.ones(len(v))
    if odd:
        cols = [] if order == 0 else [one] if order == 1 else [one, vx]
    else:
        cols = [[one], [one, dx, vx], [one, dx, vx, dx * vx, vx**2, r2, dx**2]][order]
    return np.stack(cols, axis=1) if cols else np.zeros((len(v), 0))


def left_over(error, value, dx, m, gap, odd, sides):
    """Relative rms of ``error [X, V]`` after no fit and after fits of order 0, 1, 2."""
    nv, nx = error.shape[1], error.shape[0]
    v = np.tile(m.v, (nx, 1))
    d = np.repeat(dx, nv)
    w = (gap[:, None] * np.maximum(m.odd if odd else m.even, 0.0)).ravel()
    e, y = error.ravel(), value.ravel()
    mean = 0.0 if odd else (w * y).sum() / w.sum()
    norm = np.sqrt((w * (y - mean) ** 2).sum())
    out = [np.sqrt((w * e * e).sum()) / norm]
    groups = [v[:, 0] > 0, v[:, 0] <= 0] if sides else [np.ones(len(e), bool)]
    for order in range(3):
        rest = 0.0
        for g in groups:
            c = columns(d[g], v[g], odd, order) * np.sqrt(w[g])[:, None]
            r = e[g] * np.sqrt(w[g])
            if c.shape[1]:
                r = r - c @ np.linalg.lstsq(c, r, rcond=None)[0]
            rest += (r * r).sum()
        out.append(np.sqrt(rest) / norm)
    return out


def table(problem, truth, solutions, cell, k=0):
    """Print the errors by species, reward, cell and model."""
    masses = (1.0, problem.mass)
    for s in range(2):
        for ch, name in enumerate(exact.CHANNELS):
            print(f"species {s}, {name}: rms error / standard deviation in the cell")
            print(
                f"{'cell':>5} {'model':>9} | raw  | all: const  lin   quad | sided: const lin quad"
            )
            for c in (0, 1, 3, 8):
                rows, dx, gap, m = cell_points(truth, c * cell, (c + 1) * cell, masses[s])
                y = truth.value[k, s, ch][rows].astype(float)
                for model, sol in {"nothing": None, **solutions}.items():
                    e = y - (0.0 if sol is None else sol.value[k, s, ch][rows])
                    a = left_over(e, y, dx, m, gap, ch == 0, False)
                    b = left_over(e, y, dx, m, gap, ch == 0, True)
                    print(f"{c:5d} {model:>9} | {a[0]:.3f} | " + " ".join(f"{z:.3f}" for z in a[1:])
                          + " | " + " ".join(f"{z:.3f}" for z in b[1:]))  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mass", type=float, default=0.5)
    ap.add_argument("--length", type=float, default=4.0)
    ap.add_argument("--cell", type=float, default=0.17)
    args = ap.parse_args()
    problem = exact.Problem(length=args.length, mass=args.mass, gamma=0.1, heat=5.0)
    kernels = [exact.kernels(1.0), exact.kernels(args.mass)]
    for mass, (gain, nu) in zip((1.0, args.mass), kernels, strict=True):
        for mode, (_, _, kappa, _) in enumerate(ratios(mass, gain, nu)):
            print(f"mass {mass} mode {mode} gain/loss ratios {np.round(kappa, 4)}")
    truth = exact.solve(problem, kernels)
    solutions = {"impulse": undamped(problem, kernels)}
    for name, level, wall in (("damped", 0, 0), ("wall", 0, 1), ("bgk", 1, 1), ("stress", 2, 1),
                              ("moment13", 3, 1)):  # fmt: skip
        solutions[name] = solve(problem, kernels, level, wall)
    table(problem, truth, solutions, args.cell)


if __name__ == "__main__":
    main()
