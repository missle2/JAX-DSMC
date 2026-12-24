"""Theory and measurements from G. A. Bird, *Molecular Gas Dynamics* (1994).

Every number and formula here was checked against the page image, not the OCR text; the
section, equation or table is cited beside it.  Pure numpy, SI units.
"""

from __future__ import annotations

from math import gamma, pi, sqrt

import numpy as np

KB = 1.380649e-23  # J/K
N_STP = 2.6867811e25  # 1/m^3, number density at 273.15 K and 101325 Pa

# Section 11.2, Tables 11.2-11.4: ratio of the sampled to the theoretical (eq. 4.78) collision
# rate for five species.  11.2: 20 molecules per cell, one group; 11.3: one group per species;
# 11.4: 2 molecules per cell, one group.
TABLE_11_2 = np.array(
    [
        [0.999384, 1.000546, 1.001161, 1.000897, 0.997228],
        [1.000546, 0.996645, 1.002060, 1.001812, 1.001123],
        [1.001161, 1.002060, 0.993330, 0.997551, 1.004428],
        [1.000897, 1.001812, 0.997551, 0.983847, 1.003631],
        [0.997228, 1.001123, 1.004428, 1.003631, 0.966407],
    ]
)
TABLE_11_3 = np.array(
    [
        [1.001099, 1.000952, 1.000459, 1.001607, 1.001462],
        [1.000952, 1.002584, 0.999471, 0.999052, 0.997745],
        [1.000459, 0.999471, 1.004441, 0.998531, 0.996351],
        [1.001607, 0.999052, 0.998531, 1.002897, 0.993467],
        [1.001462, 0.997745, 0.996351, 0.993467, 1.004225],
    ]
)
TABLE_11_4 = np.array(
    [
        [0.997301, 1.016905, 1.036046, 1.043018, 1.019806],
        [1.016905, 0.968886, 1.033997, 1.046500, 1.021853],
        [1.036046, 1.033997, 0.952629, 1.062859, 1.053322],
        [1.043018, 1.046500, 1.062859, 0.936944, 1.071641],
        [1.019806, 1.021853, 1.053322, 1.071641, 0.503295],
    ]
)

# Table 12.1: viscosity of He-Ar mixtures at 293 K, N s/m^2.  Bird puts the scatter of his
# values at under 1 % for most and 2 % or more for extreme cases (section 12.3).
TABLE_12_1 = {
    "helium_fraction": np.array([0.0, 0.199, 0.371, 0.634, 1.0]),
    "measured": np.array([2.2275e-5, 2.2707e-5, 2.3095e-5, 2.3161e-5, 1.9604e-5]),
    "bird_dsmc": np.array([2.22e-5, 2.24e-5, 2.31e-5, 2.27e-5, 1.99e-5]),
}

# Scalars: (Bird's DSMC, measured, relative error quoted by Bird or None, source).
MEASURED = {
    "ar_viscosity_273": (2.11e-5, 2.117e-5, None, "section 12.2, T_wall 180 K run"),
    "ar_conductivity_273": (0.0167, 0.0164, None, "section 12.2, T_wall 180 K run"),
    "n2_viscosity_273": (1.645e-5, 1.656e-5, None, "section 12.4"),
    "n2_conductivity_273": (0.0232, 0.0240, 0.01, "section 12.4 (error not less than 1 %)"),
    "n2_prandtl_273": (0.74, 0.72, None, "section 12.4"),
    "ar_self_diffusion_stp": (1.55e-5, 1.57e-5, None, "section 12.5, alpha = 1.40"),
    "ar_he_diffusion_stp": (6.39e-5, 6.41e-5, 0.01, "section 12.6, central 80 % of the flow"),
    "he_ar_thermal_diffusion_factor": (0.35, 0.38, None, "section 12.7"),
}

# Tables A1, A3 (273 K): mass, viscosity, omega, VSS alpha, VSS diameter.
GASES = {
    "Ar": (6.63e-26, 2.117e-5, 0.81, 1.40, 4.11e-10),
    "He": (6.65e-27, 1.865e-5, 0.66, 1.26, 2.30e-10),
    "N2": (4.65e-26, 1.656e-5, 0.74, 1.36, 4.11e-10),
    "O2": (5.312e-26, 1.919e-5, 0.77, 1.40, 4.01e-10),
}
# Table A4: alpha_12, omega_12.
ARGON_HELIUM_PAIR = (1.64, 0.725)


def mean_sigma_g(diam, omega, tref, mr, temp):
    """Equilibrium mean of cross-section times relative speed, m^3/s (eq. 4.74 per n_q)."""
    return 2.0 * sqrt(pi) * diam**2 * (temp / tref) ** (1.0 - omega) * np.sqrt(2.0 * KB * tref / mr)


def pair_events(diam, omega, tref, mr, temp, n_p, n_q, same):
    """Collision events per m^3 and s between species p and q, eq. 4.78.

    Eq. 4.78 counts each like collision twice, so like pairs get the factor 1/2.
    """
    return (0.5 if same else 1.0) * n_p * n_q * mean_sigma_g(diam, omega, tref, mr, temp)


def viscosity_vss(mass, diam, omega, tref, alpha, temp):
    """First Chapman-Enskog viscosity of a VSS gas, eq. 3.74 solved for mu at E_t of tref."""
    mu_ref = (
        5.0
        * (alpha + 1.0)
        * (alpha + 2.0)
        * sqrt(mass * KB * tref / pi)
        / (4.0 * alpha * (5.0 - 2.0 * omega) * (7.0 - 2.0 * omega) * diam**2)
    )
    return mu_ref * (temp / tref) ** omega


def diffusion_vss(mr, diam, omega, tref, alpha, temp, n):
    """First Chapman-Enskog binary (or self) diffusion coefficient, eq. A3 solved for D12."""
    d_ref = (
        3.0
        * (alpha + 1.0)
        * sqrt(2.0 * pi * KB * tref / mr)
        / (8.0 * (5.0 - 2.0 * omega) * n * pi * diam**2)
    )
    return d_ref * (temp / tref) ** omega


def viscosity_mixture(x, mass, diam, omega, tref, alpha, temp):
    """First Chapman-Enskog viscosity of a mixture; ``diam`` ... ``alpha`` are pair matrices.

    The standard linear system (Hirschfelder, Curtiss and Bird, eq. 8.2-22) with eqs. 3.74 and
    A3 for the pair coefficients; Bird does not print the mixture formula.
    """
    s = len(x)
    lhs = np.zeros((s, s))
    for i in range(s):
        for j in range(s):
            mr = mass[i] * mass[j] / (mass[i] + mass[j])
            pair = (diam[i][j], omega[i][j], tref[i][j], alpha[i][j])
            mu = viscosity_vss(2.0 * mr, *pair, temp)
            ratio = mu / (diffusion_vss(mr, *pair, temp, 1.0) * mr)
            f = 2.0 * x[i] * x[j] / mu * mr / (mass[i] + mass[j])
            if i == j:
                lhs[i, i] += x[i] ** 2 / mu
            else:
                lhs[i, i] += f * (ratio + mass[j] / mass[i])
                lhs[i, j] -= f * (ratio - 1.0)
    x = np.asarray(x, dtype=float)
    return float(x @ np.linalg.solve(lhs, x))


def conductivity_monatomic(mass, mu):
    """Conductivity of a monatomic gas, Prandtl number 2/3 (section 12.2)."""
    return 15.0 / 4.0 * KB / mass * mu


def relaxation(t_equilibrium, t_start, nu_t, z):
    """Internal temperature after ``nu_t`` collisions per molecule, eqs. 5.68 and 11.15."""
    return t_equilibrium - (t_equilibrium - t_start) * np.exp(-np.asarray(nu_t) / z)


def rotational_test_case(nu_t):
    """Section 11.3: (T_rot, T_tr) from 0 K and 500 K with Z = 5, eqs. 11.16 and 11.17."""
    decay = np.exp(-np.asarray(nu_t) / 5.0)
    return 300.0 * (1.0 - decay), 300.0 + 200.0 * decay


def vibrational_test_case(nu_t):
    """Section 11.3 test: T_rot = T_v from 0 K, T_tr from 5000 K, Z = 5, eq. 11.31.

    Approximate: it ignores the effect of quantised vibration on the relaxation.
    """
    return 2388.0 * (1.0 - np.exp(-np.asarray(nu_t) / 5.0))


def arrhenius(a, b, ea, temp):
    """Rate coefficient a T^b exp(-ea / kT), eq. 6.3."""
    return a * temp**b * np.exp(-ea / (KB * temp))


def tce_probability(ec, a, b, ea, zeta, diam, omega, tref, mr, like):
    """Reaction probability of a collision with energy ``ec``, eq. 6.10 (eps = 2 for like)."""
    eps = 2.0 if like else 1.0
    const = (
        sqrt(pi)
        * eps
        * a
        * tref**b
        / (2.0 * pi * diam**2 * (KB * tref) ** (b - 1.0 + omega))
        * gamma(zeta + 2.5 - omega)
        / gamma(zeta + b + 1.5)
        * sqrt(mr / (2.0 * KB * tref))
    )
    ec = np.asarray(ec, dtype=float)
    above = np.where(ec > ea, ec - ea, 1.0)
    return np.where(ec > ea, const * above ** (b + zeta + 0.5) / ec ** (zeta + 1.5 - omega), 0.0)


# Gupta et al. (1990) rates quoted by Bird: (A, b, Ea), m^3/s, K and J.
GUPTA_RATES = {
    "O2 + M --> O + O + M": (6.0e-12, -1.0, 8.2e-19),  # eq. 6.38
    "N2 + M --> N + N + M": (3.2e-13, -0.5, 1.56e-18),  # eq. 6.47
    "NO + O --> O2 + N": (5.3e-21, 1.0, 2.72e-19),  # eq. 6.50
    "N2 + O --> NO + N": (1.12e-16, 0.0, 5.17e-19),  # eq. 6.50
}


def n2_equilibrium_dissociation(temp, n_initial):
    """Equilibrium degree of dissociation of N2, eq. 11.39; ``n_initial`` counts molecules.

    Uses real partition functions with electronic levels, so a code whose recombination rates
    are independent fits need not reproduce it exactly.
    """
    temp = np.asarray(temp, dtype=float)
    g_n = 4.0 + 10.0 * np.exp(-27658.0 / temp) + 6.0 * np.exp(-41495.0 / temp)
    k = (
        0.5047e28
        / n_initial
        * np.sqrt(temp)
        * (1.0 - np.exp(-3395.0 / temp))
        * g_n**2
        * np.exp(-113200.0 / temp)
    )
    return 2.0 * k / (k + np.sqrt(k * k + 4.0 * k))
