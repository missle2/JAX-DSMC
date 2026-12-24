"""Expected values of SPARTA's own formulas at equilibrium, by quadrature (numpy only).

``bird.py`` holds the textbook results.  This module evaluates what SPARTA's *algorithm* should
give, so that a run can be checked where the algorithm and the textbook differ: TCE with partial
energy or instantaneous vibrational degrees of freedom, clipping at probability 1, the
relaxation of pairs, and the QK level sampling.
"""

from __future__ import annotations

import os
import sys
from math import gamma, pi, sqrt

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "reference"))

from bird import KB, mean_sigma_g  # noqa: E402

VSS_KEYS = ("diam", "omega", "tref", "alpha", "zrotinf", "tstar", "c1", "c2")


def _rows(path):
    with open(path) as fh:
        return [ln.split() for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]


def read_species(species_path, vss_path):
    """``{id: dict}`` of species data, and ``{(a, b): dict}`` of explicit pair parameters."""
    out, pairs = {}, {}
    for w in _rows(species_path):
        out[w[0]] = {
            "mass": float(w[2]),
            "rotdof": int(w[3]),
            "rotrel": float(w[4]),
            "vibdof": int(w[5]),
            "vibrel": float(w[6]),
            "theta": float(w[7]),
        }
    for w in _rows(vss_path):
        if w[1][0].isalpha():
            pairs[frozenset(w[:2])] = dict(zip(VSS_KEYS, map(float, w[2:]), strict=False))
        elif w[0] in out:
            out[w[0]].update(zip(VSS_KEYS, map(float, w[1:]), strict=False))
    return out, pairs


def pair(sp, a, b, pairs=None):
    """Collision parameters of a pair: SPARTA averages the species values unless given."""
    p = {k: 0.5 * (sp[a][k] + sp[b][k]) for k in ("diam", "omega", "tref", "alpha")}
    if pairs and frozenset((a, b)) in pairs:
        p.update({k: v for k, v in pairs[frozenset((a, b))].items() if k in p})
    p["mr"] = sp[a]["mass"] * sp[b]["mass"] / (sp[a]["mass"] + sp[b]["mass"])
    return p


def sigma_g(sp, a, b, temp, pairs=None):
    p = pair(sp, a, b, pairs)
    return mean_sigma_g(p["diam"], p["omega"], p["tref"], p["mr"], temp)


def read_reactions(path, names):
    """Reactions of a .tce file whose species are all in ``names``, in file order."""
    rows = _rows(path)
    out = []
    for formula, coeff in zip(rows[0::2], rows[1::2], strict=True):
        arrow = formula.index("-->")
        left = [w for w in formula[:arrow] if w != "+"]
        right = [w for w in formula[arrow + 1 :] if w != "+"]
        if set(left + right) <= set(names):
            c = [float(v) for v in coeff[2:]]
            out.append(
                {"id": " ".join(formula), "left": left, "right": right, "kind": coeff[0]}
                | dict(zip(("z", "ea", "a", "b", "heat"), c, strict=True))
            )
    return out


def _gamma_grid(shape, n, top=70.0, breaks=()):
    """Midpoints and probabilities of a Gamma(shape) variable.

    Graded towards 0 and towards ``breaks``, the thresholds where a probability may be singular.
    """
    unit = np.linspace(0.0, 1.0, n + 1)
    edge = [top * unit**2] + [b + (top - b) * unit**4 for b in breaks if 0.0 < b < top]
    edge = np.unique(np.concatenate(edge))
    mid = 0.5 * (edge[1:] + edge[:-1])
    w = mid ** (shape - 1.0) * np.exp(-mid) * np.diff(edge)
    return mid, w / w.sum()


def _probability(rx, p, like, ecc, z):
    """The summand of react_tce.cpp for energies ``ecc`` and degrees of freedom ``z``."""
    eps = 2.0 if like else 1.0
    om, b = p["omega"], rx["b"]
    c1 = (
        sqrt(pi)
        * eps
        * rx["a"]
        / (2.0 * pi * p["diam"] ** 2)
        * sqrt(p["mr"] / (2.0 * KB * p["tref"]))
        * p["tref"] ** (1.0 - om)
        / KB ** (b - 1.0 + om)
    )
    c1 = c1 * gamma(z + 2.5 - om) / max(1e-6, gamma(z + b + 1.5))
    threshold = rx["ea"] if rx["ea"] > -rx["heat"] else -rx["heat"]
    ok = ecc > threshold
    e = np.where(ok, ecc, 2.0 * max(threshold, 1e-30))
    return np.where(
        ok, c1 * (e - rx["ea"]) ** (b - 1.0 + om) * (1.0 - rx["ea"] / e) ** (z + 1.5 - om), 0.0
    )


def _take(total, p):
    """Probability of each reaction in file order when the running sum is cut off at 1."""
    new = total + p
    return new, np.minimum(new, 1.0) - np.minimum(total, 1.0)


def _levels(spec, temp):
    """(level, probability) of discrete vibration; a single level 0 for an atom."""
    if spec["vibdof"] == 0:
        return np.zeros(1), np.ones(1)
    q = np.exp(-spec["theta"] / temp)
    lev = np.arange(int(np.ceil(np.log(1e-9) / np.log(q))) + 1)
    return lev, (1.0 - q) * q**lev


def tce_rates(sp, reactions, a, b, temp, partial):
    """``{reaction id: k}`` in m^3/s for one pair, as SPARTA's TCE samples it at equilibrium.

    Discrete vibration.  ``partial`` is ``react_modify partial_energy``.  The rate is defined by
    events per volume and time = k n_a n_b, SPARTA's convention for like pairs as well.
    """
    rxs = [r for r in reactions if sorted(r["left"]) == sorted((a, b))]
    p = pair(sp, a, b)
    zrot = 0.5 * (sp[a]["rotdof"] + sp[b]["rotdof"])
    kt = KB * temp
    acc = np.zeros(len(rxs))
    breaks = [rx["ea"] / kt for rx in rxs]
    if partial:
        et, wt = _gamma_grid(2.5 - p["omega"], 6000, breaks=breaks)
        er, wr = _gamma_grid(zrot, 300) if zrot > 0 else (np.zeros(1), np.ones(1))
        total = np.zeros((len(er), len(et)))
        for m, rx in enumerate(rxs):
            share = rx["z"] / zrot if zrot > 0.1 else 0.0
            prob = _probability(rx, p, a == b, kt * (et[None] + share * er[:, None]), rx["z"])
            total, prob = _take(total, prob)
            acc[m] = wr @ prob @ wt
    else:
        e, w = _gamma_grid(2.5 - p["omega"] + zrot, 6000)
        for i, wi in zip(*_levels(sp[a], temp), strict=True):
            for j, wj in zip(*_levels(sp[b], temp), strict=True):
                if wi * wj < 1e-10:
                    continue
                zi = 2.0 * i * np.log(1.0 / i + 1.0) if i > 0 else 0.0
                zj = 2.0 * j * np.log(1.0 / j + 1.0) if j > 0 else 0.0
                ecc = kt * e + KB * (i * sp[a]["theta"] + j * sp[b]["theta"])
                total = np.zeros(len(e))
                for m, rx in enumerate(rxs):
                    prob = _probability(rx, p, a == b, ecc, zrot + 0.5 * (zi + zj))
                    total, prob = _take(total, prob)
                    acc[m] += wi * wj * (prob @ w)
    k = acc * sigma_g(sp, a, b, temp) * (0.5 if a == b else 1.0)
    return {rx["id"]: float(v) for rx, v in zip(rxs, k, strict=True)}


def qk_exchange_probability(sp, mol, atom, rx, temp, inverted):
    """Mean probability of an endothermic QK exchange in a molecule-atom collision.

    ``inverted=False`` accepts a trial level with (1 - E/Ec)^(3/2 - omega), as Bird does;
    ``inverted=True`` repeats *while* uniform < that value, as react_qk.cpp is written.
    The rotational energy enters SPARTA's first energy test only through coeff 0, zero here.
    """
    theta = sp[mol]["theta"]
    p = pair(sp, mol, atom)
    et, wt = _gamma_grid(2.5 - p["omega"], 6000)
    et = et * temp / theta
    need = int(abs(rx["heat"]) / (KB * theta))
    ea = rx["ea"] / (KB * theta)
    out = 0.0
    for i, wi in zip(*_levels(sp[mol], temp), strict=True):
        ec = et + i
        for top in range(need, int(ec.max()) + 1):
            m = (np.floor(ec) == top) & (ec > ea) & (et > ea)
            if not m.any():
                continue
            lev = np.arange(top + 1)
            acc = np.maximum(1.0 - lev[None] / ec[m][:, None], 0.0) ** (1.5 - p["omega"])
            acc = 1.0 - acc if inverted else acc
            out += wi * np.sum(wt[m] * acc[:, need:].sum(1) / acc.sum(1))
    return float(out)


def _phi(spec, ec, variable):
    if not variable:
        return np.full(ec.shape, spec["rotrel"])
    tr = ec / (KB * (2.5 - spec["omega"] + 0.5 * spec["rotdof"]))
    c2 = 0.5 * pi * sqrt(pi) * sqrt(spec["tstar"])
    c3 = (pi + 0.25 * pi * pi) * spec["tstar"]
    return np.minimum((1.0 + c2 / np.sqrt(tr) + c3 / tr) / spec["zrotinf"], 1.0)


def rotational_relaxation(spec, n, t_tr, t_rot, dt, steps, variable, samples=200_000):
    """(T_tr, T_rot) at each step for a diatomic gas under SPARTA's sequential pair exchange.

    Energies are drawn from Maxwell-Boltzmann distributions at the two current temperatures.
    With constant relaxation the equation is linear in the energies, so only that the
    translational distribution stays Maxwellian is assumed.
    """
    rng = np.random.default_rng(0)
    om = spec["omega"]
    g = rng.standard_gamma(2.5 - om, samples)
    e = rng.exponential(size=(2, samples))
    hist = [(t_tr, t_rot)]
    for _ in range(steps):
        et = KB * t_tr * g
        change = 0.0
        for k in range(2):
            er = KB * t_rot * e[k]
            ec = et + er
            d = _phi(spec, ec, variable) * (ec / (3.5 - om) - er)
            change += d.mean()
            et = et - d
        nu = n * mean_sigma_g(spec["diam"], om, spec["tref"], 0.5 * spec["mass"], t_tr)
        d_rot = 0.5 * nu * dt * change / KB
        t_rot += d_rot
        t_tr -= d_rot * 2.0 / 3.0
        hist.append((t_tr, t_rot))
    return np.array(hist)


def vibrating_equilibrium(sp_counts, energy):
    """Common temperature of harmonic oscillators, rotors and translation with total ``energy``.

    ``sp_counts`` is a list of (count, rotational dof, [vibrational temperatures of each mode]).
    """
    lo, hi = 10.0, 1e6
    for _ in range(200):
        t = 0.5 * (lo + hi)
        e = sum(
            c * KB * ((1.5 + 0.5 * dof) * t + sum(th / np.expm1(th / t) for th in modes))
            for c, dof, modes in sp_counts
        )
        lo, hi = (t, hi) if e < energy else (lo, t)
    return 0.5 * (lo + hi)


def rotational_relaxation_sampled(spec, n, t_tr, t_rot, dt, steps, variable, size=400_000, seed=0):
    """(T_tr, T_rot) as ``rotational_relaxation``, with the distributions carried by particles.

    An independent homogeneous simulation: disjoint random pairs collide with probability
    n sigma g dt, then relax as SPARTA does.  Isotropic scattering, which does not matter here
    beyond the first collisions.  Its own scatter is about 0.1 % of the temperature.
    """
    rng = np.random.default_rng(seed)
    om, m = spec["omega"], spec["mass"]
    pref = pi * spec["diam"] ** 2 * (4.0 * KB * spec["tref"] / m) ** (om - 0.5) / gamma(2.5 - om)
    v = rng.normal(size=(size, 3)) * sqrt(KB * t_tr / m)
    e = rng.exponential(size=size) * KB * t_rot
    v -= v.mean(0)
    v *= sqrt(3.0 * KB * t_tr / m / np.mean(np.sum(v * v, 1)))
    e *= KB * t_rot / e.mean()
    hist = [(t_tr, t_rot)]
    for _ in range(steps):
        i, j = rng.permutation(size).reshape(2, -1)
        g2 = np.sum((v[i] - v[j]) ** 2, 1)
        hit = rng.random(len(i)) < n * dt * pref * g2 ** (1.0 - om)
        i, j, g2 = i[hit], j[hit], g2[hit]
        et = 0.25 * m * g2
        for k in (i, j):
            ec = et + e[k]
            relax = rng.random(len(k)) <= _phi(spec, ec, variable)
            new = ec * (1.0 - rng.random(len(k)) ** (1.0 / (2.5 - om)))
            e[k] = np.where(relax, new, e[k])
            et = ec - e[k]
        c = rng.normal(size=(len(i), 3))
        half = c / np.linalg.norm(c, axis=1)[:, None] * np.sqrt(et / m)[:, None]
        mean = 0.5 * (v[i] + v[j])
        v[i], v[j] = mean + half, mean - half
        hist.append((m * np.mean(np.sum(v * v, 1)) / (3.0 * KB), e.mean() / KB))
    return np.array(hist)


def vibration_probability(spec, temp):
    """Vibrational exchange probability of a particle at ``temp``: collide_vss.cpp, vibrel."""
    return temp ** spec["omega"] * np.exp(-spec["c2"] / np.cbrt(temp)) / spec["c1"]


def _vibration_outcomes(spec, et, discrete, n=64):
    """New vibrational energies (K) and their probabilities for translational energies ``et``."""
    om, theta = spec["omega"], spec["theta"]
    if not discrete:
        u = (np.arange(n) + 0.5) / n
        new = et[:, None] * (1.0 - u ** (1.0 / (2.5 - om)))
        return new, np.full(new.shape, 1.0 / n)
    lev = np.arange(int(et.max() / theta) + 1) * theta
    p = np.where(lev <= et[:, None], np.maximum(1.0 - lev / et[:, None], 0.0) ** (1.5 - om), 0.0)
    return np.broadcast_to(lev, p.shape), p / p.sum(1, keepdims=True)


def cold_vibration_rate(spec, temp, discrete, sequential=True):
    """Initial excitation rate from the ground state over Landau-Teller's nu P(T) E_eq(T).

    ``sequential`` averages over both particles of a pair, the second of which exchanges with the
    translational energy the first has left; without it, the first particle's rate alone.
    """
    om, theta = spec["omega"], spec["theta"]
    et, w = _gamma_grid(2.5 - om, 3000)
    et = et * temp
    phi = np.minimum(vibration_probability(spec, et / (3.5 - om)), 1.0)
    new, p = _vibration_outcomes(spec, et, discrete)
    gain = phi * np.sum(new * p, 1)
    rate = w @ gain
    if sequential:
        left = np.interp(np.maximum(et[:, None] - new, 0.0), et, gain, left=0.0)
        rate = 0.5 * (rate + w @ ((1.0 - phi) * gain + phi * np.sum(left * p, 1)))
    equilibrium = theta / np.expm1(theta / temp) if discrete else temp
    return float(rate / equilibrium / vibration_probability(spec, temp))
