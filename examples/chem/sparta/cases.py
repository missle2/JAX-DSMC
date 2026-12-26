"""The SPARTA reference cases: deck, variables, number of seeds, derived quantities, theory."""

from __future__ import annotations

import os
import sys
from functools import partial
from math import pi, sqrt

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import theory  # noqa: E402  (puts ../reference on the path)
from bird import (  # noqa: E402
    KB,
    N_STP,
    arrhenius,
    conductivity_monatomic,
    diffusion_vss,
    viscosity_mixture,
)

NAMES = ("N2", "O2", "N", "O", "NO")
_AIR = os.path.join(HERE, "..", "data")
SP, _ = theory.read_species(os.path.join(_AIR, "air.species"), os.path.join(_AIR, "air.vss"))
RX = theory.read_reactions(os.path.join(_AIR, "air.tce"), NAMES)
_ARHE = [os.path.join(HERE, "data", f) for f in ("arhe.species", "arhe.vss")]
NOBLE, NOBLE_PAIRS = theory.read_species(*_ARHE)
NRHO, VOLUME = 7.07043e22, 1e-12  # the uniform cases: SPARTA's in.chem density and box

CASES = {}


def add(name, deck, variables, seeds, about, **functions):
    CASES[name] = {"deck": deck, "vars": variables, "seeds": seeds, "about": about} | functions


def _last(run, key):
    return float(run["stats"][key][-1])


def _counts(run, names):
    return {n: _last(run, f"c_count[{i + 1}]") for i, n in enumerate(names)}


# ---- pair rates ---------------------------------------------------------------------------


def derive_pair_rates(case, run):
    """Sampled over theoretical (eq. 4.78) collision rate of each pair, at the run's own counts.

    A cell with a fixed total and random composition has n_p n_q -> N_p (N_q - delta) / M^2.
    """
    v = case["vars"]
    count, temp, out, col = _counts(run, NAMES), _last(run, "f_avg[1]"), {}, 2
    raw = {}
    for i, a in enumerate(NAMES):
        for b in NAMES[i:]:
            raw[a, b] = _last(run, f"f_avg[{col}]")
            col += 1
    for (a, b), value in raw.items():
        # an unlike pair's mixture also counts the like collisions of both species
        events = value if a == b else value - raw[a, a] - raw[b, b]
        pairs = count[a] * (count[a] - 1) / 2 if a == b else count[a] * count[b]
        expect = pairs * theory.sigma_g(SP, a, b, temp) * v["fnum"] * v["dt"] / VOLUME
        out[f"{a}-{b}"] = events / expect
    return out


def unity(case, table):
    return dict.fromkeys(table["derived"], 1.0)


for label, groups in (("one_group", "all"), ("species_groups", "species")):
    for ppc in (20, 2):
        n = 1000 * ppc
        add(
            f"pair_rates_{label}_{ppc}",
            "in.pair_rates",
            {
                "temp": 5000.0,
                "nrho": NRHO,
                "npart": n,
                "fnum": NRHO * VOLUME / n,
                "dt": 7e-9,
                "eq": 200,
                "steps": 2000 * 20 // ppc,
                "groups": groups,
            },
            16,
            f"per-pair collision rate over eq. 4.78, {groups} group(s), {ppc} particles per cell",
            derive=derive_pair_rates,
            theory=unity,
        )


CASES["pair_rates_species_groups_20_noremain"] = CASES["pair_rates_species_groups_20"] | {
    "vars": CASES["pair_rates_species_groups_20"]["vars"] | {"remain": "no"},
    "about": "as pair_rates_species_groups_20 with collide_modify remain no",
}


# ---- transport ----------------------------------------------------------------------------


def _gas(sp_a, sp_b):
    """(species table, explicit pairs, species file, VSS file) that contain both species."""
    if sp_a in NOBLE:
        return NOBLE, NOBLE_PAIRS, "arhe.species", "arhe.vss"
    return SP, None, "air.species", "air.vss"


def _center(y, f, half=0.25):
    """Slope and central value of a profile over the middle half of a unit slab."""
    m = np.abs(y - 0.5) < half
    slope, _ = np.polyfit(y[m] - 0.5, f[m], 1)
    return slope, f[m].mean()


def _fractions(v):
    """[(mole fraction, mass)] of the species present in a slab case."""
    sp = _gas(v["spA"], v["spB"])[0]
    x = ((v["fracA"], v["spA"]), (1.0 - v["fracA"], v["spB"]))
    return [(f, sp[name]["mass"]) for f, name in x if f > 0.0]


# SPARTA samples particles after the collision step, but the flux is carried during the move, whose
# mean state is half a step of free streaming later.  The bulk estimates below add that half step,
# first order in dt: p dt/2 to the viscosity, 5/2 n k^2 T/m dt/2 to the monatomic conductivity and
# (dt/2) kT (x2/m1 + x1/m2) to the diffusion coefficient.  Wall fluxes need no correction.


def derive_couette(case, run):
    g, w = run["grid"], case["vars"]
    du, temp = _center(g["yc"], g["f_gav[2]"])[0], _center(g["yc"], g["f_gav[3]"])[1]
    raw = -_last(run, "f_avg[1]") * w["fnum"] / w["lx"] / du
    pressure = _center(g["yc"], g["f_gav[1]"])[1] * KB * temp
    wall = 0.5 * abs(_last(run, "f_wav[3][1]") - _last(run, "f_wav[4][1]")) / du
    scale = (w["tlo"] / temp) ** w["omega"]
    return {
        "viscosity": wall * scale,
        "viscosity_bulk": (raw + 0.5 * w["dt"] * pressure) * scale,
        "viscosity_bulk_uncorrected": raw * scale,
        "t_center": temp,
    }


def derive_fourier(case, run):
    g, w = run["grid"], case["vars"]
    dt, temp = _center(g["yc"], g["f_gav[3]"])
    raw = -_last(run, "f_avg[2]") * w["fnum"] / w["lx"] / dt
    n = _center(g["yc"], g["f_gav[1]"])[1]
    half = 1.25 * w["dt"] * n * KB**2 * temp * sum(f / m for f, m in _fractions(w))
    wall = 0.5 * abs(_last(run, "f_wav[3][2]") - _last(run, "f_wav[4][2]")) / dt
    scale = (0.5 * (w["tlo"] + w["thi"]) / temp) ** w["omega"]
    return {
        "conductivity": wall * scale,
        "conductivity_bulk_translational": (raw + half) * scale,
        "t_center": temp,
    }


def _mixture_mu(v, temp):
    sp, pairs, _, _ = _gas(v["spA"], v["spB"])
    names = [v["spA"]] if v["fracA"] == 1.0 else [v["spA"], v["spB"]]
    x = [1.0] if v["fracA"] == 1.0 else [v["fracA"], 1.0 - v["fracA"]]
    tab = [[theory.pair(sp, a, b, pairs) for b in names] for a in names]
    mats = [[[p[k] for p in row] for row in tab] for k in ("diam", "omega", "tref", "alpha")]
    return viscosity_mixture(x, [sp[a]["mass"] for a in names], *mats, temp)


def theory_couette(case, table):
    mu = _mixture_mu(case["vars"], case["vars"]["tlo"])
    return {"viscosity": mu, "viscosity_bulk": mu}


def theory_fourier(case, table):
    """Monatomic pure gas only; for the others SPARTA itself is the reference."""
    v = case["vars"]
    sp = _gas(v["spA"], v["spB"])[0]
    if v["fracA"] != 1.0 or sp[v["spA"]]["rotdof"]:
        return {}
    k = conductivity_monatomic(sp[v["spA"]]["mass"], _mixture_mu(v, 0.5 * (v["tlo"] + v["thi"])))
    return {"conductivity": k, "conductivity_bulk_translational": k}


def profile_slab(case, g):
    """Profiles averaged over groups of 5 cells: y, n, u, T and n of each species."""
    keep = {"yc": "y", "f_gav[1]": "nrho", "f_gav[2]": "u", "f_gav[3]": "temp"}
    keep |= {"f_gav[4]": "nrho_A", "f_gav[5]": "nrho_B"}
    return {new: g[old].reshape(-1, 5).mean(1) for old, new in keep.items() if old in g}


def slab(sp_a, sp_b, frac, tlo, thi, speed, steps, kn=0.04, ny=125, ppc=40):
    """Variables of a slab of 1 m at Knudsen number ``kn`` with cells of 0.2 mean free paths."""
    sp, pairs, spfile, vssfile = _gas(sp_a, sp_b)
    x = {sp_a: frac, sp_b: 1.0 - frac}
    names = [s for s in x if x[s] > 0.0]
    temp = 0.5 * (tlo + thi)
    mass = sum(x[s] * sp[s]["mass"] for s in names)
    lam_n = 0.0  # mean free path times density, eq. 4.77
    for a in names:
        inverse = 0.0
        for b in names:
            p = theory.pair(sp, a, b, pairs)
            inverse += (
                pi
                * p["diam"] ** 2
                * x[b]
                * (p["tref"] / temp) ** (p["omega"] - 0.5)
                * sqrt(1.0 + sp[a]["mass"] / sp[b]["mass"])
            )
        lam_n += x[a] / inverse
    nrho = lam_n / kn
    light = min(sp[s]["mass"] for s in names)
    lx = 0.01
    return {
        "spfile": spfile, "vssfile": vssfile, "spA": sp_a, "spB": sp_b, "fracA": frac,
        "nrho": nrho, "fnum": nrho * lx / (ny * ppc), "lx": lx, "ly": 1.0, "ny": ny,
        "uwall": speed * sqrt(2.0 * KB * temp / mass), "tlo": tlo, "thi": thi,
        "dt": 0.2 * kn / sqrt(8.0 * KB * temp / (pi * light)), "eq": 8000, "every": 2,
        "nrep": steps // 2, "steps": steps,
        "omega": sum(x[s] * sp[s]["omega"] for s in names),
    }  # fmt: skip


_SLABS = {
    "ar": ("Ar", "He", 1.0), "arhe20": ("Ar", "He", 0.801), "arhe37": ("Ar", "He", 0.629),
    "arhe63": ("Ar", "He", 0.366), "he": ("He", "Ar", 1.0), "n2": ("N2", "O2", 1.0),
    "air": ("N2", "O2", 0.79), "n2n": ("N2", "N", 0.5),
}  # fmt: skip
for label, gas in _SLABS.items():
    temp = 293.0 if label in ("ar", "arhe20", "arhe37", "arhe63", "he") else 273.0
    add(f"couette_{label}", "in.slab", slab(*gas, temp, temp, 0.4, 40000), 8,
        f"viscosity of {gas[0]}/{gas[1]} ({gas[2]:g} {gas[0]}) at {temp:g} K, Couette flow",
        derive=derive_couette, theory=theory_couette, profile=profile_slab)  # fmt: skip
for label in ("ar", "arhe63", "n2", "air", "n2n"):
    add(f"fourier_{label}", "in.slab", slab(*_SLABS[label], 193.0, 353.0, 0.0, 40000), 8,
        f"conductivity of the couette_{label} gas at 273 K, walls at 193 and 353 K",
        derive=derive_fourier, theory=theory_fourier, profile=profile_slab)  # fmt: skip


def derive_diffusion(case, run):
    """D12 from eq. 12.18 over the central 80 %, scaled to standard conditions."""
    g, v = run["grid"], case["vars"]
    n1, u1, n2, u2 = (g[f"f_gav[{i}]"] for i in (1, 2, 3, 4))
    x, n = g["xc"], n1 + n2
    m = (x > 0.1) & (x < 0.9)
    slope = np.polyval(np.polyder(np.polyfit(x[m] - 0.5, (n1 / n)[m], 5)), x[m] - 0.5)
    d = -np.mean((u1 - u2)[m] * (n1 * n2 / n**2)[m]) / np.mean(slope)
    omega = theory.pair(NOBLE, v["spA"], v["spB"], NOBLE_PAIRS)["omega"]
    temp, x1 = g["f_gav[5]"][m].mean(), (n1 / n)[m].mean()
    m1, m2 = NOBLE[v["spA"]]["mass"], NOBLE[v["spB"]]["mass"]
    half = 0.5 * v["dt"] * KB * temp * ((1.0 - x1) / m1 + x1 / m2)
    scale = n[m].mean() / N_STP * (273.15 / temp) ** omega
    return {"diffusion_stp": (d + half) * scale, "diffusion_stp_uncorrected": d * scale}


def theory_diffusion(case, table):
    v = case["vars"]
    p = theory.pair(NOBLE, v["spA"], v["spB"], NOBLE_PAIRS)
    keys = [p[k] for k in ("mr", "diam", "omega", "tref", "alpha")]
    return {"diffusion_stp": diffusion_vss(*keys, 273.15, N_STP)}


def profile_diffusion(case, g):
    keys = {"xc": "x", "f_gav[1]": "nrho_A", "f_gav[2]": "u_A", "f_gav[3]": "nrho_B"}
    keys |= {"f_gav[4]": "u_B", "f_gav[5]": "temp"}
    return {new: g[old].reshape(-1, 10).mean(1) for old, new in keys.items()}


for label, other, nrho, light in (
    ("ar", "Ar2", 1.4e20, 6.63e-26),
    ("arhe", "He", 2.8e20, 6.65e-27),
):
    nx, ppc = (500, 16) if label == "ar" else (800, 10)
    add(f"diffusion_{label}", "in.diffusion",
        {"spA": "Ar", "spB": other, "nrho": nrho, "fnum": nrho * 0.01 / (nx * ppc), "temp": 273.0,
         "nx": nx, "dt": 0.2 * (1.3e18 / nrho) / sqrt(8.0 * KB * 273.0 / (pi * light)),
         "eq": 40000, "every": 5, "nrep": 24000, "steps": 120000}, 8,
        f"Bird's diffusion cell, Ar and {other}, 273 K",
        derive=derive_diffusion, theory=theory_diffusion,
        profile=profile_diffusion)  # fmt: skip


# ---- relaxation ---------------------------------------------------------------------------


def _relax_gas(v):
    data = os.path.join(HERE, "data")
    return theory.read_species(os.path.join(data, "n2.species"), os.path.join(data, v["vssfile"]))[
        0
    ]["N2"]


def theory_relax(case, table):
    """Rotational temperature at each stats row, from an independent homogeneous simulation.

    ``mean_equations:`` entries assume Maxwellian and exponential distributions throughout, which
    is good to 0.5 % with a constant collision number but 1.5 % low with a variable one.
    """
    v = case["vars"]
    n = NRHO * (1.0 - 27.0 / v["npart"])
    args = (_relax_gas(v), n, 10000.0, 100.0, 1e-9, v["steps"], v["relax"] == "variable")
    sampled = [theory.rotational_relaxation_sampled(*args, seed=s) for s in range(4)]
    hist, eqs = np.mean(sampled, axis=0), theory.rotational_relaxation(*args)
    out = {"t_rot": hist[::2, 1].tolist(), "t_tr": hist[::2, 0].tolist()}
    if v["relax"] == "constant":  # 1 in Bird's eq. 11.15
        a = 3.5 - _relax_gas(v)["omega"]
        out["rate_times_z"] = 5.0 / 3.0 * (a - 1.0) / a * (1.0 - 1.0 / (2.0 * 5.0 * a))
    for k in (20, 50, 100, 200):
        out[f"t_rot_{k}"] = float(hist[k, 1])
        out[f"mean_equations:t_rot_{k}"] = float(eqs[k, 1])
    return out


def _collisions(s):
    """Collisions per molecule up to each stats row, from the sampled counts per step."""
    per_step = 2.0 * s["Ncoll"] / s["Np"]
    per_step[0] = per_step[1]
    mean = 0.5 * (per_step[1:] + per_step[:-1])
    return np.concatenate([[0.0], np.cumsum(mean * np.diff(s["Step"]))])


def _relaxation_rate(s):
    """Z times the decay rate of T - T_rot per collision, fitted down to 10 % of its start."""
    te = (0.6 * s["c_Ttrans"] + 0.4 * s["c_Trot"]).mean()
    gap = (te - s["c_Trot"]) / (te - s["c_Trot"][0])
    m = gap > 0.1
    x = _collisions(s)[m]
    return -np.sum(x * np.log(gap[m])) / np.sum(x * x) / 0.2


def derive_relax(case, run):
    s = run["stats"]
    out = {"t_rot": s["c_Trot"], "t_tr": s["c_Ttrans"]}
    if case["vars"]["relax"] == "constant":
        out["rate_times_z"] = _relaxation_rate(s)
    return out | {f"t_rot_{k}": s["c_Trot"][k // 2] for k in (20, 50, 100, 200)}


for name, kind, f in (
    ("relax_const", "constant", "n2.vss"),
    ("relax_const_maxwell", "constant", "n2_maxwell.vss"),
    ("relax_variable", "variable", "n2_variable.vss"),
):
    add(name, "in.relax",
        {"vssfile": f, "relax": kind, "npart": 100000, "fnum": 7.07043e5, "steps": 300}, 16,
        f"rotational relaxation of N2 with {kind} collision number",
        derive=derive_relax, theory=theory_relax)  # fmt: skip


def derive_vibrate(case, run):
    """Late temperatures over the equilibrium one, from conservation of energy.

    N2 vibration is all but frozen (probability 1.9e-5 per collision), so its sampled energy is
    subtracted and the other modes share the rest.  CO2 vibration is converted to a temperature.
    """
    s, late = run["stats"], slice(-10, None)
    modes = [959.66, 959.66, 1918.7, 3382.1]
    count = _counts(run, ("N2", "CO2"))
    energy = KB * sum(count[k] * 2.5 for k in count) * 20000.0  # vibration starts at 10 K
    energy -= count["N2"] * s["c_evib[1]"][late].mean()
    te = theory.vibrating_equilibrium([(count["N2"], 2, []), (count["CO2"], 2, modes)], energy)
    tv = theory.vibrating_equilibrium([(1.0, -3, modes)], s["c_evib[2]"][late].mean())
    late_mean = {
        "t_tr": s["c_ttr"][late].mean(),
        "t_rot": s["c_trot"][late].mean(),
        "t_vib_CO2": tv,
    }
    out = {"t_equilibrium": te} | {f"{k}_over_equilibrium": v / te for k, v in late_mean.items()}
    return out | {"t_tr": s["c_ttr"], "t_rot": s["c_trot"], "e_vib_CO2": s["c_evib[2]"]}


def theory_vibrate(case, table):
    return {k: 1.0 for k in table["derived"] if k.endswith("_over_equilibrium")}


add("vibrate", "in.vibrate", {"fnum": 100.0, "steps": 4000, "every": 40}, 8,
    "CO2/N2 with discrete vibration, from 20000 K translation to equilibrium",
    derive=derive_vibrate, theory=theory_vibrate)  # fmt: skip


def derive_vib_rate(case, run):
    """Excitation rate at zero collisions over Landau-Teller's nu P(T) E_eq.

    Molecules that gained vibrational energy relax again quickly, because their own energy raises
    their collision temperature, so the mean rate over a run is too low.  The increments of
    E = r x - b x^2 (x in collisions times P) have independent noise; r is fitted from them.
    """
    s, v = run["stats"], case["vars"]
    temp, theta = v["temp"], SP["N2"]["theta"]
    equilibrium = KB * temp
    if v["vibrate"] == "discrete":
        equilibrium = KB * theta / np.expm1(theta / temp)
    x = _collisions(s) * theory.vibration_probability(SP["N2"], temp)
    y = (s["c_evib"] - s["c_evib"][0]) / equilibrium
    fit = np.linalg.lstsq(np.stack([np.diff(x), -np.diff(x**2)], 1), np.diff(y), rcond=None)[0]
    return {
        "rate_over_landau_teller": fit[0],
        "mean_rate_over_run": y[-1] / x[-1],
        "excited_fraction": y[-1],
        "collisions": _collisions(s)[-1],
    }


def theory_vib_rate(case, table):
    v = case["vars"]
    args = (SP["N2"], v["temp"], v["vibrate"] == "discrete")
    return {
        "rate_over_landau_teller": theory.cold_vibration_rate(*args),
        "first_particle_only": theory.cold_vibration_rate(*args, sequential=False),
    }


for temp, dt, steps in ((3000.0, 1e-8, 200), (6000.0, 5e-9, 40), (12000.0, 5e-10, 20)):
    for style in ("smooth", "discrete"):
        add(f"vib_rate_{temp / 1000:g}k_{style}", "in.vib_rate",
            {"temp": temp, "vibrate": style, "npart": 1000000, "fnum": NRHO * VOLUME / 1000000,
             "dt": dt, "every": steps // 20, "steps": steps}, 8 if temp == 3000.0 else 16,
            f"initial excitation rate of cold N2 vibration at {temp:g} K, {style}",
            derive=derive_vib_rate, theory=theory_vib_rate)  # fmt: skip


# ---- chemistry ----------------------------------------------------------------------------


def _short(rx):
    return rx["id"].replace(" ", "")


def _rate(case, run, rx, count, tally):
    v = case["vars"]
    a, b = rx["left"]
    pairs = count[a] * (count[a] - 1) if a == b else count[a] * count[b]
    return tally * VOLUME / (v["fnum"] * v["dt"] * v["steps"] * pairs)


def _present(v):
    """Reactions whose reactants are all in the mixture of a chem_rates case."""
    return [r for r in RX if all(v[f"f{n}"] > 0.0 for n in r["left"])]


def derive_chem_rates(case, run):
    """Rate coefficient of every reaction (events = k n_a n_b), and its ratio to Arrhenius."""
    count, v = _counts(run, NAMES), case["vars"]
    out, ratio = {}, {}
    for r in _present(v):
        k = _rate(case, run, r, count, run["gas"].get(r["id"], 0.0))
        out[_short(r)] = k
        ratio[f"over_arrhenius:{_short(r)}"] = k / arrhenius(r["a"], r["b"], r["ea"], v["temp"])
    return out | ratio | {"temp": _last(run, "f_avg")}


def theory_chem_rates(case, table):
    """Integral of the probability SPARTA samples, clipping included; not the Arrhenius rate.

    Taken at the sampled mean temperature, since a few kelvin matter when Ea >> kT.
    """
    v, out, temp = case["vars"], {}, table["derived"]["temp"]["mean"]
    rates = {}
    for i, a in enumerate(NAMES):
        for b in NAMES[i:]:
            rates |= theory.tce_rates(SP, RX, a, b, temp, v["partial"] == "yes")
    for r in _present(v):
        k = rates[r["id"]]
        out[_short(r)] = k
        out[f"over_arrhenius:{_short(r)}"] = k / arrhenius(r["a"], r["b"], r["ea"], v["temp"])
    return out


MIX5 = {"fN2": 0.3, "fO2": 0.2, "fN": 0.15, "fO": 0.15, "fNO": 0.2}
_NONE = dict.fromkeys(MIX5, 0.0)
_RATE_CASES = [("air", t, 400, MIX5) for t in (5000.0, 10000.0, 15000.0, 20000.0, 30000.0)]
_RATE_CASES += [
    ("n2", 10000.0, 800, _NONE | {"fN2": 1.0}),
    ("no_o", 5000.0, 800, _NONE | {"fNO": 0.5, "fO": 0.5}),
]
for label, temp, steps, mix in _RATE_CASES:
    for part, word in (("yes", "partial"), ("no", "total")):
        add(f"chem_rates_{label}_{temp / 1000:g}k_{word}", "in.chem_rates",
            {"temp": temp, "partial": part, "vibrate": "discrete", "npart": 100000,
             "fnum": NRHO * VOLUME / 100000, "dt": 2e-8, "steps": steps} | mix, 16,
            f"reaction rates of the {label} mixture at {temp:g} K, partial_energy {part}",
            derive=derive_chem_rates, theory=theory_chem_rates)  # fmt: skip


def _qk_reaction(v):
    left = [v["spM"], v["spA"]]
    return next(r for r in RX if r["left"] == left and r["kind"] == "E")


def derive_qk(case, run):
    """Reactions per molecule-atom collision; the share of such collisions follows eq. 4.78."""
    v, rx, s = case["vars"], _qk_reaction(case["vars"]), run["stats"]
    n_m, n_a, temp = s["c_count[1]"].mean(), s["c_count[2]"].mean(), s["c_temp"].mean()
    mol, atom = v["spM"], v["spA"]
    weight = {
        "cross": n_m * n_a * theory.sigma_g(SP, mol, atom, temp),
        "molecules": 0.5 * n_m**2 * theory.sigma_g(SP, mol, mol, temp),
        "atoms": 0.5 * n_a**2 * theory.sigma_g(SP, atom, atom, temp),
    }
    collisions = s["Ncoll"].sum() * weight["cross"] / sum(weight.values())
    return {
        "probability": run["gas"].get(rx["id"], 0.0) / collisions,
        "conversion": 1.0 - s["c_count[1]"][-1] / s["c_count[1]"][0],
    }


def theory_qk(case, table):
    """``probability``: the code as written.  It reacts only when the molecule is drawn first."""
    v = case["vars"]
    f = partial(theory.qk_exchange_probability, SP, v["spM"], v["spA"], _qk_reaction(v), v["temp"])
    right, wrong = f(False), f(True)
    return {"probability": 0.5 * wrong, "correct_sampling": right,
            "correct_sampling_half": 0.5 * right, "inverted_sampling": wrong}  # fmt: skip


for mol in ("N2", "NO"):
    add(f"qk_{mol.lower()}_o", "in.qk_rate",
        {"temp": 20000.0, "spM": mol, "spA": "O", "npart": 1000000, "dt": 1e-9,
         "fnum": NRHO * VOLUME / 1000000, "steps": 2}, 16,
        f"probability of the QK exchange {mol} + O at 20000 K",
        derive=derive_qk, theory=theory_qk)  # fmt: skip


def derive_reactor(case, run):
    s = run["stats"]
    out = {f"n_{n}": s[f"c_count[{i + 1}]"] / s["Np"][0] for i, n in enumerate(NAMES)}
    out |= {"temp": s["c_temp"], "temp_end": s["c_temp"][-1]}
    return out | {f"n_{n}_end": out[f"n_{n}"][-1] for n in NAMES}


for label, temp, f_n2, vib in (("n2", 20000.0, 1.0, "no"), ("air", 20000.0, 0.79, "discrete")):
    add(f"reactor_{label}", "in.reactor",
        {"temp": temp, "vibrate": vib, "npart": 50000, "fnum": NRHO * VOLUME / 50000, "dt": 7e-9,
         "every": 20, "steps": 2000, "fN2": f_n2, "fO2": 1.0 - f_n2}, 16,
        f"adiabatic 0-D reactor, {label} from {temp:g} K, histories",
        derive=derive_reactor)  # fmt: skip


def profile_tube(case, g):
    names = ["nrho", "u", "t_rot", "temp", "t_vib"] + [f"nrho_{n}" for n in NAMES]
    out = {"x": g["xc"].reshape(-1, 5).mean(1)}
    return out | {n: g[f"f_gav[{i + 1}]"].reshape(-1, 5).mean(1) for i, n in enumerate(names)}


for chem in ("no", "yes"):
    add(f"shock_tube_{'reacting' if chem == 'yes' else 'inert'}", "in.shock_tube",
        {"nhi": 1e23, "thi": 15000.0, "nlo": 1e22, "tlo": 300.0, "lx": 0.01, "nx": 500,
         "fnum": 1e23 * 0.01 * 1e-4 / 1e5 / 2, "dt": 2e-9, "steps": 500, "window": 20,
         "chem": chem}, 16,
        f"air shock tube at 1 microsecond, chemistry {chem}", profile=profile_tube)  # fmt: skip


# ---- recombination and inflow (examples/chem/gas_gates.py) ----------------------------------


def reaction_file(name):
    """``[(formula, reactants)]`` of a reaction file among the five neutrals, in file order."""
    path = os.path.join(HERE, "data", name)
    with open(path) as fh:
        lines = [line.strip() for line in fh]
    lines = [line for line in lines if line and not line.startswith("#")]
    out = []
    for head in lines[::2]:
        left = head.split("-->")[0].split(" + ")
        out.append((head, [w.strip() for w in left]))
    return [(head, left) for head, left in out if all(n in NAMES for n in left)]


def derive_recomb_rates(case, run):
    """As ``derive_chem_rates``; for a recombination the coefficient is ``k3 n`` (the third body
    is not divided out), so that events = k n_a n_b still."""
    count, v = _counts(run, NAMES), case["vars"]
    out = {}
    for formula, left in reaction_file(v["tce"]):
        if all(v[f"f{n}"] > 0.0 for n in left):
            tally = run["gas"].get(formula, 0.0)
            out[formula.replace(" ", "")] = _rate(case, run, {"left": left}, count, tally)
    return out | {"temp": _last(run, "f_avg")}


for temp in (5000.0, 10000.0):
    for part, word in (("yes", "partial"), ("no", "total")):
        add(f"chem_rates_recomb_{temp / 1000:g}k_{word}", "in.chem_recomb",
            {"temp": temp, "partial": part, "vibrate": "discrete", "npart": 100000,
             "fnum": NRHO * VOLUME / 100000, "dt": 2e-8, "steps": 400, "tce": "recomb.tce",
             "rboost": 1000.0} | MIX5, 16,
            f"reaction rates with recombination at {temp:g} K, partial_energy {part}",
            derive=derive_recomb_rates)  # fmt: skip

add("reactor_recomb", "in.reactor_recomb",
    {"temp": 8000.0, "vibrate": "discrete", "npart": 50000, "fnum": NRHO * VOLUME / 50000,
     "dt": 7e-9, "every": 20, "steps": 2000, "fN2": 0.2, "fO2": 0.1, "fN": 0.35, "fO": 0.35,
     "tce": "recomb_fast.tce", "rboost": 100.0}, 16,
    "adiabatic 0-D reactor with recombination, atom-rich air from 8000 K",
    derive=derive_reactor)  # fmt: skip

add("inflow_tube", "in.inflow_tube",
    {"nrho": 1e22, "temp": 12000.0, "vx": 3000.0, "lx": 0.02, "nx": 200,
     "fnum": 1e22 * 0.02 * 1e-4 / 40000, "dt": 1e-8, "eq": 2000, "window": 1000}, 16,
    "reacting air entering a tube hot and leaving into vacuum", profile=profile_tube)  # fmt: skip


# ---- circle and adsorption ----------------------------------------------------------------


def derive_circle(case, run):
    """Drag (N) and heat flow (W) per metre of span, summed over the surface."""
    s = run["stats"]
    keys = ("hits", "drag", "lift", "ke", "erot", "evib", "echem", "heat")
    out = {k: float(s[f"c_tot[{i + 1}]"][-1]) for i, k in enumerate(keys)}
    out |= {f"hits_{n}": float(s[f"c_sptot[{i + 1}]"][-1]) for i, n in enumerate(NAMES)}
    return out | {"np": float(s["Np"][-1])}


def profile_circle(case, g):
    """Fields on 10 x 10 blocks of cells of the regular grid (split cells merged)."""
    nx, m = case["vars"]["nx"], 10
    ix = np.minimum((g["xc"] * nx).astype(int) * m // nx, m - 1)
    iy = np.minimum((g["yc"] * nx).astype(int) * m // nx, m - 1)
    names = ["nrho", "u", "v", "t_rot", "temp"] + [f"nrho_{n}" for n in NAMES]
    size = np.bincount(iy * m + ix, minlength=m * m)
    return {
        n: np.bincount(iy * m + ix, g[f"f_gav[{i + 1}]"], minlength=m * m) / size
        for i, n in enumerate(names)
    }


for label, gas, surf in (("inert", "no", "no"), ("gas", "yes", "no"), ("surface", "no", "yes"),
                         ("both", "yes", "yes")):  # fmt: skip
    add(f"circle_{label}", "in.circle",
        {"nrho": 2e19, "fnum": 2e19 / 54000, "temp": 300.0, "vstream": 7000.0, "twall": 1000.0,
         "nx": 60, "dt": 1e-6, "eq": 1000, "every": 5, "nrep": 400, "steps": 2000,
         "gas": gas, "surf": surf}, 8,
        f"7 km/s air over a circle, Kn about 0.1, gas chemistry {gas}, surface chemistry {surf}",
        derive=derive_circle, profile=profile_circle)  # fmt: skip

for shape in ("beam.surf", "circle"):
    for mode in ("gs", "ps", "gs_ps"):
        add(
            f"adsorb_{shape.split('.')[0]}_{mode}",
            f"in.adsorb.{shape}.{mode}",
            {},
            16,
            f"SPARTA surf_react_adsorb/in.{shape}.{mode}: particle and reaction histories",
        )
