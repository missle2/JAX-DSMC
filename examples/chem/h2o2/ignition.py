"""Continuum 0-D constant-volume adiabatic H2/O2 ignition, as reference for a DSMC box.

    python ignition.py              # validation, DSMC reference states, feasibility table
    python ignition.py LOG T0 N DT  # compare the stats of a SPARTA in.ignite log with the ODE

Two models: "burke" = published mechanism with falloff, reverse rates from NASA-7 equilibrium
constants; "tce" = exactly the lines of h2o2.tce with the energies of the DSMC molecules (rigid
rotors + harmonic oscillators in equilibrium, `vib=False` for frozen vibration).
"""

import sys
from pathlib import Path

import numpy as np
from build_h2o2 import (
    HERE,
    KB,
    NA,
    TREF,
    delivered,
    expand,
    gibbs_rt,
    ground_energy,
    ln_k,
    load_all,
    pair_vss,
)
from scipy.integrate import solve_ivp


def compile_tce(lines, names):
    """Arrays (reactant indices, stoichiometry, ln A, b, Ea/k, z, heat/k, recombination flag, ...)."""
    ix = {s: i for i, s in enumerate(names)}
    nu = np.zeros((len(lines), len(names)))
    third = np.zeros_like(nu)
    for m, ln in enumerate(lines):
        for s in ln["pair"]:
            nu[m, ix[s]] -= 1
        for s in ln["prod"][:1] if ln["kind"] == "R" else ln["prod"]:
            nu[m, ix[s]] += 1
        if ln["kind"] == "R":
            third[m, [ix[s] for s in ln["cols"]]] = 1.0
    lhs = np.array([[ix[s] for s in ln["pair"]] for ln in lines]).T
    lna, b, th = np.array([(np.log(x["a"]), x["b"], x["ea"] / KB) for x in lines]).T
    z, heat = np.array([(x["z"], x["heat"] / KB) for x in lines]).T
    return lhs, nu, lna, b, th, z, heat, np.array([x["kind"] == "R" for x in lines]), third


def rate_tce(comp, n, t):
    """dn/dt from the TCE lines, molecules/m3/s."""
    lhs, nu, lna, b, th, z, heat, rec, third = comp
    q = np.exp(lna + b * np.log(t) - th / t) * n[lhs[0]] * n[lhs[1]]
    q = q * delivered(z, b, th, heat, t)
    return (q * np.where(rec, third @ n, 1.0)) @ nu


def compile_burke(mech, names):
    """Arrays of the published mechanism; reactant indices are padded with len(names)."""
    ix = {s: i for i, s in enumerate(names)}
    nu, w = np.zeros((2, len(mech), len(names)))
    sides = np.full((2, 2, len(mech)), len(names))
    kinf = np.tile([1.0, 0.0, 0.0, 0.5], (len(mech), 1))
    for m, rx in enumerate(mech):
        for j, (side, sign) in enumerate(((rx["left"], -1), (rx["right"], 1))):
            for i, s in enumerate(side):
                nu[m, ix[s]] += sign
                sides[j, i, m] = ix[s]
        if rx["collider"]:
            for s, e in expand(rx, names):
                w[m, ix[s]] = e
        if rx["kinf"]:
            kinf[m] = rx["kinf"]
    k = np.array([rx["k"] for rx in mech]).T
    has = [np.array([bool(rx[key]) for rx in mech]) for key in ("collider", "kinf")]
    return k, nu, w, sides, kinf.T, has


def rate_burke(comp, coef, n, t):
    """dn/dt of the published mechanism, molecules/m3/s."""
    k, nu, w, sides, kinf, (third, fall) = comp
    c = n * 1e-6 / NA
    kf = np.exp(ln_k(k, t)) * np.where(third, w @ c, 1.0)
    pr = np.maximum(kf / np.exp(ln_k(kinf[:3], t)), 1e-300)
    lf = np.log10(kinf[3])
    x = np.log10(pr) - 0.4 - 0.67 * lf
    blend = 10 ** (lf / (1 + (x / (0.75 - 1.27 * lf - 0.14 * x)) ** 2)) / (1 + pr)
    kf = np.where(fall, kf * blend, kf)
    kc = np.exp(-nu @ gibbs_rt(coef, np.array([t]))) * (82.057366 * t) ** -nu.sum(1)
    cp = np.append(c, 1.0)
    q = kf * (cp[sides[0]].prod(0) - cp[sides[1]].prod(0) / kc)
    return (q @ nu) * 1e6 * NA


def compile_energy(sp, thermo, model, vib):
    """(NASA-7 coefficients [low/high, coefficient, species], u0, dof/2, mode temperatures)."""
    coef = np.array([thermo[s] for s in sp]).transpose(1, 2, 0)
    if model == "burke":
        return coef, None, None, None
    e0 = np.array([ground_energy(v, thermo[s]) for s, v in sp.items()]) / NA
    theta = np.full((len(sp), 4), np.inf)
    for i, v in enumerate(sp.values()):
        if vib:
            theta[i, : len(v["theta"])] = v["theta"]
    return coef, e0, np.array([1.5 + v["rotdof"] / 2 for v in sp.values()]), theta


def energies(coef, e0, dof, theta, t):
    """(internal energy J, heat capacity J/K) per molecule of each species."""
    if e0 is None:
        a = coef[0] if t < 1000.0 else coef[1]
        p = t ** np.arange(5)
        u = KB * ((a[:5].T * p / np.arange(1, 6)).sum(1) * t + a[5] - t)
        return u, KB * (p @ a[:5] - 1)
    x = np.minimum(theta / t, 500.0)
    u = e0 + KB * t * (dof + np.sum(x / np.expm1(x), axis=1))
    return u, KB * (dof + np.sum(x**2 * np.exp(-x) / np.expm1(-x) ** 2, axis=1))


def rhs(_, y, comp, energy, model):
    """Time derivative of (number densities, temperature)."""
    n, t = y[:-1], y[-1]
    dn = rate_burke(comp, energy[0], n, t) if model == "burke" else rate_tce(comp, n, t)
    u, cv = energies(*energy, t)
    return np.append(dn, -(u @ dn) / (cv @ n))


def ignite(data, x0, t0, ntot, tend, model="tce", vib=True):
    """Integrate; x0 = {species: mole fraction}.  Returns the solve_ivp solution."""
    sp, thermo, mech, lines = data
    names = list(sp)
    comp = compile_burke(mech, names) if model == "burke" else compile_tce(lines, names)
    y0 = np.append([x0.get(s, 0.0) * ntot for s in names], t0)
    atol = np.append(np.full(len(names), ntot * 1e-14), 1e-5)
    args = (comp, compile_energy(sp, thermo, model, vib), model)
    return solve_ivp(rhs, (0, tend), y0, method="LSODA", rtol=1e-6, atol=atol, args=args)


def delays(sol, names, oh_mark=6.02214076e19):
    """(time of max dT/dt, time to [OH] = oh_mark /m3, d ln[OH]/dt between 1 % of it and it)."""
    oh = sol.y[names.index("OH")]
    cross = []
    for mark in (0.01 * oh_mark, oh_mark):
        i = int(np.argmax(oh > mark))
        cross.append(np.interp(mark, oh[i - 1 : i + 1], sol.t[i - 1 : i + 1]) if i else np.nan)
    slope = np.diff(sol.y[-1]) / np.diff(sol.t)
    i = int(np.argmax(slope))
    return 0.5 * (sol.t[i] + sol.t[i + 1]), cross[1], np.log(100.0) / (cross[1] - cross[0])


def collision_rate(sp, n, t):
    """Mean collision frequency per particle (1/s)."""
    names, tot = list(sp), 0.0
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            d, w = pair_vss(sp, a, b)
            mr = sp[a]["mass"] * sp[b]["mass"] / (sp[a]["mass"] + sp[b]["mass"])
            g = 2 * np.sqrt(np.pi) * d**2 * np.sqrt(2 * KB * TREF / mr) * (t / TREF) ** (1 - w)
            tot += n[i] * n[j] * g
    return tot / n.sum()


def validate(data):
    """Compare with the shock-tube table of NASA TN D-6990."""
    names = list(data[0])
    mixes = {"a": {"H2": 0.01, "O2": 0.04, "AR": 0.95}, "b": {"H2": 0.01, "O2": 0.08, "AR": 0.91}}
    print("NASA TN D-6990: induction time (us) and growth rate (1/ms): measured, burke, tce")
    ratios = []
    for line in (HERE / "tn_d6990.dat").read_text().splitlines():
        if line[0] == "#":
            continue
        mix, *vals = line.split()
        t0, p, tau, lam = (float(v) for v in vals)
        n = p * 101325 / (KB * t0)
        runs = [ignite(data, mixes[mix], t0, n, 5e-3, model) for model in ("burke", "tce")]
        (_, t1, g1), (_, t2, g2) = (delays(s, names) for s in runs)
        ratios.append([t1 * 1e6 / tau, t2 * 1e6 / tau, g1 / 1e4 / lam, g2 / 1e4 / lam])
        print(f"  {mix} {t0:.0f} K {p} atm {tau:5.0f} {t1 * 1e6:6.0f} {t2 * 1e6:6.0f}", end="")
        print(f"   {10 * lam:6.1f} {g1 / 1e3:6.1f} {g2 / 1e3:6.1f}")
    r = np.exp(np.log(ratios).mean(0)).round(3)
    print("  geometric mean model/data: tau burke, tce; growth burke, tce:", r)


def compare(log, t0, n, dt):
    """Print a SPARTA in.ignite log beside the continuum solution (tce lines, vib on / frozen)."""
    data = load_all()
    names = list(data[0])
    rows, on = [], False
    for line in Path(log).read_text().splitlines():
        word = line.split()
        if word[:2] == ["Step", "Np"]:
            on = True
        elif on and word and word[0] == "Loop":
            break
        elif on and word and word[0].isdigit():
            rows.append([float(v) for v in word])
    d = np.array(rows)
    t = d[:, 0] * dt
    x0 = {"H2": 2 / 3, "O2": 1 / 3}
    sols = [ignite(data, x0, t0, n, t[-1], vib=v) for v in (True, False)]
    show = ["H2", "H", "O2", "O", "OH", "H2O"]
    print("t(us): % of initial particles, DSMC / ODE / ODE frozen vibration; translational T (K)")
    print("  t   ", *(f"{s:^17s}" for s in show), " T")
    for i in range(0, len(t), max(1, len(t) // 20)):
        ode = [[np.interp(t[i], s.t, y) for y in s.y] for s in sols]
        cells = []
        for s in show:
            j = names.index(s)
            vals = (d[i, 5 + j] / d[0, 1], ode[0][j] / n, ode[1][j] / n)
            cells.append("/".join(f"{100 * v:5.2f}" for v in vals))
        print(f"{t[i] * 1e6:6.3f}", *cells, f"{d[i, 4]:.0f}/{ode[0][-1]:.0f}/{ode[1][-1]:.0f}")
    half = [np.interp(-1 / 3, -s.y[0] / n, s.t) * 1e6 for s in sols]
    sim = np.interp(-1 / 3, -d[:, 5] / d[0, 1], t) * 1e6
    print(f"time to half H2 consumption (us): {sim:.3f} / {half[0]:.3f} / {half[1]:.3f}")


def main():
    """Print the validation and the feasibility table."""
    data = load_all()
    validate(data)
    sp, names = data[0], list(data[0])
    print("\n0-D runs from x0 at T0 and number density n.  tau = time of max dT/dt (us)")
    print("coll = collisions per particle to tau; cost = particle-steps for 1e5 particles,")
    print("dt = 0.2/nu_max, run to 2 tau; mfp = initial mean free path; T at 3 tau (burke/tce)")
    print("mix T0 n p(atm) | tau burke tce frozen-vib | T | coll cost mfp(um)")
    mixes = {"st": {"H2": 2 / 3, "O2": 1 / 3}, "ar": {"H2": 0.2, "O2": 0.1, "AR": 0.7}}
    for m, x0 in mixes.items():
        for t0 in (1000.0, 1200.0, 1500.0, 2000.0, 2500.0):
            for n in (1e23, 1e24, 1e25):
                tend = 5e-2 * 1e23 / n
                tau = delays(ignite(data, x0, t0, n, tend, "burke"), names)[0]
                sb = ignite(data, x0, t0, n, 3 * tau, "burke")
                st = ignite(data, x0, t0, n, 3 * tau)
                sf = ignite(data, x0, t0, n, 3 * tau, vib=False)
                tb, tt, tf = (delays(s, names)[0] * 1e6 for s in (sb, st, sf))
                nu = np.array([collision_rate(sp, y[:-1], y[-1]) for y in st.y.T])
                on = st.t <= tt * 1e-6
                coll = np.trapezoid(nu[on], st.t[on])
                cost = 1e5 * 2e-6 * tt * nu.max() / 0.2
                mbar = sum(x * sp[s]["mass"] for s, x in x0.items())
                lam = np.sqrt(8 * KB * t0 / (np.pi * mbar)) / nu[0] * 1e6
                print(f"{m} {t0:.0f} {n:.0e} {n * KB * t0 / 101325:7.4f}", end=" | ")
                print(
                    f"{tb:9.2f} {tt:9.2f} {tf:9.2f} | {sb.y[-1, -1]:.0f}/{st.y[-1, -1]:.0f}", end=""
                )
                print(f" | {coll:8.0f} {cost:.1e} {lam:7.3f}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        compare(sys.argv[1], *(float(v) for v in sys.argv[2:5]))
    else:
        main()
