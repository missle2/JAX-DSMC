"""Build h2o2.species / .vss / .vib / .tce from the human-readable tables in this directory.

    python build_h2o2.py            # writes the four files and prints the audit report

Inputs: mechanism.dat (Burke et al. 2012), burke2012_thermo.dat (NASA-7), species.dat.
Each line of the .tce file is the published rate unless TCE cannot represent it; then it is the
least-squares Arrhenius fit over TFIT that satisfies the constraints in `fit_tce`.
"""

import re
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import gammaincc, gammaln

HERE = Path(__file__).parent
KB, NA, CAL, R = 1.380649e-23, 6.02214076e23, 4.184, 8.31446261815324
C2 = 1.438777  # second radiation constant, K cm
AW = {"H": 1.008, "O": 15.999, "AR": 39.948}
TREF = 273.15
TFIT = 1.0 / np.linspace(1 / 800.0, 1 / 3500.0, 60)
TVISC = np.linspace(800.0, 3000.0, 45)  # viscosity fit range
BOOST = 1000.0  # SPARTA recomb_boost default


# ---------------------------------------------------------------- tables


def rows(name):
    """Pipe-separated fields of the data lines of a table."""
    for line in (HERE / name).read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            yield [f.strip() for f in line.split("|")]


def load_thermo():
    """{species: (low-T, high-T)} NASA-7 coefficients."""
    lines = [x for x in (HERE / "burke2012_thermo.dat").read_text().splitlines() if x[:1] != "#"]
    out = {}
    for i in range(0, len(lines), 4):
        text = "".join(x[:75].ljust(75) for x in lines[i + 1 : i + 4])
        c = [float(v) for v in re.findall(r"[-+]?\d*\.\d+E[-+]\d+", text)]
        out[lines[i].split()[0]] = (np.array(c[7:14]), np.array(c[:7]))
    return out


def composition(name):
    """Atom counts of a species ID."""
    if name == "AR":
        return {"AR": 1}
    return {el: int(n or 1) for el, n in re.findall(r"([HO])(\d*)", name)}


def load_species():
    """Species table with VSS parameters filled in."""
    out = {}
    for name, rot, lj, zrot, bird, pvib, modes in rows("species.dat"):
        sig, eps, dip = (float(v) for v in lj.split()[:3])
        unit, *vals = re.sub(r"\[.\]", "", modes).split() if modes != "-" else ["K"]
        molwt = sum(AW[e] * n for e, n in composition(name).items())
        s = {"rotdof": int(rot), "molwt": molwt, "mass": molwt * 1e-3 / NA}
        s["theta"] = np.array([float(v) * (C2 if unit == "cm" else 1.0) for v in vals])
        s["zrot"], s["pvib"] = float(zrot.split()[0]), float(pvib.split()[0])
        s["ljfit"] = vss_from_lj(s["mass"], sig * 1e-10, eps, dip)
        s["vss"] = tuple(float(v) for v in bird.split()[:3]) if bird != "-" else s["ljfit"]
        out[name] = s
    return out


def load_mechanism():
    """List of reactions with elementary sides, Arrhenius triple and collider data."""
    out = []
    for rid, eq, k, extra, _ in rows("mechanism.dat"):
        left, right = ([x.strip() for x in side.split(" + ")] for side in eq.split(" = "))
        rx = {"id": rid, "k": tuple(float(v) for v in k.split()), "eff": {}, "kinf": None}
        rx["collider"] = None
        if max(len(left), len(right)) == 3:
            rx["collider"] = left[-1]
            left, right = left[:-1], right[:-1]
        rx["left"], rx["right"] = left, right
        tok = extra.split()
        if "kinf" in tok:
            i = tok.index("kinf")
            rx["kinf"] = [float(v) for v in tok[i + 1 : i + 5]]
            tok = tok[:i]
        if tok:
            rx["eff"] = {tok[i]: float(tok[i + 1]) for i in range(1, len(tok), 2)}
        out.append(rx)
    return out


# ---------------------------------------------------------------- transport -> VSS


def omega22(t):
    """Neufeld et al. (1972) fit of the Lennard-Jones (2,2) collision integral."""
    return 1.16145 * t**-0.14874 + 0.52487 * np.exp(-0.7732 * t) + 2.16178 * np.exp(-2.43787 * t)


def omega11(t):
    """Neufeld et al. (1972) fit of the Lennard-Jones (1,1) collision integral."""
    return (
        1.06036 * t**-0.1561
        + 0.193 * np.exp(-0.47635 * t)
        + 1.03587 * np.exp(-1.52996 * t)
        + 1.76474 * np.exp(-3.89411 * t)
    )


def vss_from_lj(mass, sig, eps, dipole, temps=TVISC):
    """VSS (d, omega, alpha) at TREF matching Chapman-Enskog viscosity and self-diffusion.

    omega: power-law slope of the viscosity over `temps`.  alpha: mean Schmidt number.
    d: Bird eq. (4.62) from the power law extrapolated to TREF, so d is a fitted reference value
    for the flame range and not the true 273 K diameter.
    """
    ts = temps / eps
    delta = 0.5 * (dipole * 3.33564e-30) ** 2 / (4e-7 * np.pi * 8.8541878128e-12 * 1e7)
    delta = delta / (eps * KB * sig**3)
    o22 = omega22(ts) + 0.2 * delta**2 / ts
    o11 = omega11(ts) + 0.19 * delta**2 / ts
    mu = 5 / 16 * np.sqrt(np.pi * mass * KB * temps) / (np.pi * sig**2 * o22)
    omega, c = np.polyfit(np.log(temps / TREF), np.log(mu), 1)
    schmidt = np.mean(5 / 6 * o11 / o22)
    alpha = 10 / (3 * schmidt * (7 - 2 * omega) - 5)
    num = 5 * (alpha + 1) * (alpha + 2) * np.sqrt(mass * KB * TREF / np.pi)
    d = np.sqrt(num / (4 * alpha * (5 - 2 * omega) * (7 - 2 * omega) * np.exp(c)))
    return d, omega, alpha


def pair_vss(sp, a, b):
    """SPARTA's default arithmetic-mean cross diameter and omega."""
    return tuple(0.5 * (sp[a]["vss"][i] + sp[b]["vss"][i]) for i in range(2))


# ---------------------------------------------------------------- thermodynamics


def gibbs_rt(c, t):
    """g/RT at 1 atm from NASA-7 coefficients (low, high): one species or a (7, species) pair."""
    a = np.where(t < 1000.0, np.reshape(c[0], (7, -1)), np.reshape(c[1], (7, -1)))
    h = a[0] + a[1] * t / 2 + a[2] * t**2 / 3 + a[3] * t**3 / 4 + a[4] * t**4 / 5 + a[5] / t
    s = a[0] * np.log(t) + a[1] * t + a[2] * t**2 / 2 + a[3] * t**3 / 3 + a[4] * t**4 / 4 + a[6]
    return h - s


def enthalpy(c, t):
    """Molar enthalpy, J/mol, from NASA-7 coefficients."""
    a = c[0] if t < 1000.0 else c[1]
    return R * (sum(a[i] * t ** (i + 1) / (i + 1) for i in range(5)) + a[5])


def ground_energy(s, c):
    """0 K formation energy (J/mol): H(298.15) less the thermal enthalpy of the DSMC molecule."""
    x = s["theta"] / 298.15
    return enthalpy(c, 298.15) - R * 298.15 * (2.5 + s["rotdof"] / 2 + np.sum(x / np.expm1(x)))


def equilibrium(thermo, left, right, t):
    """Kc in (mol/cm3)^dn."""
    dg = sum(gibbs_rt(thermo[s], t) for s in right) - sum(gibbs_rt(thermo[s], t) for s in left)
    return np.exp(-dg) * (82.057366 * t) ** (len(left) - len(right))


# ---------------------------------------------------------------- TCE fits


def ln_k(k, t):
    """ln of the Arrhenius form; k = (A, b, Ea in cal/mol)."""
    return np.log(k[0]) + k[1] * np.log(t) - k[2] * CAL / (R * t)


def fit_tce(lnk, z, ea_min):
    """Arrhenius fit of ln k(TFIT) that TCE reproduces exactly.

    Ea >= ea_min = max(0, endothermicity): otherwise the threshold cuts the rate integral.
    First choice: threshold power z+b+1/2 >= 0.  When that misses by more than 10 % and
    no threshold is needed, Ea = 0 with only the gamma argument z+b+3/2 >= 1/4 is tried.
    Returns ((A, b, Ea cal), max relative error).
    """
    m = np.column_stack([np.ones_like(TFIT), np.log(TFIT / 1500.0), -1.0 / TFIT * 1e3])
    lo = ea_min / R / 1e3
    best = None
    for bmin, ehi in ((-z - 0.5, np.inf), (-z - 1.25, 1e-9)):
        if ehi < lo or (best is not None and best[1] < 0.1):
            continue
        x = lsq_linear(m, lnk, ([-np.inf, bmin, lo], [np.inf, np.inf, max(ehi, lo + 1e-12)])).x
        ea = 0.0 if x[2] < 1e-8 else x[2] * 1e3 * R / CAL
        k = (np.exp(x[0]) * 1500.0 ** -x[1], x[1], ea)
        err = np.max(np.abs(np.expm1(ln_k(k, TFIT) - lnk)))
        if best is None or err < best[1]:
            best = (k, err)
    return best


def delivered(z, b, ea, heat, t):
    """TCE rate / Arrhenius rate (energies in K).  < 1 when the threshold max(0, -heat) > Ea."""
    cut = np.maximum(np.maximum(0.0, -heat) - ea, 0.0)
    return gammaincc(z + b + 1.5, cut / t)


def represent(k, z, heat):
    """Published rate if TCE delivers it at least as well as the constrained fit, else the fit.

    `heat` in J/mol.  Returns (k, max relative error of the delivered rate, reasons).
    """
    why = []
    if k[2] < 0:
        why.append("Ea<0")
    elif k[2] * CAL < -heat - 1.0:
        why.append("Ea<-heat")
    if z + k[1] + 1.5 < 0.25:
        why.append("gamma<0" if z + k[1] + 1.5 <= 0 else "gamma~0")
    elif z + k[1] + 0.5 < 0 and k[2] > 0:
        why.append("singular")
    if not why:
        return k, 0.0, ["published"]
    fit = fit_tce(ln_k(k, TFIT), z, max(0.0, -heat))
    if "Ea" in why[0] and len(why) == 1:
        loss = 1 - np.min(delivered(z, k[1], k[2] * CAL / R, heat / R, TFIT))
        if loss < fit[1]:
            return k, loss, ["published", *why]
    return *fit, ["refit", *why]


def expand(rx, names):
    """[(collider or None, A multiplier)] of a reaction."""
    if rx["collider"] is None:
        return [(None, 1.0)]
    if rx["collider"] != "M":
        return [(rx["collider"], 1.0)]
    eff = [(s, rx["eff"].get(s, 1.0)) for s in names]
    return [(s, e) for s, e in eff if e > 0]


def merge_duplicates(mech):
    """[(id, reaction, [Arrhenius terms])]: SPARTA rejects duplicate reactions, so sum them."""
    out = {}
    for rx in mech:
        key = (*rx["left"], "=", *rx["right"], rx["collider"])
        out.setdefault(key, (rx, []))[1].append(rx["k"])
    return [(rx["id"] if len(ks) == 1 else rx["id"][:-1], rx, ks) for rx, ks in out.values()]


def build_lines(sp, thermo, mech):
    """All TCE lines as dicts, in SPARTA units."""
    e0 = {s: ground_energy(sp[s], thermo[s]) for s in sp}
    lines = []
    for rid, rx, terms in merge_duplicates(mech):
        for way in ("f", "r"):
            lhs, rhs = (rx["left"], rx["right"])[:: 1 if way == "f" else -1]
            heat = sum(e0[s] for s in lhs) - sum(e0[s] for s in rhs)
            ea_min = max(0.0, -heat)
            recomb = {}
            for col, mult in expand(rx, sp):
                lnk = np.log(mult * sum(np.exp(ln_k(k, TFIT)) for k in terms))
                kind = "E" if col is None else ("D" if len(lhs) == 1 else "R")
                pair = [*lhs, col] if kind == "D" else lhs
                z = 0.5 * sum(sp[s]["rotdof"] for s in pair)
                if way == "r":
                    lnk = lnk - np.log(equilibrium(thermo, rx["left"], rx["right"], TFIT))
                if way == "f" and len(terms) == 1:
                    k, err, why = represent((terms[0][0] * mult, *terms[0][1:]), z, heat)
                else:
                    k, err = fit_tce(lnk, z, ea_min)
                    why = ["reverse"] if way == "r" else ["refit", "sum of two terms"]
                prod = rhs + ([col] if col else [])
                si = 1e-12 / NA**2 if kind == "R" else 1e-6 / NA
                line = {"id": rid + way, "kind": kind, "pair": pair, "prod": prod, "z": z}
                line |= {"ea": k[2] * CAL / NA, "a": k[0] * si, "b": k[1], "heat": heat / NA}
                line |= {"err": err, "why": why, "cols": [col]}
                if kind == "R":
                    recomb.setdefault(round(mult, 6), []).append(line)
                else:
                    lines.append(line)
            # merge third bodies of equal efficiency into one line without a named third body
            if recomb:
                big = max(recomb.values(), key=len)
                for group in recomb.values():
                    if group is big and len(big) > 1:
                        cols = [g["cols"][0] for g in group]
                        lines.append(group[0] | {"prod": rhs, "cols": cols})
                    else:
                        lines += group
    return lines


# ---------------------------------------------------------------- probability checks


def pair_checks(sp, lines, n, t):
    """{pair: (thermal collision rate m3/s, exact P sum, clipped rate fraction, P(E = kT))}.

    With z = mean rotational dof the TCE energy ecc/kT follows Gamma(z + 5/2 - omega) over
    colliding pairs.  Recombination uses the worst third body, including the boost factor.
    """
    x = np.geomspace(1e-9, 200.0, 40001)
    out = {}
    for ln in lines:
        key = tuple(sorted(ln["pair"]))
        d, w = pair_vss(sp, *key)
        ma, mb = sp[key[0]]["mass"], sp[key[1]]["mass"]
        mr = ma * mb / (ma + mb)
        g = 2 / np.sqrt(np.pi) * np.pi * d**2 * np.sqrt(2 * KB * TREF / mr) * (t / TREF) ** (1 - w)
        eps = 2.0 if key[0] == key[1] else 1.0
        s, th = ln["z"] + 2.5 - w, ln["ea"] / (KB * t)
        ex = np.where(x > max(th, -ln["heat"] / (KB * t)), x - th, 0.0)
        p = np.zeros_like(x)
        on = ex > 0
        coef = np.log(eps * ln["a"] / g) + ln["b"] * np.log(t)
        coef += gammaln(s) - gammaln(ln["z"] + ln["b"] + 1.5)
        p[on] = np.exp(coef + (ln["b"] - 1 + w) * np.log(ex[on]) + (s - 1) * np.log(ex[on] / x[on]))
        rec = p * n if ln["kind"] == "R" else 0.0 * p
        tot = out.setdefault(key, [g, s, np.zeros_like(x), np.zeros_like(x)])
        tot[2] += 0.0 if ln["kind"] == "R" else p
        tot[3] = np.maximum(tot[3], rec)
    res = {}
    for key, (g, s, p, rec) in out.items():
        f = np.exp((s - 1) * np.log(x) - x - gammaln(s)) * x * np.gradient(np.log(x))
        # a fraction 1/BOOST of collisions attempts recombination with P*BOOST, on top of the rest
        full = np.sum(f * (p + rec))
        got = np.sum(f * np.minimum(p, 1.0)) * (1 - 1 / BOOST)
        got += np.sum(f * np.minimum(p + rec * BOOST, 1.0)) / BOOST
        res[key] = (g, full, 1 - got / full, np.interp(1.0, x, p))
    return res


# ---------------------------------------------------------------- output


def write_files(sp, lines):
    """Write the four SPARTA files."""
    head = "# generated by build_h2o2.py; sources in README.md\n"
    with open(HERE / "h2o2.species", "w") as f:
        f.write(head + "# ID molwt mass rotdof rotrel vibdof vibrel vibtemp specwt charge\n")
        f.write("# polyatomics need 'vibfile h2o2.vib'\n")
        for name, s in sp.items():
            nv = len(s["theta"])
            rel = 1 / s["zrot"] if s["rotdof"] else 0.0
            f.write(f"{name:5s} {s['molwt']:.4f} {s['mass']:.6e} {s['rotdof']} {rel:.6g} {2 * nv}")
            f.write(f" {s['pvib']:.6g} {s['theta'][0] if nv else 0:.2f} 1.0 0.0\n")
    with open(HERE / "h2o2.vib", "w") as f:
        f.write(head + "# ID N (vibtemp vibrel degeneracy) x N\n")
        for name, s in sp.items():
            if len(s["theta"]) > 1:
                modes = " ".join(f"{t:.2f} {s['pvib']:.6g} 1" for t in s["theta"])
                f.write(f"{name:5s} {len(s['theta'])} {modes}\n")
    with open(HERE / "h2o2.vss", "w") as f:
        f.write(head + "# ID diam omega tref alpha\n")
        for name, s in sp.items():
            d, w, a = s["vss"]
            f.write(f"{name:5s} {d:.4e} {w:.4f} {TREF} {a:.4f}\n")
    with open(HERE / "h2o2.tce", "w") as f:
        f.write(head + "# type style z Ea(J) A(m3/s or m6/s) b heat(J)\n")
        for ln in lines:
            tag = ", ".join(ln["why"])
            f.write(f"\n# {ln['id']} [{tag}] max rate error {100 * ln['err']:.1f} %\n")
            f.write(f"{' + '.join(ln['pair'])} --> {' + '.join(ln['prod'])}\n")
            f.write(f"{ln['kind']} A {ln['z']:g} {ln['ea']:.6e} {ln['a']:.6e} {ln['b']:.5f}")
            f.write(f" {ln['heat']:.6e}\n")


def load_all():
    """(species, thermo, mechanism, tce lines)."""
    sp, thermo, mech = load_species(), load_thermo(), load_mechanism()
    return sp, thermo, mech, build_lines(sp, thermo, mech)


def main():
    """Write the files and print the audit."""
    sp, thermo, _, lines = load_all()
    write_files(sp, lines)
    print("species   used d,omega,alpha          LJ-derived d,omega,alpha    E0 kJ/mol")
    for s, v in sp.items():
        e0 = ground_energy(v, thermo[s]) / 1e3
        print(f"{s:5s}", *(f"{x:10.3e}" for x in v["vss"] + v["ljfit"]), f"{e0:9.2f}")
    print("\nid kind reactants -> products   z  b  z+b+1/2  Ea/k  heat/k  max err over 800-3500 K")
    for ln in lines:
        name = f"{'+'.join(ln['pair'])}>{'+'.join(ln['prod'])}"
        nums = f"{ln['z']:4.1f} {ln['b']:7.3f} {ln['z'] + ln['b'] + 0.5:6.2f}"
        nums += f" {ln['ea'] / KB:8.0f} {ln['heat'] / KB:8.0f} {100 * ln['err']:6.1f}%"
        print(f"{ln['id']:4s} {ln['kind']} {name:26s} {nums}  {','.join(ln['why'])}")
    for n in (1e23, 1e24, 1e25):
        for t in (1000.0, 2000.0, 3500.0):
            chk = pair_checks(sp, lines, n, t)
            bad = {
                "+".join(k): (float(round(v[1], 4)), float(round(v[2], 3))) for k, v in chk.items()
            }
            bad = {k: v for k, v in bad.items() if v[1] > 0.01}
            print(f"n={n:.0e} T={t:.0f} pairs losing >1% of rate to clipping (<P>, lost):", bad)


if __name__ == "__main__":
    main()
