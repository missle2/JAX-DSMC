"""TCE probabilities (docs/CHEM.md, F3) against SPARTA's formulas and the Arrhenius law."""

import dataclasses
import math
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from jax_dsmc.chem import sparta_files as sf
from jax_dsmc.chem import tce
from jax_dsmc.chem.energy import ChemStatic, Internal
from jax_dsmc.chem.tables import build_species
from jax_dsmc.constants import K_BOLTZ as KB

DATA = os.path.join(os.path.dirname(__file__), "..", "examples", "chem", "data")
AIR = ("O2", "N2", "O", "N", "NO")
O2, N2, O, N, NO = range(5)
RECOMB = """
O + O --> O2 + N2
R A 1.0 0.0 8.0e-45 -0.5 8.197e-19

O + O --> O2 + atom
R A 0.0 0.0 3.0e-45 -0.5 8.197e-19

N + O --> NO + O2
R A 1.0 1.0e-20 5.0e-45 -0.4 1.043e-18
"""


def tables(tmp_path=None, extra=""):
    data = sf.read_species(os.path.join(DATA, "air.species"), os.path.join(DATA, "air.vss"), AIR)
    path = os.path.join(DATA, "air.tce")
    if extra:
        text = Path(path).read_text() + extra
        path = tmp_path / "extra.tce"
        path.write_text(text)
    return data, sf.read_reactions(path, data)


def newton_tvib(theta, evib):
    """ReactTCE::newtonTvib from 3000 K, tolerance 1e-4."""
    temp, err, it = 3000.0, 1.0, 1
    while err >= 1e-4 and it <= 1000:
        f = sum(KB * th / (math.exp(th / temp) - 1) for th in theta) - evib
        df = sum(
            KB * th**2 * math.exp(th / temp) / (temp * (math.exp(th / temp) - 1)) ** 2
            for th in theta
        )
        new = temp - f / df
        err, temp, it = abs(new - temp), new, it + 1
    return temp


def sparta_vib_dof(vibdof, theta, evib, level):
    if vibdof == 2:
        return 2.0 * level * math.log(1.0 / level + 1.0) if level > 0 else 0.0
    if vibdof > 2 and evib >= 1e-26:
        return 2 * evib / (KB * newton_tvib(theta[: vibdof // 2], evib))
    return 0.0


def sparta_tce(data, rx, cfg, isp, jsp, etrans, int_i, int_j, third, density):
    """``react_bird.cpp`` init + ``react_tce.cpp`` attempt, scalar, straight from the source.

    Returns the increments of ``react_prob`` in list order."""
    mass, diam, omega, tref = (np.asarray(x) for x in (data.mass, data.diam, data.omega, data.tref))
    d, om, tr = (0.5 * (x[isp] + x[jsp]) for x in (diam, omega, tref))
    mr = mass[isp] * mass[jsp] / (mass[isp] + mass[jsp])
    ave_rot = (data.rotdof[isp] + data.rotdof[jsp]) / 2.0
    erot, evib = int_i[0] + int_j[0], int_i[1] + int_j[1]
    theta = np.asarray(data.vibtemp)
    out = []
    for r in rx.pairs[isp][jsp]:
        c = [float(x[r]) for x in (rx.z, rx.ea, rx.a, rx.b, rx.heat)]
        eps = 2.0 if rx.reactants[r][0] == rx.reactants[r][1] else 1.0
        c1 = math.pi**0.5 * eps * c[2] / (2.0 * math.pi * d * d)
        c1 *= math.sqrt(mr / (2.0 * KB * tr)) * tr ** (1.0 - om) / KB ** (c[3] - 1.0 + om)
        if cfg.partial_energy:
            ecc, z = etrans, c[0]
            if ave_rot > 0.1:
                ecc += erot * z / ave_rot
        else:
            ecc, z = etrans + erot + evib, ave_rot
        excess = ecc - c[1] if c[1] > -c[4] else ecc + c[4]
        if excess <= 0.0:
            out.append(0.0)
            continue
        if not cfg.partial_energy and cfg.vibrate == "smooth":
            z += (data.vibdof[isp] + data.vibdof[jsp]) / 2.0
        elif not cfg.partial_energy and cfg.vibrate == "discrete":
            z += 0.5 * sparta_vib_dof(data.vibdof[isp], theta[isp], int_i[1], int_i[2])
            z += 0.5 * sparta_vib_dof(data.vibdof[jsp], theta[jsp], int_j[1], int_j[2])
        p = c1 * math.gamma(z + 2.5 - om) / max(1.0e-6, math.gamma(z + c[3] + 1.5))
        p *= (ecc - c[1]) ** (c[3] - 1 + om) * (1.0 - c[1] / ecc) ** (z + 1.5 - om)
        if rx.kind[r] == "R":
            if third < 0 or rx.recomb_of[isp][jsp][third] != r:
                out.append(0.0)
                continue
            p *= cfg.recomb_boost * density
        out.append(p)
    return out


CONFIGS = [
    ChemStatic(),
    ChemStatic(partial_energy=False),
    ChemStatic(partial_energy=False, vibrate="smooth"),
    ChemStatic(partial_energy=False, vibrate="discrete"),
]


def random_states(data, n, seed):
    rng = np.random.default_rng(seed)
    isp, jsp = rng.integers(0, len(data.names), (2, n))
    et, eri, erj = rng.exponential(1.2e-18, (3, n))
    rot = np.array(data.rotdof) > 0
    levels = rng.integers(0, 7, (2, n, np.asarray(data.vibtemp).shape[1]))
    levels[rng.random((2, n)) < 0.25] = 0
    modes = np.array(data.vibdof) // 2
    out = []
    for s, er, raw in ((isp, eri, levels[0]), (jsp, erj, levels[1])):
        lev = np.where(np.arange(raw.shape[-1]) < modes[s][:, None], raw, 0)
        ev = KB * np.sum(lev * np.asarray(data.vibtemp)[s], axis=-1)
        out.append(Internal(np.where(rot[s], er, 0.0), ev, lev.astype(np.int32)))
    third = rng.integers(-1, len(data.names), n)
    return isp, jsp, et, *out, third


def against_reference(data, rx, cfg, n=600, seed=0):
    t = build_species(data)
    isp, jsp, et, int_i, int_j, third = random_states(data, n, seed)
    density = 3.0e23
    got = np.asarray(
        jax.jit(tce.probabilities, static_argnums=2)(
            t, rx, cfg, isp, jsp, et, int_i, int_j, jnp.asarray(third), density
        )
    )
    want = np.zeros_like(got)
    for m in range(n):
        one = [(float(x.erot[m]), float(x.evib[m]), int(x.vlevel[m, 0])) for x in (int_i, int_j)]
        row = sparta_tce(data, rx, cfg, isp[m], jsp[m], et[m], *one, third[m], density)
        want[m, : len(row)] = row
    return got, want


@pytest.mark.parametrize("cfg", CONFIGS, ids=["partial", "total", "total-smooth", "total-discrete"])
def test_probabilities_match_sparta(cfg, tmp_path):
    data, rx = tables(tmp_path, RECOMB)
    got, want = against_reference(data, rx, cfg)
    assert np.sum(want > 0) > 300
    assert np.array_equal(got > 0, want > 0)
    np.testing.assert_allclose(got, want, rtol=1e-10)


def test_polyatomic_vibrational_dof():
    """Two and three modes with levels: the instantaneous dof against SPARTA's Newton."""
    data, _ = tables()
    theta = np.asarray(data.vibtemp)
    modes = max(3, theta.shape[1])
    theta = np.pad(theta, ((0, 0), (0, modes - theta.shape[1])))
    theta[O2, :3] = [5254.0, 2294.0, 5400.0]
    theta[NO, :2] = [1000.0, 2500.0]
    vibdof = list(data.vibdof)
    vibdof[O2], vibdof[NO] = 6, 4
    vibrel = np.zeros_like(theta)
    data = dataclasses.replace(
        data, vibtemp=jnp.asarray(theta), vibrel=jnp.asarray(vibrel), vibdof=tuple(vibdof)
    )
    t = build_species(data)
    rng = np.random.default_rng(1)
    s = rng.choice([O2, N2, O, NO], 200)
    count = np.array(vibdof)[s] // 2
    level = np.where(np.arange(modes) < count[:, None], rng.integers(0, 5, (200, modes)), 0)
    evib = KB * np.sum(level * theta[s], axis=-1)
    got = tce.vibrational_dof(t, jnp.asarray(s), Internal(jnp.zeros(200), evib, jnp.asarray(level)))
    want = [
        sparta_vib_dof(vibdof[k], theta[k], e, n)
        for k, e, n in zip(s, evib, level[:, 0], strict=True)
    ]
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-6)


# --- the Arrhenius law ------------------------------------------------------

EXACT = [
    ("O2 + N --> O + O + N", 0.0),
    ("O2 + O --> O + O + O", 0.0),
    ("N2 + O --> N + N + O", -0.1),
    ("NO + N --> N + O + N", 1.5),
    ("N2 + O --> NO + N", -0.5),
    ("O2 + N --> NO + O", -0.046),
    ("NO + N --> N2 + O", -0.859),
    ("NO + O --> O2 + N", 0.5),
]


def quad_grid(low, order, width=60.0, n=160):
    """Nodes and weights on ``[low, low + width]`` for ``(x - low)^order`` behaviour,
    ``order > -1``: ``x = low + w^k`` leaves a smooth integrand."""
    k = max(2, math.ceil(4.0 / (order + 1.0)))
    x, w = leggauss(n)
    top = width ** (1.0 / k)
    s = 0.5 * top * (x + 1.0)
    return low + s**k, 0.5 * top * w * k * s ** (k - 1)


def equilibrium_rate(data, rx, cfg, r, temp, split=24, clipped=False):
    """Rate coefficient ``<sigma g P> / eps`` of reaction ``r`` at ``temp``, by quadrature over
    the collision energies: ``etrans/kT ~ Gamma(5/2 - omega)`` (weighted by the collision
    rate), ``erot/kT ~ Gamma(mean rotdof)``; no vibration.  Outer variable: ``ecc``.
    ``clipped``: the rate realised by :func:`tce.choose`, not that of the raw ``P``."""
    t = build_species(data)
    i, j = rx.reactants[r]
    om, d, tr, mr = (float(x[i, j]) for x in (t.vss.omega, t.vss.diam, t.vss.tref, t.vss.mr))
    a, zeta = 2.5 - om, 0.5 * (data.rotdof[i] + data.rotdof[j])
    mean_rate = (
        2.0 * math.sqrt(math.pi) * d * d * (temp / tr) ** (1.0 - om)
        * math.sqrt(2.0 * KB * tr / mr)
    )  # fmt: skip
    weight = float(rx.z[r]) / zeta if zeta > 0.1 else 0.0
    weight = weight if cfg.partial_energy else 1.0
    z = float(rx.z[r]) if cfg.partial_energy else zeta
    low = max(float(rx.ea[r]), -float(rx.heat[r]), 0.0) / (KB * temp)
    order = z + float(rx.b[r]) + 0.5 if low > 0 else float(rx.b[r]) - 1.0 + om + a - 1 + z
    x, wx = quad_grid(low, min(order, 0.0) if low > 0 else order)
    if zeta > 0 and weight > 0:
        # ecc = et + weight * er; er = f * ecc / weight; f in (0, 1), (1 - f)^(a-1) endpoint
        g, wg = leggauss(split)
        y, wy = 0.5 * (g + 1.0), 0.5 * wg
        rest, wrest = y**4, wy * 4.0 * y**3  # 1 - f = y^4
        x2, rest2 = np.meshgrid(x, rest, indexing="ij")
        w2 = np.outer(wx, wrest)
        et, er = x2 * rest2, x2 * (1.0 - rest2) / weight
        density = et ** (a - 1) * er ** (zeta - 1) * np.exp(-et - er) * x2 / weight
        density /= math.gamma(a) * math.gamma(zeta)
    else:
        et, er, w2 = x, np.zeros_like(x), wx
        density = et ** (a - 1) * np.exp(-et) / math.gamma(a)
    et, er, w = et.ravel(), er.ravel(), (w2 * density).ravel()
    zero = jnp.zeros(et.size)
    p = tce.probabilities(
        t, rx, cfg, jnp.full(et.size, i), jnp.full(et.size, j), et * KB * temp,
        Internal(er * KB * temp, zero), Internal(zero, zero), jnp.full(et.size, -1), 0.0,
    )  # fmt: skip
    p = tce.selection_probabilities(p, cfg) if clipped else p
    column = rx.pairs[i][j].index(r)
    eps = 2.0 if i == j else 1.0
    return mean_rate * float(np.sum(w * np.asarray(p[:, column]))) / eps


def arrhenius(rx, r, temp):
    return float(rx.a[r]) * temp ** float(rx.b[r]) * math.exp(-float(rx.ea[r]) / (KB * temp))


@pytest.mark.parametrize(("formula", "order"), EXACT)
@pytest.mark.parametrize("temp", [5000.0, 20000.0])
def test_equilibrium_rate_is_arrhenius(formula, order, temp):
    """Exact wherever the file's ``z`` is the pair's mean rotational dof, or 0."""
    data, rx = tables()
    r = rx.formula.index(formula)
    assert float(rx.z[r] + rx.b[r]) + 0.5 == pytest.approx(order)
    got = equilibrium_rate(data, rx, ChemStatic(), r, temp)
    assert got == pytest.approx(arrhenius(rx, r, temp), rel=1e-6)


def test_total_energy_option_is_arrhenius_for_molecule_pairs():
    """``partial_energy = False`` counts all rotation, so molecule pairs are exact as well."""
    data, rx = tables()
    for formula in ("O2 + O2 --> O + O + O2", "N2 + NO --> N + N + NO"):
        r = rx.formula.index(formula)
        got = equilibrium_rate(data, rx, ChemStatic(partial_energy=False), r, 15000.0)
        assert got == pytest.approx(arrhenius(rx, r, 15000.0), rel=1e-6)


def test_partial_energy_molecule_pairs_are_not_arrhenius():
    """SPARTA's default with ``z = 1`` and mean rotational dof 2 counts half of the pair's
    rotational energy, which is not the energy of one dof: the realised rate is not the
    file's.  Pinned (quadrature, and sampling at 20000 K) so nobody takes it for a bug."""
    data, rx = tables()
    t = build_species(data)
    pinned = {
        "O2 + O2 --> O + O + O2": (0.4761, 1.0333),
        "N2 + N2 --> N + N + N2": (0.2801, 0.8116),
    }
    for formula, want in pinned.items():
        r = rx.formula.index(formula)
        ratio = [
            equilibrium_rate(data, rx, ChemStatic(), r, temp) / arrhenius(rx, r, temp)
            for temp in (5000.0, 20000.0)
        ]
        np.testing.assert_allclose(ratio, want, rtol=1e-3)
        s, n, kt = rx.reactants[r][0], 400000, KB * 20000.0
        rng = np.random.default_rng(r)
        om, d = float(t.vss.omega[s, s]), float(t.vss.diam[s, s])
        et, er = kt * rng.gamma(2.5 - om, size=n), kt * rng.exponential(size=(2, n))
        ids, zero = jnp.full(n, s), jnp.zeros(n)
        p = tce.probabilities(
            t, rx, ChemStatic(), ids, ids, et, Internal(er[0], zero), Internal(er[1], zero),
            jnp.full(n, -1), 0.0,
        )  # fmt: skip
        p = np.asarray(p[:, rx.pairs[s][s].index(r)])
        tr, mr = float(t.vss.tref[s, s]), float(t.vss.mr[s, s])
        rate = 2 * math.sqrt(math.pi) * d * d * (2e4 / tr) ** (1 - om) * math.sqrt(2 * KB * tr / mr)
        scale = rate / 2.0 / arrhenius(rx, r, 20000.0)
        error = scale * p.std() / math.sqrt(n)
        assert abs(scale * p.mean() - ratio[1]) < 4.0 * error


def test_saturated_reactions_fall_below_arrhenius():
    """Total ``P > 1`` is not rare in air.tce: SPARTA then realises less than the file's rate."""
    data, rx = tables()
    for formula in ("NO + O --> N + O + O", "O2 + N --> O + O + N"):
        r = rx.formula.index(formula)
        for temp in (5000.0, 15000.0):
            raw = equilibrium_rate(data, rx, ChemStatic(), r, temp) / arrhenius(rx, r, temp)
            real = equilibrium_rate(data, rx, ChemStatic(), r, temp, clipped=True)
            real /= arrhenius(rx, r, temp)
            print(formula, temp, "raw", round(raw, 4), "realised", round(real, 4))
            assert raw == pytest.approx(1.0, rel=1e-6)
            assert real < 0.8


# --- gradients --------------------------------------------------------------


def _p_of(theta, data, rx, cfg, isp, jsp, third):
    """Sum-free probabilities as a function of every continuous input."""
    data = dataclasses.replace(
        data, diam=theta["diam"], omega=theta["omega"], tref=theta["tref"], mass=theta["mass"]
    )
    rx = dataclasses.replace(rx, **{k: theta[k] for k in ("z", "ea", "a", "b", "heat")})
    int_i = Internal(theta["eri"], theta["evi"])
    int_j = Internal(theta["erj"], theta["evj"])
    return tce.probabilities(
        build_species(data), rx, cfg, isp, jsp, theta["et"], int_i, int_j, third, theta["n"]
    )


@pytest.mark.parametrize("cfg", CONFIGS[:3], ids=["partial", "total", "total-smooth"])
def test_gradients_match_finite_differences(cfg, tmp_path):
    data, rx = tables(tmp_path, RECOMB)
    isp, jsp = jnp.array([O2, N2, NO, O2, O, O]), jnp.array([N, O, N, O2, O, N])
    third = jnp.array([-1, -1, -1, -1, N2, O2])
    size = isp.size
    theta = {k: getattr(data, k) for k in ("diam", "omega", "tref", "mass")}
    theta |= {k: getattr(rx, k) for k in ("z", "ea", "a", "b", "heat")}
    theta |= {"et": jnp.linspace(2.3e-18, 3.1e-18, size), "n": jnp.asarray(2.0e23)}
    theta |= {k: jnp.linspace(1.1e-19, 4e-19, size) for k in ("eri", "erj", "evi", "evj")}
    args = (data, rx, cfg, isp, jsp, third)
    base = _p_of(theta, *args)
    weight = jnp.where(base > 0, 1.0 / jnp.where(base > 0, base, 1.0), 0.0)
    assert int(jnp.sum(base > 0)) >= 8
    rng = np.random.default_rng(3)
    for name, x in theta.items():
        # relative perturbation; a zero Ea stays zero (its threshold is the origin)
        step = jnp.asarray(rng.normal(size=x.shape)) * jnp.where(x == 0.0, 0.0, x)
        moved = [
            jnp.sum(weight * _p_of(theta | {name: x + h * step}, *args)) for h in (1e-6, -1e-6)
        ]
        fd = float((moved[0] - moved[1]) / 2e-6)
        grad = jax.grad(lambda v, k=name: jnp.sum(weight * _p_of(theta | {k: v}, *args)))(x)
        assert jnp.all(jnp.isfinite(grad)), name
        assert float(jnp.sum(grad * step)) == pytest.approx(fd, rel=1e-6, abs=1e-6), name


def test_closed_and_degenerate_branches_have_finite_gradients():
    """Below, exactly at and just above ``Ea``; zero energy; pairs without reactions."""
    data, rx = tables()
    ea = float(rx.ea[rx.formula.index("O2 + N --> O + O + N")])
    et = jnp.array([0.0, 0.5 * ea, ea, ea * (1 + 1e-15), 0.0, 1e-18])
    isp, jsp = jnp.array([O2, O2, O2, O2, O, O]), jnp.array([N, N, N, N, O, O])
    third = jnp.full(6, -1)
    theta = {k: getattr(data, k) for k in ("diam", "omega", "tref", "mass")}
    theta |= {k: getattr(rx, k) for k in ("z", "ea", "a", "b", "heat")}
    theta |= {"et": et, "n": jnp.asarray(1e23)}
    theta |= {k: jnp.zeros(6) for k in ("eri", "erj", "evi", "evj")}
    for cfg in CONFIGS[:3]:
        args = (data, rx, cfg, isp, jsp, third)
        p, pull = jax.vjp(lambda th, a=args: _p_of(th, *a), theta)
        column = rx.pairs[O2][N].index(rx.formula.index("O2 + N --> O + O + N"))
        assert jnp.all(p[:3, column] == 0.0) and jnp.all(p[4:] == 0.0)
        assert jnp.all(jnp.isfinite(p))
        grads = pull(jnp.ones_like(p))[0]
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in grads.values())
        closed = pull(jnp.where(p == 0.0, 1.0, 0.0))[0]
        assert all(bool(jnp.all(g == 0.0)) for g in closed.values())


def test_discrete_vibration_gradient_is_finite():
    data, rx = tables()
    t = build_species(data)
    int_i = Internal(jnp.zeros(2), jnp.array([0.0, 3 * KB * 2256.0]), jnp.array([[0], [3]]))
    int_j = Internal(jnp.zeros(2), jnp.zeros(2), jnp.zeros((2, 1), jnp.int32))
    if t.vibtemp.shape[1] > 1:
        pad = t.vibtemp.shape[1] - 1
        int_i, int_j = (
            x._replace(vlevel=jnp.pad(x.vlevel, ((0, 0), (0, pad)))) for x in (int_i, int_j)
        )

    def total(et):
        p = tce.probabilities(
            t, rx, CONFIGS[3], jnp.array([O2, O2]), jnp.array([N, N]), et, int_i, int_j,
            jnp.array([-1, -1]), 0.0,
        )  # fmt: skip
        return jnp.sum(p)

    assert jnp.all(jnp.isfinite(jax.grad(total)(jnp.array([1.5e-18, 1.5e-18]))))


# --- threshold --------------------------------------------------------------


def test_threshold_energy_order_and_amplitude(tmp_path):
    """``P -> amplitude (ecc - energy)^exponent`` for jump, singular, free and cut reactions."""
    extra = "\nN2 + NO --> N2 + NO\nE A 0.0 1.0e-19 1.0e-17 0.0 -3.0e-19\n"
    data, rx = tables(tmp_path, extra)
    t, cfg = build_species(data), ChemStatic()
    isp, jsp = jnp.array([O2, N2, NO, N2]), jnp.array([N, O, N, NO])
    zero = Internal(jnp.zeros(4), jnp.zeros(4))
    th = tce.threshold(t, rx, cfg, isp, jsp, zero, zero)
    third = jnp.full(4, -1)
    checked = 0
    for col in range(th.energy.shape[1]):
        step = 1e-9 * 1e-19 if col >= 0 else 0.0
        step = jnp.maximum(step, 1e-9 * th.energy[:, col])
        p = tce.probabilities(
            t, rx, cfg, isp, jsp, th.energy[:, col] + step, zero, zero, third, 0.0
        )[:, col]
        for m in range(4):
            if col < len(rx.pairs[int(isp[m])][int(jsp[m])]):
                want = float(th.amplitude[m, col] * step[m] ** th.exponent[m, col])
                assert float(p[m]) == pytest.approx(want, rel=1e-6)
                checked += 1
    assert checked >= 7
    jump = rx.pairs[O2][N].index(rx.formula.index("O2 + N --> O + O + N"))
    assert float(th.exponent[0, jump]) == 0.0 and float(th.amplitude[0, jump]) > 0.0
    cut = rx.pairs[N2][NO].index(rx.formula.index("N2 + NO --> N2 + NO"))
    assert float(th.energy[3, cut]) == 3.0e-19 and float(th.exponent[3, cut]) == 0.0


# --- choice -----------------------------------------------------------------


def _choice_reference(p, u):
    total = 0.0
    for k, x in enumerate(p):
        total += x
        if total > u:
            return k
    return -1


def test_choose_sparta_and_normalised():
    rng = np.random.default_rng(5)
    p = rng.random((4000, 4)) * rng.choice([0.0, 0.2, 1.0], (4000, 4))
    u = rng.random(4000)
    got = np.asarray(tce.choose(jnp.asarray(p), jnp.asarray(u), ChemStatic()))
    assert list(got) == [_choice_reference(a, b) for a, b in zip(p, u, strict=True)]
    norm = p / np.maximum(p.sum(axis=1, keepdims=True), 1.0)
    cfg = ChemStatic(channel_choice="normalised")
    got = np.asarray(tce.choose(jnp.asarray(p), jnp.asarray(u), cfg))
    assert list(got) == [_choice_reference(a, b) for a, b in zip(norm, u, strict=True)]


@pytest.mark.parametrize("mode", ["sparta", "normalised"])
def test_selection_probabilities_are_the_choice_frequencies(mode):
    """Including totals above 1: SPARTA truncates later entries, the option keeps ratios."""
    cfg = ChemStatic(channel_choice=mode)
    p = jnp.array([[0.2, 0.0, 0.3], [0.7, 0.6, 0.4], [2.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    n = 200000
    u = (jnp.arange(n) + 0.5) / n
    want = tce.selection_probabilities(p, cfg)
    for m in range(4):
        col = tce.choose(jnp.broadcast_to(p[m], (n, 3)), u, cfg)
        freq = [float(jnp.mean(col == k)) for k in range(3)]
        np.testing.assert_allclose(freq, np.asarray(want[m]), atol=1e-5)
    expect = [0.7, 0.3, 0.0] if mode == "sparta" else [0.7 / 1.7, 0.6 / 1.7, 0.4 / 1.7]
    np.testing.assert_allclose(np.asarray(want[1]), expect, rtol=1e-12)
    top = tce.choose(p[1:3], jnp.full(2, np.nextafter(1.0, 0.0)), cfg)
    assert np.all(np.asarray(top) >= 0)
