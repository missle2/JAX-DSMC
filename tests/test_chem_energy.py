"""Internal energy: distributions, conservation, relaxation, gradients (chem/energy.py)."""

import dataclasses
import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax
from scipy import stats

from jax_dsmc.chem import energy as en
from jax_dsmc.chem import levels
from jax_dsmc.chem import sparta_files as sf
from jax_dsmc.chem.tables import build_species
from jax_dsmc.constants import K_BOLTZ as KB

DATA = os.path.join(os.path.dirname(__file__), "..", "examples", "chem", "data")
P_MIN = 1e-3
SMOOTH = en.ChemStatic(vibrate="smooth")
DISCRETE = en.ChemStatic(vibrate="discrete")
ROTATE = en.ChemStatic()
N = 100_000


def air_data():
    names = ("O2", "N2", "O", "N", "NO")
    return sf.read_species(os.path.join(DATA, "air.species"), os.path.join(DATA, "air.vss"), names)


def table(omega=None, rate=None):
    """Air plus made-up polyatomics: species 0 = 3 rotational dof and 3 modes, 1 = N2, 2 = O."""
    data = air_data()
    pad = jnp.zeros((5, 2))
    theta = (
        jnp.concatenate([data.vibtemp[:, :1], pad], axis=1)
        .at[0]
        .set(jnp.array([2000.0, 900.0, 3500.0]))
    )
    vibrel = jnp.concatenate([data.vibrel[:, :1], pad], axis=1)
    new = {"vibtemp": theta, "vibrel": vibrel, "rotdof": (3, 2, 0, 0, 2)}
    new["vibdof"] = (6, 2, 0, 0, 2)
    if omega is not None:
        new["omega"] = jnp.full(5, omega)
    if rate is not None:
        new["rotrel"], new["vibrel"] = jnp.full(5, rate), jnp.full((5, 3), rate)
    return build_species(dataclasses.replace(data, **new))


def uniforms(seed, n, k):
    return jax.random.uniform(jax.random.key(seed), (n, k))


def full(s, n=N):
    return jnp.full(n, s)


def chi2_p(counts, p):
    """p-value of integer counts against probabilities, cells below 10 expected pooled."""
    expect = p * counts.sum()
    keep = expect >= 10
    c = np.append(counts[keep], counts[~keep].sum())
    e = np.append(expect[keep], expect[~keep].sum())
    ok = e > 0
    assert c[~ok].sum() == 0
    if e[-1] < 5:
        c, e = c[:-1], e[:-1]
        ok = ok[:-1]
    if ok.sum() == 1:  # a certain outcome: nothing left to test
        return 1.0
    return stats.chisquare(c[ok], e[ok] * c[ok].sum() / e[ok].sum()).pvalue


def bincount(levels, size):
    return np.bincount(np.asarray(levels), minlength=size)[:size]


# --- SPARTA's rejection loops, transcribed ------------------------------------


def sparta_bl(rng, e1, e2, n):
    """``sample_bl``."""
    out = np.empty(0)
    while out.size < n:
        x = rng.random(4 * n)
        s = e1 + e2
        y = (x * s / e1) ** e1 * ((1 - x) * s / e2) ** e2
        out = np.append(out, x[y >= rng.random(4 * n)])
    return out[:n]


def sparta_level(rng, energy, theta, exponent):
    """The level loop of both disposal routines (vectorised over ``energy``)."""
    level = np.zeros(energy.shape, int)
    todo = np.arange(energy.size)
    top = (energy / (KB * theta)).astype(int)
    while todo.size:
        n = (rng.random(todo.size) * (top[todo] + 0.99999999)).astype(int)
        prob = (1 - n * KB * theta / energy[todo]) ** np.broadcast_to(exponent, energy.shape)[todo]
        ok = prob >= rng.random(todo.size)
        level[todo[ok]] = n[ok]
        todo = todo[~ok]
    return level


# --- distributions ------------------------------------------------------------


@pytest.mark.parametrize("dof", [2, 3, 4, 6])
def test_pool_fraction_is_beta(dof):
    b = 1.76
    if dof == 3:
        x = en.pool_fraction(full(3), b, uniforms(1, N, 3))
    else:
        x = en._pairs_fraction(full(dof), b, uniforms(dof, N, 3))
    assert stats.kstest(np.asarray(x), stats.beta(dof / 2, b).cdf).pvalue > P_MIN
    if dof > 2:
        rejection = sparta_bl(np.random.default_rng(dof), dof / 2 - 1, b - 1, N)
        assert stats.ks_2samp(np.asarray(x), rejection).pvalue > P_MIN
    grid = np.linspace(0.05, 0.95, 7)
    np.testing.assert_allclose(
        en.log_fraction_density(grid, dof, b), stats.beta(dof / 2, b).logpdf(grid), rtol=1e-11
    )


@pytest.mark.parametrize("quanta", [0.4, 1.0001, 7.3, 60.5])
def test_levels_match_the_categorical_and_rejection(quanta):
    theta, exponent = 2256.0, 0.755
    e = np.full(N, quanta * KB * theta)
    log_p = en.level_log_probabilities(
        jnp.asarray(e[:1]), jnp.array([theta]), jnp.array([exponent]), 80
    )[0]
    n = np.arange(81)
    w = np.where(n < quanta, np.maximum(1 - n / quanta, 0) ** exponent, 0)
    np.testing.assert_allclose(np.exp(log_p), w / w.sum(), atol=1e-14)
    level, _ = en.draw_level(jnp.broadcast_to(log_p, (N, 81)), uniforms(5, N, 1)[:, 0])
    assert chi2_p(bincount(level, 81), w / w.sum()) > P_MIN
    ref = sparta_level(np.random.default_rng(6), e, theta, exponent)
    assert chi2_p(bincount(ref, 81), w / w.sum()) > P_MIN


def test_equilibrium_sampling():
    t, temp = table(), 3000.0
    for s in (0, 1):
        u = uniforms(10 + s, N, en.n_uniforms_sample(t, SMOOTH))
        x = en.sample_internal(t, SMOOTH, full(s), temp, u)
        for e, dof in ((x.erot, t.rotdof[s]), (x.evib, t.vibdof[s])):
            assert (
                stats.kstest(np.asarray(e) / (KB * temp), stats.gamma(dof / 2).cdf).pvalue > P_MIN
            )
        d = en.sample_internal(t, DISCRETE, full(s), temp, u)
        total = np.zeros(N)
        for m in range(t.vibdof[s] // 2):
            theta = float(t.vibtemp[s, m])
            q = np.exp(-theta / temp)
            p = (1 - q) * q ** np.arange(60)
            assert chi2_p(bincount(d.vlevel[:, m], 60), p) > P_MIN
            total += np.asarray(d.vlevel[:, m]) * KB * theta
        np.testing.assert_allclose(d.evib, total, rtol=1e-14)
    atom = en.sample_internal(t, DISCRETE, full(2, 10), temp, u[:10])
    assert not np.any(atom.erot) and not np.any(atom.evib) and not np.any(atom.vlevel)


def test_two_temperature_sampling():
    t = table()
    u = uniforms(3, N, en.n_uniforms_sample(t, SMOOTH))
    x = en.sample_internal(t, SMOOTH, full(1), 1000.0, u, temp_vib=4000.0)
    assert float(x.erot.mean()) / KB == pytest.approx(1000.0, rel=0.02)
    assert float(x.evib.mean()) / KB == pytest.approx(4000.0, rel=0.02)


# --- exchange -----------------------------------------------------------------


def mixed_batch(t, cfg, seed, n=20_000):
    """Every species pair, internal states at 4000 K, and a relative energy."""
    rng = np.random.default_rng(seed)
    isp, jsp = jnp.asarray(rng.integers(0, 5, n)), jnp.asarray(rng.integers(0, 5, n))
    k = en.n_uniforms_sample(t, cfg)
    int_i = en.sample_internal(t, cfg, isp, 4000.0, uniforms(seed + 1, n, k))
    int_j = en.sample_internal(t, cfg, jsp, 4000.0, uniforms(seed + 2, n, k))
    etrans = jnp.asarray(rng.gamma(1.75, KB * 5000.0, n))
    return isp, jsp, etrans, int_i, int_j


def internal_sum(*parts):
    return sum(p.erot + p.evib for p in parts)


@pytest.mark.parametrize("cfg", [ROTATE, SMOOTH, DISCRETE], ids=["rot", "smooth", "discrete"])
@pytest.mark.parametrize("relax", ["constant", "variable"])
def test_exchange_conserves_energy(cfg, relax):
    cfg = dataclasses.replace(cfg, relax=relax)
    t = table(rate=0.5 if relax == "constant" else None)
    if relax == "variable":  # the file has these constants for the air molecules only
        t = dataclasses.replace(t, vibc1=t.vibc1.at[4].set(56.5), vibc2=t.vibc2.at[4].set(153.5))
        en.check(t, cfg)
    isp, jsp, etrans, a, b = mixed_batch(t, cfg, 20)
    u = uniforms(30, isp.size, en.n_uniforms_exchange(t, cfg))
    e, a2, b2, log_p = jax.jit(partial(en.exchange_scored, t, cfg))(isp, jsp, etrans, a, b, u)
    before, after = etrans + internal_sum(a, b), e + internal_sum(a2, b2)
    np.testing.assert_allclose(after, before, rtol=1e-14)
    assert np.all(np.asarray(e) >= 0) and np.all(np.isfinite(log_p)) and np.all(log_p <= 1e-14)
    assert np.any(np.asarray(e) != np.asarray(etrans))
    for s, x in ((isp, a2), (jsp, b2)):
        atom = np.asarray((s == 2) | (s == 3))
        assert not np.any(np.asarray(x.erot)[atom]) and not np.any(np.asarray(x.evib)[atom])
        if cfg.vibrate == "discrete":
            level_energy = KB * jnp.sum(x.vlevel * t.vibtemp[s], axis=-1)
            np.testing.assert_allclose(x.evib, level_energy, rtol=1e-13)


def test_zero_uniform_and_zero_energy_are_finite():
    t = table(rate=0.5)
    n = 25
    isp, jsp = jnp.repeat(jnp.arange(5), 5), jnp.tile(jnp.arange(5), 5)
    zero = en.no_internal(t, DISCRETE, (n,))
    for value in (0.0, 1.0 - 2.0**-53):
        u = jnp.full((n, en.n_uniforms_exchange(t, DISCRETE)), value)
        for e0 in (0.0, 1e-20):
            out = en.exchange_scored(t, DISCRETE, isp, jsp, jnp.full(n, e0), zero, zero, u)
            assert all(np.all(np.isfinite(x)) for x in jax.tree.leaves(out))
        u = jnp.full((n, en.n_uniforms_dispose(t, DISCRETE)), value)
        out = en.dispose_scored(t, DISCRETE, isp, jsp, full(-1, n), jnp.zeros(n), u)
        assert all(np.all(np.isfinite(x)) for x in jax.tree.leaves(out))


def test_relaxation_numbers():
    t = table()
    cfg = en.ChemStatic(vibrate="smooth", relax="variable")
    s, ec = jnp.array([1]), jnp.array([2.0e-19])
    # rotrel / vibrel written out for N2: Z_inf 18.1, T* 91.5, C1 9.1, C2 220, omega 0.74
    tr = 2.0e-19 / (KB * (2.5 - 0.74 + 1.0))
    c2, c3 = np.pi**1.5 / 2 * np.sqrt(91.5), (np.pi + np.pi**2 / 4) * 91.5
    want = (1 + c2 / np.sqrt(tr) + c3 / tr) / 18.1
    assert float(en.rotation_probability(t, cfg, s, ec)[0]) == pytest.approx(want, rel=1e-12)
    tv = 2.0e-19 / (KB * (3.5 - 0.74))
    want = tv**0.74 / 9.1 * np.exp(-220 / tv ** (1 / 3))
    assert float(en.vibration_probability(t, cfg, s, ec)[0]) == pytest.approx(want, rel=1e-12)


# --- disposal after a reaction --------------------------------------------------


def test_dispose_smooth_is_dirichlet():
    """Every energy's marginal is the Beta law of its own dof in the whole pool."""
    t = table(omega=0.75)
    k = en.n_uniforms_dispose(t, SMOOTH)
    e0 = 3e-19
    cases = ((0, 1, -1), (1, 2, 4), (0, 1, 4), (1, 1, 2))
    for q, (i, j, l) in enumerate(cases):
        out = en.dispose(
            t, SMOOTH, full(i), full(j), full(l), jnp.full(N, e0), uniforms(40 + q, N, k)
        )
        np.testing.assert_allclose(out[0] + internal_sum(*out[1:]), e0, rtol=1e-14)
        species = [s for s in (i, j, l) if s >= 0]
        shape = 1.75 + 0.5 * sum(t.rotdof[s] + t.vibdof[s] for s in species)
        law = [(out[0], 1.75)]
        for s, x in zip(species, out[1:], strict=False):
            law += [(x.erot, t.rotdof[s] / 2), (x.evib, t.vibdof[s] / 2)]
        for x, a in law:
            if a > 0:
                p = stats.kstest(np.asarray(x) / e0, stats.beta(a, shape - a).cdf).pvalue
                assert p > P_MIN / 5
        if l < 0:
            assert not np.any(out[3].erot) and not np.any(out[3].evib)


def sparta_pool_temp(shape, thetas, energy):
    """``vib_pool_temp`` (with its 1e-4 stopping rule), by bisection to round-off instead."""
    lo, hi = 0.0, energy / (KB * shape)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f = shape * mid + sum(x / np.expm1(min(x / mid, 700.0)) for x in thetas) - energy / KB
        lo, hi = (lo, mid) if f > 0 else (mid, hi)
    return hi


def sparta_dispose(rng, t, species, energy, n):
    """``EEXCHANGE_ReactingEDisposal`` with discrete vibration and 2-dof rotation."""
    om = np.asarray(t.vss.omega)
    om = om[species[0], species[1]] if len(species) == 2 else np.mean([om[s, s] for s in species])
    theta = [float(t.vibtemp[s, 0]) for s in species if t.vibdof[s]]
    remaining = float(sum(t.rotdof[s] for s in species))
    temp = sparta_pool_temp(2.5 - om + remaining / 2, theta, energy)
    remaining += sum(2 * (x / temp) / np.expm1(x / temp) for x in theta)
    pool, out = np.full(n, energy), []
    for s in species:
        if not t.rotdof[s]:
            continue
        b = 1.5 - om + 0.5 * (remaining - 2)
        erot = (1 - rng.random(n) ** (1 / (1 + b))) * pool
        pool, remaining = pool - erot, remaining - 2
        x = float(t.vibtemp[s, 0])
        zeta = 2 * (x / temp) / np.expm1(x / temp)
        level = sparta_level(rng, pool, x, 1.5 - om + 0.5 * (remaining - zeta))
        pool, remaining = pool - level * KB * x, remaining - zeta
        out += [erot, level]
    return [*out, pool]


@pytest.mark.parametrize("species", [(1, 4), (1, 1, 2), (4, 2, 1)])
def test_dispose_discrete_matches_sparta_rejection(species):
    t = table()
    e0 = 4.1e-19
    three = (*species, -1)[:3]
    u = uniforms(50, N, en.n_uniforms_dispose(t, DISCRETE))
    out = en.dispose(t, DISCRETE, *(full(s) for s in three), jnp.full(N, e0), u)
    np.testing.assert_allclose(out[0] + internal_sum(*out[1:]), e0, rtol=1e-14)
    ref = sparta_dispose(np.random.default_rng(51), t, species, e0, N)
    mine = []
    for s, x in zip(species, out[1:], strict=False):
        if t.rotdof[s]:
            mine += [np.asarray(x.erot), np.asarray(x.vlevel[:, 0])]
    for a, b in zip([*mine, np.asarray(out[0])], ref, strict=True):
        if a.dtype.kind == "i":
            top = max(a.max(), b.max()) + 1
            both = np.stack([bincount(a, top), bincount(b, top)])
            assert stats.chi2_contingency(both[:, both.sum(0) >= 20]).pvalue > P_MIN
        else:
            assert stats.ks_2samp(a, b).pvalue > P_MIN


def test_dispose_polyatomic_discrete_conserves_energy():
    t = table()
    isp, jsp, etotal, _, _ = mixed_batch(t, DISCRETE, 60)
    ksp = jnp.asarray(np.random.default_rng(61).integers(-1, 5, isp.size))
    u = uniforms(62, isp.size, en.n_uniforms_dispose(t, DISCRETE))
    e, a, b, c, log_p = jax.jit(partial(en.dispose_scored, t, DISCRETE))(isp, jsp, ksp, etotal, u)
    np.testing.assert_allclose(e + internal_sum(a, b, c), etotal, rtol=1e-14)
    assert np.all(np.asarray(e) >= 0) and np.all(np.isfinite(log_p))
    level_energy = KB * jnp.sum(a.vlevel * t.vibtemp[isp], axis=-1)
    np.testing.assert_allclose(a.evib, level_energy, rtol=1e-13, atol=1e-40)


def test_pool_temperature_root_and_gradient():
    theta = jnp.array([2256.0, 3371.0, 900.0])
    on = jnp.array([True, True, False])
    for energy in np.geomspace(1e-23, 1e-16, 15):
        got = float(en.pool_temperature(2.75, theta, on, jnp.asarray(energy)))
        assert got == pytest.approx(sparta_pool_temp(2.75, (2256.0, 3371.0), energy), rel=1e-10)
    e0 = jnp.asarray(2e-19)
    for arg, x in ((0, 2.75), (1, theta), (3, e0)):
        args = [2.75, theta, on, e0]
        grad = np.atleast_1d(jax.grad(en.pool_temperature, argnums=arg)(*args))
        for k in range(grad.size):
            h = 1e-5 * float(np.atleast_1d(x)[k])
            step = h if np.ndim(x) == 0 else h * np.eye(3)[k]
            hi = en.pool_temperature(*args[:arg], x + step, *args[arg + 1 :])
            lo = en.pool_temperature(*args[:arg], x - step, *args[arg + 1 :])
            assert grad[k] == pytest.approx(float(hi - lo) / (2 * h), rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("a", [0.26, 0.76, 2.5, 6.0])
def test_level_formula_matches_the_table(a):
    """The closed form draws the level the table draws, with the same probability and slopes."""
    x = jnp.concatenate([jnp.linspace(0.0, 9.0, 91), jnp.geomspace(9.3, 180.0, 60)])
    u = jnp.concatenate([jnp.linspace(0.0, 1.0 - 1e-12, 201), 1.0 - jnp.geomspace(1e-9, 1e-2, 20)])
    xs, us = (z.ravel() for z in jnp.meshgrid(x, u, indexing="ij"))
    exponent, theta = jnp.full(xs.shape, a), jnp.ones(xs.shape)
    table_log_p = en.level_log_probabilities(xs * KB, theta, exponent, 200)
    want, log_want = en.draw_level(table_log_p, us)
    got = levels.level_invert(xs, exponent, us)
    edge = jnp.min(jnp.abs(jnp.cumsum(jnp.exp(table_log_p), 1) - us[:, None]), 1) < 1e-9
    assert jnp.all((got == want) | edge)
    assert jnp.mean(edge) < 0.05
    np.testing.assert_allclose(levels.log_p_level(want, xs, exponent), log_want, atol=1e-9)


# --- 0-D relaxation ---------------------------------------------------------------


def pair_step(t, cfg, gmax, m, state, key):
    """One round: ``m`` disjoint random pairs, accepted as VHS, isotropic scattering.

    The pairs are two blocks at random offsets.  ``m << n`` keeps the round short against a
    collision time, so counting collisions is counting ``nu t``.
    """
    v, internal, count = state
    n = v.shape[0]
    k1, k2, k3, k4 = jax.random.split(key, 4)
    ka, kb = jax.random.split(k1)
    start = jax.random.randint(ka, (), 0, n)
    i = (start + jnp.arange(m)) % n
    j = (i + jax.random.randint(kb, (), m, n - m + 1)) % n
    species = jnp.ones(m, jnp.int32)
    mr, omega = t.vss.mr[1, 1], t.vss.omega[1, 1]
    rel = v[i] - v[j]
    g = jnp.linalg.norm(rel, axis=-1)
    hit = jax.random.uniform(k2, (m,)) < (g / gmax) ** (2.0 - 2.0 * omega)
    a, b = (jax.tree.map(partial(jnp.take, indices=k, axis=0), internal) for k in (i, j))
    u = jax.random.uniform(k3, (m, en.n_uniforms_exchange(t, cfg)))
    e, a2, b2 = en.exchange(t, cfg, species, species, 0.5 * mr * g * g, a, b, u)
    way = jax.random.normal(k4, (m, 3))
    way = way / jnp.linalg.norm(way, axis=-1, keepdims=True)
    new = way * jnp.sqrt(2.0 * e / mr)[:, None]
    dv = jnp.where(hit[:, None], 0.5 * (new - rel), 0.0)
    v = v.at[i].add(dv).at[j].add(-dv)
    out = [
        x.at[i].set(jnp.where(hit.reshape(-1, *[1] * (x.ndim - 1)), p, x[i]))
        .at[j].set(jnp.where(hit.reshape(-1, *[1] * (x.ndim - 1)), q, x[j]))
        for x, p, q in zip(jax.tree.leaves(internal), jax.tree.leaves(a2), jax.tree.leaves(b2),
                           strict=True)
    ]  # fmt: skip
    internal = jax.tree.unflatten(jax.tree.structure(internal), out)
    count = count + jnp.sum(hit) * 2.0 / n
    t_tr = 0.5 * jnp.mean(jnp.sum(v * v, axis=-1)) * 2.0 * mr / (1.5 * KB)
    record = (count, t_tr, internal.erot.mean() / KB, internal.evib.mean() / KB)
    return (v, internal, count), record


def relax(t, cfg, n, m, steps, t_tr, seed=0):
    """``(collisions per particle, T_tr, <erot>/k, <evib>/k)`` histories from cold modes, N2."""
    mass = 2.0 * t.vss.mr[1, 1]
    v = jax.random.normal(jax.random.key(seed), (n, 3)) * jnp.sqrt(KB * t_tr / mass)
    v = v - v.mean(axis=0)
    gmax = 7.0 * jnp.sqrt(2.0 * KB * t_tr / mass)
    state = (v, en.no_internal(t, cfg, (n,)), 0.0)
    keys = jax.random.split(jax.random.key(seed + 1), steps)
    state, record = jax.jit(partial(lax.scan, partial(pair_step, t, cfg, gmax, m)))(state, keys)
    return state, [np.asarray(x) for x in record]


@pytest.mark.parametrize("omega", [1.0, 0.74])
def test_rotational_relaxation(omega, record_property):
    """Bird 11.3: Z = 5, T_tr 500 K, T_rot 0, ending at 300 K.

    Bird's exponential is ``exp(-nu t / Z)``.  The per-collision exchange moves
    ``(5/2 - omega)/(7/2 - omega)`` of the gap to the translational mean, and the gap is 5/3 of
    the distance to equilibrium: the rate is ``(5/3)(5/2 - omega)/(7/2 - omega) / Z`` to leading
    order in ``1/Z``, which is ``1/Z`` for Maxwell molecules (omega = 1) and 1.063/Z for N2.
    SPARTA's serial order (``j`` draws from the pool ``i`` just changed) multiplies it by
    ``1 - 1/(2 Z (7/2 - omega))``: 0.960 and 1.024 in all.
    """
    t = table(omega=omega)
    steps = 500 if omega == 1.0 else 1500
    runs = [relax(t, ROTATE, 200_000, 2500, steps, 500.0, seed=10 * k)[1] for k in range(4)]
    for _, t_tr, t_rot, _ in runs:
        np.testing.assert_allclose(1.5 * t_tr + t_rot, 1.5 * t_tr[0] + t_rot[0], rtol=1e-12)
    nu_t, t_tr, t_rot, _ = np.mean(runs, axis=0)
    end = (1.5 * t_tr[0] + t_rot[0]) / 2.5
    use = t_rot < 0.7 * end  # nearer the end the logarithm amplifies the noise
    x, y = nu_t[use], -np.log(1 - t_rot[use] / end)
    slope = 5.0 * np.sum(x * y) / np.sum(x * x)
    leading = (5 / 3) * (2.5 - omega) / (3.5 - omega)
    theory = leading * (1 - 0.1 / (3.5 - omega))
    record_property("rate_times_Z", slope)
    print(
        f"\nomega {omega}: rotational rate x Z = {slope:.4f}, serial theory {theory:.4f}, 1/Z -> 0 {leading:.4f}"
    )
    assert slope == pytest.approx(theory, rel=0.02)
    np.testing.assert_allclose(t_rot, end * (1 - np.exp(-theory * nu_t / 5)), atol=0.01 * end)


@pytest.mark.parametrize("cfg", [SMOOTH, DISCRETE], ids=["smooth", "discrete"])
def test_equipartition(cfg):
    """Cold modes end in equilibrium: a common temperature and Boltzmann distributions."""
    t = table(rate=0.5)
    state, (_, t_tr, t_rot, e_vib) = relax(t, cfg, 60_000, 15_000, 400, 9000.0)
    total = 1.5 * t_tr + t_rot + e_vib
    np.testing.assert_allclose(total, total[0], rtol=1e-12)
    temp = t_tr[-50:].mean()
    theta = 3371.0
    vib = temp if cfg.vibrate == "smooth" else theta / np.expm1(theta / temp)
    assert t_rot[-50:].mean() == pytest.approx(temp, rel=0.01)
    assert e_vib[-50:].mean() == pytest.approx(vib, rel=0.01)
    internal = state[1]
    assert stats.kstest(np.asarray(internal.erot) / (KB * temp), stats.expon.cdf).pvalue > P_MIN
    if cfg.vibrate == "smooth":
        x = np.asarray(internal.evib) / (KB * temp)
        assert stats.kstest(x, stats.expon.cdf).pvalue > P_MIN
    else:
        q = np.exp(-theta / temp)
        p = (1 - q) * q ** np.arange(40)
        assert chi2_p(bincount(internal.vlevel[:, 0], 40), p) > P_MIN


def initial_gain(style, temp):
    """``<P(E) <evib' | E>> / k`` over the colliding pairs' energies, by quadrature (N2, K)."""
    omega, theta = 0.74, 3371.0
    x = np.linspace(0, 60, 60_001)[1:]
    weight = stats.gamma(2.5 - omega).pdf(x)
    e = x * temp
    tr = e / (3.5 - omega)
    p = np.minimum(tr**omega / 9.1 * np.exp(-220 / tr ** (1 / 3)), 1.0)
    if style == "smooth":
        after = e / (3.5 - omega)
    else:
        n = np.arange(int(60 * temp / theta) + 2)
        w = np.maximum(1 - n * theta / e[:, None], 0.0) ** (1.5 - omega)
        after = theta * (w @ n) / w.sum(axis=1)
    return np.sum(weight * p * after) * (x[1] - x[0])


def test_landau_teller_rate_is_reported(record_property):
    """Effective vibrational rate over the intended ``1/Z_v(T)`` (N2, bath at T, cold modes).

    A number, not a requirement: Landau-Teller would give 1.  What is asserted is that the
    kernels reproduce the quadrature of SPARTA's formulas, whatever its value.
    """
    t = table()
    n = 400_000
    omega, theta = 0.74, 3371.0
    zero = {c: en.no_internal(t, c, (n,)) for c in (SMOOTH, DISCRETE)}
    print()
    for temp in (3000.0, 6000.0, 12000.0):
        ec = jax.random.gamma(jax.random.key(7), 2.5 - omega, (n,)) * KB * temp
        inverse_z = temp**omega / 9.1 * np.exp(-220 / temp ** (1 / 3))
        for style, internal in zero.items():
            cfg = dataclasses.replace(style, relax="variable", rotate="no")
            p = en.vibration_probability(t, cfg, full(1, n), ec)
            forced = dataclasses.replace(t, vibrel=t.vibrel.at[1, 0].set(1.0))
            one = dataclasses.replace(style, rotate="no")
            u = uniforms(8, n, en.n_uniforms_exchange(t, one))
            _, after, _ = en.exchange(
                forced, one, full(1, n), full(1, n), ec, internal, internal, u
            )
            gain = float(jnp.mean(p * after.evib)) / KB
            limit = temp if style.vibrate == "smooth" else theta / np.expm1(theta / temp)
            ratio = gain / limit / inverse_z
            record_property(f"{style.vibrate}_{temp:.0f}", ratio)
            print(f"{style.vibrate:9s} T = {temp:6.0f} K: rate / Landau-Teller = {ratio:.3f}, "
                  f"<P>/P(T) = {float(p.mean()) / inverse_z:.3f}")  # fmt: skip
            assert ratio == pytest.approx(
                initial_gain(style.vibrate, temp) / limit / inverse_z, rel=0.03
            )


# --- gradients ----------------------------------------------------------------------


def scaled_exchange(cfg, args, u, x):
    """A scalar of the outcome and its log-probability at scaled inputs ``x``."""
    isp, jsp, e, a, b = args
    t = build_species(dataclasses.replace(grad_data(), omega=grad_data().omega * x[0]))
    t = dataclasses.replace(t, zrot_inf=t.zrot_inf * x[3], vibc2=t.vibc2 * x[4])
    if cfg.vibrate == "smooth":
        a = a._replace(evib=a.evib * x[2])
    a = a._replace(erot=a.erot * x[2])
    e2, a2, b2, log_p = en.exchange_scored(t, cfg, isp, jsp, e * x[1], a, b, u)
    value = (e2 + 2.0 * a2.erot + 3.0 * a2.evib - b2.erot + 0.5 * b2.evib) / 1e-19
    return jnp.stack([value, log_p])


def grad_data():
    data = air_data()
    fill = {
        "vibc1": jnp.array([56.5, 9.1, 0, 0, 20.0]),
        "vibc2": jnp.array([153.5, 220, 0, 0, 180]),
    }
    return dataclasses.replace(data, **fill)


@pytest.mark.parametrize("cfg", [SMOOTH, DISCRETE], ids=["smooth", "discrete"])
def test_exchange_gradients_match_fd(cfg):
    """Pathwise derivative and score, against central differences at fixed uniforms.

    Rows whose decisions flip inside the step are excluded; they must be few.
    """
    cfg = dataclasses.replace(cfg, relax="variable")
    t = build_species(grad_data())
    args = mixed_batch(t, cfg, 70, n=2000)
    u = uniforms(73, 2000, en.n_uniforms_exchange(t, cfg))
    f = jax.jit(partial(scaled_exchange, cfg, args, u))
    x0, h = jnp.ones(5), 1e-6
    jac = np.asarray(jax.jit(jax.jacfwd(partial(scaled_exchange, cfg, args, u)))(x0))
    back = jax.jit(jax.grad(partial(summed, f)))(x0)
    np.testing.assert_allclose(back, jac.sum((0, 1)), rtol=1e-9, atol=1e-9)
    assert np.all(np.isfinite(jac))
    for k in range(5):
        step = h * jnp.eye(5)[k]
        fd = np.asarray((f(x0 + step) - f(x0 - step)) / (2 * h))
        off = np.abs(fd - jac[..., k]) > 1e-4 * (1 + np.abs(jac[..., k]))
        assert off.any(axis=0).mean() < 2e-3


def summed(f, x):
    return jnp.sum(f(x))


def mean_after(e, n_level=40):
    """Exact mean post-exchange vibrational energy (quanta) of one mode at pool ``e``."""
    log_p = en.level_log_probabilities(e[None], jnp.array([3371.0]), jnp.array([0.76]), n_level)
    return jnp.sum(jnp.exp(log_p[0]) * jnp.arange(n_level + 1))


def test_level_table_derivative_and_score():
    """The exact mean's derivative equals FD, and the score estimator converges to it."""
    e = jnp.asarray(6.4 * KB * 3371.0)
    h = 1e-6 * e
    exact = float(jax.grad(mean_after)(e) * e)
    fd = float((mean_after(e + h) - mean_after(e - h)) / (2 * h) * e)
    assert exact == pytest.approx(fd, rel=1e-6)
    score = jax.jit(jax.vmap(jax.value_and_grad(level_log_p, has_aux=True), (0, 0)))
    (_, level), s = score(jnp.full(N, e), uniforms(80, N, 1)[:, 0])
    terms = np.asarray(level * s * e)
    assert abs(terms.mean() - exact) < 4 * terms.std() / np.sqrt(N)
    assert abs(np.mean(np.asarray(s * e))) < 4 * np.std(np.asarray(s * e)) / np.sqrt(N)


def level_log_p(e, u):
    log_p = en.level_log_probabilities(e[None], jnp.array([3371.0]), jnp.array([0.76]), 40)
    n, chosen = en.draw_level(log_p, u[None])
    return chosen[0], n[0]


def scaled_dispose(cfg, t, species, u, x):
    t = dataclasses.replace(t, vibtemp=t.vibtemp * x[1])
    e, a, b, c, log_p = en.dispose_scored(t, cfg, *species, jnp.full(u.shape[0], 4e-19) * x[0], u)
    value = (e + 2.0 * a.erot + 3.0 * a.evib - b.erot + 0.5 * b.evib + 1.5 * c.erot) / 1e-19
    return jnp.stack([value, log_p])


@pytest.mark.parametrize("cfg", [SMOOTH, DISCRETE], ids=["smooth", "discrete"])
def test_dispose_gradients_match_fd(cfg):
    t, n = table(), 1000
    rng = np.random.default_rng(90)
    species = tuple(jnp.asarray(rng.integers(lo, 5, n)) for lo in (0, 0, -1))
    u = uniforms(91, n, en.n_uniforms_dispose(t, cfg))
    g = partial(scaled_dispose, cfg, t, species, u)
    f, x0, h = jax.jit(g), jnp.ones(2), 1e-6
    jac = np.asarray(jax.jit(jax.jacfwd(g))(x0))
    back = np.asarray(jax.jit(jax.grad(partial(summed, g)))(x0))
    np.testing.assert_allclose(back, jac.sum((0, 1)), rtol=1e-9)
    for k in range(2):
        step = h * jnp.eye(2)[k]
        fd = np.asarray((f(x0 + step) - f(x0 - step)) / (2 * h))
        off = np.abs(fd - jac[..., k]) > 1e-4 * (1 + np.abs(jac[..., k]))
        assert off.any(axis=0).mean() < 5e-3


@pytest.mark.parametrize("cfg", [SMOOTH, DISCRETE], ids=["smooth", "discrete"])
def test_equilibrium_score(cfg):
    """The score of the density gives d<e>/dT, for 2-, 3- and 6-dof modes."""
    t, temp = table(), 3000.0
    for s in (0, 1):
        x = en.sample_internal(t, cfg, full(s), temp, uniforms(95, N, en.n_uniforms_sample(t, cfg)))
        _, score = jax.jvp(
            partial(en.log_internal_density, t, cfg, full(s), x), (temp,), (1.0,)
        )  # fmt: skip
        e = (x.erot + x.evib) / KB
        terms = np.asarray((e - e.mean()) * score)
        cv = t.rotdof[s] / 2
        if cfg.vibrate == "smooth":
            cv += t.vibdof[s] / 2
        else:
            y = np.asarray(t.vibtemp[s, : t.vibdof[s] // 2]) / temp
            cv += np.sum(y**2 * np.exp(y) / np.expm1(y) ** 2)
        assert abs(terms.mean() - cv) < 4 * terms.std() / np.sqrt(N)


def test_bad_options_raise():
    with pytest.raises(ValueError, match="vibrate"):
        en.ChemStatic(vibrate="quantum")
    t = table()
    with pytest.raises(ValueError, match="vibrational temperatures"):
        en.check(dataclasses.replace(t, vibtemp=jnp.zeros((5, 3))), DISCRETE)
