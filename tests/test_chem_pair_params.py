"""Gradients of the gas parameters from virtual pairs (chem/pair_params.py, chem/threshold.py)
against rate integrals by quadrature and against finite differences of the mean increment."""

import dataclasses
import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_chem_increments import (
    N2,
    NO,
    O2,
    OTHER,
    PLAIN,
    N,
    O,
    gas,
    inputs,
    mean,
    random_pairs,
    with_rates,
)

from jax_dsmc.chem import increments, pair_params, threshold, value
from jax_dsmc.chem.energy import ChemStatic, Internal
from jax_dsmc.chem.tables import build_species
from jax_dsmc.collide.vss import collision_rate
from jax_dsmc.constants import K_BOLTZ as KB

SPECIES = ("diam", "omega", "tref", "alpha", "rotrel", "vibrel", "zrot_inf", "tstar", "vibc1",
           "vibc2")  # fmt: skip


# --- rates by quadrature ----------------------------------------------------


def _panel(lo, hi, n, grade=1):
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    return lo + (hi - lo) * x**grade, (hi - lo) * w * grade * x ** (grade - 1)


def rate_pairs(t, rx, r, temp):
    """Atom + molecule pairs on a grid of ``(E, E_t / E)`` with weights: ``sum w q p`` is the rate
    coefficient of reaction ``r`` at ``temp`` (half of it for like reactants).  Without a
    rotational energy that counts, ``E = E_t`` and the molecule does not turn."""
    i, j = rx.reactants[r]
    kt, mr = KB * temp, t.vss.mr[i, j]
    turns = float(rx.z[r]) > 0.0
    ea = max(float(rx.ea[r]), -float(rx.heat[r]), 0.0) / kt
    # breaks at the edge of the threshold kernel and close together where a cap may set in
    edges = [ea + k for k in (0, 0.1, 0.2, 0.4, 0.7, 1, threshold.WIDTH, 2, 3, 5, 8, 13, 22, 45)]
    panels = [_panel(a, b, 20, 4 if k == 0 else 1)
              for k, (a, b) in enumerate(itertools.pairwise(edges))]  # fmt: skip
    e, we = (np.concatenate(p) for p in zip(*panels, strict=True))
    f, wf = _panel(0.0, 1.0, 24, 2) if turns else (np.ones(1), np.ones(1))
    e, f = (a.ravel() for a in np.meshgrid(e, f, indexing="ij"))
    w = np.outer(we, wf).ravel()
    # Maxwell density of E_t, exponential of the rotational energy, Jacobian E of (E, f)
    w = w * 2.0 / np.sqrt(np.pi) * np.sqrt(e * f) * np.exp(-e) * (e if turns else 1.0)
    n, zero = len(e), jnp.zeros(len(e))
    g = np.sqrt(2.0 * e * f * kt / float(mr))
    points = [
        value.Points(
            jnp.zeros(n, jnp.int32), jnp.full(n, s, jnp.int32), jnp.zeros((n, 2)),
            jnp.asarray(np.stack([side * g, 0 * g, 0 * g], axis=1)),
            Internal(jnp.asarray((1.0 - f) * e * kt) if t.rotdof[s] else zero, zero),
        )
        for s, side in ((i, 0.5), (j, -0.5))
    ]  # fmt: skip
    return increments.Pairs(*points, None, zero), jnp.asarray(w), jnp.full(n, temp)


def _count(data, species):
    """``lambda`` = number of particles of ``species``."""
    mu = jnp.zeros((5, 1)).at[species, 0].set(1.0)
    return value.Invariant(data.mass, mu, jnp.zeros((3, 1)), jnp.zeros(1), jnp.zeros(5))


def _only(rx, r):
    """Reaction ``r`` alone; the others need energies that no pair has."""
    return dataclasses.replace(rx, ea=jnp.where(jnp.arange(rx.n_reactions) == r, rx.ea, 1e-15))


def log_rate_slopes(data, rx, r, temp):
    """``(k, {parameter: d ln k})`` from the loss of the molecule of reaction ``r``."""
    t, rx = build_species(data), _only(rx, r)
    pairs, w, temps = rate_pairs(t, rx, r, temp)
    q = collision_rate(pairs.one.v, pairs.two.v, pairs.one.species, pairs.two.species, t.vss)
    molecule = next(s for s in rx.reactants[r] if t.rotdof[s])
    u = increments.uniforms(jax.random.key(0), len(w), t, rx, PLAIN)
    inc, g = jax.jit(pair_params.gradient, static_argnums=3)(
        _count(data, molecule), t, rx, PLAIN, pairs, u, w * q, temps
    )
    k = float(jnp.sum(w * q * inc.two[:, 0]))
    g = {name: np.asarray(a[0]) / k for name, a in pair_params.to_inputs(data, g).items()}
    return -k, g


RATES = {"D, power 0": (0, 6000.0), "D, power -0.1": (5, 9000.0), "D, power 1.5": (13, 9000.0),
         "E, power 0.5": (15, 9000.0), "E, power -0.5": (16, 9000.0),
         "E, Ea = 0": (17, 9000.0)}  # fmt: skip


@pytest.mark.parametrize("name", RATES)
def test_arrhenius_slopes(name):
    """An unclipped atom + molecule reaction has ``k = A T^b exp(-Ea / kT)`` exactly, so
    ``d ln k / dA = 1/A``, ``/db = ln T``, ``/dEa = -1/kT`` and 0 for the cross-section.
    Criterion: 1e-4 relative (absolute for the zeros, per relative change)."""
    r, temp = RATES[name]
    data, rx = inputs("")
    rx = dataclasses.replace(rx, a=rx.a * 1e-6)  # nowhere above 1
    rate, g = log_rate_slopes(data, rx, r, temp)
    a, b, ea = (float(x[r]) for x in (rx.a, rx.b, rx.ea))
    assert abs(rate / (a * temp**b * np.exp(-ea / (KB * temp))) - 1) < 1e-4
    assert abs(g["a"][r] * a - 1) < 1e-9
    assert abs(g["b"][r] / np.log(temp) - 1) < 1e-4
    if ea > 0.0:  # at Ea = 0 the kernel does not resolve a cap that sets in very close to E = 0
        assert abs(g["ea"][r] * KB * temp + 1) < 1e-3
    assert np.sum(g["ea"][np.arange(rx.n_reactions) != r]) == 0
    # the shape scores in alpha and omega vanish only on average over the products' angle and
    # rotation, which are drawn once here; atoms alone leave omega without one
    for k in ("diam", "tref", *(("omega",) if rx.kind[r] == "D" else ())):
        scaled = np.sum(g[k] * np.asarray(getattr(data, k)))
        assert abs(scaled) < 1e-4, (k, scaled)
    assert np.all(np.abs(g["heat"] * KB * temp) < 1e-9)


def test_clipped_rate_depends_on_the_cross_section():
    """Where ``P > 1`` the rate is that of collisions.  chem_adjoint.tex: ``d ln k / d ln d`` of
    NO + O -> N + O + O is 1.72 at 5000 K and 1.92 at 15000 K, ``kT d ln k / d Ea`` -0.911 and
    -0.740; -0.868 and -0.711 for O2 + N."""
    data, rx = inputs("")
    for r, temp, by_diam, by_ea in ((13, 5e3, 1.72, -0.911), (13, 1.5e4, 1.92, -0.740),
                                    (0, 5e3, None, -0.868), (0, 1.5e4, None, -0.711)):  # fmt: skip
        _, g = log_rate_slopes(data, rx, r, temp)
        assert abs(g["ea"][r] * KB * temp - by_ea) < 0.01
        if by_diam:
            assert abs(np.sum(g["diam"] * np.asarray(data.diam)) - by_diam) < 0.01


# --- everything against finite differences ----------------------------------


def _moved(data, rx, name, along, h):
    if name == "ea_tied":
        return data, dataclasses.replace(
            rx, ea=rx.ea * (1 + h * along), heat=rx.heat - h * along * rx.ea
        )
    owner = data if name in SPECIES else rx
    x = getattr(owner, name)
    size = jnp.abs(x) if name in ONE_SIDED else x
    x = x + h * size * along.reshape(along.shape + (1,) * (x.ndim - 1))
    owner = dataclasses.replace(owner, **{name: x})
    return (owner, rx) if name in SPECIES else (data, owner)


def _mean_increment(data, rx, cfg, pairs, u, field, q0):
    t = build_species(data)
    out = increments.increment(field, t, rx, cfg, pairs, u, floor=0.5)
    q = collision_rate(pairs.one.v, pairs.two.v, pairs.one.species, pairs.two.species, t.vss)
    return jnp.mean((q / q0)[:, None] * (out.two + out.three), axis=0)


def _rate0(t, pairs):
    return collision_rate(pairs.one.v, pairs.two.v, pairs.one.species, pairs.two.species, t.vss)


@functools.partial(jax.jit, static_argnames=("cfg", "names"))
def _differences(key, data, rx, cfg, field, along, names, h):
    """Differences with the same pairs and uniforms, ``{name: f64[R]}``: central, but for ``ea``
    and ``heat`` alone, which have a kink at ``heat = -Ea``, upwards."""
    t = build_species(data)
    pairs, u = _batch(key, t, rx, cfg)
    q0, out = _rate0(t, pairs), {}
    for name in names:
        step = h[name]
        rule = {0: -1.5, 1: 2.0, 2: -0.5} if name in ONE_SIDED else {1: 0.5, -1: -0.5}
        out[name] = sum(
            c * _mean_increment(
                *_moved(data, rx, name, along[name], s * step), cfg, pairs, u, field, q0
            )
            for s, c in rule.items()
        ) / step  # fmt: skip
    return out


@functools.partial(jax.jit, static_argnames="cfg")
def _gradient(key, data, rx, cfg, field):
    t = build_species(data)
    pairs, u = _batch(key, t, rx, cfg)
    n = u.chi.shape[0]
    g = pair_params.gradient(field, t, rx, cfg, pairs, u, jnp.ones(n) / n, jnp.full(n, 15000.0))[1]
    return pair_params.to_inputs(data, g)


def _colder(internal, cfg):
    if cfg.vibrate == "discrete":
        return internal
    return internal._replace(erot=0.1 * internal.erot, evib=0.1 * internal.evib)


BATCH = 1 << 14
ONE_SIDED = ("ea", "heat")


def _batch(key, t, rx, cfg):
    keys = jax.random.split(key, 6)
    points = [gas(k, t, cfg, jax.random.randint(s, (BATCH,), 0, 5), 4000.0, 0.01)
              for k, s in zip(keys[:3], keys[3:], strict=True)]  # fmt: skip
    # streams through each other, cold inside: angles and exchange then matter
    drift = (jnp.array([4500.0, 0.0, 0.0]), jnp.array([-4500.0, 1000.0, 0.0]), jnp.zeros(3))
    points = [
        p._replace(v=p.v + d, internal=_colder(p.internal, cfg))
        for p, d in zip(points, drift, strict=True)
    ]
    u = increments.uniforms(jax.random.fold_in(key, 1), BATCH, t, rx, cfg)
    return increments.Pairs(*points, jnp.full(BATCH, 1.0e24)), u


CASES = {
    "partial": (PLAIN, 1.0, 1.0, ("diam", "omega", "tref", "alpha", "rotrel", "a", "b", "heat", "ea",
                                   "ea_tied")),
    "other options, clipped": (OTHER, 30.0, 10.0, ("diam", "omega", "tref", "alpha", "rotrel",
                                                  "vibrel", "a", "b", "heat", "ea",
 "ea_tied")),
    "variable relaxation": (ChemStatic(vibrate="smooth", relax="variable"), None, None,
                            ("zrot_inf", "tstar", "vibc1", "vibc2", "omega")),
}  # fmt: skip


def _relaxing(data, cfg):
    rot, vib = (jnp.asarray(d) > 0 for d in (data.rotdof, data.vibdof))
    if cfg.relax == "constant":
        return dataclasses.replace(data, vibrel=0.1 * vib[:, None])
    return dataclasses.replace(
        data, zrot_inf=18.0 * rot, tstar=90.0 * rot, vibc1=900.0 * vib, vibc2=20.0 * vib
    )


@pytest.mark.parametrize("name", CASES)
def test_gradient_matches_finite_differences(name, monkeypatch):
    """Each parameter along a random positive direction, two smooth fields.  Criterion: the
    difference on the same pairs within 3.5 s.e., s.e. at most 5 % of the larger gradient (10 %
    for Ea, whose differences count pairs that cross the threshold)."""
    cfg, plain, recomb, names = CASES[name]
    data, rx = inputs()
    data = _relaxing(data, cfg)
    rx = with_rates(rx, plain, recomb) if plain else dataclasses.replace(rx, a=1e-200 * rx.a)
    field = value.smooth_field(jax.random.key(77), data.mass, 15000.0, 2, 0.01, columns=2)
    # a peak at one stream's velocity and a trend in the internal energies, for every species
    field = field._replace(
        d=3.0 + 0.3 * field.d, w0=0.2 * field.w0 + jnp.array([1.5, 0.0, 0.0])[:, None],
        r=2.0 + 0.2 * field.r, q=-2.0 + 0.2 * field.q,
    )  # fmt: skip
    rng = np.random.default_rng(3)
    along = {k: jnp.asarray(rng.uniform(0.5, 1, 5 if k in SPECIES else rx.n_reactions))
             for k in names}  # fmt: skip
    h = {k: 0.03 if k in ("ea", "ea_tied") else 0.01 for k in names}
    keys = [jax.random.key(s) for s in range(40)]
    grads = [_gradient(k, data, rx, cfg, field) for k in keys]
    monkeypatch.setattr(increments, "EVEN_SHARE", 1.0)  # the draw of the branch stays put
    diffs = [_differences(k, data, rx, cfg, field, along, names, h) for k in keys]
    failed = []
    for k in names:
        owner = data if k in SPECIES else rx
        x = np.asarray(getattr(owner, "ea" if k == "ea_tied" else k))
        by = (np.abs(x) if k in ONE_SIDED else x) * np.asarray(along[k]).reshape(
            (-1,) + (1,) * (x.ndim - 1)
        )
        ad = np.array([(np.asarray(g[k]).reshape(2, -1) @ by.ravel()) for g in grads])
        fd = np.array([d[k] for d in diffs])
        gap, err = mean(ad - fd)
        size = np.abs(fd.mean(axis=0)).max()
        print(k, ad.mean(axis=0), fd.mean(axis=0), gap / err, err / size)
        if np.any(np.abs(gap) > 3.5 * err + 1e-12):
            failed.append(f"{k} differs")
        # alpha's own accuracy: test_angle_score
        if k != "alpha" and err.max() > (0.1 if k in ("ea", "ea_tied") else 0.05) * size:
            failed.append(f"{k} inconclusive")
    assert not failed


def test_inert_mixture_and_exports():
    """Without reactions the same call works and gives the elastic parameters."""
    data, rx = inputs()
    t, n = build_species(data), 256
    cfg = ChemStatic()
    pairs = random_pairs(t, cfg, n)
    field = value.smooth_field(jax.random.key(7), data.mass, 15000.0, 2, 1e-5, columns=2)
    u = increments.uniforms(jax.random.key(0), n, t, None, cfg)
    inc, g = pair_params.gradient(field, t, None, cfg, pairs, u, jnp.ones(n), jnp.ones(n))
    out = pair_params.to_inputs(data, g)
    same = increments.increment(field, t, None, cfg, pairs, u)
    np.testing.assert_allclose(inc.two, same.two, atol=1e-12)
    assert out["diam"].shape == (2, 5) and out["a"].shape == (2, 0)
    assert np.abs(np.asarray(out["alpha"])).max() > 0
    assert {N2, NO, O2, N, O} == set(range(5))


def test_parts_of_the_gradient_add_up():
    data, rx = inputs()
    t, n = build_species(data), 1000
    pairs = random_pairs(t, PLAIN, n)
    field = value.smooth_field(jax.random.key(3), data.mass, 15000.0, 2, 1e-5, columns=2)
    u = increments.uniforms(jax.random.key(1), n, t, rx, PLAIN)
    out = [
        pair_params.gradient(
            field, t, rx, PLAIN, pairs, u, jnp.ones(n), jnp.full(n, 15000.0), parts=part
        )
        for part in ("both", "elastic", "reactions")
    ]
    both, elastic, reacting = (pair_params.to_inputs(data, g) for _, g in out)
    for k, whole in both.items():
        scale = float(jnp.max(jnp.abs(whole)))
        np.testing.assert_allclose(elastic[k] + reacting[k], whole, atol=1e-10 * scale)


@pytest.mark.parametrize("reacts", [False, True])
def test_angle_score(reacts):
    """``d / d alpha`` for one pair, averaged over a grid of both angles, against differences of
    the averaged increment.  Criterion: 0.1 %."""
    data, rx = inputs("")
    x, w = _panel(0.0, 1.0, 60, 4)
    chi, eps = (jnp.asarray(a.ravel()) for a in np.meshgrid(x, (np.arange(32) + 0.5) / 32))
    w, n = jnp.tile(jnp.asarray(w), 32) / 32, len(chi)
    rx = dataclasses.replace(rx, a=rx.a * (1.0 if reacts else 1e-100))
    zero = jnp.zeros(n)
    points = [
        value.Points(
            jnp.zeros(n, jnp.int32), jnp.full(n, s, jnp.int32), jnp.zeros((n, 2)),
            jnp.tile(jnp.array([v, 400.0, -300.0]), (n, 1)), Internal(zero + 1e-20 * r, zero),
        )
        for s, v, r in ((O2, 6000.0, 1.0), (N, -6000.0, 0.0))
    ]  # fmt: skip
    pairs = increments.Pairs(*points, None, zero)
    t = build_species(data)
    u = increments.uniforms(jax.random.key(0), n, t, rx, PLAIN)
    u = u._replace(order=zero + 1, channel=zero + 0.3, chi=chi, eps=eps, mode=zero)
    u = u._replace(energy=jnp.full_like(u.energy, 0.5))
    field = value.smooth_field(jax.random.key(8), data.mass, 15000.0, 2, 0.01, columns=2)
    g = pair_params.gradient(field, t, rx, PLAIN, pairs, u, w, jnp.full(n, 15000.0))[1]
    got = np.asarray(pair_params.to_inputs(data, g)["alpha"]) @ np.asarray(data.alpha)
    ends = [
        w @ increments.increment(
            field, build_species(dataclasses.replace(data, alpha=data.alpha * (1 + h))), rx,
            PLAIN, pairs, u,
        ).two
        for h in (1e-4, -1e-4)
    ]  # fmt: skip
    want = np.asarray(ends[0] - ends[1]) / 2e-4
    print(reacts, got, want)
    np.testing.assert_allclose(got, want, atol=1e-3 * np.abs(want).max())
