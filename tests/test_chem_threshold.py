"""The derivative at a reaction's threshold (chem/threshold.py) against quadrature of the forward's
probabilities over the collision energy, for densities of pairs in and out of equilibrium."""

import dataclasses
import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_chem_increments import NO, O2, PLAIN, N, O, inputs

from jax_dsmc.chem import increments, threshold, value
from jax_dsmc.chem.energy import Internal
from jax_dsmc.chem.tables import build_species
from jax_dsmc.constants import K_BOLTZ as KB

TEMP = 10000.0
KT = KB * TEMP


def _grid(edges, n=80):
    """Gauss nodes and weights on panels between ``edges``, clustered at each lower edge."""
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = 0.5 * (x + 1.0), 0.5 * w
    e = [a + (b - a) * x**4 for a, b in itertools.pairwise(edges)]
    v = [(b - a) * 4 * x**3 * w for a, b in itertools.pairwise(edges)]
    return np.concatenate(e), np.concatenate(v)


def _pairs(t, species, energy):
    """Pairs with relative translational energy ``energy`` and no internal energy."""
    n, zero = len(energy), jnp.zeros(len(energy))
    g = jnp.sqrt(2.0 * jnp.asarray(energy) / t.vss.mr[species[0], species[1]])
    points = [
        value.Points(
            jnp.zeros(n, jnp.int32), jnp.full(n, s, jnp.int32), jnp.zeros((n, 2)),
            jnp.stack([part * g, zero, zero], axis=1), Internal(zero, zero),
        )
        for s, part in zip(species, (0.5, -0.5, 0.0), strict=True)
    ]  # fmt: skip
    return increments.Pairs(*points, jnp.full(n, 1.0e25))


def _edges(rx, ids, crossing=()):
    cuts = [max(float(rx.ea[r]), -float(rx.heat[r]), 0.0) for r in ids]
    marks = sorted({1e-9 * KT, *cuts, *crossing})
    return [*marks, marks[-1] + 2 * KT, marks[-1] + 40 * KT]


def _crossings(t, rx, cfg, species, ids):
    """Energies where the summed raw probability passes 1, by bisection between fine nodes."""
    out = []
    lo = min(max(float(rx.ea[r]), -float(rx.heat[r]), 0.0) for r in ids)
    e = lo + np.geomspace(1e-9, 60.0, 3000) * KT
    high = _total(t, rx, cfg, species, e) > 1.0
    for k in np.flatnonzero(high[1:] != high[:-1]):
        a, b = e[k], e[k + 1]
        for _ in range(45):
            m = 0.5 * (a + b)
            a, b = (
                (m, b) if (_total(t, rx, cfg, species, np.array([m]))[0] > 1) == high[k] else (a, m)
            )
        out.append(b)
    return out


@functools.partial(jax.jit, static_argnames="cfg")
def _raw(t, rx, cfg, pairs):
    return increments.raw_probabilities(t, rx, cfg, pairs, increments.relative_energy(t, pairs))


def _total(t, rx, cfg, species, energy):
    # one padded size, one compilation
    e = np.pad(energy, (0, 3000 - len(energy)), mode="edge")
    return np.asarray(jnp.sum(_raw(t, rx, cfg, _pairs(t, species, e))[1], axis=1))[: len(energy)]


_chances = jax.jit(increments.chances, static_argnums=2)
_slopes = jax.jit(threshold.slopes, static_argnums=2)


def _integral(t, rx, cfg, species, ids, density):
    """``integral of p_l(E) h(E) dE`` over all energies, ``f64[L]``."""
    e, w = _grid(_edges(rx, ids, _crossings(t, rx, cfg, species, ids)))
    p = np.asarray(_chances(t, rx, cfg, _pairs(t, species, e)).total)
    return (w * density(e)) @ p


def compare(rx, species, r, density, by_heat=False, cfg=PLAIN, temp=TEMP):
    """``(estimator, quadrature)`` of ``d / d Ea_r`` (tied to the heat if that is ``-Ea``), or of
    ``d / d heat_r``, of the mean probability of every reaction of the pair; times ``kT``."""
    data, _ = inputs()
    t = build_species(data)
    row = [int(i) for i in np.asarray(rx.pair_array())[species[0], species[1]] if i >= 0]
    ids = [i for i in row if rx.kind[i] != "R"] + [i for i in row if rx.kind[i] == "R"]
    step, ends = 2e-3 * KT, []
    tied = float(rx.heat[r]) == -float(rx.ea[r])
    for s in (step, -step):
        ea = rx.ea.at[r].add(0.0 if by_heat else s)
        heat = rx.heat.at[r].add(s if by_heat else (-s if tied else 0.0))
        moved = dataclasses.replace(rx, ea=ea, heat=heat)
        ends.append(_integral(t, moved, cfg, species, ids, density))
    want = (ends[0] - ends[1]) / (2 * step) * KT
    cut = max(float(rx.ea[r]), -float(rx.heat[r]))
    crossing = [*_crossings(t, rx, cfg, species, ids), cut + threshold.WIDTH * KB * temp]
    e, w = _grid(_edges(rx, ids, crossing))
    pairs = _pairs(t, species, e)
    slopes = _slopes(t, rx, cfg, pairs, jnp.full(len(e), temp))[int(by_heat)]
    got = (w * density(e)) @ np.asarray(slopes)[:, row.index(r)] * KT
    return got, want


def maxwell(e, s=1.7, temp=TEMP):
    return (e / KT) ** s * np.exp(-(e - 8 * KT) / (KB * temp))


REACTIONS = {
    "jump, clipped": ((O2, N, NO), 0), "power -0.1": ((1, O, NO), 5),
    "power -0.5": ((1, O, NO), 16), "power 0.5, two reactions": ((NO, O, NO), 15),
    "power 1.5, two reactions": ((NO, O, NO), 13), "recombination": ((N, O, O2), None),
}  # fmt: skip


def _table(name, scale=1.0):
    _, rx = inputs()
    species, r = REACTIONS[name]
    if r is None:
        r = rx.n_reactions - 2
    return dataclasses.replace(rx, a=rx.a * scale), species, r


KINK = pytest.mark.xfail(strict=True, reason="1.7 %: a boosted recombination clipped inside the "
                         "band, whose kink the kernel's quadrature does not resolve")  # fmt: skip


@pytest.mark.parametrize(
    ("name", "scale"),
    [pytest.param(k, s, marks=KINK if (k, s) == ("recombination", 1.0) else ())
     for k in REACTIONS for s in (1.0, 0.01)],
)  # fmt: skip
def test_exact_in_equilibrium(name, scale):
    """Density ``E^s exp(-E / kT)`` with the reaction's own ``s``.  Criterion: 0.3 % of the
    largest derivative, for every reaction of the pair, clipped or not."""
    rx, species, r = _table(name, scale)
    omega = float(build_species(inputs()[0]).vss.omega[species[0], species[1]])
    s = float(rx.z[r]) + 1.5 - omega
    got, want = compare(rx, species, r, functools.partial(maxwell, s=s))
    print(name, scale, got, want)
    np.testing.assert_allclose(got, want, atol=3e-3 * np.abs(want).max())
    assert np.abs(want).max() > 0


def _two_temperatures(e):
    return maxwell(e) + 0.3 * maxwell(e, temp=2 * TEMP)


DENSITIES = {
    "0.7 T": functools.partial(maxwell, temp=0.7 * TEMP),
    "1.5 T": functools.partial(maxwell, temp=1.5 * TEMP),
    "T and 2 T": _two_temperatures,
}


@pytest.mark.parametrize("which", DENSITIES)
def test_bias_out_of_equilibrium(which):
    """The kernel is told ``T`` while the pairs have another energy law.  Criterion: 2 %."""
    for name in ("jump, clipped", "power -0.1", "power -0.5", "power 0.5, two reactions"):
        rx, species, r = _table(name)
        got, want = compare(rx, species, r, DENSITIES[which])
        k = np.argmax(np.abs(want))
        print(which, name, got[k] / want[k] - 1)
        assert abs(got[k] / want[k] - 1) < 0.02


def test_pointwise_derivative_is_wrong_and_the_term_is_needed():
    """Without the kernel the jump gives nothing and the singular reaction the wrong sign."""
    rx, species, r = _table("jump, clipped", 0.01)
    got, want = compare(rx, species, r, maxwell)
    data, _ = inputs()
    t = build_species(data)
    e, w = _grid(_edges(rx, [r]))
    slopes = threshold.slopes(t, rx, PLAIN, _pairs(t, species, e), jnp.full(len(e), TEMP),
                              width=1e-20, order=0)[0]  # fmt: skip
    point = (w * maxwell(e)) @ np.asarray(slopes)[:, 0] * KT
    k = np.argmax(np.abs(want))
    assert abs(point[k]) < 1e-6 * abs(want[k]) and want[k] < 0 and abs(got[k] / want[k] - 1) < 0.01


def test_heat_as_the_cut():
    """``-heat > Ea``: the reaction jumps open at ``-heat``, which moves with the heat, while
    ``Ea`` only changes the power.  Criterion: 0.3 % for both."""
    rx, species, r = _table("power 0.5, two reactions", 0.1)
    rx = dataclasses.replace(rx, heat=rx.heat.at[r].add(-1.5 * KT))
    s = 1.5 - float(build_species(inputs()[0]).vss.omega[NO, O])
    law = functools.partial(maxwell, s=s)
    for by_heat in (True, False):
        got, want = compare(rx, species, r, law, by_heat=by_heat)
        print(by_heat, got, want)
        np.testing.assert_allclose(got, want, atol=3e-3 * np.abs(want).max())
        assert (want[1 if len(want) > 1 else 0] > 0) == by_heat


@pytest.mark.parametrize("shift", [0.0, 1.5])
def test_slope_in_the_energy(shift):
    """``integral of (dp/dE) h = - integral of p dh/dE`` for both reactions of NO + O, with the
    usual threshold and with ``-heat`` above ``Ea``.  Criterion: 0.3 %."""
    rx, species, r = _table("power 0.5, two reactions")
    rx = dataclasses.replace(rx, heat=rx.heat.at[r].add(-shift * KT))
    t = build_species(inputs()[0])
    ids = [i for i in range(rx.n_reactions) if i in (13, 15)]
    crossing = _crossings(t, rx, PLAIN, species, ids)
    bands = [max(float(rx.ea[i]), -float(rx.heat[i])) + threshold.WIDTH * KT for i in ids]
    e, w = _grid(_edges(rx, ids, [*crossing, *bands]))
    pairs = _pairs(t, species, e)
    law = functools.partial(maxwell, s=0.72)
    slope = law(e) * (0.72 / e - 1.0 / KT)
    want = -(w * slope) @ np.asarray(_chances(t, rx, PLAIN, pairs).total)
    got = (w * law(e)) @ np.asarray(
        threshold.energy_slopes(t, rx, PLAIN, pairs, jnp.full(len(e), TEMP))
    )
    print(got, want)
    np.testing.assert_allclose(got, want, atol=3e-3 * np.abs(want).max())
