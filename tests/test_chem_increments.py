"""The virtual-pair collision increment (chem/increments.py) against exact statements about the
forward: collision invariants, particle counts, and the mean change of one forward collision step."""

import dataclasses
import functools
import os
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_dsmc.chem import collide, energy, increments, value
from jax_dsmc.chem import sparta_files as sf
from jax_dsmc.chem.energy import ChemStatic, Internal
from jax_dsmc.chem.tables import build_species
from jax_dsmc.collide.vss import collision_rate
from jax_dsmc.constants import K_BOLTZ as KB
from jax_dsmc.sort import build_table
from jax_dsmc.state import CollideState, GridSpec, ParticleState, SimParams, SimStatic

DATA = Path(os.path.dirname(__file__)) / ".." / "examples" / "chem" / "data"
AIR = ("O2", "N2", "O", "N", "NO")
O2, N2, O, N, NO = range(5)
ATOMS = np.array([[2, 0], [0, 2], [1, 0], [0, 1], [1, 1]])
RECOMB = """
O + O --> O2 + N2
R A 1.0 0.0 8.0e-39 -0.5 8.197e-19

N + O --> NO + O2
R A 1.0 1.0e-20 5.0e-39 -0.4 1.043e-18

O2 + N --> NO + atom
R A 1.0 0.0 5e-39 -0.4 1e-19
"""
SIDE = 1.0e-5
PLAIN = ChemStatic(recomb_boost=2.0)
OTHER = ChemStatic(
    recomb_boost=2.0, partial_energy=False, vibrate="smooth",
    dissociation_scatter="two_stage", channel_choice="normalised",
)  # fmt: skip


@functools.lru_cache
def inputs(extra=RECOMB):
    """``(SpeciesData, ReactionData)`` of air; masses made additive in the atoms."""
    data = sf.read_species(DATA / "air.species", DATA / "air.vss", AIR)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "x.tce"
        path.write_text((DATA / "air.tce").read_text() + extra)
        rx = sf.read_reactions(path, data)
    mass = ATOMS @ np.asarray(data.mass)[[O, N]]
    return dataclasses.replace(data, mass=jnp.asarray(mass)), rx


def with_rates(rx, plain, recomb):
    return dataclasses.replace(rx, a=rx.a * np.where(np.array(rx.kind) == "R", recomb, plain))


def gas(key, t, cfg, species, temp, length=SIDE):
    """Equilibrium :class:`value.Points` of the given species."""
    species = jnp.asarray(species, jnp.int32)
    n, k = species.shape[0], jax.random.split(key, 3)
    v = jax.random.normal(k[0], (n, 3)) * jnp.sqrt(KB * temp / t.vss.mass[species])[:, None]
    u = jax.random.uniform(k[1], (n, energy.n_uniforms_sample(t, cfg)))
    inner = energy.sample_internal(t, cfg, species, temp, u)
    x = jax.random.uniform(k[2], (n, 2)) * length
    return value.Points(jnp.zeros(n, jnp.int32), species, x, v, inner, jnp.zeros((n, 3)))


def random_pairs(t, cfg, n, seed=0, species=None, density=1.0e25, temp=15000.0):
    keys = jax.random.split(jax.random.key(seed), 4)
    if species is None:
        species = jax.random.randint(keys[3], (3, n), 0, t.n_species)
    points = [gas(k, t, cfg, s, temp) for k, s in zip(keys, species, strict=False)]
    return increments.Pairs(*points, jnp.full(n, density))


def mean(blocks):
    blocks = np.asarray(blocks)
    return blocks.mean(axis=0), blocks.std(axis=0, ddof=1) / np.sqrt(len(blocks))


# --- exact statements -------------------------------------------------------


def _invariant(data, rx, r):
    """An invariant of reaction ``r`` alone: its heat shared out through the formation energies."""
    left = np.zeros(5)
    for s in rx.reactants[r]:
        left[s] += 1
    for s in rx.products[r]:
        left[s] -= 1 if s >= 0 else 0
    h = np.linalg.lstsq(left[None], np.asarray(rx.heat)[r : r + 1], rcond=None)[0]
    rng = np.random.default_rng(r)
    return value.Invariant(
        mass=data.mass, mu=jnp.asarray(ATOMS @ rng.normal(size=(2, 2))),
        b=jnp.asarray(rng.normal(size=(3, 2)) * 1e22), c=jnp.asarray(rng.normal(size=2) * 1e18),
        h=jnp.asarray(h),
    )  # fmt: skip


@pytest.mark.parametrize("cfg", [PLAIN, OTHER], ids=["partial", "all energy, two stage"])
def test_invariants_have_no_increment(cfg):
    """Criterion: below 1e-10 of the values, for each reaction alone, as reactant and third body.
    (``O2 + N -> NO`` of the test mechanism loses an atom, so it has none and is left out.)"""
    data, rx = inputs()
    t = build_species(data)
    run = jax.jit(increments.increment, static_argnums=3)
    n, seen = 2000, 0
    for r, (i, j) in enumerate(rx.reactants[:-1]):
        third = {0: N2, 1: O2, 2: O}.get(r - rx.n_reactions + 3, N)
        species = np.stack([np.full(n, i), np.full(n, j), np.full(n, third)])
        pairs = random_pairs(t, cfg, n, seed=r, species=jnp.asarray(species))
        alone = dataclasses.replace(
            rx, a=jnp.where(jnp.arange(rx.n_reactions) == r, 1e3 * rx.a, 1e-200 * rx.a)
        )
        u = increments.uniforms(jax.random.key(r), n, t, rx, cfg)
        field = _invariant(data, rx, r)
        out = run(field, t, alone, cfg, pairs, u)
        size = float(jnp.max(jnp.abs(field.value(pairs.one))))
        worst = max(float(jnp.max(jnp.abs(a))) for a in out)
        assert worst < 1e-10 * size, (rx.formula[r], worst, size)
        chance = increments.chances(t, alone, cfg, increments.ordered(pairs, u))
        seen += float(jnp.max(chance.total)) > 1e-3
    assert seen == rx.n_reactions - 1


def test_value_one_counts_particles():
    """``lambda = 1`` for every species: the increment is the mean change of the particle number,
    plus the dissociation probability, minus the recombination probability."""
    data, rx = inputs()
    t, n = build_species(data), 20000
    rx = with_rates(rx, 1.0, 0.05)
    zero = jnp.zeros((3, 1))
    one = value.Invariant(data.mass, jnp.ones((5, 1)), zero, jnp.zeros(1), jnp.zeros(5))
    pairs = random_pairs(t, PLAIN, n)
    u = increments.uniforms(jax.random.key(1), n, t, rx, PLAIN)
    u = u._replace(order=jnp.ones(n))
    out = increments.increment(one, t, rx, PLAIN, pairs, u)
    p = increments.chances(t, rx, PLAIN, pairs)
    listed = np.asarray(rx.pair_array())[
        np.asarray(pairs.one.species), np.asarray(pairs.two.species)
    ]
    change = np.array([{"D": 1.0, "E": 0.0, "R": -1.0}[k] for k in rx.kind])[listed]
    want = np.asarray(p.total) * change * (listed >= 0)
    drawn = np.asarray(out.two + out.three)[:, 0]
    # one reaction is drawn per row, so compare means
    m, e = mean((drawn - want.sum(axis=1)).reshape(50, -1).mean(axis=1))
    assert abs(m) < 3 * e and e < 0.05 * np.abs(want.sum(axis=1)).mean()
    single = (np.asarray(p.two + jnp.abs(p.three)) > 0).sum(axis=1) <= 1
    np.testing.assert_allclose(drawn[single], want.sum(axis=1)[single], atol=1e-12)


def test_density_slope():
    """``density = three`` while unclipped, and the derivative of ``three`` when clipped."""
    data, rx = inputs()
    t, n = build_species(data), 4000
    # normalised: a recombination displaces the pair's other reactions wherever it is listed
    cfg = dataclasses.replace(PLAIN, channel_choice="normalised")
    pairs = random_pairs(t, cfg, n)
    p = increments.chances(t, with_rates(rx, 1e-6, 1e-4), cfg, pairs)
    assert float(jnp.max(jnp.abs(p.three))) > 0
    np.testing.assert_allclose(p.density, p.three, rtol=1e-10)
    strong = with_rates(rx, 10.0, 0.3)
    h = 1e-6
    ends = [increments.chances(t, strong, cfg, pairs._replace(density=pairs.density * (1 + s)))
            for s in (h, -h)]  # fmt: skip
    p = increments.chances(t, strong, cfg, pairs)
    slope = np.asarray((ends[0].three - ends[1].three) / (2 * h))
    assert float(np.mean(np.asarray(p.density) == 0)) < 1 and np.any(np.asarray(p.three) < 0)
    # a few rows change branch inside the step
    assert np.mean(np.abs(slope - np.asarray(p.density)) > 1e-6) < 1e-3
    assert np.max(np.abs(np.asarray(p.density - p.three))) > 0.1


def test_missing_particles_and_known_values():
    data, rx = inputs()
    t, n = build_species(data), 500
    pairs = random_pairs(t, OTHER, n)
    gone = jnp.arange(n) % 3 == 0
    two = pairs.two._replace(species=jnp.where(gone, -1, pairs.two.species))
    pairs = pairs._replace(two=two)
    field = value.smooth_field(jax.random.key(3), data.mass, 15000.0, 2, SIDE, columns=2)
    u = increments.uniforms(jax.random.key(1), n, t, rx, OTHER)
    out = increments.increment(field, t, rx, OTHER, pairs, u)
    assert all((np.asarray(a)[gone] == 0).all() and np.isfinite(np.asarray(a)).all() for a in out)
    own = [field.value(p) for p in (pairs.one, pairs.two, pairs.third)]
    again = increments.increment(field, t, rx, OTHER, pairs, u, own=own)
    for a, b in zip(out, again, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12)


# --- the forward's own step --------------------------------------------------


def _copies(points, cells):
    """``cells`` cells that all hold the same particles, and one dead slot per cell."""
    n, spare = points.species.shape[0], cells

    def tile(a):
        full = jnp.tile(a, (cells,) + (1,) * (a.ndim - 1))
        return jnp.concatenate([full, jnp.zeros((spare, *a.shape[1:]), a.dtype)])

    x = tile(jnp.concatenate([points.x, jnp.full((n, 1), 0.5 * SIDE)], axis=1))
    x = x.at[: n * cells, 0].add(jnp.repeat(jnp.arange(cells), n) * SIDE)
    alive = jnp.arange(x.shape[0]) < n * cells
    inner = jax.tree.map(tile, points.internal)._asdict()
    return ParticleState(
        x=x, v=tile(points.v), species=tile(points.species), alive=alive,
        logh_acc=jnp.zeros(x.shape[0]), **inner,
    )  # fmt: skip


def _cell_values(field, state, cells):
    cell = jnp.clip(jnp.floor(state.x[:, 0] / SIDE).astype(jnp.int32), 0, cells - 1)
    x = state.x[:, :2].at[:, 0].add(-cell * SIDE)
    species = jnp.where(state.alive, state.species, -1)
    inner = Internal(state.erot, state.evib, state.vlevel)
    out = field.value(value.Points(cell, species, x, state.v, inner, jnp.zeros_like(state.v)))
    return jnp.zeros((cells, out.shape[1])).at[cell].add(out)


@functools.partial(jax.jit, static_argnames=("cfg", "cells"))
def _forward_change(key, points, field, t, rx, cfg, cells):
    """``(mean change of the cells' total value in 20 blocks, majorant)`` of one attempt per cell."""
    state = _copies(points, cells)
    grid = GridSpec(lo=jnp.zeros(3), hi=SIDE * jnp.array([1.0 * cells, 1.0, 1.0]), n=(cells, 1, 1))
    size = state.alive.shape[0]
    static = SimStatic(N=size, D=3, S=5, G=1, A_max=1, K_bounce=3, n_steps=1)
    params = SimParams(dt=jnp.float64(1e-3), fnum=jnp.full(cells, 1e8), epsilon=jnp.float64(0.0))
    zero = jnp.zeros((cells, 1, 1))
    after, _, _, _, sigma = collide.collide(
        state, build_table(state, grid), CollideState(zero, zero), grid, t.vss, params=params,
        static=static, cell_temp=jnp.ones(cells), step=0, base_key=key, chem=(t, rx), cfg=cfg,
        capture=True,
    )  # fmt: skip
    change = _cell_values(field, after, cells) - _cell_values(field, state, cells)
    return change.reshape(20, -1, change.shape[1]).mean(axis=1), sigma[0]


@functools.partial(jax.jit, static_argnames="cfg")
def _predicted(key, points, field, t, rx, cfg, sigma, floor):
    """Blocks of ``(two, three)`` averaged over ordered pairs and third bodies of the cell."""
    n = points.species.shape[0]
    ids = np.array([(i, j, k) for i in range(n) for j in range(n) for k in range(n)
                    if len({i, j, k}) == 3])  # fmt: skip
    ids = jnp.asarray(np.tile(ids, (4000, 1)))
    who = [jax.tree.map(functools.partial(collide._fill, idx=ids[:, k]), points) for k in range(3)]
    pairs = increments.Pairs(*who, jnp.full(len(ids), n * 1e8 / SIDE**3))
    u = increments.uniforms(key, len(ids), t, rx, cfg)
    out = increments.increment(field, t, rx, cfg, pairs, u, floor=floor)
    q = collision_rate(who[0].v, who[1].v, who[0].species, who[1].species, t.vss) / sigma
    return [(q[:, None] * a).reshape(20, -1, a.shape[1]).mean(axis=1) for a in out[:2]]


FORWARD = {
    "partial": (PLAIN, 1.0, 1.0, None),
    "clipped": (PLAIN, 100.0, 1000.0, None),
    "recombination": (PLAIN, 1.0, 1000.0, None),
    "other options, clipped": (OTHER, 30.0, 30.0, None),
    "levels": (dataclasses.replace(OTHER, vibrate="discrete"), 10.0, 3.0, None),
    "raised exchange": (dataclasses.replace(PLAIN, vibrate="smooth"), 1.0, 1.0, 0.2),
    "tally only": (dataclasses.replace(PLAIN, tally_only=True), 10.0, 3.0, None),
}


@pytest.mark.parametrize("name", FORWARD)
def test_increment_is_the_mean_change_of_a_forward_step(name):
    """One attempt in a cell of four particles: ``E[sum after - sum before]`` equals the average
    of ``q / Sigma (two + three)`` over pairs and third bodies.  Criterion: 3 random fields within
    3.5 s.e., s.e. at most 5 % of the largest; and the third-body part must be needed."""
    cfg, plain, recomb, floor = FORWARD[name]
    data, rx = inputs()
    t, rx = build_species(data), with_rates(rx, plain, recomb)
    points = gas(jax.random.key(len(name)), t, cfg, [O2, N, NO, O], 15000.0)
    field = value.smooth_field(jax.random.key(2), data.mass, 15000.0, 2, SIDE, columns=3)
    blocks = [_forward_change(jax.random.key(s), points, field, t, rx, cfg, 5000)
              for s in range(16)]  # fmt: skip
    got, err = mean(np.concatenate([np.asarray(b[0]) for b in blocks]))
    two, three = (
        np.concatenate(p)
        for p in zip(*[_predicted(jax.random.key(50 + s), points, field, t, rx, cfg,
                                  blocks[0][1], floor) for s in range(4)], strict=True)
    )  # fmt: skip
    want, err2 = mean(two + three)
    s = np.hypot(err, err2)
    print(name, got, want, (got - want) / s, s / np.abs(want).max(), three.mean(axis=0))
    assert np.all(np.abs(got - want) < 3.5 * s) and s.max() < 0.05 * np.abs(want).max()
    if name == "recombination":
        assert np.any(np.abs(got - two.mean(axis=0)) > 6 * s)
    if name == "tally only":
        assert np.all(three == 0)


def test_parts_add_up():
    data, rx = inputs()
    t, n = build_species(data), 1000
    pairs = random_pairs(t, PLAIN, n)
    field = value.smooth_field(jax.random.key(3), data.mass, 15000.0, 2, SIDE, columns=2)
    u = increments.uniforms(jax.random.key(1), n, t, rx, PLAIN)
    run = functools.partial(increments.increment, field, t, rx, PLAIN, pairs, u)
    whole, elastic, reacting = run(), run(parts="elastic"), run(parts="reactions")
    for a, b, c in zip(whole, elastic, reacting, strict=True):
        np.testing.assert_allclose(b + c, a, atol=1e-12)
    assert np.abs(np.asarray(reacting.two)).max() > 0.01


def test_focus_keeps_the_mean():
    """Averaged over a fine grid of its uniform, the drawn candidate's value times the factor is
    the plain mean over the candidates."""
    rate = jnp.asarray([[0.0, 2.0, 0.5, 0.0, 1.0]])
    values = np.array([0.0, 3.0, -1.0, 0.0, 7.0])  # zero where the rate is
    n = 70000
    u = (jnp.arange(n) + 0.5) / n
    k, factor = increments.focus(jnp.broadcast_to(rate, (n, 5)), u)
    assert abs(np.mean(np.asarray(factor) * values[np.asarray(k)]) - values.mean()) < 1e-3
    assert np.all(np.asarray(increments.focus(jnp.zeros((3, 4)), jnp.ones(3) * 0.5)[1]) == 0)
