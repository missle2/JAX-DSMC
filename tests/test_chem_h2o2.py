"""The H2/O2 mechanism (examples/chem/h2o2) in the JAX reacting step: tables, conservation,
``rounds`` against the reference scan."""

import dataclasses
import functools
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import test_chem_collide as box
import test_chem_rounds as agree

from jax_dsmc import sample, sort
from jax_dsmc.chem import collide, rounds
from jax_dsmc.chem import sparta_files as sf
from jax_dsmc.chem.energy import ChemStatic, check
from jax_dsmc.chem.tables import build_species
from jax_dsmc.validation import require_valid

DATA = Path(os.path.dirname(__file__)) / ".." / "examples" / "chem" / "h2o2"
NAMES = ("H2", "H", "O2", "O", "OH", "H2O", "HO2", "H2O2", "AR")
H2, H, O2, O, OH, H2O, HO2, H2O2, AR = range(9)
ATOMS = np.array([[2, 1, 0, 0, 1, 2, 1, 2, 0], [0, 0, 2, 1, 1, 1, 2, 2, 0], [0] * 8 + [1]])
MIX = [0.25, 0.1, 0.15, 0.1, 0.1, 0.1, 0.05, 0.05, 0.1]
CELLS, PER_CELL, A_MAX = 8, 100, 600
TEMP, DT, FNUM = 4000.0, 8e-12, 1.0e9  # 1e26 m^-3 (cells of 1e-15 m^3): recombination is frequent
CFG = ChemStatic(vibrate="discrete", recomb_boost=10.0, spare_rows=40)


def tables():
    species = sf.read_species(
        DATA / "h2o2.species", DATA / "h2o2.vss", NAMES, vib_path=DATA / "h2o2.vib"
    )
    return build_species(species), sf.read_reactions(DATA / "h2o2.tce", species)


def fast_recombination(rx):
    """Recombination 100 times faster, so that a few hundred collisions show it."""
    return dataclasses.replace(rx, a=rx.a * np.where(np.array(rx.kind) == "R", 100.0, 1.0))


def case(t):
    out = box.make(t, CFG, CELLS, PER_CELL, 800, A_MAX, MIX, temp=TEMP, dt=DT, fnum=FNUM)
    check(t, CFG)
    return out


def test_tables():
    t, rx = tables()
    assert [d // 2 for d in t.vibdof] == [1, 0, 1, 0, 1, 3, 3, 4, 0]
    np.testing.assert_allclose(t.vibtemp[H2O], [5261.10, 2294.26, 5403.74, 0.0])
    np.testing.assert_allclose(t.vibtemp[H2O2], [533.63, 1263.15, 1832.54, 2004.94])
    np.testing.assert_allclose(t.vibtemp[O2, 0], 2256.0)
    np.testing.assert_allclose(t.vibrel[H2O], [0.01, 0.01, 0.01, 0.0])
    kind = np.array(rx.kind)
    assert (rx.n_reactions, sorted(set(rx.kind))) == (105, ["D", "E", "R"])
    assert rx.max_per_pair > 3
    # third-body efficiencies: a line per special partner, one line for the rest
    named = {k: rx.formula[rx.recomb_of[H][H][k]] for k in range(9)}
    assert named[H2].endswith("H2 + H2") and named[H2O].endswith("H2 + H2O")
    assert named[AR].endswith("H2 + AR")
    assert named[O] == named[O2] == "H + H --> H2"
    for i, j in ((H, H), (O, O), (O, H), (H, OH), (H, O2), (OH, OH)):
        assert all(rx.recomb_of[i][j][k] >= 0 for k in range(9)), (i, j)
    assert (kind == "R").sum() >= 24
    # every heat is the difference of one set of formation energies
    change = np.zeros((rx.n_reactions, 9))
    for r, (reactants, products) in enumerate(zip(rx.reactants, rx.products, strict=True)):
        for s in reactants:
            change[r, s] += 1
        for s in [p for p in products if p >= 0]:
            change[r, s] -= 1
    e0 = np.linalg.lstsq(change, np.asarray(rx.heat), rcond=None)[0]
    assert np.abs(change @ e0 - np.asarray(rx.heat)).max() < 1e-5 * np.abs(rx.heat).max()


def totals(state, t):
    alive = np.asarray(state.alive)
    species = np.asarray(state.species)[alive]
    mass = np.asarray(t.vss.mass)[species]
    v = np.asarray(state.v)[alive]
    energy = 0.5 * np.sum(mass[:, None] * v**2)
    energy += np.sum(np.asarray(state.erot)[alive]) + np.sum(np.asarray(state.evib)[alive])
    return ATOMS[:, species].sum(1), energy


def test_conservation_and_every_kind():
    t, rx = tables()
    rx = fast_recombination(rx)
    state, cstate, grid, params, static = case(t)
    run = jax.jit(
        functools.partial(
            rounds.collide, static=static, cfg=CFG, chem=(t, rx), base_key=jax.random.key(3)
        )
    )
    atoms, energy = totals(state, t)
    start = energy
    done = np.zeros(rx.n_reactions)
    for k in range(20):
        table = sort.build_table(state, grid)
        state, cstate, diag = run(state, table, cstate, grid, t.vss, params, cell_temp=None, step=k)
        require_valid(diag)
        done += np.asarray(diag.chem["reactions"])
    atoms_after, energy_after = totals(state, t)
    assert np.array_equal(atoms, atoms_after)
    heat = float(np.sum(done * np.asarray(rx.heat)))
    # the file rounds the masses to 7 digits, so a reaction moves the energy by about 1e-7
    assert abs(energy_after - start - heat) < 1e-5 * start
    kind = np.array(rx.kind)
    counts = {k: int(done[kind == k].sum()) for k in "DER"}
    assert min(counts.values()) >= 10, counts
    # polyatomic levels stay consistent with the energies
    theta = np.asarray(t.vibtemp)[np.asarray(state.species)]
    levels = np.sum(np.asarray(state.vlevel) * theta, axis=1) * 1.380649e-23
    alive = np.asarray(state.alive)
    np.testing.assert_allclose(levels[alive], np.asarray(state.evib)[alive], rtol=1e-9, atol=1e-30)


def test_rounds_equals_scan():
    t, rx = tables()
    rx = fast_recombination(rx)
    state, cstate, grid, params, static = case(t)
    static = dataclasses.replace(static, A_max=A_MAX)
    table = sort.build_table(state, grid)
    temp = sample.cell_temperature(state, table, grid, t.vss)
    key = jax.random.key(11)
    out = []
    small = rounds.Lanes(1 << 9, 1 << 9, commit=1 << 5, born=1 << 9, reactions=3, shrink=(1, 4))
    for step in (collide.collide, functools.partial(rounds.collide, lanes=small)):
        run = jax.jit(functools.partial(step, static=static, cfg=CFG, capture=True))
        args = (state, table, cstate, grid, t.vss, params)
        out.append(run(*args, cell_temp=temp, step=2, base_key=key, chem=(t, rx)))
    assert int(np.sum(out[0][2].chem["reactions"])) > 10
    agree.compare(*out)
    assert jnp.all(out[0][0].alive == out[1][0].alive)
