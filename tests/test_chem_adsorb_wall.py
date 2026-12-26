"""The adsorbing wall as a wall model (docs/CHEM.md, F6): balances, lag, emission, the tracker."""

import json
import os
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from examples.chem import adsorb_case as case_mod
from jax_dsmc.chem import adsorb as ads
from jax_dsmc.chem import adsorb_wall, track
from jax_dsmc.chem.energy import ChemStatic, Internal
from jax_dsmc.mesh import surface as mesh_surface

NAMES = ("O", "CO", "CO2", "O2", "C")
ADSORBED = ("O", "CO")
# atoms (C, O) of each species, gas, adsorbed or bulk
ATOMS = {"O": (0, 1), "CO": (1, 1), "CO2": (1, 2), "O2": (0, 2), "C": (1, 0)}
TABLE = np.array([ATOMS[n] for n in NAMES])
ADSORBED_TABLE = np.array([ATOMS[n] for n in ADSORBED])
GS = os.path.join(case_mod.DATA, "sample-GS_2.surf")
# the reaction types of SPARTA's sample-PS_2.surf, with rates that suit a few hundred adsorbates
PS_FILE = """
O(s) --> O(g)
DS A 200.0 0 0
td 300.0
CO(s) --> CO(g)
DS A 300.0 0 0
td 300.0
2O(s) + C(b) --> CO2(g)
LH2 A 10.0 0 0
td 300.0
O(s) + C(b) --> CO(s)
LH4 A 100.0 0 0
C(b) --> C(g)
SB A 1e4 0 0
td 300.0
"""
PS = os.path.join(tempfile.mkdtemp(), "ps.surf")
with open(PS, "w") as fh:
    fh.write(PS_FILE)
DT = 1e-4
FACES = 4  # box faces of a 2-D run come before the elements in the surface ids
E = 6


def body():
    return mesh_surface.circle(1.0, E)


def wall(gs=GS, ps=PS, *, nsync=1, count0=400, flight="full", max_births=4096):
    """Few sites, so coverage matters: capacity about 1000 particles per element."""
    data, table = case_mod.species(NAMES)
    count = jnp.full((E, len(ADSORBED)), count0, jnp.int32)
    return adsorb_wall.make_wall(
        data, table, body(), ADSORBED, gs=gs, ps=ps, fnum=1e-3, max_cover=1.0, temp=1000.0,
        nsync=nsync, surface_model=ads.CLL, surface_coeff=case_mod.CLL, dt=DT,
        cfg=ChemStatic(rotate="no"), count0=count, max_births=max_births, flight=flight,
    )  # fmt: skip


def hits(model, params, seed, n=600):
    """Random particles of every species falling onto the elements; a tenth of the rows off."""
    rng = np.random.default_rng(seed)
    element = rng.integers(0, E, n)
    normal = np.asarray(params.normals)[element]
    normal = np.pad(normal, ((0, 0), (0, 1)))
    v = 500.0 * rng.normal(size=(n, 3))
    v -= (np.abs(np.sum(v * normal, axis=1)) + np.sum(v * normal, axis=1))[:, None] * normal
    corner = np.asarray(params.corners)[element]
    x = corner[:, 0] + rng.random((n, 1)) * (corner[:, 1] - corner[:, 0])
    zero = jnp.zeros(n)
    return track.Hits(
        jnp.asarray(rng.random(n) > 0.1),
        jnp.asarray(element + FACES, jnp.int32),
        jnp.asarray(rng.integers(0, len(NAMES), n), jnp.int32),
        jnp.asarray(v),
        Internal(zero, zero),
        jnp.asarray(normal),
        jnp.asarray(x),
        jnp.full(n, 0.5 * DT),
        jnp.arange(n, dtype=jnp.int32),
        jnp.asarray(rng.random((n, model.n_uniforms))),
    )


def gas_atoms(species):
    s = np.asarray(species)
    return TABLE[s[s >= 0]].sum(axis=0)


def adsorbed_atoms(wstate):
    return ADSORBED_TABLE.T @ np.asarray(wstate.coverage.count + wstate.coverage.delta).sum(0)


def made_by_formulas(params, wstate):
    """What the reactions so far add to gas plus adsorbed atoms, from their formulas.

    Not zero: the bulk ``(b)`` is not counted, and several of SPARTA's sample reactions make a
    carbon atom that no term provides (``O(g) --> CO(s)``).
    """
    out = np.zeros(2, int)
    for rx, events in ((params.gs, wstate.gs_events), (params.ps, wstate.ps_events)):
        for r, n in enumerate(np.asarray(events)):
            for sign, side in ((-1, rx.reactants[r]), (1, rx.products[r])):
                for term in side:
                    if term.state != "b" and term.consumed:
                        out = out + sign * term.count * n * TABLE[term.species]
    return out


def test_atoms_and_sites_balance_over_several_steps():
    """Gas in and out, the adsorbed counts and the reaction tallies agree."""
    model, params = wall()
    wstate = model.start(params, FACES + E)
    initial = adsorbed_atoms(wstate)
    gas = np.zeros(2, int)  # released minus absorbed
    released = 0
    for step in range(4):
        h = hits(model, params, step)
        wstate, result = model.hit(params, wstate, h)
        on = np.asarray(h.on)
        gas -= gas_atoms(np.where(on, np.asarray(h.species), -1))
        gas += sum(gas_atoms(np.where(on, o.species, -1)) for o in (result.out_i, result.out_j))
        wstate, births = model.finish(params, wstate, step, jax.random.key(step))
        gas += gas_atoms(births.out.species)
        released += int(np.sum(np.asarray(births.out.species) >= 0))
        change = gas + adsorbed_atoms(wstate) - initial
        np.testing.assert_array_equal(change, made_by_formulas(params, wstate))
    assert released > 0 and int(wstate.gs_events.sum()) > 0 and int(wstate.ps_events.sum()) > 0
    assert int(wstate.invented) == 0 and int(wstate.births_lost) == 0
    assert np.all(np.asarray(wstate.coverage.delta) == 0)


def test_probabilities_see_the_counts_of_the_last_sync():
    model, params = wall(ps=None, nsync=3)
    wstate = model.start(params, FACES + E)
    start = np.asarray(wstate.coverage.count)
    for step in range(3):
        h = hits(model, params, step)
        wstate, _ = model.hit(params, wstate, h)
        assert np.any(np.asarray(wstate.coverage.delta) != 0)
        pending = np.asarray(wstate.coverage.count + wstate.coverage.delta)
        wstate, births = model.finish(params, wstate, step, jax.random.key(step))
        assert births is None
        want = start if step < 2 else np.maximum(pending, 0)  # ntimestep = step + 1 = 3 syncs
        np.testing.assert_array_equal(np.asarray(wstate.coverage.count), want)


@pytest.mark.parametrize("flight", ["full", "sampled"])
def test_desorbed_particles_start_on_their_element(flight):
    model, params = wall(gs=None, flight=flight)
    wstate = model.start(params, FACES + E)
    for step in range(3):
        wstate, births = model.finish(params, wstate, step, jax.random.key(step))
    on = np.asarray(births.out.species) >= 0
    assert on.sum() > 20 and int(wstate.births_lost) == 0
    x, v, left = (np.asarray(q)[on] for q in (births.x, births.out.v, births.left))
    normal = np.asarray(births.normal)[on]
    # on a chord of the hexagon: distance from the centre along its normal
    np.testing.assert_allclose(np.sum(x * normal[:, :2], axis=1), np.cos(np.pi / E), rtol=1e-12)
    assert np.all(np.sum(x * x, axis=1) <= 1.0 + 1e-12)
    assert np.all(np.sum(v * normal, axis=1) > 0.0)
    if flight == "full":
        np.testing.assert_array_equal(left, DT)
    else:
        assert np.all((left >= 0.0) & (left < DT)) and abs(left.mean() - DT / 2) < 0.1 * DT
    assert np.all(np.asarray(births.element)[on] == FACES + E)  # not in the flux tally


def test_desorbed_beyond_the_rows_are_counted():
    model, params = wall(gs=None, max_births=4)
    wstate = model.start(params, FACES + E)
    for step in range(3):
        wstate, births = model.finish(params, wstate, step, jax.random.key(step))
    assert int(wstate.births_lost) > 0


def test_row_order_does_not_matter_and_seeds_repeat():
    model, params = wall()
    wstate = model.start(params, FACES + E)
    h = hits(model, params, 5)
    order = np.random.default_rng(0).permutation(h.on.shape[0])
    a, out_a = model.hit(params, wstate, h)
    b, out_b = model.hit(params, wstate, jax.tree.map(lambda q: q[order], h))
    jax.tree.map(np.testing.assert_array_equal, a, b)
    np.testing.assert_array_equal(out_a.out_i.species[order], out_b.out_i.species)
    np.testing.assert_allclose(out_a.out_i.v[order], out_b.out_i.v, rtol=1e-14)
    first = model.finish(params, a, 0, jax.random.key(3))
    again = model.finish(params, a, 0, jax.random.key(3))
    jax.tree.map(np.testing.assert_array_equal, first, again)


def test_closed_form_surface_reactions_match_the_event_loop():
    """:func:`adsorb.ps_counts` against SPARTA's loop (:func:`adsorb.ps_react`)."""
    _, params = wall()
    elements, trips = 4000, 600
    count = jnp.tile(jnp.array([[300, 40]], jnp.int32), (elements, 1))
    sites = ads.Sites(
        jnp.ones(elements), jnp.float64(1.0), jnp.float64(1000.0), jnp.float64(1e-3), 1
    )  # fmt: skip
    clock = jnp.full((elements, params.ps.n_reactions), 2e-5)
    cover = ads.Coverage(count, jnp.zeros_like(count), clock)
    u = jax.random.uniform(jax.random.key(1), (trips, elements, 2), jnp.float64)
    loop, reactions, left = ads.ps_react(params.ps, sites, cover, DT, u)
    closed, n = ads.ps_counts(params.ps, sites, cover, DT, jax.random.key(2))
    assert np.all(np.asarray(left) == 0)
    by_loop = np.stack(
        [np.sum(np.asarray(reactions) == r, axis=0) for r in range(params.ps.n_reactions)], 1
    )
    assert by_loop.sum() > 10 * elements
    for a, b in ((by_loop, n), (loop.clock, closed.clock), (loop.delta, closed.delta)):
        x, y = np.asarray(a, float), np.asarray(b, float)
        sem = np.sqrt((x.var(0) + y.var(0)) / elements)
        assert np.all(np.abs(x.mean(0) - y.mean(0)) <= 4.0 * sem + 1e-12)


def test_tracked_circle_balances_and_keeps_particles_outside():
    """The deck through ``track`` and ``simulate.run``: particles, counters, the tally."""
    case = case_mod.build("circle_gs_ps", scale=50.0)
    step = case_mod.stepper(case)
    out = case_mod.run_seed(case, step, 3, 200)
    again = case_mod.run_seed(case, step, 3, 200)
    jax.tree.map(np.testing.assert_array_equal, out, again)
    assert out.counts[9].sum() == 200  # the first emission, fnum times 50
    assert out.reactions[-1].sum() > 0 and out.flux[:, 0].sum() > 0


def test_reference_has_every_case_and_every_excluded_checkpoint():
    with open(case_mod.REFERENCE) as fh:
        ref = json.load(fh)
    assert set(case_mod.CASES) == set(ref)
    for name, block, key in case_mod.EXCLUDED:
        assert key in ref[name][block]
