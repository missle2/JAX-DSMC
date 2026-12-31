"""Inert mixtures (docs/CHEM.md, F1): collision rates per species pair, conservation, the
per-species inflow, species mass in moments and at walls, the replacement collision hook."""

from __future__ import annotations

import dataclasses
import functools
import math
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jax_dsmc import (  # noqa: E402
    decomp,
    ensemble_device,
    inflow,
    initialize,
    output,
    sample,
    simulate,
    sort,
)
from jax_dsmc.adjoint import trajectory_surrogate  # noqa: E402
from jax_dsmc.boundary import BC, Faces, WallParams, apply_faces  # noqa: E402
from jax_dsmc.chem import sparta_files  # noqa: E402
from jax_dsmc.chem.tables import build_species  # noqa: E402
from jax_dsmc.collide import ntc, species_params  # noqa: E402
from jax_dsmc.collide.vss import scatter  # noqa: E402
from jax_dsmc.constants import K_BOLTZ  # noqa: E402
from jax_dsmc.mesh import cut  # noqa: E402
from jax_dsmc.mesh.types import AnalyticBody  # noqa: E402
from jax_dsmc.state import FlowParams, GridSpec, ParticleState, SimParams, SimStatic  # noqa: E402
from jax_dsmc.validation import require_valid, validate_inputs  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "examples", "chem", "data")
AIR = ("N2", "O2", "NO", "N", "O")
FRACTION = (0.54, 0.26, 0.12, 0.06, 0.02)
NRHO, TEMP = 1.0e20, 1000.0


@functools.cache
def air():
    files = [os.path.join(DATA, f"air.{kind}") for kind in ("species", "vss")]
    return build_species(sparta_files.read_species(*files, AIR)).vss


def helium_argon(twin=False):
    """A light and a heavy species; ``twin``: argon twice."""
    a = jnp.array([[4.11e-10, 0.81, 1.4, 66.3e-27]] * 2)
    b = a if twin else a.at[0].set(jnp.array([2.30e-10, 0.66, 1.26, 6.65e-27]))
    diam, omega, alpha = (0.5 * (b[:, None, k] + b[None, :, k]) for k in range(3))
    return species_params(b[:, 3], diam, omega, jnp.full((2, 2), 273.0), alpha)


def rate_coefficient(sp, temp):
    """``<sigma_T g>`` of each pair at equilibrium, ``f64[S, S]`` (Bird 4.74 and 4.78):
    ``2 sqrt(pi) d^2 (T / T_ref)^(1 - omega) sqrt(2 k T_ref / m_r)``."""
    d, w, tref, mr = (np.asarray(a) for a in (sp.diam, sp.omega, sp.tref, sp.mr))
    speed = np.sqrt(2.0 * K_BOLTZ * tref / mr)
    return 2.0 * math.sqrt(math.pi) * d**2 * (temp / tref) ** (1.0 - w) * speed


def maxwellian(key, species, mass, temp):
    z = jax.random.normal(key, (species.shape[0], 3), dtype=jnp.float64)
    return z * jnp.sqrt(K_BOLTZ * temp / mass[species])[:, None]


# --- collision rates ----------------------------------------------------------


def _pair_counts(state, cstate, step0, run, n_species):
    """Accepted collisions per ordered species pair over one block of steps."""
    (state, cstate), (_, diag, rec) = run(state, cstate, step0=step0)
    p = rec.pairs
    accepted = (p.accept & (p.pi < state.x.shape[0])).astype(jnp.int32)
    key = (p.isp * n_species + p.jsp).reshape(-1)
    counts = jax.ops.segment_sum(accepted.reshape(-1), key, num_segments=n_species**2)
    return state, cstate, diag, counts.reshape(n_species, n_species)


@pytest.mark.parametrize(("per_cell", "steps"), [(20, 600), (2, 600)])
def test_pair_collision_rates_match_theory(per_cell, steps):
    """Five species with one majorant for all pairs, a 2 % trace species included.  The box is
    periodic, so the cells' occupancies are those of independent uniform particles and the
    expected number of (p, q) pairs in a cell is ``N_p N_q / C^2`` exactly."""
    sp, n_part, n_species, block = air(), 20000, len(AIR), 20
    cells = n_part // per_cell
    numbers = np.round(np.array(FRACTION) * n_part).astype(int)
    species = jnp.asarray(np.repeat(np.arange(n_species), numbers), jnp.int32)
    grid = GridSpec(jnp.zeros(1), jnp.array([1.0e-3 * cells]), (cells,))
    fnum = NRHO * 1.0e-3 / per_cell
    k = rate_coefficient(sp, TEMP)
    x = np.array(FRACTION)
    dt = 0.1 / (NRHO * x @ k @ x)  # 0.1 collisions per particle per step
    params = SimParams(jnp.float64(dt), jnp.full(cells, fnum), jnp.float64(0.0))
    static = SimStatic(n_part, 1, n_species, 1, 96 if per_cell > 2 else 24, 1, block)
    k_x, k_v, base = jax.random.split(jax.random.key(11), 3)
    pos = jax.random.uniform(k_x, (n_part, 1), dtype=jnp.float64) * grid.hi
    v = maxwellian(k_v, species, sp.mass, TEMP)
    state = ParticleState(pos, v, species, jnp.ones(n_part, bool), jnp.zeros(n_part))
    flow = FlowParams(jnp.float64(NRHO), jnp.float64(TEMP), jnp.zeros(3), jnp.array(x))
    cstate = initialize.initial_collide_state(flow, grid, sp, static)
    run = functools.partial(
        simulate.run,
        grid=grid,
        sp=sp,
        params=params,
        static=static,
        base_key=base,
        emit_moments="none",
        capture=True,
    )
    advance = jax.jit(functools.partial(_pair_counts, run=run, n_species=n_species))
    total = np.zeros((n_species, n_species))
    for b in range(steps // block):
        state, cstate, diag, counts = advance(state, cstate, b * block)
        require_valid(diag)
        total += np.asarray(counts)
    # the realised temperature is conserved: 3 N k T / 2 is the box's (momentum-free) energy
    momentum = np.asarray(jnp.sum(sp.mass[species][:, None] * state.v, axis=0))
    mass = float(jnp.sum(sp.mass[species]))
    energy = float(jnp.sum(sp.mass[species] * jnp.sum(state.v**2, axis=1)))
    temp = (energy - momentum @ momentum / mass) / (3.0 * K_BOLTZ * (n_part - 1))
    pairs = np.outer(numbers, numbers) - np.diag(numbers)
    ordered = pairs / 2.0 * rate_coefficient(sp, temp) * fnum * dt / 1.0e-3 / cells * steps
    i, j = np.triu_indices(n_species)
    got = (total + total.T)[i, j] / (1 + (i == j))
    want = (ordered + ordered.T)[i, j] / (1 + (i == j))
    z = (got - want) / np.sqrt(want)
    table = [
        f"{AIR[a]}-{AIR[b]} {g:.0f} {w:.1f}" for a, b, g, w in zip(i, j, got, want, strict=True)
    ]
    print(f"\nper cell {per_cell}: pair, counted, theory:", *table, sep="\n  ")
    assert want.min() > 100, "the trace pair needs enough events to test"
    assert np.all(np.abs(z) < 4.0), dict(zip(table, z.round(2), strict=True))
    assert abs(got.sum() / want.sum() - 1.0) < 0.005


def test_majorant_covers_the_pairs_present_only():
    """Cell 0 holds only argon, cell 1 both, cell 2 one of each, cell 3 one particle."""
    sp = helium_argon()
    cell = jnp.array([0, 0, 1, 1, 1, 2, 2, 3])
    species = jnp.array([1, 1, 0, 0, 1, 0, 1, 0], jnp.int32)
    x = (cell[:, None] + 0.5) / 4.0
    state = ParticleState(x, jnp.zeros((8, 3)), species, jnp.ones(8, bool), jnp.zeros(8))
    table = sort.build_table(state, GridSpec(jnp.zeros(1), jnp.ones(1), (4,)))
    assert ntc.species_counts(species, table, 2).tolist() == [[0, 2], [2, 1], [1, 1], [1, 0]]
    got = ntc.mixture_majorant(species, table, sp, jnp.full(4, TEMP))
    pair = np.array(
        [
            [
                float(ntc.thermal_majorant(TEMP, sp.omega[a, b], sp.tref[a, b], sp.mr[a, b], q))
                for b, q in enumerate(sp.prefactor[a])
            ]
            for a in range(2)
        ]
    )
    want = [pair[1, 1], pair.max(), pair[0, 1], pair.max()]
    np.testing.assert_allclose(got, want, rtol=1e-13)


# --- conservation -------------------------------------------------------------


def test_collisions_conserve_momentum_and_energy():
    sp, n = air(), 3000
    species = jax.random.randint(jax.random.key(0), (n,), 0, 5, dtype=jnp.int32)
    v = maxwellian(jax.random.key(1), species, sp.mass, TEMP) + jnp.array([900.0, -200.0, 50.0])
    grid = GridSpec(jnp.zeros(1), jnp.ones(1), (30,))
    pos = jax.random.uniform(jax.random.key(2), (n, 1), dtype=jnp.float64)
    state = ParticleState(pos, v, species, jnp.ones(n, bool), jnp.zeros(n))
    static = SimStatic(n, 1, 5, 1, 400, 1, 5)
    params = SimParams(jnp.float64(2.0e-5), jnp.full(30, NRHO / n), jnp.float64(0.0))
    flow = FlowParams(jnp.float64(NRHO), jnp.float64(TEMP), jnp.zeros(3))
    cstate = initialize.initial_collide_state(flow, grid, sp, static)
    (out, _), (_, diag, rec) = simulate.run(
        state, cstate, grid, sp, params, static, jax.random.key(3), collide_only=True, capture=True
    )
    require_valid(diag)
    assert int(jnp.sum(rec.pairs.accept)) > n  # most particles collided
    m = sp.mass[species][:, None]
    scale = float(jnp.sum(m * jnp.abs(v)))
    drift = np.asarray(jnp.sum(m * (out.v - v), axis=0)) / scale
    assert np.abs(drift).max() < 1e-13
    energy = [float(jnp.sum(m * s**2)) for s in (v, out.v)]
    assert energy[1] == pytest.approx(energy[0], rel=1e-13)
    assert np.array_equal(out.species, species)
    # the record rebuilds the post-collision state, and a compact one carries the species
    np.testing.assert_array_equal(simulate.post_collision_v(rec)[-1], out.v)
    lean = simulate.lean_record(rec, capacity=4000)
    np.testing.assert_array_equal(simulate.post_collision_v(lean)[-1], out.v)
    used = np.asarray(lean.pairs.slot) >= 0
    np.testing.assert_array_equal(
        np.asarray(lean.pairs.isp)[used], np.asarray(species)[np.asarray(lean.pairs.pi)[used]]
    )


def test_scatter_uses_each_partners_mass():
    sp = helium_argon()
    vi, vj = jnp.array([[1000.0, 0.0, 200.0]] * 2), jnp.array([[-300.0, 50.0, 0.0]] * 2)
    isp, jsp = jnp.array([0, 1]), jnp.array([1, 1])
    a, b = scatter(vi, vj, isp, jsp, sp, jnp.array([0.3, 0.3]), jnp.array([0.8, 0.8]))
    mi, mj = sp.mass[isp][:, None], sp.mass[jsp][:, None]
    np.testing.assert_allclose(mi * a + mj * b, mi * vi + mj * vj, rtol=1e-12)
    # the light partner takes the larger velocity change
    assert float(jnp.linalg.norm(a[0] - vi[0])) > 5 * float(jnp.linalg.norm(b[0] - vj[0]))


# --- one species written as two -----------------------------------------------


def _walls_case(sp, fraction, tracker=None, acc=0.8):
    """A box with diffuse y faces, or (``tracker``) with a circle in a specular box."""
    n_species = sp.mass.shape[0]
    if tracker is None:
        grid, mesh = GridSpec(jnp.zeros(2), jnp.array([0.02, 0.04]), (3, 10)), None
        faces = Faces((BC.PERIODIC, BC.PERIODIC, BC.DIFFUSE, BC.DIFFUSE))
        wall = WallParams.uniform(2, 350.0, acc=acc)
        wall = wall.with_wall_velocity(1, 1, jnp.array([150.0, 0.0, 0.0]))
    else:
        grid = GridSpec(jnp.zeros(2), jnp.array([0.04, 0.04]), (8, 8))
        body = AnalyticBody(centre=jnp.array([0.02, 0.02]), radius=jnp.float64(0.011))
        mesh = cut.build_mesh(body, grid, radius=2)
        grid = cut.with_volume(grid, mesh)
        faces = Faces((BC.SPECULAR,) * 4)
        wall = WallParams.uniform(2, 350.0, acc=0.0, n_models=1).with_model(2, 0, acc=acc)
    cells = int(np.prod(grid.n))
    static = SimStatic(
        3000, 2, n_species, 1, 64, 6, 10, tracker=tracker or "stencil", K_walk=12, lane_size=3000
    )
    params = SimParams(jnp.float64(4.0e-6), jnp.full(cells, 1.0e13), jnp.float64(0.0))
    flow = FlowParams(jnp.float64(NRHO), jnp.float64(300.0), jnp.array([50.0, 20.0, 0.0]), fraction)
    key = jax.random.key(6)
    state = initialize.initial_state(key, flow, grid, sp, static)
    if tracker is not None:
        outside = jnp.sum((state.x - 0.02) ** 2, axis=1) > 0.0111**2
        state = dataclasses.replace(state, alive=outside)
    cstate = initialize.initial_collide_state(flow, grid, sp, static)
    rules = {"faces": faces, "wall": wall, "mesh": mesh, "emit_surface": True}
    run = functools.partial(
        simulate.run, grid=grid, sp=sp, params=params, static=static, base_key=key, **rules
    )
    (out, _), (moments, diag, tally) = jax.jit(run)(state, cstate)
    require_valid(diag)
    lost = (diag.lane_overflow, diag.inside_body, diag.surface_stuck, diag.walk_exhausted)
    assert not np.any(np.asarray(lost))
    return state, out, moments, diag, tally


@pytest.mark.parametrize("tracker", [None, "lane"])
def test_twin_species_are_one_species(tracker):
    """Two species with argon's constants give the single-species run: same draws, same
    decisions, the same state to round-off."""
    twin = helium_argon(twin=True)
    single = species_params(twin.mass[:1], *(getattr(twin, f)[:1, :1] for f in PRIMITIVES))
    one = _walls_case(single, None, tracker)
    two = _walls_case(twin, jnp.array([0.3, 0.7]), tracker)
    assert 0.2 < float(jnp.mean(two[1].species == 0)) < 0.4
    np.testing.assert_array_equal(one[3].decision_checksum, two[3].decision_checksum)
    np.testing.assert_allclose(two[1].v, one[1].v, rtol=1e-9, atol=1e-7)
    for field in ("nrho", "u", "temp", "P", "q"):
        a, b = getattr(one[2], field), getattr(two[2], field)
        np.testing.assert_allclose(b, a, rtol=1e-8, atol=1e-9 * float(jnp.max(jnp.abs(a))))
    np.testing.assert_allclose(two[4].energy, one[4].energy, rtol=1e-8, atol=1e-30)


PRIMITIVES = ("diam", "omega", "tref", "alpha")


# --- species mass at walls and in moments ----------------------------------------


@pytest.mark.parametrize("tracker", [None, "stencil", "lane", "walk"])
def test_wall_tallies_balance_the_mixtures_energy(tracker):
    """The energy the walls receive is the energy the gas loses, with each particle's own
    mass.  (Nothing enters or leaves the box.)"""
    sp = helium_argon()
    before, after, _, diag, tally = _walls_case(sp, jnp.array([0.5, 0.5]), tracker)
    assert int(jnp.sum(after.alive)) == int(jnp.sum(before.alive))
    m = sp.mass[before.species]
    kinetic = [0.5 * float(jnp.sum(m * s.alive * jnp.sum(s.v**2, axis=1))) for s in (before, after)]
    received = float(jnp.sum(tally.energy))
    assert int(jnp.sum(tally.hits)) > 200
    assert received == pytest.approx(kinetic[0] - kinetic[1], rel=1e-9, abs=1e-12 * kinetic[0])
    assert abs(received) > 1e-4 * kinetic[0]


def test_lane_and_stencil_trackers_agree_on_a_mixture():
    """The lane tracker gathers the mass at its compacted rows; the stencil does not."""
    runs = [_walls_case(helium_argon(), jnp.array([0.5, 0.5]), t) for t in ("stencil", "lane")]
    np.testing.assert_allclose(runs[0][1].v, runs[1][1].v, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(runs[0][4].momentum, runs[1][4].momentum, rtol=1e-9, atol=1e-30)


def test_diffuse_wall_emits_each_species_at_its_own_speed():
    sp, n = helium_argon(), 200_000
    species = jnp.arange(n, dtype=jnp.int32) % 2
    grid = GridSpec(jnp.zeros(1), jnp.ones(1), (1,))
    faces, wall = Faces((BC.DIFFUSE, BC.OUTFLOW)), WallParams.uniform(1, 500.0)
    v = jnp.tile(jnp.array([-1000.0, 0.0, 0.0]), (n, 1))
    x = jnp.full((n, 1), 1.0e-3)
    alive = jnp.ones(n, bool)
    _, v, alive, *_ = apply_faces(
        x, v, alive, grid, faces, wall, sp.mass[species], 2.0e-6, jax.random.key(1)
    )
    assert bool(jnp.all(alive & (v[:, 0] > 0)))
    for s in range(2):
        got = np.asarray(v)[np.asarray(species) == s]
        var = K_BOLTZ * 500.0 / float(sp.mass[s])
        assert np.mean(got[:, 0] ** 2) == pytest.approx(2.0 * var, rel=0.015)  # flux-weighted
        assert np.mean(got[:, 1] ** 2) == pytest.approx(var, rel=0.02)


def _numpy_moments(state, sp, cell, fnum, volume):
    keep = (np.asarray(state.alive)) & (cell == 1)
    m = np.asarray(sp.mass)[np.asarray(state.species)[keep]]
    v = np.asarray(state.v)[keep]
    u = (m[:, None] * v).sum(0) / m.sum()
    c = v - u
    c2 = (c**2).sum(1)
    return {
        "nrho": keep.sum() * fnum / volume,
        "rho": m.sum() * fnum / volume,
        "u": u,
        "temp": (m * c2).sum() / (3 * K_BOLTZ * keep.sum()),
        "P": np.einsum("n,ni,nj->ij", m, c, c) * fnum / volume,
        "q": 0.5 * np.einsum("n,ni,n->i", m, c, c2) * fnum / volume,
    }


def test_mixture_moments_are_mass_weighted():
    sp, n, fnum = air(), 4000, 1.0e12
    grid = GridSpec(jnp.zeros(1), jnp.array([4.0e-3]), (4,))
    params = SimParams(jnp.float64(1.0), jnp.full(4, fnum), jnp.float64(0.0))
    acc, pooled = sample.zero_accumulator(grid, sp.mass), []
    for seed in range(3):
        k = jax.random.split(jax.random.key(seed), 4)
        species = jax.random.randint(k[0], (n,), 0, 5, dtype=jnp.int32)
        x = jax.random.uniform(k[1], (n, 1), dtype=jnp.float64) * grid.hi
        v = maxwellian(k[2], species, sp.mass, TEMP) + jnp.array([3000.0, 100.0 * seed, 0.0])
        alive = jax.random.bernoulli(k[3], 0.7, (n,))
        state = ParticleState(x, v, species, alive, jnp.zeros(n))
        table = sort.build_table(state, grid)
        got = sample.moments(state, table, grid, params, sp)
        cell = np.floor(np.asarray(x)[:, 0] / 1.0e-3).astype(int)
        want = _numpy_moments(state, sp, cell, fnum, 1.0e-3)
        for name, value in want.items():
            scale = np.abs(value).max()
            np.testing.assert_allclose(getattr(got, name)[1], value, rtol=1e-9, atol=1e-10 * scale)
        fast = sample.cell_temperature(state, table, grid, sp)
        np.testing.assert_allclose(fast, got.temp, rtol=1e-11)
        by_species = sample.species_moments(state, grid, params, sp)
        np.testing.assert_allclose(jnp.sum(by_species.nrho, axis=1), got.nrho, rtol=1e-12)
        partial = jnp.sum(by_species.nrho * by_species.temp, axis=1)
        np.testing.assert_allclose(partial, got.nrho * got.temp, rtol=1e-12)
        acc = sample.accumulate(acc, got)
        pooled.append((state, cell))
    # the accumulated window is the moments of the pooled particles
    joined = jax.tree.map(lambda *a: jnp.concatenate(a), *(s for s, _ in pooled))
    want = _numpy_moments(joined, sp, np.concatenate([c for _, c in pooled]), fnum / 3, 1.0e-3)
    got = sample.finalize(acc)
    for name, value in want.items():
        scale = np.abs(value).max()
        np.testing.assert_allclose(getattr(got, name)[1], value, rtol=1e-9, atol=1e-9 * scale)


# --- inflow -------------------------------------------------------------------


def _reservoir(vstream, fraction=(0.7, 0.3)):
    grid = GridSpec(jnp.zeros(1), jnp.ones(1) * 0.01, (1,))
    res = inflow.InflowParams.uniform(1, NRHO, 300.0, [vstream, 0.0, 0.0], fraction)
    return grid, res, Faces((BC.INFLOW, BC.OUTFLOW))


def _inject(key, res, grid, faces, sp, n, capacity, fnum, dt, **kw):
    zero = jnp.zeros(n)
    state = ParticleState(zero[:, None], jnp.zeros((n, 3)), jnp.full(n, 1), zero > 0, zero)
    state = dataclasses.replace(state, species=state.species.astype(jnp.int32))
    out, _, short, d = inflow.inject(
        state, grid, faces, res, sp.mass, fnum, dt, key, capacity, return_diagnostics=True, **kw
    )
    return out, short, d


@pytest.mark.parametrize("vstream", [0.0, 600.0, -400.0])
def test_inflow_flux_and_temperature_per_species(vstream):
    """Each species enters at its own flux (Bird 4.22, own speed ratio) and with its own
    thermal speed; the expected counts here are 1 to 60 a step, so rounding matters."""
    sp, fraction = helium_argon(), np.array([0.7, 0.3])
    grid, res, faces = _reservoir(vstream)
    dt, fnum, steps = 1.0e-6, 1.0e15, 4000
    inject = functools.partial(
        _inject, res=res, grid=grid, faces=faces, sp=sp, n=200, capacity=200, fnum=fnum, dt=dt
    )
    out, short, _ = jax.jit(jax.vmap(inject))(jax.random.split(jax.random.key(2), steps))
    assert float(jnp.sum(short)) == 0.0
    alive, species, v = (np.asarray(a) for a in (out.alive, out.species, out.v))
    scale = np.sqrt(2.0 * K_BOLTZ * 300.0 / np.asarray(sp.mass))
    s = vstream / scale
    erf = np.array([math.erf(a) for a in s])
    flux = (np.exp(-(s**2)) + math.sqrt(math.pi) * s * (1.0 + erf)) / (2.0 * math.sqrt(math.pi))
    want = NRHO * fraction * scale * flux * dt / fnum
    for k in range(2):
        mine = alive & (species == k)
        per_step = mine.sum(axis=1)
        # rounding leaves two adjacent integers, so the mean is known to 0.5 / sqrt(steps)
        assert set(per_step) <= {math.floor(want[k]), math.floor(want[k]) + 1}
        assert per_step.mean() == pytest.approx(want[k], abs=4 * 0.5 / math.sqrt(steps))
        # mean normal speed and energy of the flux-weighted drifting Maxwellian, by quadrature
        g = np.linspace(max(0.0, s[k] - 8.0), max(s[k], 0.0) + 8.0, 200_001)
        weight = g * np.exp(-((g - s[k]) ** 2))
        mean, square = ((weight * g**p).sum() / weight.sum() for p in (1, 2))
        n, vk = mine.sum(), v[mine]
        sigma = scale[k] * math.sqrt(square - mean**2)
        assert abs(vk[:, 0].mean() - scale[k] * mean) < 4.5 * sigma / math.sqrt(n)
        temp = float(sp.mass[k]) * (vk[:, 1:] ** 2).mean() / K_BOLTZ
        assert temp == pytest.approx(300.0, rel=4.5 / math.sqrt(n))


def _entering_mass(fraction, key, sp):
    """Mass (in argon masses) entering in a step, with the score of the rounded counts."""
    grid, res, faces = _reservoir(300.0)
    res = dataclasses.replace(res, fraction=jnp.stack([fraction, fraction]))
    out, *_ = _inject(key, res, grid, faces, sp, 16, 16, 7.3e15, 1e-6, score_mode="trajectory")
    value = jnp.sum(jnp.where(out.alive, sp.mass[out.species], 0.0)) / sp.mass[1]
    return trajectory_surrogate(value, out.logh_acc[0], 1.0)


def test_inflow_count_score_reaches_the_fractions():
    """``d E[mass entering] / d fraction_s = m_s target_s / fraction_s``: the count is the only
    path by which a composition reaches an objective."""
    sp, fraction, n = helium_argon(), jnp.array([0.7, 0.3]), 200_000
    grid, res, _ = _reservoir(300.0)
    target = inflow.target_count(res, grid, 0, 0, sp.mass, 7.3e15, 1e-6)
    want = np.asarray(sp.mass / sp.mass[1] * target / fraction)
    keys = jax.random.split(jax.random.key(5), n)
    grad = jax.jit(jax.vmap(jax.grad(_entering_mass), in_axes=(None, 0, None)))
    got = np.asarray(grad(fraction, keys, sp))
    error = got.std(axis=0) / math.sqrt(n)
    assert np.all(np.abs(got.mean(axis=0) - want) < 4.5 * error), (got.mean(0), want, error)
    assert np.all(error < 0.1 * np.abs(want).max())


def test_reservoirs_hold_an_equilibrium_mixture():
    """Reservoirs of the gas's own state on both ends leave density, composition and
    temperature unchanged."""
    sp, n_alive = helium_argon(), 20000
    grid = GridSpec(jnp.zeros(1), jnp.array([0.01]), (5,))
    fraction = jnp.array([0.7, 0.3])
    fnum, stream = NRHO * 0.01 / n_alive, [200.0, 0.0, 0.0]
    flow = FlowParams(jnp.float64(NRHO), jnp.float64(300.0), jnp.array(stream), fraction)
    static = SimStatic(30000, 1, 2, 1, 1500, 4, 100)
    params = SimParams(jnp.float64(4.0e-7), jnp.full(5, fnum), jnp.float64(0.0))
    key = jax.random.key(4)
    state = initialize.initial_state(key, flow, grid, sp, static, n_alive=n_alive)
    cstate = initialize.initial_collide_state(flow, grid, sp, static)
    res = inflow.InflowParams.uniform(1, NRHO, 300.0, stream, fraction)
    run = functools.partial(
        simulate.run,
        grid=grid,
        sp=sp,
        params=params,
        static=static,
        base_key=key,
        faces=Faces((BC.INFLOW, BC.INFLOW)),
        res=res,
        capacity=1500,
    )
    run, windows = jax.jit(run), []
    for block in range(12):
        (state, cstate), (_, diag) = run(state, cstate, step0=100 * block)
        require_valid(diag)
        if block >= 4:
            windows.append(sample.species_moments(state, grid, params, sp))
    nrho = np.mean([np.asarray(w.nrho) for w in windows], axis=(0, 1))
    temp = np.mean([np.asarray(w.temp) for w in windows], axis=(0, 1))
    np.testing.assert_allclose(nrho, NRHO * np.asarray(fraction), rtol=0.03)
    np.testing.assert_allclose(temp, 300.0, rtol=0.02)


# --- plumbing -----------------------------------------------------------------


def _with_internal(state):
    n = state.x.shape[0]
    fields = {"erot": jnp.arange(n) * 1e-21, "evib": jnp.arange(n) * 1e-22}
    return dataclasses.replace(state, **fields, vlevel=jnp.ones((n, 2), jnp.int32))


def test_revived_slots_take_the_newcomers_species_and_energy():
    n = 6
    state = ParticleState(
        jnp.zeros((n, 1)),
        jnp.zeros((n, 3)),
        jnp.full(n, 1, jnp.int32),
        jnp.arange(n) < 3,
        jnp.ones(n),
    )
    with_energy = _with_internal(state)
    internal = (
        jnp.array([7.0, 8.0]),
        jnp.array([5.0, 6.0]),
        jnp.array([[3, 4], [5, 6]], jnp.int32),
    )
    slots, x, v = jnp.array([4, n]), jnp.ones((2, 1)), jnp.ones((2, 3))
    out = inflow.revive_at(with_energy, slots, x, v, jnp.zeros(2, jnp.int32), internal)
    assert out.species.tolist() == [1, 1, 1, 1, 0, 1]
    assert (float(out.erot[4]), float(out.evib[4]), out.vlevel[4].tolist()) == (7.0, 5.0, [3, 4])
    assert float(out.erot[3]) == float(with_energy.erot[3])
    mask = jnp.arange(n) == 4
    wide = tuple(jnp.broadcast_to(a[:1], (n, *a.shape[1:])) for a in internal)
    ones = (jnp.ones((n, 1)), jnp.ones((n, 3)))
    same = inflow.revive_slots(with_energy, mask, *ones, species=0, internal=wide)
    jax.tree.map(np.testing.assert_array_equal, out, same)
    # without energies nothing is asked for; with them, leaving them out is refused
    assert inflow.revive_at(state, slots, x, v).erot is None
    with pytest.raises(ValueError, match="internal energy"):
        inflow.revive_at(with_energy, slots, x, v)


def _species_tagged_energy(key, species, temp, scale):
    del key
    return scale * (species + 1.0), scale * temp * jnp.ones(species.shape), None


def test_internal_fields_survive_a_run_and_entrants_get_their_own():
    sp, fraction = helium_argon(), jnp.array([0.5, 0.5])
    grid = GridSpec(jnp.zeros(1), jnp.array([0.01]), (4,))
    static = SimStatic(1500, 1, 2, 1, 200, 4, 8)
    params = SimParams(jnp.float64(2.0e-6), jnp.full(4, NRHO * 0.01 / 800), jnp.float64(0.0))
    flow = FlowParams(jnp.float64(NRHO), jnp.float64(300.0), jnp.zeros(3), fraction)
    kw = {"internal_fn": _species_tagged_energy, "internal_params": 1e-21}
    key = jax.random.key(0)
    state = initialize.initial_state(key, flow, grid, sp, static, n_alive=800, **kw)
    np.testing.assert_array_equal(state.erot, 1e-21 * (state.species + 1.0))
    cstate = initialize.initial_collide_state(flow, grid, sp, static)
    res = inflow.InflowParams.uniform(1, NRHO, 400.0, fraction=fraction)
    rules = {"faces": Faces((BC.INFLOW, BC.DIFFUSE)), "wall": WallParams.uniform(1, 300.0)}
    run = functools.partial(
        simulate.run, state, cstate, grid, sp, params, static, key, res=res, capacity=300, **rules
    )
    (out, _), _ = run(internal_fn=_species_tagged_energy, collision_params=1e-21)
    alive = np.asarray(out.alive)
    assert np.sum(np.asarray(out.evib)[alive] == 1e-21 * 400.0) > 20  # entrants
    np.testing.assert_array_equal(np.asarray(out.erot), 1e-21 * (np.asarray(out.species) + 1.0))
    assert out.vlevel is None
    with pytest.raises(ValueError, match="internal energy"):
        run()


def test_migration_and_checkpoints_carry_every_field(tmp_path):
    n = 5
    state = _with_internal(
        ParticleState(
            jnp.arange(n, dtype=jnp.float64)[:, None],
            jnp.ones((n, 3)),
            jnp.arange(n, dtype=jnp.int32),
            jnp.array([True, True, False, False, True]),
            jnp.arange(n) * 1.0,
        )
    )
    sent = decomp._gather(state, jnp.array([1, -1]))
    assert sent.alive.tolist() == [True, False]
    out = decomp._scatter(state, jnp.array([3, 2]), sent)
    assert out.alive.tolist() == [True, True, False, True, True]
    for name in ("x", "species", "erot", "evib", "vlevel", "logh_acc"):
        got, old = getattr(out, name), getattr(state, name)
        np.testing.assert_array_equal(got[3], old[1])
        np.testing.assert_array_equal(got[2], old[2])
    saved = output.load_checkpoint(output.save_checkpoint(str(tmp_path / "c.npz"), state=state))
    np.testing.assert_array_equal(saved["vlevel"], state.vlevel)
    np.testing.assert_array_equal(saved["erot"], state.erot)


def _ntc_with_counter(*args):
    *ntc_args, collision_params = args
    state, cstate, diag = ntc.collide(*ntc_args)
    chem = {"reactions": jnp.int32(3), "spare_overflow": collision_params["overflow"]}
    return state, cstate, dataclasses.replace(diag, chem=chem)


def test_collision_hook_replaces_ntc_and_reports_its_counters():
    sp = helium_argon()
    grid = GridSpec(jnp.zeros(1), jnp.array([0.01]), (4,))
    static = SimStatic(400, 1, 2, 1, 200, 4, 5)
    params = SimParams(jnp.float64(2.0e-6), jnp.full(4, NRHO * 0.01 / 400), jnp.float64(0.0))
    fraction = jnp.array([0.5, 0.5])
    flow = FlowParams(jnp.float64(NRHO), jnp.float64(300.0), jnp.zeros(3), fraction)
    key = jax.random.key(0)
    state = initialize.initial_state(key, flow, grid, sp, static)
    cstate = initialize.initial_collide_state(flow, grid, sp, static)
    run = functools.partial(simulate.run, state, cstate, grid, sp, params, static, key)
    (plain, _), (_, diag0) = run()
    hook = {"collide_fn": _ntc_with_counter}
    (hooked, _), (_, diag) = run(**hook, collision_params={"overflow": jnp.int32(0)})
    np.testing.assert_array_equal(plain.v, hooked.v)
    assert diag0.chem is None
    assert diag.chem["reactions"].tolist() == [3] * 5
    require_valid(diag)
    _, (_, bad) = run(**hook, collision_params={"overflow": jnp.int32(2)})
    with pytest.raises(RuntimeError, match="spare_overflow"):
        require_valid(bad)
    with pytest.raises(TypeError, match="capture"):  # recording needs an operator that can
        run(**hook, collision_params={"overflow": jnp.int32(0)}, capture=True)


def test_unsupported_mixture_settings_are_refused():
    sp, params = helium_argon(), SimParams(jnp.float64(1.0), jnp.ones(1), jnp.float64(0.0))
    static = SimStatic(10, 1, 2, 1, 4, 1, 1)
    validate_inputs(sp, params, static)
    for bad in ({"G": 2}, {"S": 3}, {"majorant_mode": "certified"}):
        with pytest.raises(ValueError):
            validate_inputs(sp, params, dataclasses.replace(static, **bad))
    grid, res, faces = _reservoir(0.0)
    with pytest.raises(ValueError, match="fraction"):
        no_fraction = dataclasses.replace(res, fraction=None)
        _inject(jax.random.key(0), no_fraction, grid, faces, sp, 8, 8, 1e15, 1e-6)
    record = simulate.EventRecord(*([None] * 9), species=jnp.zeros((1, 4), jnp.int32))
    with pytest.raises(NotImplementedError, match="mixtures"):
        ensemble_device.backward(record, None, None, None, grid, None, 4)
