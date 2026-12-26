"""The reacting forward's particle move and walls (``chem/track.py``, ``chem/walls.py``)."""

import dataclasses
import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jax_dsmc import boundary, initialize, simulate  # noqa: E402
from jax_dsmc.boundary import BC, Faces  # noqa: E402
from jax_dsmc.chem import energy, rounds, sparta_files, surface, track, walls  # noqa: E402
from jax_dsmc.chem.tables import build_species  # noqa: E402
from jax_dsmc.constants import K_BOLTZ  # noqa: E402
from jax_dsmc.inflow import InflowParams  # noqa: E402
from jax_dsmc.mesh import cut  # noqa: E402
from jax_dsmc.mesh import surface as mesh_surface  # noqa: E402
from jax_dsmc.state import (  # noqa: E402
    FlowParams,
    GridSpec,
    ParticleState,
    SimParams,
    SimStatic,
)
from jax_dsmc.validation import require_valid  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "examples" / "chem"
NAMES = ("N2", "O2", "N", "O", "NO")
N = 512
DT = 4e-5


def species_table():
    data = DATA / "data"
    return build_species(
        sparta_files.read_species(data / "air.species", data / "air.vss", NAMES)
    )  # fmt: skip


T = species_table()
CFG = energy.ChemStatic(rotate="smooth", vibrate="discrete")
SR = sparta_files.read_surface_reactions(
    DATA / "sparta" / "data" / "air_circle.surf",
    sparta_files.read_species(DATA / "data" / "air.species", DATA / "data" / "air.vss", NAMES),
)


def grid_1d(cells=4):
    return GridSpec(jnp.zeros(1), jnp.ones(1), (cells,), jnp.float64(1.0))


def grid_2d(cells=8):
    return GridSpec(jnp.zeros(2), jnp.ones(2), (cells, cells), jnp.float64(1.0))


def make_state(seed, dim, n=N, alive=0.75, temp=3000.0, inside=None):
    k = jax.random.split(jax.random.key(seed), 5)
    x = jax.random.uniform(k[0], (n, dim), jnp.float64)
    live = jax.random.uniform(k[1], (n,)) < alive
    if inside is not None:
        live = live & (jnp.sum((x - 0.5) ** 2, axis=1) > inside**2)
    species = jax.random.randint(k[2], (n,), 0, len(NAMES)).astype(jnp.int32)
    v = jax.random.normal(k[3], (n, 3), jnp.float64)
    v = v * jnp.sqrt(K_BOLTZ * temp / T.vss.mass[species])[:, None]
    u = jax.random.uniform(k[4], (n, energy.n_uniforms_sample(T, CFG)), jnp.float64)
    e = energy.sample_internal(T, CFG, species, temp, u)
    return ParticleState(
        x, v, species, live, jnp.zeros(n), erot=e.erot, evib=e.evib, vlevel=e.vlevel
    )  # fmt: skip


def wall_input(**kw):
    return walls.WallInput(T, jnp.float64(1000.0), **kw)


def step(tracker, state, carry, grid, faces, params, mesh=None, k=0, dt=DT):
    state, carry, rows, counts = tracker.move(
        state, carry, grid, T.vss, faces, mesh, params, dt, k, jax.random.key(1)
    )  # fmt: skip
    return state, carry, track.unpack_tally(rows), {a: int(b) for a, b in counts.items()}


def totals(state):
    """``(number, mass, momentum, energy)`` of the alive particles."""
    on = np.asarray(state.alive)
    s = np.asarray(state.species)[on]
    m = np.asarray(T.vss.mass)[s]
    v = np.asarray(state.v)[on]
    internal = np.asarray(state.erot)[on].sum() + np.asarray(state.evib)[on].sum()
    return on.sum(), m.sum(), (m[:, None] * v).sum(0), 0.5 * (m * (v**2).sum(1)).sum() + internal


def clean(counts):
    return {a: b for a, b in counts.items() if "overflow" in a and b}


def check_balance(before, after, tally, heat=0.0):
    """Gas change plus what the wall received is zero."""
    s = tally.surf
    n0, m0, p0, e0 = totals(before)
    n1, m1, p1, e1 = totals(after)
    assert n1 - n0 + float(s.nflux.sum()) == pytest.approx(0.0, abs=1e-9)
    assert m1 - m0 + float(s.mflux.sum()) == pytest.approx(0.0, abs=1e-12 * m0)
    np.testing.assert_allclose(p1 - p0, -np.asarray(s.force.sum(0)), atol=1e-12 * np.abs(p0).max())
    energy_wall = float(s.etot.sum()) - float(s.echem.sum())
    assert e1 - e0 + energy_wall == pytest.approx(0.0, abs=1e-11 * e0)
    assert float(s.echem.sum()) == pytest.approx(heat, rel=1e-12, abs=1e-30)


@pytest.mark.parametrize("bc", [BC.SPECULAR, BC.PERIODIC, BC.OUTFLOW])
def test_box_rules_match_main(bc):
    grid, state = grid_2d(), make_state(0, 2)
    faces = Faces.uniform(bc, 2)
    tracker = track.Tracker(walls.SurfaceWall.build(T, CFG), lane=N, born=8)
    params = wall_input()
    carry = tracker.start(params, grid, None, state)
    new, _, tally, counts = step(tracker, state, carry, grid, faces, params)
    assert not clean(counts) and float(tally.surf.nflux_in.sum()) == 0.0
    x, v, alive = boundary.apply(state.x + state.v[:, :2] * DT, state.v, state.alive, grid, bc)
    on = np.asarray(alive)
    np.testing.assert_array_equal(np.asarray(new.alive), on)
    np.testing.assert_allclose(np.asarray(new.x)[on], np.asarray(x)[on], atol=1e-12)
    np.testing.assert_allclose(np.asarray(new.v)[on], np.asarray(v)[on], atol=1e-12)


def test_elastic_specular_run_matches_main():
    """The same collisions and trajectories as main's path, to round-off."""
    grid = grid_1d()
    state = make_state(1, 1, temp=300.0)
    static = SimStatic(N, 1, len(NAMES), 1, 64, 4, 3)
    params = SimParams(jnp.float64(2e-6), jnp.full(4, 1e18), jnp.float64(0.0))
    flow = FlowParams(jnp.float64(5e20), jnp.float64(300.0), jnp.zeros(3), jnp.ones(5) / 5)
    cstate = initialize.initial_collide_state(flow, grid, T.vss, static)
    collide = functools.partial(rounds.collide, cfg=CFG)
    kw = {"collide_fn": collide, "collision_params": (T, None), "emit_moments": "none"}
    args = (state, cstate, grid, T.vss, params, static, jax.random.key(3))
    (ref, _), _ = simulate.run(*args, bc=BC.SPECULAR, **kw)
    tracker = track.Tracker(walls.SurfaceWall.build(T, CFG), lane=N, born=8)
    walls_in = wall_input()
    (new, _, _), (_, diag, _) = simulate.run(
        *args,
        faces=Faces.uniform(BC.SPECULAR, 1),
        move_fn=tracker,
        move_params=walls_in,
        move_state=tracker.start(walls_in, grid, None, state),
        **kw,
    )
    require_valid(diag)
    np.testing.assert_array_equal(np.asarray(new.alive), np.asarray(ref.alive))
    on = np.asarray(ref.alive)
    np.testing.assert_allclose(np.asarray(new.x)[on], np.asarray(ref.x)[on], atol=1e-10)
    np.testing.assert_allclose(np.asarray(new.v)[on], np.asarray(ref.v)[on], rtol=1e-10, atol=1e-8)


@pytest.mark.parametrize("chem", ["none", "prob", "create", "destroy"])
def test_diffuse_box_balance(chem):
    """Mass, momentum and energy lost by the gas are in the tally, with and without reactions."""
    grid, state = grid_2d(), make_state(2, 2, alive=0.5)
    model = walls.SurfaceWall.build(T, CFG)
    reactions = {
        "none": None,
        "prob": SR,
        "create": surface.GlobalReaction(jnp.float64(0.0), jnp.float64(0.5)),
        "destroy": surface.GlobalReaction(jnp.float64(0.5), jnp.float64(0.0)),
    }[chem]
    params = wall_input(chem=reactions)
    tracker = track.Tracker(model, lane=N, born=N, max_passes=32)
    faces = Faces.uniform(BC.DIFFUSE, 2)
    carry = tracker.start(params, grid, None, state)
    new, carry, tally, counts = step(tracker, state, carry, grid, faces, params)
    assert not clean(counts) and counts["wall_hits"] > 20
    count = np.asarray(carry.model)
    heat = float(count @ np.asarray(SR.heat)) if chem == "prob" else 0.0
    check_balance(state, new, tally, heat)
    assert float(tally.species.sum()) == counts["wall_hits"]
    if chem == "create":
        assert int(new.alive.sum()) == int(state.alive.sum()) + int(count[1])
    if chem == "destroy":
        assert int(new.alive.sum()) == int(state.alive.sum()) - int(count[0])
    on = np.asarray(new.alive)
    assert np.all((np.asarray(new.x)[on] >= -1e-12) & (np.asarray(new.x)[on] <= 1 + 1e-12))


def test_second_particle_starts_at_the_hit_and_flies_the_rest():
    grid = grid_1d()
    state = make_state(3, 1, n=4, alive=0.0)
    s = NAMES.index("O")
    state = dataclasses.replace(
        state,
        x=state.x.at[0].set(0.1),
        v=state.v.at[0].set(jnp.array([-2000.0, 0.0, 0.0])),
        species=state.species.at[0].set(s),
        alive=state.alive.at[0].set(True),
        logh_acc=state.logh_acc.at[1].set(7.0),
    )
    params = wall_input(chem=surface.GlobalReaction(jnp.float64(0.0), jnp.float64(1.0)))
    tracker = track.Tracker(walls.SurfaceWall.build(T, CFG), lane=4, born=4)
    carry = tracker.start(params, grid, None, state)
    faces = Faces((BC.DIFFUSE, BC.SPECULAR))
    new, _, tally, counts = step(tracker, state, carry, grid, faces, params, dt=1e-4)
    assert not clean(counts)
    assert np.asarray(new.alive).tolist() == [True, True, False, False]
    remaining = 1e-4 - 0.1 / 2000.0
    for i in (0, 1):
        assert float(new.x[i, 0]) == pytest.approx(float(new.v[i, 0]) * remaining, abs=1e-12)
    assert np.asarray(new.species)[:2].tolist() == [s, s]
    assert float(new.logh_acc[1]) == 0.0
    assert float(tally.surf.nflux[0]) == -1.0


def test_overflows_are_counted():
    grid, state = grid_2d(), make_state(4, 2, alive=0.5)
    faces = Faces.uniform(BC.DIFFUSE, 2)
    model = walls.SurfaceWall.build(T, CFG)
    params = wall_input(chem=surface.GlobalReaction(jnp.float64(0.0), jnp.float64(1.0)))
    for options, name in (
        ({"lane": 4, "born": N}, "wall_lane_overflow"),
        ({"lane": N, "born": 2}, "wall_born_overflow"),
        ({"lane": N, "born": N, "max_passes": 1}, "wall_pass_overflow"),
    ):
        tracker = track.Tracker(model, **options)
        carry = tracker.start(params, grid, None, state)
        *_, counts = step(tracker, state, carry, grid, faces, params)
        assert counts[name] > 0, name


def test_same_seed_same_result():
    grid, state = grid_2d(), make_state(5, 2)
    faces = Faces.uniform(BC.DIFFUSE, 2)
    tracker = track.Tracker(walls.SurfaceWall.build(T, CFG), lane=N, born=64, max_passes=32)
    params = wall_input(chem=SR)
    carry = tracker.start(params, grid, None, state)
    a = step(tracker, state, carry, grid, faces, params)
    b = step(tracker, state, carry, grid, faces, params)
    for p, q in zip(jax.tree.leaves(a[:3]), jax.tree.leaves(b[:3]), strict=True):
        np.testing.assert_array_equal(np.asarray(p), np.asarray(q))


def circle_mesh(grid, radius=0.25, segments=24):
    angle = 2 * np.pi * np.arange(segments) / segments
    points = 0.5 + radius * np.c_[np.cos(angle), np.sin(angle)]
    lines = np.c_[(np.arange(segments) + 1) % segments, np.arange(segments)]
    mesh = cut.build_mesh(mesh_surface.make_surface(points, lines), grid)
    return mesh, cut.with_volume(grid, mesh)


def test_body_balance_and_nothing_inside():
    mesh, grid = circle_mesh(grid_2d())
    state = make_state(6, 2, n=2048, inside=0.25)
    faces = Faces.uniform(BC.SPECULAR, 2)
    tracker = track.Tracker(walls.SurfaceWall.build(T, CFG), lane=2048, born=256, max_passes=32)
    params = wall_input(chem=SR)
    carry = tracker.start(params, grid, mesh, state)
    new, carry, tally, counts = step(tracker, state, carry, grid, faces, params, mesh, dt=2e-5)
    assert not clean(counts) and counts["wall_hits"] > 20
    n0, m0, _, _ = totals(state)
    n1, m1, _, _ = totals(new)
    assert n1 - n0 + float(tally.surf.nflux.sum()) == 0.0
    assert m1 - m0 + float(tally.surf.mflux.sum()) == pytest.approx(0.0, abs=1e-12 * m0)
    assert float(tally.surf.nflux_in[:4].sum()) == 0.0
    x = np.asarray(new.x)[np.asarray(new.alive)]
    assert np.all(np.sum((x - 0.5) ** 2, axis=1) > (0.25 * np.cos(np.pi / 24)) ** 2 - 1e-12)


def test_sticking_wall_holds_releases_and_balances():
    grid, state = grid_2d(), make_state(7, 2, alive=0.5)
    faces = Faces.uniform(BC.DIFFUSE, 2)
    sw = surface.StickingWall(jnp.full(5, 0.5), jnp.full(5, 3 * DT))
    params = wall_input(sticking=sw)
    tracker = track.Tracker(walls.StickingWallModel.build(T, CFG), lane=N, born=8, max_passes=32)
    move = jax.jit(functools.partial(step_arrays, tracker, grid=grid, faces=faces))
    carry = tracker.start(params, grid, None, state)
    s, summed = state, 0.0
    for k in range(5):
        s, carry, rows, counts = move(s, carry, params=params, k=k)
        assert not clean({a: int(b) for a, b in counts.items()})
        summed = summed + rows
    held = np.asarray(carry.held) >= 0
    stuck = float(carry.model.stuck - carry.model.released)
    assert held.sum() == stuck and stuck > 10
    assert np.asarray(s.alive)[held].all()
    tally = track.unpack_tally(summed)
    gas = dataclasses.replace(s, alive=s.alive & ~jnp.asarray(held))
    check_balance(state, gas, tally)


def step_arrays(tracker, state, carry, grid, faces, params, k):
    return tracker.move(state, carry, grid, T.vss, faces, None, params, DT, k, jax.random.key(1))


def test_inflow_entrants_are_flown_and_hit_the_wall():
    """Entrants of a fast stream meet the wall in their first, partial step."""
    grid = grid_1d()
    state = make_state(8, 1, alive=0.0)
    static = SimStatic(N, 1, len(NAMES), 1, 1024, 4, 1)
    params = SimParams(jnp.float64(2e-4), jnp.full(4, 1e14), jnp.float64(0.0))
    flow = FlowParams(jnp.float64(1e16), jnp.float64(300.0), jnp.zeros(3), jnp.ones(5) / 5)
    cstate = initialize.initial_collide_state(flow, grid, T.vss, static)
    res = InflowParams.uniform(
        1, 2.56e16, 300.0, vstream=[6000.0, 0.0, 0.0], fraction=np.ones(5) / 5
    )  # fmt: skip
    faces = Faces((BC.INFLOW, BC.DIFFUSE))
    tracker = track.Tracker(walls.SurfaceWall.build(T, CFG), lane=N, born=8)
    walls_in = wall_input()

    def internal(key, species, temp, _params):
        u = jax.random.uniform(key, (species.shape[0], energy.n_uniforms_sample(T, CFG)))
        return energy.sample_internal(T, CFG, species, temp, u)

    (new, _, _), (_, diag, tally) = simulate.run(
        state,
        cstate,
        grid,
        T.vss,
        params,
        static,
        jax.random.key(2),
        faces=faces,
        res=res,
        capacity=N,
        collide_fn=functools.partial(rounds.collide, cfg=CFG),
        collision_params=(T, None),
        internal_fn=internal,
        move_fn=tracker,
        move_params=walls_in,
        move_state=tracker.start(walls_in, grid, None, state),
        emit_moments="none",
    )
    require_valid(diag)
    hits = float(track.unpack_tally(tally).surf.nflux_in[:, 1].sum())
    n = int(diag.inflow_injected[0])
    assert n > 100 and 0 < hits < n and int(new.alive.sum()) <= n
    x = np.asarray(new.x)[np.asarray(new.alive), 0]
    assert np.all((x >= 0) & (x <= 1))
