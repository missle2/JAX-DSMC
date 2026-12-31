"""The captured record (``chem/capture.py``): same trajectory, exact replay, right pre-states."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import test_chem_collide as box
import test_chem_track as tubes

from examples.chem import adsorb_case
from jax_dsmc import initialize, simulate, sort
from jax_dsmc.boundary import BC, Faces
from jax_dsmc.chem import capture, collide, energy, rounds, surface, track, walls
from jax_dsmc.chem.energy import ChemStatic
from jax_dsmc.inflow import InflowParams
from jax_dsmc.state import FlowParams, SimParams, SimStatic

SMALL = rounds.Lanes(1 << 9, 1 << 9, commit=1 << 5, born=1 << 10, reactions=3, shrink=(1, 4))


def same(a, b):
    """Bitwise equality of two pytrees."""
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def at(tree, k):
    return jax.tree.map(lambda a: a[k], tree)


def population(state):
    return capture.Population(
        state.x, state.v, state.species, capture.internal_of(state), state.alive
    )  # fmt: skip


def reacting_box(tmp_path, vibrate="discrete", steps=3, cells=12, lanes=SMALL, spare_rows=40):
    t, rx = box.tables(tmp_path, scale=30.0)
    cfg = ChemStatic(vibrate=vibrate, recomb_boost=1.0, spare_rows=spare_rows)
    case = box.make(t, cfg, cells, 80, 1500, 400, [0.2] * 5, dt=2e-15, fnum=7.07e12)
    state, cstate, grid, params, static = case
    static = dataclasses.replace(static, n_steps=steps)
    fn = functools.partial(rounds.collide, cfg=cfg, lanes=lanes)
    run = functools.partial(
        simulate.run, state, cstate, grid, t.vss, params, static, jax.random.key(3),
        collide_only=True, emit_moments="none", collide_fn=fn, collision_params=(t, rx),
    )  # fmt: skip
    return run, (t, rx, cfg, case)


@pytest.mark.parametrize("vibrate", ["no", "discrete"])
def test_box_replays_bitwise(tmp_path, vibrate):
    run, (_, rx, _, _) = reacting_box(tmp_path, vibrate)
    plain, (_, diag) = jax.jit(run)()
    kept, (_, diag_kept, rec) = jax.jit(functools.partial(run, capture=True))()
    same(plain, kept)
    same(diag, diag_kept)
    capture.check_record(rec)
    done = np.asarray(diag.chem["reactions"]).sum(0)
    kinds = np.array(rx.kind)
    assert min(done[kinds == k].sum() for k in "DER") >= 20
    assert np.array_equal(np.asarray(rec.events.n), np.asarray(diag.chem["collisions"]))
    for k in range(3):  # nothing moves, so the next step's record starts where this one ends
        end = capture.next_state(at(rec, k))
        same(end, population(plain[0]) if k == 2 else capture.moved(at(rec, k + 1)))
    # a product made and used up within one step, and a second reaction of a product
    ev = at(rec.events, 0)
    slots = np.asarray(ev.reactions.slot)[np.asarray(ev.reactions.row) < ev.pi.shape[0]]
    new = ~np.asarray(rec.alive[0])[np.minimum(slots, rec.alive.shape[1] - 1)]
    again = np.isin(slots[new], np.concatenate([np.asarray(ev.pi), np.asarray(ev.pj)]))
    assert again.sum() > 0


def test_states_before_and_stages_agree_with_the_reference(tmp_path):
    """Against the attempt-by-attempt scan's own record of every attempt."""
    _, (t, rx, cfg, case) = reacting_box(tmp_path)
    state, cstate, grid, params, static = case
    table = sort.build_table(state, grid)
    args = (state, table, cstate, grid, t.vss, params, static, jnp.zeros(12), 0, jax.random.key(3))
    kw = {"chem": (t, rx), "cfg": cfg}
    *_, pairs, sigma = jax.jit(functools.partial(collide.collide, *args, **kw, capture=True))()
    fn = functools.partial(rounds.collide, *args, **kw, lanes=SMALL, capture="events")
    *_, ev = jax.jit(fn)()
    rec = capture.step_record(0, state, ev)
    n = int(ev.n)
    k, c = np.asarray(ev.k)[:n], np.asarray(ev.cell)[:n]
    assert n == int(pairs.accept.sum()) and np.asarray(pairs.accept)[k, c].all()
    found = capture.before(rec)
    np.testing.assert_array_equal(ev.sigma, sigma)
    for name, got in (("pi", ev.pi), ("pj", ev.pj), ("reaction", ev.reaction)):
        np.testing.assert_array_equal(got[:n], np.asarray(getattr(pairs, name))[k, c])
    for side, name in enumerate(("species_i", "species_j")):
        np.testing.assert_array_equal(
            getattr(found, name)[:n], np.asarray(pairs.species)[k, c, side]
        )
    for name in ("vi", "vj", "int_i", "int_j"):
        for a, b in zip(
            jax.tree.leaves(getattr(found, name)), jax.tree.leaves(getattr(pairs, name)),
            strict=True,
        ):  # fmt: skip
            want = np.asarray(b)[k, c]
            np.testing.assert_allclose(a[:n], want, rtol=1e-9, atol=1e-9 * np.abs(want).max())
    # half way: the number alive follows from the reactions before that point
    half = capture.stage(rec, 0.5)
    first = np.asarray(capture.attempt_fraction(ev))[:n] < 0.5
    kind = np.array([*rx.kind, "-"])[np.asarray(ev.reaction)[:n]]
    made = (kind[first] == "D").sum() - (kind[first] == "R").sum()
    assert int(half.alive.sum()) == int(state.alive.sum()) + made and first.sum() < n
    same(capture.stage(rec, 0.0), capture.moved(rec))
    same(capture.stage(rec, 1.0), capture.after_collisions(rec))


def test_short_lists_are_counted(tmp_path):
    lanes = dataclasses.replace(SMALL, events=16, reacting=4)
    run, _ = reacting_box(tmp_path, "no", steps=1, lanes=lanes)
    _, (_, diag, rec) = jax.jit(functools.partial(run, capture=True))()
    total = int(diag.chem["collisions"][0]) + int(diag.chem["reactions"].sum())
    assert int(capture.lost_rows(rec)) == total - 16 - 4
    with pytest.raises(ValueError, match="did not fit"):
        capture.check_record(rec)


def fly_and_hit(rec, start):
    """The state after the move, from the state before it and the recorded wall events."""
    v, s, alive = (np.asarray(a).copy() for a in (start.v, start.species, start.alive))
    e = [np.asarray(a).copy() for a in jax.tree.leaves(start.internal)]
    n = alive.shape[0]
    new = rec.entrants
    if new is not None:
        on = np.asarray(new.slot) < n
        q = np.asarray(new.slot)[on]
        v[q], s[q], alive[q] = np.asarray(new.v)[on], np.asarray(new.species)[on], True
        for a, b in zip(e, jax.tree.leaves(new.internal), strict=True):
            a[q] = np.asarray(b)[on]
    h = rec.hits
    for r in np.flatnonzero(np.asarray(h.slot) < n):
        i, j = int(h.slot[r]), int(h.slot_j[r])
        assert alive[i] and s[i] == h.species_in[r]
        np.testing.assert_array_equal(v[i], h.v_in[r])
        for q, species, vel, inner in (
            (i, h.species_i[r], h.v_i[r], h.int_i), (j, h.species_j[r], h.v_j[r], h.int_j)
        ):  # fmt: skip
            if q == n:
                continue
            alive[q] = species >= 0
            if species < 0:
                continue
            v[q], s[q] = vel, species
            for a, b in zip(e, jax.tree.leaves(inner), strict=True):
                a[q] = np.asarray(b)[r]
    return v, s, alive, e


def check_tube(run, steps, face_deaths=False, mirror=None):
    """Same trajectory with and without capture; every recorded step follows from the last.
    ``mirror``: an axis with specular box faces, which turn velocities without an event."""
    plain, out = jax.jit(run)()
    kept, (*out_kept, rec) = jax.jit(functools.partial(run, capture=True))()
    same(plain, kept)
    same(out, tuple(out_kept))
    capture.check_record(rec)
    for k in range(steps):
        now = at(rec, k)
        end = capture.next_state(now)
        if k == steps - 1:
            same(end, population(plain[0]))
            continue
        ahead = at(rec, k + 1)
        v, s, alive, e = fly_and_hit(ahead, end)
        seen = np.asarray(ahead.alive)
        if ahead.held is not None:
            seen = seen | (np.asarray(ahead.held) >= 0)
        assert np.all(alive[seen]) and (face_deaths or np.array_equal(alive, seen))
        now_v = np.array(ahead.v)[seen]
        if mirror is not None:
            turned = v[seen][:, mirror] == -now_v[:, mirror]
            assert turned.mean() < 0.1
            now_v[turned, mirror] *= -1.0
        np.testing.assert_array_equal(v[seen], now_v)
        np.testing.assert_array_equal(s[seen], np.asarray(ahead.species)[seen])
        for a, b in zip(e, jax.tree.leaves(ahead.internal), strict=True):
            np.testing.assert_array_equal(a[seen], np.asarray(b)[seen])
    return rec, out


def tube(model, params_in, faces, res=None, capacity=0, steps=4, **tracker_kw):
    t, cfg = tubes.T, tubes.CFG
    grid = tubes.grid_1d()
    state = tubes.make_state(8, 1, alive=0.5)
    static = SimStatic(tubes.N, 1, len(tubes.NAMES), 1, 1024, 4, steps)
    params = SimParams(jnp.float64(2e-4), jnp.full(4, 1e17), jnp.float64(0.0))
    flow = FlowParams(jnp.float64(1e19), jnp.float64(300.0), jnp.zeros(3), jnp.ones(5) / 5)
    cstate = initialize.initial_collide_state(flow, grid, t.vss, static)
    tracker = track.Tracker(model, lane=tubes.N, born=64, max_passes=32, **tracker_kw)
    return functools.partial(
        simulate.run, state, cstate, grid, t.vss, params, static, jax.random.key(2),
        faces=faces, res=res, capacity=capacity, emit_moments="none",
        collide_fn=functools.partial(rounds.collide, cfg=cfg, lanes=rounds.Lanes(events=4 * tubes.N)),
        collision_params=(t, None),
        internal_fn=entrant_energy, move_fn=tracker, move_params=params_in,
        move_state=tracker.start(params_in, grid, None, state),
    )  # fmt: skip


def entrant_energy(key, species, temp, _params):
    n = energy.n_uniforms_sample(tubes.T, tubes.CFG)
    u = jax.random.uniform(key, (species.shape[0], n), jnp.float64)
    return energy.sample_internal(tubes.T, tubes.CFG, species, temp, u)


def test_inflow_and_reacting_walls_replay():
    res = InflowParams.uniform(
        1, 1e19, 300.0, vstream=[1500.0, 0.0, 0.0], fraction=np.ones(5) / 5
    )  # fmt: skip
    chem = surface.GlobalReaction(jnp.float64(0.2), jnp.float64(0.3))  # both 0 and 2 products
    model = walls.SurfaceWall.build(tubes.T, tubes.CFG)
    run = tube(model, tubes.wall_input(chem=chem), Faces((BC.INFLOW, BC.DIFFUSE)), res, 64)
    rec, _ = check_tube(run, 4, face_deaths=True)
    h = rec.hits
    on = np.asarray(h.slot) < tubes.N
    assert on.sum() > 100
    assert ((np.asarray(h.slot_j) < tubes.N) & on).sum() > 10
    assert ((np.asarray(h.species_i) < 0) & on).sum() > 10
    assert (np.asarray(rec.entrants.slot) < tubes.N).sum() > 40
    assert int(rec.events.n.sum()) > 20


def test_sticking_wall_replays():
    sw = surface.StickingWall(jnp.full(5, 0.5), jnp.full(5, 2e-4))
    params = tubes.wall_input(sticking=sw)
    model = walls.StickingWallModel.build(tubes.T, tubes.CFG)
    rec, _ = check_tube(tube(model, params, Faces.uniform(BC.DIFFUSE, 1)), 4)
    kind, turn = np.asarray(rec.hits.kind), np.asarray(rec.hits.turn)
    release = kind == capture.RELEASE
    assert (release & (turn < 0)).sum() > 10 and (release & (turn >= 0)).sum() > 10
    assert (np.asarray(rec.held) >= 0).sum() > 10


def _no_rows(a):
    return jnp.zeros_like(a[:1])


def no_events(*args, **kw):
    """``adsorb_case.no_collisions`` with an empty record."""
    state, cstate, diag = adsorb_case.no_collisions(*args)
    if not kw:
        return state, cstate, diag
    n, cells = state.alive.shape[0], args[1].counts.shape[0]
    zero, v = jnp.int32(0), jnp.zeros((1, 3))
    full = capture.full_internal(capture.internal_of(state), n)
    internal = jax.tree.map(_no_rows, full)
    none = jnp.full(1, n, jnp.int32)
    events = capture.Events(
        zero, none, none, none, none, v, v, internal, internal, none, None,
        jnp.ones(cells), jnp.zeros(cells, jnp.int32), zero,
    )  # fmt: skip
    return state, cstate, diag, events


def adsorbing_run():
    """``(case, params, run)``: steps 150.. of a deck whose surface releases particles; ``run(n_steps)``
    goes on from there."""
    case = adsorb_case.build("circle_gs_ps", scale=50.0)
    (state, cstate, wcarry), params = adsorb_case.start(case, 3)
    # the deck's own source also adds its particles at the end of a step
    warm = functools.partial(
        simulate.run, grid=case.grid, sp=case.vss, base_key=jax.random.key(3), faces=case.faces,
        params=SimParams(jnp.float64(adsorb_case.DT), jnp.ones(int(np.prod(case.grid.n))),
                         jnp.float64(0.0)),
        mesh=case.mesh, move_fn=case.tracker, move_params=params, emit_moments="none",
        collide_fn=no_events,
    )  # fmt: skip
    static = dataclasses.replace(case.static, n_steps=150)
    (state, cstate, wcarry), _ = jax.jit(functools.partial(warm, static=static))(
        state, cstate, move_state=wcarry
    )
    static = dataclasses.replace(case.static, n_steps=6)
    run = functools.partial(warm, state, cstate, static=static, move_state=wcarry, step0=150)
    return case, params, run


def adsorbing_steps(steps):
    """``(case, params, last wall state, record)``."""
    case, params, run = adsorbing_run()
    carry, (*_, rec) = jax.jit(functools.partial(run, capture=True))()
    assert steps == rec.step.shape[0]
    return case, params, carry[-1].model, rec


def test_surface_births_replay():
    """An adsorbing body: particles lost to it, and released by it at the end of a step."""
    case, _, run = adsorbing_run()
    rec, _ = check_tube(run, 6, face_deaths=True, mirror=1)
    n = rec.alive.shape[1]
    first = 2 * len(case.grid.n)
    made = np.asarray(rec.emitted.slot) < n
    hit = np.asarray(rec.hits.slot) < n
    assert made.sum() > 10 and (np.asarray(rec.hits.surface)[hit] >= first).all()
    assert (hit & (np.asarray(rec.hits.species_i) < 0)).sum() > 5
