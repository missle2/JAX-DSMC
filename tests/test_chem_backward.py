"""The reverse sweep (``chem/backward.py``): main's for one inert species, and exact invariants."""

import dataclasses
import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import test_chem_capture as captured
import test_chem_collide as box
import test_chem_wall_adjoint as beam
from test_ensemble_device import CONTROLS, relaxation_run, species

from jax_dsmc import ensemble_device as device
from jax_dsmc import simulate
from jax_dsmc.boundary import BC, Faces
from jax_dsmc.chem import (
    backward,
    capture,
    energy,
    fields,
    increments,
    rounds,
    surface,
    track,
    value,
    wall_adjoint,
    walls,
)
from jax_dsmc.chem import coverage_adjoint as cov
from jax_dsmc.chem.energy import ChemStatic, Internal
from jax_dsmc.chem.tables import SpeciesTable
from jax_dsmc.inflow import InflowParams
from jax_dsmc.state import CollideState, SimParams, SimStatic

BASIS = "cell:cubicv:adapt1.5:guard32"


# --- against main's backward ----------------------------------------------------


class MainField(NamedTuple):
    field: object
    scale: jax.Array

    def value(self, p):
        out = device._query(self.field, p.cell, p.x, p.v, None, self.scale, 32, BASIS, 4096)
        return jnp.where((p.species >= 0)[:, None], out, 0.0)


@dataclasses.dataclass(frozen=True)
class MainFit:
    """Main's per-cell fit behind the sweep's interface."""

    npc: int
    grid: object

    def plan(self, k, nodes, last):
        return None

    def fit(self, plan, nodes, lam, key, use=None):
        n, scale = nodes.order.shape[0], jnp.ones(4)
        rank = jnp.arange(self.npc)[None, :]
        ids = nodes.order[jnp.minimum(nodes.starts[:, None] + rank, n - 1)]
        valid = rank < nodes.counts[:, None]
        p = nodes.points
        tables = (p.x[ids], p.v[ids], valid, lam[ids])
        return MainField(device._field(tables, scale, BASIS, self.grid), scale)


class MainDraws(NamedTuple):
    """The uniforms main's sweep draws, by step, substep, partner and slot."""

    second: jax.Array  # f64[M, S, P, N]
    chi: jax.Array
    eps: jax.Array

    def rows(self, k, substep, partner, slot, n):
        at = (k, substep, partner, slot)
        half, ones = jnp.full(n, 0.5), jnp.ones(n)
        pair = increments.Uniforms(
            ones, half, half, self.chi[at], self.eps[at], jnp.zeros((n, 0)), jnp.zeros((n, 0))
        )
        return backward.Rows(self.second[at], half, pair)


def main_draws(key, steps, substeps, partners, n, others):
    """Follow main's key chain (its scans run from the last step and substep)."""
    out = np.zeros((3, steps, substeps, partners, n))
    for k in reversed(range(steps)):
        key, step_key = jax.random.split(key)
        for s in reversed(range(substeps)):
            step_key, sub = jax.random.split(step_key)
            for p, part in enumerate(jax.random.split(sub, partners)):
                k_j, k_chi, k_eps = jax.random.split(part, 3)
                u = jax.random.randint(k_j, (n,), 0, others)
                out[0, k, s, p] = (np.asarray(u) + 0.5) / others
                out[1, k, s, p] = jax.random.uniform(k_chi, (n,))
                out[2, k, s, p] = jax.random.uniform(k_eps, (n,))
    return MainDraws(*map(jnp.asarray, out))


def as_step_record(rec):
    """Main's dense record as the chemistry's, one cell row per accepted pair."""
    n = rec.x.shape[1]
    steps, a_max, cells = rec.pairs.pi.shape
    accept = np.asarray(rec.pairs.accept) & (np.asarray(rec.pairs.pi) < n)
    size = accept.reshape(steps, -1).sum(1).max()
    rows = []
    for k in range(steps):
        a, c = np.nonzero(accept[k])
        pad = size - a.size
        get = functools.partial(_padded, a, c, pad)
        p = jax.tree.map(lambda q, k=k: np.asarray(q)[k], rec.pairs)
        zero = jnp.zeros(size)
        rows.append(capture.Events(
            jnp.int32(a.size), jnp.asarray(np.pad(c, (0, pad), constant_values=cells)),
            jnp.asarray(np.pad(a, (0, pad))), get(p.pi, n), get(p.pj, n), get(p.vi_post, 0.0),
            get(p.vj_post, 0.0), Internal(zero, zero), Internal(zero, zero),
            jnp.full(size, -1), None, rec.sigma[k], jnp.sum(rec.pairs.pi[k] < n, axis=0),
            jnp.int32(0),
        ))  # fmt: skip
    events = jax.tree.map(lambda *q: jnp.stack(q), *rows)
    none = Internal(None, None, None)
    species_of = jnp.zeros(rec.alive.shape, jnp.int32)
    return capture.StepRecord(
        jnp.arange(steps), rec.x, rec.v, species_of, none, rec.alive, None, events, None, None,
        None, None,
    )  # fmt: skip


def _padded(a, c, pad, values, fill):
    out = values[a, c]
    return jnp.asarray(np.concatenate([out, np.full((pad, *out.shape[1:]), fill, out.dtype)]))


def one_species(sp):
    """A one-species table without internal energy around ``SpeciesParams``."""
    zero = jnp.zeros(1)
    none = jnp.zeros((1, 0))
    return SpeciesTable(sp, zero, none, none, zero, zero, zero, zero, ("A",), (0,), (0,))


@pytest.mark.parametrize("nodes", ["post", "staged"])
def test_one_inert_species_is_mains_backward(nodes):
    n, steps, substeps, partners = 400, 3, 2, 3
    t = dict(CONTROLS)
    state0, out, _, rec, grid = relaxation_run(
        t, jax.random.key(3), n, steps, 512, 0.2, "certified", capture=True
    )
    reward = jnp.stack((jnp.sum(out.v**2, axis=1), out.v[:, 0] ** 3), axis=1) / n
    phi_step = jnp.zeros((steps, n, 2)).at[1].set(rec.v_post[1][:, :2] ** 4 / n)
    sp, key = species(t), jax.random.key(0)
    ref = device.backward_virtual(
        rec, state0.alive, out, reward, grid, jnp.ones(4), sp, key, n, 32, BASIS, 4096,
        substeps, partners, nodes, _unit, phi_step, collision_out=2,
    )  # fmt: skip
    mine = as_step_record(rec)
    table = one_species(sp)
    cells = ref.cell_collision.shape[1]
    gas = backward.Gas(table, None, jnp.ones(cells), ChemStatic(rotate="no"))
    opt = backward.Options(
        substeps, partners, partners, nodes=nodes, rows=n, keep_lam=True, keep_collision=True
    )
    draws = main_draws(key, steps, substeps, partners, n, n - 1)
    final = capture.Population(out.x, out.v, out.species, Internal(None, None, None), out.alive)
    carry = backward.start(final, reward, gas, opt)
    add = functools.partial(_stepped, phi_step)
    end, got = jax.jit(
        lambda: backward.backward(
            mine, carry, gas, grid, MainFit(n, grid), key, opt, draws=draws, reward=add
        )
    )()
    for a, b in ((end.lam, ref.lambda0), (got.lam, ref.lam), (got.cell_all, ref.cell_collision)):
        scale = float(jnp.sqrt(jnp.mean(b**2)))
        assert scale > 0
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9 * scale)
    np.testing.assert_allclose(got.collision, ref.collision, rtol=0, atol=1e-5 * scale)
    kernel = end.total.gas.table.vss.prefactor[:, 0, 0] * sp.prefactor[0, 0]
    np.testing.assert_allclose(kernel, jnp.sum(ref.kernel, axis=0), rtol=1e-8)
    assert float(got.cell_density.max()) == 0.0 and int(end.lost) == 0


def _unit(vi, vj):
    return jnp.float64(1.0)


def _stepped(phi_step, k, _population):
    return phi_step[k]


# --- invariants with changing membership -------------------------------------------


ATOMS = np.array([[2, 0], [0, 2], [1, 0], [0, 1], [1, 1]])  # O and N atoms of O2 N2 O N NO
FORMED = np.array([0.0, 0.0, 4.1e-19, 7.8e-19, 1.5e-19])


def consistent(t, rx):
    """The tables with masses that add up and heats that follow from ``FORMED``."""
    mass = jnp.asarray(ATOMS @ np.array([2.65e-26, 2.325e-26]))
    vss = dataclasses.replace(t.vss, mass=mass, mr=mass[:, None] * mass / (mass[:, None] + mass))
    heat = [sum(FORMED[s] for s in a) - sum(FORMED[s] for s in b if s >= 0)
            for a, b in zip(rx.reactants, rx.products, strict=True)]  # fmt: skip
    ea = jnp.maximum(rx.ea, -jnp.array(heat))
    return dataclasses.replace(t, vss=vss), dataclasses.replace(rx, heat=jnp.array(heat), ea=ea)


def invariant(t):
    """Three columns: O atoms, N atoms plus momentum, energy; each of order one a particle."""
    scale = 1.0 / 5e-19
    mu = jnp.asarray(np.column_stack([ATOMS, np.zeros(5)]))
    b = jnp.array([[0.0, 1e22, 0.0], [0.0, -2e22, 0.0], [0.0, 5e21, 0.0]])
    return value.Invariant(t.vss.mass, mu, b, jnp.array([0.0, 0.0, scale]), jnp.asarray(FORMED))


@pytest.fixture(scope="module")
def reacting(tmp_path_factory):
    """Three steps of a box with many reactions of all kinds, consistent tables."""
    path = tmp_path_factory.mktemp("rx")
    tables = box.tables
    try:
        box.tables = lambda *a, **k: consistent(*tables(*a, **k))
        run, (t, rx, cfg, case) = captured.reacting_box(path)
    finally:
        box.tables = tables
    (end, _), (_, diag, rec) = jax.jit(functools.partial(run, capture=True))()
    capture.check_record(rec)
    done = np.asarray(diag.chem["reactions"]).sum(0)
    assert min(done[np.array(rx.kind) == k].sum() for k in "DER") > 20
    assert int(diag.chem["pool_overflow"].sum()) == 0
    return t, rx, cfg, case, end, rec


def values_of(field, pop, grid):
    return field.value(backward.nodes_of(pop, grid).points)


def sweep(reacting, field, builder, opt, **kw):
    t, rx, cfg, (_, _, grid, params, _), end, rec = reacting
    gas = backward.Gas.of(t, rx, cfg, grid, params)
    final = captured.population(end)
    carry = backward.start(final, values_of(field, final, grid), gas, opt)
    call = functools.partial(
        backward.backward, rec, carry, gas, grid, builder, jax.random.key(1), opt, **kw
    )
    return jax.jit(call)()


def test_invariants_survive_created_and_destroyed_particles(reacting):
    """Every increment of a collision invariant is zero, and a particle's value follows its state
    through reactions, births and deaths: the value at the start is the invariant there."""
    t, _, _, (state, _, grid, *_), _, _ = reacting
    field = invariant(t)
    opt = backward.Options(3, 2, 1, 1, rows=700)
    carry, out = sweep(reacting, field, backward.Known(field), opt)
    want = values_of(field, captured.population(state), grid)
    scale = np.sqrt(np.mean(np.asarray(want) ** 2, axis=0))
    np.testing.assert_allclose(carry.lam / scale, want / scale, atol=1e-8)
    assert np.abs(np.asarray(out.cell_all) / scale).max() < 1e-7
    assert (np.asarray(carry.lam)[~np.asarray(state.alive)] == 0.0).all()
    a = carry.total.gas.a * reacting[1].a
    assert np.abs(np.asarray(a) / scale[:, None]).max() < 1e-7


def test_own_history_carries_invariants(reacting):
    """The same with every radical (O, N) on its own history and per-cell fits for the rest."""
    t, _, _, (state, _, grid, _, static), _, _ = reacting
    field = invariant(t)
    cfg = fields.FieldConfig(own_below=1e9, pool=0)
    builder = Exact(t, grid, cfg, field, static.A_max)
    opt = backward.Options(3, 1)
    carry, _ = sweep(reacting, field, builder, opt)
    want = values_of(field, captured.population(state), grid)
    scale = np.sqrt(np.mean(np.asarray(want) ** 2, axis=0))
    assert int(carry.lost) == 0
    np.testing.assert_allclose(carry.lam / scale, want / scale, atol=1e-8)


@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True)
class Exact:
    """Own histories for O and N, with a known field for every other value."""

    t: object
    grid: object
    cfg: object
    field: object
    attempts: int
    capacity: int = 4096
    keeps_history = True

    def tree_flatten(self):
        return (self.t, self.grid, self.field), (self.cfg, self.attempts, self.capacity)

    @classmethod
    def tree_unflatten(cls, aux, leaves):
        t, grid, field = leaves
        return cls(t, grid, aux[0], field, *aux[1:])

    def plan(self, k, nodes, last):
        lay = fields.plan(self.cfg, self.t, self.grid, nodes.points, nodes.points.species >= 0)
        radical = jnp.array([False, False, True, True, False])
        return lay._replace(own=jnp.broadcast_to(radical, lay.own.shape))

    def fit(self, plan, nodes, lam, key, use=None):
        return self.field


def test_own_events_have_every_particle_at_its_own_place(reacting):
    rec = captured.at(reacting[-1], 1)
    ev = backward.own_events(rec, jnp.arange(rec.events.pi.shape[0]) < rec.events.n)
    used, slot, x = (np.asarray(a) for a in (ev.on, ev.slot, ev.x))
    place = np.asarray(capture.after_collisions(rec).x)
    for role in range(3):
        on = used & (slot[:, role] < place.shape[0])
        assert on.any()
        np.testing.assert_array_equal(x[on, role], place[slot[on, role]])
    assert (x[used, 0] != x[used, 1]).any()


def test_blocks_give_the_whole_sweep(reacting):
    """Two blocks of the record, the carry handed over, are the sweep of the whole."""
    t, rx, cfg, (_, _, grid, params, _), end, rec = reacting
    gas = backward.Gas.of(t, rx, cfg, grid, params)
    opt = backward.Options(2, 1)
    final = captured.population(end)
    field = invariant(t)
    start = backward.start(final, values_of(field, final, grid) ** 2, gas, opt)
    run = jax.jit(functools.partial(
        backward.backward, gas=gas, grid=grid, field=backward.Means(5), key=jax.random.key(1),
        opt=opt, final_step=2,
    ))  # fmt: skip
    whole, out = run(rec, start)
    carry = start
    for block in (slice(1, 3), slice(0, 1)):
        carry, part = run(jax.tree.map(lambda a, b=block: a[b], rec), carry)
    captured.same(whole.lam, carry.lam)
    captured.same(out.rms[0], part.rms[0])


def test_blocks_captured_again_give_the_whole_sweep(reacting):
    """Steps run again from kept states, with capture, and swept block by block."""
    t, rx, cfg, (state, cstate, grid, params, static), end, rec = reacting
    fn = functools.partial(rounds.collide, cfg=cfg, lanes=captured.SMALL)
    run = functools.partial(
        simulate.run, grid=grid, sp=t.vss, params=params, base_key=jax.random.key(3),
        collide_only=True, emit_moments="none", collide_fn=fn, collision_params=(t, rx),
    )  # fmt: skip
    two, one = (dataclasses.replace(static, n_steps=n) for n in (2, 1))
    middle, _ = jax.jit(functools.partial(run, static=two))(state, cstate)
    starts = [(state, cstate, two, 0), (*middle, one, 2)]
    gas = backward.Gas.of(t, rx, cfg, grid, params)
    opt, final, field = backward.Options(2, 1), captured.population(end), invariant(t)
    carry = backward.start(final, values_of(field, final, grid) ** 2, gas, opt)
    back = functools.partial(
        backward.backward, gas=gas, grid=grid, field=backward.Means(5), key=jax.random.key(1),
        opt=opt, final_step=2,
    )  # fmt: skip
    whole, _ = jax.jit(back)(rec, carry)
    again = functools.partial(_captured_again, run)
    got, outs = backward.by_blocks(starts, again, jax.jit(back), carry)
    captured.same(whole.lam, got.lam)
    assert len(outs) == 2


def _captured_again(run, start):
    state, cstate, static, step0 = start
    again = functools.partial(run, state, cstate, static=static, step0=step0, capture=True)
    return jax.jit(again)()[1][-1]


# --- the third-body role ---------------------------------------------------------------


class Counts(NamedTuple):
    """A value for every species: here the number of particles, and that of the atoms."""

    each: jax.Array  # f64[S, R]

    def value(self, p):
        out = self.each[jnp.maximum(p.species, 0)]
        return jnp.where((p.species >= 0)[:, None], out, 0.0)


def _shares(key, reacting, third_partners):
    """``(sum over slots of the third-body and clipping parts, the same from the pairs)``."""
    field = Counts(jnp.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [1.0, 1.0], [1.0, 0.0]]))
    opt = backward.Options(1, 4, 0, third_partners, keep_collision=True)
    t, rx, cfg, (_, _, grid, params, _), end, rec = reacting
    gas = backward.Gas.of(t, rx, cfg, grid, params)
    final = captured.population(end)
    carry = backward.start(final, values_of(field, final, grid), gas, opt)
    _, out = backward.backward(rec, carry, gas, grid, backward.Known(field), key, opt)
    slots = jnp.sum(out.collision.astype(jnp.float64), axis=(0, 1))
    return slots - 2.0 * jnp.sum(out.cell_all, axis=(0, 1)), jnp.sum(out.cell_density, axis=(0, 1))


def test_third_bodies_get_the_three_body_share(reacting):
    """What all particles get for being third bodies (and for a clipped probability) is, in the
    mean over the draws, the three-body part of the pairs: two estimates with their own partners.
    Within 4 s.e., and s.e. below 1 % of what the third-body rows give (the weight per particle,
    attempts / N, differs from attempts / (N - 2) by 2.5 % here)."""
    keys = jax.random.split(jax.random.key(8), 24)
    run = functools.partial(_shares, reacting=reacting)
    got, want = jax.lax.map(functools.partial(run, third_partners=8), keys)
    without, _ = jax.lax.map(functools.partial(run, third_partners=0), keys[:4])
    size = np.abs(np.asarray(got).mean(axis=0) - np.asarray(without).mean(axis=0))
    d = np.asarray(got - want)
    se = d.std(axis=0, ddof=1) / np.sqrt(len(keys))
    print("third rows", size, "difference", d.mean(0), "se", se)
    assert (se < 0.01 * size).all() and (np.abs(d.mean(axis=0)) < 4 * se).all()


# --- walls, inflow, adsorption ---------------------------------------------------------


class One(NamedTuple):
    """A value of one for every particle."""

    def value(self, p):
        return (p.species >= 0).astype(jnp.float64)[:, None]


class Entered(NamedTuple):
    """In place of the source part: the summed value of the entrants."""

    def zeros(self, n_r):
        return jnp.zeros(n_r)

    def step(self, rec, lam):
        return jnp.sum(lam.at[rec.entrants.slot].get(mode="fill", fill_value=0.0), axis=0)


def test_every_particle_counts_its_descendants():
    """With the number of particles at the end as reward and a gas that makes none, the values of
    the first particles and of all entrants add up to it, whatever the walls destroy or double."""
    t, cfg, grid = captured.tubes.T, captured.tubes.CFG, captured.tubes.grid_1d()
    res = InflowParams.uniform(1, 1e19, 300.0, [1500.0, 0.0, 0.0], np.ones(5) / 5)
    chem = surface.GlobalReaction(jnp.float64(0.2), jnp.float64(0.3))
    params = captured.tubes.wall_input(chem=chem)
    model, faces = walls.SurfaceWall.build(t, cfg), Faces((BC.INFLOW, BC.DIFFUSE))
    run = captured.tube(model, params, faces, res, 64)
    (end, *_), (*_, rec) = jax.jit(functools.partial(run, capture=True))()
    capture.check_record(rec)
    keep = SimParams(jnp.float64(2e-4), jnp.full(4, 1e17), jnp.float64(0.0))
    gas = backward.Gas.of(t, None, cfg, grid, keep)
    none = wall_adjoint.Reward(jnp.zeros((2, 16 + t.n_species, 1)))
    wm = wall_adjoint.WallMap(params, none, grid, None, keep.dt, cfg, faces)
    parts = {"walls": backward.Walls(wm), "inflow": Entered()}
    opt = backward.Options(2, 1)
    final = captured.population(end)
    carry = backward.start(
        final, One().value(backward.nodes_of(final, grid).points), gas, opt, **parts
    )
    carry, _ = jax.jit(functools.partial(
        backward.backward, rec, carry, gas, grid, backward.Known(One()), jax.random.key(0), opt,
        **parts,
    ))()  # fmt: skip
    total = float(carry.lam.sum() + carry.total.inflow.sum())
    assert abs(total - int(final.alive.sum())) < 1e-9 * total
    assert float(carry.total.inflow.sum()) > 10 and float(carry.lam.max()) >= 2.0
    assert float(jnp.abs(carry.total.walls["destroy"]).sum()) > 0.0


class Nobody(NamedTuple):
    def value(self, p):
        return jnp.zeros((p.species.shape[0], 2))


def test_adsorbing_walls_are_the_coverage_adjoint():
    """The sweep gives the coverage part the right record and states: the same as its functions
    called step by step (a gas without value, rewards on the reactions and the final coverage)."""
    case, params, last, rec = captured.adsorbing_steps(6)
    wall, model = params.wall, case.model.wall
    n = rec.alive.shape[1]
    events = jnp.arange(2.0 * wall.gs.n_reactions).reshape(-1, 2)
    released = 1.0 + jnp.arange(2.0 * wall.ps.n_reactions).reshape(-1, 2)
    n_tally = 16 + wall.species.n_species
    e, faces = wall.corners.shape[0], 2 * len(case.grid.n)
    none = wall_adjoint.Reward(jnp.zeros((faces + e, n_tally, 2)))
    wm = wall_adjoint.WallMap(wall, none, case.grid, case.mesh, wall.dt, model.cfg, case.faces)
    part = backward.Adsorbing(wm, last, None, events, released, model)
    keep = SimParams(wall.dt, jnp.ones(rec.events.n_att.shape[1]), jnp.float64(0.0))
    gas = backward.Gas.of(wall.species, None, model.cfg, case.grid, keep)
    opt, key = backward.Options(1, 1), jax.random.key(0)
    final = capture.next_state(captured.at(rec, 5))
    carry = backward.start(final, jnp.zeros((n, 2)), gas, opt, part)
    carry, _ = jax.jit(functools.partial(
        backward.backward, rec, carry, gas, case.grid, backward.Known(Nobody()), key, opt,
        walls=part,
    ))()  # fmt: skip
    want, total = cov.start(wall, last, 2), part.zeros(2)
    after = last
    for k in reversed(range(6)):
        now = captured.at(rec, k)
        args = (Nobody(), case.grid, key)
        want, g = cov.back_sync(model, wall, want, now.step, after, *args, events=released)
        gone = cov.branch_values(model, wall, now.hits, *args, n, events=events)
        count, after = now.wall_state.coverage.count, now.wall_state
        want, _, h = cov.back_hits(model, wall, want, now.hits, count, gone, n)
        total = jax.tree.map(lambda *a: sum(a), total, g, h)
    for a, b in zip(jax.tree.leaves(carry.total.walls), jax.tree.leaves(total), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(carry.parts[0].lam, want.lam, rtol=1e-9)
    assert float(jnp.abs(want.lam).max()) > 0.0


# --- a sticking wall, free-molecular ------------------------------------------------------


def beam_sweep(seed, n=3000, steps=32):
    """A beam that arrives at a sticking wall at a constant rate; released particles never return.
    Reward: the particles attached at the end."""
    t, cfg, dt = beam.T, beam.CFG, 0.9 / beam.SPEED / steps
    tau, on = 4.0 * dt, jnp.zeros(16, jnp.int32)
    sticking = surface.StickingWall(jnp.full(5, beam.STICK), jnp.full(5, tau))
    params = walls.WallInput(t, jnp.float64(beam.WALL_T), jnp.float64(1.0), None, sticking)
    model, grid, faces = walls.StickingWallModel.build(t, cfg), beam.grid_of(1), Faces(beam.BOX)
    tracker = track.Tracker(model, lane=n, born=8, max_passes=4, log=n)
    state = beam.one_state(1, beam.O2, [0.5], [-beam.SPEED, 0.0, 0.0], n=n, born=1)
    state = dataclasses.replace(state, x=((jnp.arange(n) + 0.5) / n * 0.9)[:, None])
    cells = grid.n[0]
    sim = SimParams(jnp.float64(dt), jnp.ones(cells), jnp.float64(0.0))
    zero = jnp.zeros((cells, 1, 1))
    (end, _, walled), (*_, rec) = simulate.run(
        state, CollideState(zero, zero), grid, t.vss, sim, SimStatic(n, 1, 5, 1, 64, 4, steps),
        jax.random.key(seed), faces=faces, emit_moments="none", collide_fn=captured.no_events,
        capture=True, move_fn=tracker, move_params=params,
        move_state=tracker.start(params, grid, None, state),
    )  # fmt: skip
    none = wall_adjoint.Reward(jnp.zeros((2, 16 + t.n_species, 1)))
    wm = wall_adjoint.WallMap(params, none, grid, None, sim.dt, cfg, faces)
    table = jnp.ones((2, 5, 1))
    part = backward.Walls(wm, gradients="branch", attached=table, points=(jnp.zeros((16, 1)), on))
    gas = backward.Gas.of(t, None, cfg, grid, sim)
    held = (walled.held >= 0).astype(jnp.float64)[:, None]
    final = captured.population(end)._replace(alive=end.alive | (held[:, 0] > 0.0))
    opt, field = backward.Options(1, 1), backward.Known(Free())
    carry = backward.start(final, held, gas, opt, part)
    carry, _ = backward.backward(
        rec, carry, gas, grid, backward.WallMapped(field, part), jax.random.key(seed), opt,
        walls=part,
    )  # fmt: skip
    # a particle that will hit within the next move, seen through the wall map with the table
    q = jnp.array([0.2, 0.7]) * beam.SPEED * dt
    points = backward.points_of(
        capture.Population(q[:, None], jnp.array([[-beam.SPEED, 0.0, 0.0]] * 2),
                           jnp.full(2, beam.O2), energy.no_internal(t, cfg, (2,)), jnp.ones(2, bool)),
        jnp.zeros(2, jnp.int32),
    )  # fmt: skip
    ahead = dataclasses.replace(wm, attached=carry.parts[1])
    seen = wall_adjoint.Mapped(Free(), ahead, jax.random.key(1)).value(points)[:, 0]
    grads = carry.total.walls
    return {
        "J": held.sum(), "pulled": carry.lam.sum(), "table": carry.parts[0][0, beam.O2, 0],
        "seen": seen, "stick": grads["stick"][0, beam.O2], "tau": grads["tau"][0, beam.O2],
        "lost": carry.lost,
    }  # fmt: skip


class Free(NamedTuple):
    """Flying particles never come back."""

    def value(self, p):
        return jnp.zeros((p.species.shape[0], 1))


def test_sticking_wall_with_the_wall_map_and_branch_gradients():
    """The attached value goes back as exp(-t / tau), a particle about to hit is worth ``stick``
    times that at its hit, and the gradients are those of the free-molecular population (4 s.e.,
    s.e. below 5 %)."""
    steps = 32
    dt = 0.9 / beam.SPEED / steps
    got = jax.jit(functools.partial(jax.lax.map, beam_sweep))(200 + jnp.arange(12))
    got = {k: np.asarray(v) for k, v in got.items()}
    assert got["lost"].sum() == 0
    np.testing.assert_allclose(got["pulled"], got["J"], rtol=1e-10)
    np.testing.assert_allclose(got["table"], np.exp(-steps / 4.0), rtol=1e-10)
    left = steps - np.array([0.2, 0.7])  # moves from the hit to the end of the run, first step
    np.testing.assert_allclose(got["seen"], beam.STICK * np.exp(-left / 4.0)[None] * np.ones((12, 1)), rtol=1e-10)  # fmt: skip
    exact = functools.partial(beam.stick_exact, n=3000, total=steps * dt, window=8 * dt)
    for name, want in zip(("stick", "tau"), jax.jacfwd(exact, (0, 1))(beam.STICK, 4.0 * dt), strict=True):  # fmt: skip
        wanted, se = float(want[0]), got[name].std(ddof=1) / np.sqrt(12)
        print(name, got[name].mean(), "exact", wanted, "se", se)
        assert se < 0.05 * abs(wanted)
        assert abs(got[name].mean() - wanted) < 4 * se + 1e-6 * abs(wanted)
