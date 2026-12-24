"""The reacting NTC step (docs/CHEM.md, F3): conservation, membership, slots, a 0-D reactor."""

import dataclasses
import functools
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from jax_dsmc import simulate
from jax_dsmc.chem import collide as cc
from jax_dsmc.chem import energy
from jax_dsmc.chem import sparta_files as sf
from jax_dsmc.chem.energy import ChemStatic
from jax_dsmc.chem.tables import build_species
from jax_dsmc.collide import vss
from jax_dsmc.constants import K_BOLTZ as KB
from jax_dsmc.rng import key_for
from jax_dsmc.sort import build_table
from jax_dsmc.state import CollideState, GridSpec, ParticleState, SimParams, SimStatic
from jax_dsmc.validation import require_valid

DATA = os.path.join(os.path.dirname(__file__), "..", "examples", "chem", "data")
AIR = ("O2", "N2", "O", "N", "NO")
O2, N2, O, N, NO = range(5)
RECOMB = """
O + O --> O2 + N2
R A 1.0 0.0 8.0e-45 -0.5 8.197e-19

O + O --> O2 + atom
R A 1.0 0.0 3.0e-45 -0.5 8.197e-19

N + O --> NO + mol
R A 1.0 0.0 5.0e-45 -0.4 1.043e-18

N + N --> N2 + N
R A 1.0 0.0 5.0e-45 -0.4 1.561e-18
"""
SIDE = 1.0e-5


def tables(tmp_path=None, names=AIR, scale=1.0):
    """Air, with (fast) recombinations if ``tmp_path`` is given; ``scale`` multiplies the D/E
    rates."""
    data = sf.read_species(os.path.join(DATA, "air.species"), os.path.join(DATA, "air.vss"), names)
    path = Path(DATA) / "air.tce"
    if tmp_path is not None:
        text = path.read_text() + RECOMB
        path = tmp_path / "recomb.tce"
        path.write_text(text)
    rx = sf.read_reactions(path, data)
    factor = np.array([50.0 if k == "R" else scale for k in rx.kind])
    return build_species(data), dataclasses.replace(rx, a=rx.a * factor)


def make(t, cfg, cells, per_cell, spare, a_max, mix, temp=2.0e4, dt=7e-9, fnum=7.07043e5, seed=0):
    """A box of ``cells`` cells in a row at ``temp`` with ``spare`` dead slots."""
    rng = np.random.default_rng(seed)
    live, size = cells * per_cell, cells * per_cell + spare
    alive = np.arange(size) < live
    alive = alive[rng.permutation(size)]
    cell = np.zeros(size)
    cell[alive] = rng.permutation(np.repeat(np.arange(cells), per_cell))
    x = (np.stack([cell, np.zeros(size), np.zeros(size)], axis=1) + rng.random((size, 3))) * SIDE
    species = np.where(alive, rng.choice(len(mix), size, p=mix), 0)
    sigma = np.sqrt(KB * temp / np.asarray(t.vss.mass)[species])
    u = jnp.asarray(rng.random((size, energy.n_uniforms_sample(t, cfg))))
    inner = energy.sample_internal(t, cfg, jnp.asarray(species), jnp.full(size, temp), u)
    inner = jax.tree.map(functools.partial(cc._where_leaf, jnp.asarray(alive)), inner,
                         energy.no_internal(t, cfg, (size,)))  # fmt: skip
    state = ParticleState(
        x=jnp.asarray(x),
        v=jnp.asarray(np.where(alive[:, None], rng.normal(size=(size, 3)) * sigma[:, None], 0.0)),
        species=jnp.asarray(species, jnp.int32),
        alive=jnp.asarray(alive),
        logh_acc=jnp.asarray(rng.random(size)),
        **inner._asdict(),
    )
    grid = GridSpec(lo=jnp.zeros(3), hi=SIDE * jnp.array([cells, 1.0, 1.0]), n=(cells, 1, 1))
    static = SimStatic(N=size, D=3, S=t.n_species, G=1, A_max=a_max, K_bounce=3, n_steps=1)
    params = SimParams(dt=jnp.float64(dt), fnum=jnp.full(cells, fnum), epsilon=jnp.float64(0.0))
    zero = jnp.zeros((cells, 1, 1))
    return state, CollideState(zero, zero), grid, params, static


def step(case, t, rx, cfg, k=0, temp=2.0e4, capture=True, seed=7):
    state, cstate, grid, params, static = case
    table = build_table(state, grid)
    run = jax.jit(cc.collide, static_argnames=("cfg", "static", "capture"))
    cell_temp = jnp.full(table.counts.shape, temp)
    state, cstate, diag, *captured = run(
        state, table, cstate, grid, t.vss, params=params, static=static, cell_temp=cell_temp,
        step=k, base_key=jax.random.key(seed), chem=(t, rx), cfg=cfg, capture=capture,
    )  # fmt: skip
    return state, cstate, diag, cc.ChemDiagnostics(**diag.chem), *captured


def atoms_of(names):
    """``[S, 2]`` numbers of O and N atoms."""
    return np.array([[n.count("O") * (2 if n == "O2" else 1), n.count("N") * (2 if n == "N2" else 1)]
                     for n in names])  # fmt: skip


# --- scatter ----------------------------------------------------------------


def random_pairs(n, seed=0):
    rng = np.random.default_rng(seed)
    v = jnp.asarray(rng.normal(size=(3, n, 3)) * 2500.0)
    return rng, v


def test_two_body_scatter_is_the_elastic_kernel_at_unchanged_energy():
    t, _ = tables()
    rng, (vi, vj, _) = random_pairs(500)
    vj = vj.at[0].set(vi[0] + jnp.array([800.0, 0.0, 0.0]))  # along x: the degenerate frame
    s1, s2 = (jnp.asarray(rng.integers(0, 5, 500)) for _ in range(2))
    u, w = jnp.asarray(rng.random((2, 500)))
    want = vss.scatter(vi, vj, s1, s2, t.vss, u, w)
    etrans = cc._relative_energy(t, s1, s2, vi, vj)
    got = cc.scatter_two(t, s1, s2, vi - vj, cc._centre(t, s1, s2, vi, vj), etrans, u, w)
    np.testing.assert_allclose(np.stack(got), np.stack(want), atol=1e-8)


def test_pair_at_rest_scatters_with_the_given_energy():
    t, _ = tables()
    zero, s = jnp.zeros((4, 3)), jnp.full(4, N2)
    u = jnp.array([0.0, 0.3, 0.6, 0.999])
    v1, v2 = cc.scatter_two(t, s, s, zero, zero, jnp.full(4, 1e-19), u, u)
    np.testing.assert_allclose(cc._relative_energy(t, s, s, v1, v2), 1e-19, rtol=1e-12)
    jac = jax.jacobian(lambda e: cc.scatter_two(t, s, s, zero, zero, e, u, u)[0])(jnp.zeros(4))
    assert jnp.all(jnp.isfinite(jac))


@pytest.mark.parametrize("mode", ["sparta", "two_stage"])
def test_three_body_scatter_conserves(mode):
    t, _ = tables()
    cfg = ChemStatic(dissociation_scatter=mode)
    n = 4000
    rng, (vr, vcm, _) = random_pairs(n)
    s = [jnp.asarray(rng.integers(0, 5, n)) for _ in range(3)]
    etrans = jnp.asarray(rng.exponential(1e-19, n))
    u = jnp.asarray(rng.random((n, 7)))
    v = cc.scatter_three(t, cfg, *s, vr, vcm, etrans, u[:, 0], u[:, 1], u[:, 2:])
    m = [t.vss.mass[k][:, None] for k in s]
    momentum = sum(a * b for a, b in zip(m, v, strict=True)) / sum(m)
    np.testing.assert_allclose(momentum, vcm, atol=1e-8)
    kinetic = sum(0.5 * a[:, 0] * jnp.sum((b - vcm) ** 2, -1) for a, b in zip(m, v, strict=True))
    np.testing.assert_allclose(kinetic, etrans, rtol=1e-9)
    inner = cc._relative_energy(t, s[0], s[1], v[0], v[1]) / etrans
    if mode == "sparta":
        assert float(jnp.max(inner)) < 1e-20
    else:
        om = sum(t.vss.omega[k, k] for k in s) / 3.0
        a, b = 1.5, 2.5 - om
        assert abs(float(jnp.mean(inner - a / (a + b)))) < 4 * float(jnp.std(inner)) / n**0.5


# --- conservation -----------------------------------------------------------


def event_balance(t, rx, pairs):
    """Per accepted collision: ``(momentum error, energy error, atom error, total energy)``.

    The products' masses in a species file need not add up to the reactants' (O2 is 5.31e-26 kg,
    two O are 5.30e-26 kg).  SPARTA keeps the *centre-of-mass velocity*, so momentum changes by
    ``dm V`` and energy by ``dm V^2 / 2``, with ``V`` the velocity of the reactants' centre of
    mass (of I and J alone for a recombination) and ``dm`` the mass gained.  Those terms are
    subtracted here; what is left must be round-off."""
    mass = np.asarray(t.vss.mass)
    on = np.asarray(pairs.accept)
    pick = functools.partial(_masked, on=on)
    s0, s1 = pick(pairs.species), pick(pairs.species_post)
    rid = pick(pairs.reaction)
    v0 = [pick(x) for x in (pairs.vi, pairs.vj, pairs.vk)]
    v1 = [pick(x) for x in (pairs.vi_post, pairs.vj_post, pairs.vk_post)]
    e0 = [pick(x.erot + x.evib) for x in (pairs.int_i, pairs.int_j, pairs.int_k)]
    e1 = [pick(x.erot + x.evib) for x in (pairs.int_i_post, pairs.int_j_post, pairs.int_k_post)]
    p, e = np.zeros((rid.size, 3)), np.zeros(rid.size)
    scale = np.zeros(rid.size)
    atoms = np.zeros((rid.size, 2))
    m_ij = mass[s0[:, 0]] + mass[s0[:, 1]]
    centre = (mass[s0[:, 0]][:, None] * v0[0] + mass[s0[:, 1]][:, None] * v0[1]) / m_ij[:, None]
    dm = np.zeros(rid.size)
    for sign, s, v, inner in ((-1.0, s0, v0, e0), (1.0, s1, v1, e1)):
        for q in range(3):
            here = s[:, q] >= 0
            m = np.where(here, mass[s[:, q]], 0.0)
            dm += sign * m
            p += sign * m[:, None] * v[q]
            e_q = 0.5 * m * np.sum(v[q] ** 2, axis=1) + np.where(here, inner[q], 0.0)
            e += sign * e_q
            scale += np.where(sign < 0, e_q, 0.0)
            atoms += sign * np.where(here[:, None], atoms_of(t.names)[s[:, q]], 0)
    heat = np.where(rid >= 0, np.asarray(rx.heat)[rid], 0.0)
    p -= dm[:, None] * centre
    e -= heat + 0.5 * dm * np.sum(centre**2, axis=1)
    return p, e, atoms, scale, rid, dm


def _masked(x, on):
    return np.asarray(x)[on]


@pytest.mark.parametrize("vibrate", ["no", "smooth", "discrete"])
@pytest.mark.parametrize("mode", ["sparta", "two_stage"])
def test_every_event_conserves_atoms_momentum_energy(tmp_path, vibrate, mode):
    t, rx = tables(tmp_path, scale=30.0)
    cfg = ChemStatic(vibrate=vibrate, dissociation_scatter=mode, recomb_boost=1.0, spare_rows=40)
    # the boost cannot be raised, so the density is: 1e7 times more molecules per particle
    case = make(t, cfg, 100, 30, 3000, 60, [0.2] * 5, dt=2e-15, fnum=7.07e12)
    _, _, diag, chem, pairs, _ = step(case, t, rx, cfg)
    p, e, atoms, scale, rid, dm = event_balance(t, rx, pairs)
    kinds = [rx.kind[r] for r in rid if r >= 0]
    assert all(kinds.count(k) >= 10 for k in "DER"), {k: kinds.count(k) for k in "DER"}
    assert int(diag.attempts_clipped) == int(chem.pool_overflow) == int(chem.slot_overflow) == 0
    assert np.all(atoms == 0)
    assert np.max(np.abs(p)) < 1e-12 * 5e-26 * 5000.0
    assert np.max(np.abs(e) / scale) < 1e-12
    assert np.any(dm != 0.0) and np.max(np.abs(dm)) < 2.1e-28


def population_balance(before, after, t):
    """``(atoms, energy, particles)`` of both states, energy without chemical energy."""
    mass, atoms = np.asarray(t.vss.mass), atoms_of(t.names)
    out = []
    for s in (before, after):
        live, sp = np.asarray(s.alive), np.asarray(s.species)
        e = 0.5 * mass[sp] * np.sum(np.asarray(s.v) ** 2, axis=1) + np.asarray(s.erot)
        e = e + (np.asarray(s.evib) if s.evib is not None else 0.0)
        out.append((atoms[sp][live].sum(axis=0), e[live].sum(), live.sum()))
    return out


def released(chem, rx):
    """Heat of the reactions performed.  Not a difference of formation energies: the file's
    heats do not close every cycle (O2 + N --> NO + O against the dissociations)."""
    return float(np.sum(np.asarray(chem.reactions) * np.asarray(rx.heat)))


def test_state_matches_the_record(tmp_path):
    """The state changes are those of the record, and only those: population balance."""
    t, rx = tables(tmp_path, scale=30.0)
    cfg = ChemStatic(recomb_boost=1.0, spare_rows=40)
    case = make(t, cfg, 100, 30, 3000, 60, [0.2] * 5, dt=2e-15, fnum=7.07e12)
    state, _, _, chem, pairs, _ = step(case, t, rx, cfg)
    count = np.asarray(chem.reactions)
    kind = np.array(rx.kind)
    (a0, e0, n0), (a1, e1, n1) = population_balance(case[0], state, t)
    assert np.array_equal(a0, a1)
    assert n1 - n0 == count[kind == "D"].sum() - count[kind == "R"].sum()
    # to the mass rounding; exact per event above
    assert e1 - e0 == pytest.approx(released(chem, rx), rel=0.02)
    rid = np.asarray(pairs.reaction)
    assert np.array_equal(np.bincount(rid[rid >= 0], minlength=kind.size), count)
    # untouched particles are bitwise unchanged
    touched = np.zeros(state.alive.size + 1, bool)
    for idx in (pairs.pi, pairs.pj, pairs.pk):
        touched[np.asarray(idx)[np.asarray(pairs.accept)]] = True
    same = ~touched[:-1]
    for f in ("x", "v", "species", "alive", "logh_acc", "erot"):
        assert np.array_equal(getattr(state, f)[same], getattr(case[0], f)[same])


# --- membership -------------------------------------------------------------


def reference_step(  # noqa: PLR0915
    case, t, rx, cfg, pairs, sigma, draws, attempts
):
    """``collisions_one`` in plain Python with lists: who meets whom.

    Everything discrete -- picks, acceptance, the third body, the list after each reaction, the
    slot a product gets -- is redone here from the uniforms and this function's own state.  Only
    the reaction chosen and the post-collision velocities are read from the record."""
    state, _, grid, params, _ = case
    table = build_table(state, grid)
    v, species, alive = (np.array(x) for x in (state.v, state.species, state.alive))
    order, starts, counts = (np.asarray(x) for x in (table.order, table.starts, table.counts))
    lists = [list(order[a : a + n]) for a, n in zip(starts, counts, strict=True)]
    room = [len(x) + cfg.spare_rows for x in lists]
    free = list(np.flatnonzero(~alive))
    d = jax.tree.map(np.asarray, draws)
    pre, om = np.asarray(t.vss.prefactor), np.asarray(t.vss.omega)
    waits = no_slot = 0
    for a in range(d.i.shape[0]):
        for c, members in enumerate(lists):
            np_, record = len(members), jax.tree.map(functools.partial(_entry, a=a, c=c), pairs)
            if a >= attempts[c] or np_ < 2:
                assert record.pi == record.pj == v.shape[0] and not record.accept
                continue
            i = int(d.i[a, c] * np_)
            j = [m for m in range(np_) if m != i][int(d.j[a, c] * (np_ - 1))]
            pi, pj = members[i], members[j]
            assert (record.pi, record.pj, record.count) == (pi, pj, np_)
            si, sj = species[pi], species[pj]
            q = pre[si, sj] * np.sum((v[pi] - v[pj]) ** 2) ** (1.0 - om[si, sj])
            assert record.accept == (d.accept[a, c] * sigma[c] < q)
            if not record.accept:
                continue
            third = -1
            if max(rx.recomb_of[si][sj]) >= 0 and np_ > 2:
                u = d.third[a, c] * cfg.recomb_boost
                if u < 1.0:
                    left = [m for m in range(np_) if m not in (i, j)]
                    third = members[left[int(u * (np_ - 2))]]
            assert record.third == (species[third] if third >= 0 else -1)
            r = record.reaction
            kind = rx.kind[r] if r >= 0 else ""
            v[pi], species[pi] = record.vi_post, record.species_post[0]
            if kind == "R":
                assert record.pk == third and rx.recomb_of[si][sj][species[third]] == r
                v[third] = record.vk_post
                alive[pj] = False
                members[j] = members[-1]
                members.pop()
                continue
            v[pj], species[pj] = record.vj_post, record.species_post[1]
            if kind == "D":
                new = free.pop(0)
                assert record.pk == new
                v[new], species[new], alive[new] = record.vk_post, record.species_post[2], True
                if len(members) < room[c]:
                    members.append(new)
                else:
                    waits += 1
            else:
                assert record.pk == v.shape[0]
    return v, species, alive, waits, no_slot


def _entry(x, a, c):
    return x[a, c]


@pytest.mark.parametrize("spare_rows", [0, 2, 40])
def test_membership_against_a_plain_python_reference(tmp_path, spare_rows):
    t, rx = tables(tmp_path, scale=30.0)
    cfg = ChemStatic(recomb_boost=2.0, spare_rows=spare_rows)
    cells = 60
    case = make(t, cfg, cells, 12, 900, 60, [0.1, 0.1, 0.35, 0.35, 0.1], dt=2e-14, fnum=7.07e12)
    state, _, diag, chem, pairs, sigma = step(case, t, rx, cfg)
    static, grid, params = case[4], case[2], case[3]
    key = jax.random.key(7)
    draws = cc.draw(t, rx, cfg, static.A_max, cells, 0, key)
    counts = build_table(case[0], grid).counts
    volume = jnp.full(cells, SIDE**3)
    attempts, _ = cc._attempts(counts, sigma, volume, case[1], params, static, 0, key)
    pairs = jax.tree.map(np.asarray, pairs)
    v, species, alive, waits, _ = reference_step(
        case, t, rx, cfg, pairs, np.asarray(sigma), draws, np.asarray(attempts)
    )
    kind = np.array(rx.kind)
    done = np.asarray(chem.reactions)
    assert done[kind == "D"].sum() >= 5 and done[kind == "R"].sum() >= 5
    live = np.asarray(state.alive)
    assert np.array_equal(live, alive)
    assert np.array_equal(np.asarray(state.v)[live], v[live])
    assert np.array_equal(np.asarray(state.species)[live], species[live])
    assert int(chem.list_overflow) == waits
    assert waits > 0 if spare_rows == 0 else waits == 0 or spare_rows == 2
    assert int(diag.attempts_clipped) == 0
    assert int(chem.slot_overflow) == 0
    if spare_rows:
        born = np.asarray(pairs.pk)[(pairs.species[..., 2] < 0) & (pairs.reaction >= 0)
                                    & (kind[pairs.reaction] == "D")]  # fmt: skip
        again = np.isin(np.asarray(pairs.pi), born) | np.isin(np.asarray(pairs.pj), born)
        assert np.any(again)  # a product collided again in its first step


def test_cell_loop_stops_below_two_members(tmp_path):
    """Three atoms: one recombination leaves two, and then the cell can only collide those."""
    t, rx = tables(tmp_path)
    rx = dataclasses.replace(rx, a=jnp.where(jnp.array([k == "R" for k in rx.kind]), 1.0, 0.0))
    cfg = ChemStatic(recomb_boost=1.0)
    case = make(t, cfg, 5, 3, 3, 120, [0, 0, 1.0, 0, 0], temp=3000.0, dt=3e-13, fnum=7.07e12)
    state, _, _, chem, pairs, _ = step(case, t, rx, cfg, temp=3000.0)
    assert int(jnp.sum(chem.reactions)) == 5  # exactly one per cell: then O2 + O, no partner
    count = np.asarray(pairs.count)
    assert set(np.unique(count)) == {2, 3}
    assert int(jnp.sum(state.alive)) == 10


# --- slots ------------------------------------------------------------------


def test_claim_takes_dead_slots_in_order():
    free = jnp.array([3, 5, 8, 9, -1, -1])
    wants = jnp.array([True, False, True, True, True])
    slot, ok = cc.claim(wants, jnp.int32(1), free, 4, 10)
    assert slot.tolist() == [5, 10, 8, 9, 10]
    assert ok.tolist() == [True, False, True, True, False]


def test_slot_overflow_is_counted_and_conserves(tmp_path):
    """With three dead slots, three dissociations happen and the others stay collisions."""
    t, rx = tables(scale=30.0)
    cfg = ChemStatic(spare_rows=40)
    case = make(t, cfg, 20, 30, 3, 60, [0.5, 0.5, 0, 0, 0], dt=2e-15, fnum=7.07e12)
    state, _, _, chem, pairs, _ = step(case, t, rx, cfg)
    kind = np.array(rx.kind)
    assert np.asarray(chem.reactions)[kind == "D"].sum() == 3
    assert int(chem.slot_overflow) > 0
    assert int(jnp.sum(state.alive)) == state.alive.size
    p, e, atoms, scale, _, _ = event_balance(t, rx, pairs)
    assert np.all(atoms == 0) and np.max(np.abs(e) / scale) < 1e-12


def test_freed_slots_are_reused_next_step_with_clean_fields(tmp_path):
    t, rx = tables(tmp_path, scale=30.0)
    cfg = ChemStatic(vibrate="discrete", recomb_boost=1.0, spare_rows=40)
    case = make(t, cfg, 75, 30, 500, 60, [0.2] * 5, dt=1.5e-15, fnum=7.07e12)
    first, cstate, _, chem, pairs, _ = step(case, t, rx, cfg)
    assert int(chem.slot_overflow) == 0
    freed = np.asarray(case[0].alive) & ~np.asarray(first.alive)
    assert freed.sum() > 5
    taken = np.asarray(pairs.pk)[np.asarray(pairs.species)[..., 2] < 0]
    assert not np.any(np.isin(taken, np.flatnonzero(freed)))  # not in the same step
    # leave only the freed slots empty, with rubbish in every field
    dead = ~np.asarray(first.alive)
    junk = dataclasses.replace(
        first,
        logh_acc=jnp.where(dead, 99.0, first.logh_acc),
        erot=jnp.where(dead, 9.0, first.erot),
        evib=jnp.where(dead, 9.0, first.evib),
        vlevel=jnp.where(dead[:, None], 77, first.vlevel),
        x=jnp.where(dead[:, None], -5.0, first.x),
    )
    second, _, _, chem, pairs, _ = step((junk, cstate, *case[2:]), t, rx, cfg, k=1)
    born = dead & np.asarray(second.alive)
    assert born.sum() > 5 and np.any(born & freed)
    assert np.all(np.asarray(second.logh_acc)[born] == 0.0)
    assert np.all(np.asarray(second.erot)[born] < 1e-16)
    level, sp = np.asarray(second.vlevel), np.asarray(second.species)
    theta = np.asarray(t.vibtemp)
    live = np.asarray(second.alive)
    np.testing.assert_allclose(
        np.asarray(second.evib)[live], KB * np.sum(level * theta[sp], axis=1)[live], rtol=1e-12
    )
    cells = np.floor(np.asarray(second.x)[:, 0] / SIDE).astype(int)
    assert np.all((cells[live] >= 0) & (cells[live] < 75))


# --- the inert limit and the options ----------------------------------------


def test_without_reactions_the_step_is_inert():
    t, rx = tables()
    cfg = ChemStatic()
    case = make(t, cfg, 20, 20, 5, 40, [0.3, 0.3, 0.2, 0.1, 0.1], temp=300.0, dt=7e-8)
    none = step(case, t, None, cfg, temp=300.0)
    cold = step(case, t, dataclasses.replace(rx, a=0.0 * rx.a), cfg, temp=300.0)
    for out in (none, cold):
        assert int(jnp.sum(out[3].reactions)) == 0 and int(out[3].collisions) > 20
        assert np.array_equal(out[0].species, case[0].species)
    (_, e0, _), (_, e1, _) = population_balance(case[0], none[0], t)
    assert e1 == pytest.approx(e0, rel=1e-13)


def test_more_attempt_rows_change_nothing(tmp_path):
    t, rx = tables(tmp_path, scale=30.0)
    cfg = ChemStatic(recomb_boost=2.0, spare_rows=40)
    case = make(t, cfg, 12, 9, 400, 60, [0.2] * 5, dt=1.5e-14, fnum=7.07e12)
    small, big = (
        step((*case[:4], dataclasses.replace(case[4], A_max=a)), t, rx, cfg) for a in (60, 90)
    )
    assert int(small[2].attempts_clipped) == 0
    assert np.array_equal(small[0].v, big[0].v)
    assert float(small[2].decision_checksum) == float(big[2].decision_checksum)


def test_step_is_differentiable_pathwise(tmp_path):
    """Finite gradients through the whole step, with every kind of reaction in it."""
    t, rx = tables(tmp_path, scale=30.0)
    cfg = ChemStatic(recomb_boost=2.0, spare_rows=40)
    case = make(t, cfg, 12, 9, 400, 60, [0.2] * 5, dt=1.5e-14, fnum=7.07e12)

    def loss(v, heat):
        state = dataclasses.replace(case[0], v=v)
        out = step((state, *case[1:]), t, dataclasses.replace(rx, heat=heat), cfg, capture=False)
        return jnp.sum(jnp.where(out[0].alive[:, None], out[0].v ** 4, 0.0)) * 1e-14

    gv, gh = jax.grad(loss, argnums=(0, 1))(case[0].v, rx.heat)
    assert jnp.all(jnp.isfinite(gv)) and jnp.all(jnp.isfinite(gh)) and jnp.any(gh != 0.0)


def test_simulate_run_drives_the_reacting_step():
    """The hook of ``simulate.run``: atoms are kept over steps, slots reused, counters clean."""
    t, rx = tables(scale=30.0)
    cfg = ChemStatic(spare_rows=20)
    case = make(t, cfg, 20, 20, 600, 60, [0.5, 0.5, 0, 0, 0], dt=1e-9, fnum=7.07e6)
    static = dataclasses.replace(case[4], n_steps=10)
    (end, _), (_, diag) = simulate.run(
        case[0], case[1], case[2], t.vss, case[3], static, jax.random.key(3), collide_only=True,
        collide_fn=functools.partial(cc.collide, cfg=cfg), collision_params=(t, rx),
    )  # fmt: skip
    (a0, _, n0), (a1, _, n1) = population_balance(case[0], end, t)
    assert np.array_equal(a0, a1) and n1 > n0
    require_valid(diag)
    assert int(jnp.sum(diag.chem["reactions"])) >= n1 - n0


# --- 0-D reactor ------------------------------------------------------------

SPARTA_LOGS = {  # examples/chem, log.11Sep23.mpi_1 and mpi_4: step -> (Np, c_temp)
    0: ((10000, 19907.187), (10000, 19847.392)),
    100: ((10190, 18764.989), (10187, 18979.069)),
    200: ((10335, 18038.695), (10362, 18220.89)),
    300: ((10484, 17426.475), (10529, 17415.447)),
    400: ((10627, 16707.966), (10658, 16700.368)),
    500: ((10760, 16036.998), (10778, 15978.454)),
}


def _reactor_step(carry, k, t, rx, cfg, grid, params, static, key):
    """Free mixing (new uniform positions) then one collision step."""
    state, cstate = carry
    shuffle = jax.random.uniform(key_for(key, k, 0), state.x.shape, dtype=jnp.float64)
    state = dataclasses.replace(state, x=grid.lo + shuffle * (grid.hi - grid.lo))
    live = jnp.sum(state.alive)
    kinetic = t.vss.mass[state.species] * jnp.sum(state.v**2, axis=1)
    temp = jnp.sum(jnp.where(state.alive, kinetic, 0.0)) / (3.0 * KB * live)
    table = build_table(state, grid)
    cell_temp = jnp.full(table.counts.shape, temp)
    state, cstate, diag = cc.collide(
        state, table, cstate, grid, t.vss, params, static, cell_temp, k, key, (t, rx), cfg
    )
    return (state, cstate), (live, temp, diag, cc.ChemDiagnostics(**diag.chem))


def test_reactor_cools_like_sparta():
    """``examples/chem/in.chem``: N2 at 20000 K dissociates.  Temperature and particle count
    against SPARTA's two logged runs; particles are re-mixed every step instead of flying."""
    t, rx = tables(names=("N2", "N"))
    cfg = ChemStatic(spare_rows=4)
    case = make(t, cfg, 1000, 10, 2000, 16, [1.0, 0.0])
    state, cstate, grid, params, static = case
    body = functools.partial(
        _reactor_step, t=t, rx=rx, cfg=cfg, grid=grid, params=params, static=static,
        key=jax.random.key(11),
    )  # fmt: skip
    (end, _), (live, temp, diag, chem) = jax.jit(functools.partial(lax.scan, body))(
        (state, cstate), jnp.arange(501)
    )
    for k, runs in SPARTA_LOGS.items():
        print(k, int(live[k]), float(temp[k]), runs)
    print("collisions/step", float(jnp.mean(chem.collisions)), "max P", float(chem.max_probability.max()),
          "above one", int(chem.above_one.sum()), "clipped", int(diag.attempts_clipped.sum()),
          "violations", int(diag.majorant_violations.sum()), "list", int(chem.list_overflow.sum()))  # fmt: skip
    assert int(diag.attempts_clipped.sum()) == int(chem.slot_overflow.sum()) == 0
    assert int(chem.list_overflow.sum()) == int(diag.majorant_violations.sum()) == 0
    (a0, e0, _), (a1, e1, _) = population_balance(state, end, t)
    assert np.array_equal(a0, a1)
    # 2 N weigh exactly N2 in this file, so only the heat is left
    assert e1 - e0 == pytest.approx(released(chem, rx), rel=1e-9)
    coarse = np.asarray(temp)[::100]
    assert np.all(np.diff(coarse) < 0.0)
    for k, runs in SPARTA_LOGS.items():
        made = np.mean([r[0] for r in runs]) - 10000
        heat = np.mean([r[1] for r in runs])
        # one run each side: 4 sigma of a Poisson count, and of c_temp over 1e4 particles
        noise = np.sqrt(max(made, 1.0) * 1.5)
        assert abs(int(live[k]) - 10000 - made) < 4.0 * noise + 1.0
        assert abs(float(temp[k]) - heat) < 4.0 * (heat * np.sqrt(2 / 3 / 1e4) * 1.25 + 7.0 * noise)
