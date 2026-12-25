"""The reacting collision step in a few wide rounds: the result of ``collide.collide``, faster.

The scan there runs one attempt per cell at a time, hundreds of narrow kernels a step.  Here the
attempts of all cells lie in one packed lane.

Within a *segment* of a cell (no reaction) the member list is fixed, so every attempt's pair is
known up front.  All pending attempts are tested at once with the current velocities.  With
``T[p]`` the first pending attempt on particle ``p`` that is accepted, or is itself after ``T``
of one of its particles, an attempt is *certain* iff ``k <= T`` for both its particles: nothing
pending before it can change them.  Certain rejections are dropped, certain accepted collisions
are committed, the rest wait for the next round.

A reaction changes the list, so it ends the cell's segment: attempts after it are discarded
(their writes are undone from the records), the reaction is executed with the scan's own
kernels, and the next *pass* redoes the rest of those cells.  Lanes are static; whatever does
not fit waits (cells for a later pass, commits for a later round), so nothing overflows.

New particles get provisional rows and are relabelled at the end in (attempt, cell) order, the
order in which the scan hands out dead slots.  Only there can the two differ: when the dead slots
run out, a different dissociation may be refused, and that is counted (``slot_overflow``).
Forward mode only (``while_loop``).  Under ``vmap`` over seeds every lane waits for the slowest.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from jax_dsmc.chem import collide as C
from jax_dsmc.chem.tables import NONE
from jax_dsmc.collide.vss import collision_rate
from jax_dsmc.compaction import prefix_count
from jax_dsmc.fusion import materialise
from jax_dsmc.grid import cell_volume
from jax_dsmc.state import CollideState, Diagnostics

INF = np.int32(2**31 - 1)


@dataclass(frozen=True)
class Lanes:
    """Static lane sizes; any size gives the same result.  Only ``born`` can overflow (counted as
    ``slot_overflow``): what does not fit elsewhere waits."""

    attempts: int = 1 << 16  # of the first pass
    again: int = 1 << 14  # of the later ones
    commit: int = 1 << 11  # accepted collisions computed at a time
    born: int = 1 << 12  # dissociation products of one step
    reactions: int = 64  # cells whose reaction is executed in one pass
    shrink: tuple = (1, 8, 64)  # round lane sizes are attempts // shrink


DEFAULT_LANES = Lanes()


class Attempts(NamedTuple):
    """The attempts of one pass, ``[L]``: fixed while the pass runs."""

    cell: jax.Array
    k: jax.Array
    pi: jax.Array
    pj: jax.Array
    accept_u: jax.Array


class Record(NamedTuple):
    """What a resolved attempt did, ``[L]``."""

    q: jax.Array
    accept: jax.Array
    reacts: jax.Array
    total: jax.Array
    post: tuple  # (v_i, v_j, int_i, int_j)
    pre: tuple  # same and the third body's species; empty without capture


class Round(NamedTuple):
    p: C.Particles
    pend: jax.Array  # i32[size] lane ids
    n_pend: jax.Array
    stop: jax.Array  # i32[C] first reacting attempt found
    rec: Record
    rounds: jax.Array
    waves: jax.Array  # iterations of the certainty fixed point


class Totals(NamedTuple):
    qmax: jax.Array  # f64[C]
    violations: jax.Array
    margin: jax.Array
    diag: C.ChemDiagnostics
    passes: jax.Array
    rounds: jax.Array
    waves: jax.Array


class Events(NamedTuple):
    """Dense ``[A_max, C]`` record of the decisions; ``full``: ReactPairs, or None."""

    active: jax.Array
    pi: jax.Array
    pj: jax.Array
    pk: jax.Array
    accept: jax.Array
    reaction: jax.Array
    full: object


class Code(NamedTuple):
    """The decision checksum so far.  It is linear in the slot numbers, so the rows born in this
    step, whose slots are known at the end, are kept as the sum of their weights."""

    total: jax.Array  # i64
    born: jax.Array  # i64[born]


class Pass(NamedTuple):
    p: C.Particles
    member: jax.Array
    count: jax.Array
    start: jax.Array  # i32[C] next attempt of the cell
    used: jax.Array
    born: jax.Array  # i32[P] key k * C + cell of each provisional row
    tot: Totals
    ev: Events | None  # with capture only: copying it every pass is slow
    code: Code


class Fixed(NamedTuple):
    n: jax.Array  # attempts per cell, clipped to A_max
    base: jax.Array
    room: jax.Array
    sigma: jax.Array
    per_volume: jax.Array
    n_free: jax.Array
    d: C.Keyed
    a_max: int


class Opt(NamedTuple):
    rx: object
    cfg: object
    lanes: Lanes
    capture: bool


# --- small helpers ------------------------------------------------------------


def _take(tree, idx):
    return jax.tree.map(functools.partial(_take_leaf, idx), tree)


def _take_leaf(idx, a):
    return a[idx]


def _join(a, b):
    return jnp.concatenate([a, b])


def _put_at(idx, a, value):
    return a.at[idx].set(value.astype(a.dtype), mode="drop")


def _scatter(tree, idx, values):
    return jax.tree.map(functools.partial(_put_at, idx), tree, values)


def _select_rows(keep, tree, other):
    return jax.tree.map(functools.partial(C._where_leaf, keep), tree, other)


def _indices(mask, size):
    """Positions of the set entries of ``mask``, packed; ``mask.shape[0]`` past the last."""
    at = jnp.where(mask, prefix_count(mask) - 1, size)
    n = mask.shape[0]
    return jnp.full(size, n, jnp.int32).at[at].set(jnp.arange(n, dtype=jnp.int32), mode="drop")


def _pairs_of(p, pi, pj):
    si, vi, int_i = C._read(p, pi)
    sj, vj, int_j = C._read(p, pj)
    return (si, sj), (vi, vj), (int_i, int_j)


# --- certainty ----------------------------------------------------------------


def _first(blocks, a_pi, a_pj, k, n_rows):
    """``T``: per particle the first blocking attempt."""
    key = jnp.where(blocks, k, INF)
    return jnp.full(n_rows, INF).at[a_pi].min(key, mode="drop").at[a_pj].min(key, mode="drop")


def _spread(state, accept, pi, pj, k, n_rows):
    blocks, _, waves = state
    first = _first(blocks, pi, pj, k, n_rows)
    t_i = first.at[pi].get(mode="fill", fill_value=INF)
    t_j = first.at[pj].get(mode="fill", fill_value=INF)
    unsure = (k > t_i) | (k > t_j)
    new = accept | unsure
    return new, jnp.any(new != blocks), waves + 1


def _changed(state):
    return state[1]


def _certain(accept, valid, pi, pj, k, n_rows):
    """Which lanes are certain, and the number of fixed-point iterations."""
    body = functools.partial(_spread, accept=accept, pi=pi, pj=pj, k=k, n_rows=n_rows)
    blocks, _, waves = lax.while_loop(_changed, body, (accept, True, 0))
    first = _first(blocks, pi, pj, k, n_rows)
    t_i = first.at[pi].get(mode="fill", fill_value=INF)
    t_j = first.at[pj].get(mode="fill", fill_value=INF)
    return valid & (k <= t_i) & (k <= t_j), waves


# --- one round ----------------------------------------------------------------


def _third_of(u_third, u_i, u_j, accept, species, cell, count, member, base, p, rx, cfg):
    """``(offered, list position, slot)`` of the third body of accepted pairs."""
    offered, u = C._third_body(rx, cfg, *species, accept, count, u_third)
    k = C.pick(u_i, u_j, u, count)[2]
    none = p.v.shape[0]
    return offered, k, jnp.where(offered, member[base + k], none)


class Chunk(NamedTuple):
    p: C.Particles
    stop: jax.Array
    rec: Record
    j: jax.Array


def _more_chunks(c: Chunk, m, n_wanted):
    return c.j * m < n_wanted


def _commit_chunk(c: Chunk, m, at, lane, a, q, count, member, fix: Fixed, t, opt: Opt):
    """React or collide the next ``m`` certain accepted attempts (disjoint particles)."""
    rx, cfg = opt.rx, opt.cfg
    size = lane.shape[0]
    L = c.rec.q.shape[0]
    n_rows = c.p.v.shape[0]
    part = lax.dynamic_slice(at, (c.j * m,), (m,))
    got = part < size
    at_c = jnp.minimum(part, size - 1)
    b = _take(a, at_c)
    mi = jnp.where(got, b.pi, n_rows)
    mj = jnp.where(got, b.pj, n_rows)
    species, v, internal = _pairs_of(c.p, mi, mj)
    cnt = count[b.cell]
    dr = C.draws_at(fix.d, b.k, b.cell)
    offered, _, pk = _third_of(
        dr.third, dr.i, dr.j, got, species, b.cell, cnt, member, fix.base[b.cell], c.p, rx, cfg
    )  # fmt: skip
    sk, vk, int_k = C._read(c.p, pk)
    pick = C._Pick(
        got, None, (mi, mj, pk), (*species, sk), (*v, vk), (*internal, int_k), q[at_c], got, offered
    )  # fmt: skip
    per_volume = jnp.broadcast_to(fix.per_volume, count.shape)[b.cell]
    reaction, total, _, _ = C._react(pick, cnt, per_volume, dr, t, rx, cfg)
    reacts = got & (reaction >= 0)
    none = jnp.full(m, NONE, jnp.int32)
    out = C.collide_pair(t, None, cfg, none, (*species, sk), (*v, vk), (*internal, int_k), dr)
    plain = got & ~reacts
    wi = jnp.where(plain, mi, n_rows)
    wj = jnp.where(plain, mj, n_rows)
    first, second = ((out.v[k], out.internal[k]) for k in (0, 1))
    v_new, int_new = jax.tree.map(_join, first, second)
    both = jnp.concatenate([wi, wj])  # one write: a second would copy the arrays
    p = c.p._replace(v=_put_at(both, c.p.v, v_new), internal=_scatter(c.p.internal, both, int_new))
    stop = c.stop.at[jnp.where(reacts, b.cell, c.stop.shape[0])].min(b.k, mode="drop")

    rec = c.rec
    m_lane = jnp.where(got, lane[at_c], L)
    post = (out.v[0], out.v[1], out.internal[0], out.internal[1])
    reacts_r, total_r, post_r = _scatter(
        (rec.reacts, rec.total, rec.post), m_lane, (reacts, total, post)
    )
    pre_r = rec.pre
    if opt.capture:
        third = _put_at(m_lane, pre_r[4], jnp.where(offered, sk, NONE))
        pre_r = (*pre_r[:4], third)
    rec = rec._replace(reacts=reacts_r, total=total_r, post=post_r, pre=pre_r)
    return Chunk(p, stop, rec, c.j + 1)


def _round(state: Round, att: Attempts, count, member, fix: Fixed, t, opt: Opt):
    size = state.pend.shape[0]
    L = att.k.shape[0]
    n_rows = state.p.v.shape[0]
    lane = state.pend
    valid = jnp.arange(size) < state.n_pend
    a = _take(att, jnp.minimum(lane, L - 1))
    pi = jnp.where(valid, a.pi, n_rows)
    pj = jnp.where(valid, a.pj, n_rows)
    sp_i, sp_j = C._fill(state.p.species, pi), C._fill(state.p.species, pj)
    q = collision_rate(C._fill(state.p.v, pi), C._fill(state.p.v, pj), sp_i, sp_j, t.vss)
    accept = valid & (a.accept_u * fix.sigma[a.cell] < q)
    certain, waves = _certain(accept, valid, pi, pj, a.k, n_rows)

    # every certain accepted collision, `commit` lanes at a time
    m = min(opt.lanes.commit, size)
    wanted = certain & accept
    at = _indices(wanted, size)  # positions within the pending list
    n_wanted = jnp.sum(wanted, dtype=jnp.int32)
    body = functools.partial(
        _commit_chunk, m=m, at=at, lane=lane, a=a, q=q, count=count, member=member, fix=fix,
        t=t, opt=opt,
    )  # fmt: skip
    done = lax.while_loop(
        functools.partial(_more_chunks, m=m, n_wanted=n_wanted), body,
        Chunk(state.p, state.stop, state.rec, jnp.int32(0)),
    )  # fmt: skip
    p, stop, rec = done.p, done.stop, done.rec
    if opt.capture:  # rejected pairs too: the score of a rejection needs their velocities
        _, v, internal = _pairs_of(state.p, pi, pj)
        pre = _scatter(rec.pre[:4], jnp.where(certain, lane, L), (*v, *internal))
        rec = rec._replace(pre=(*pre, rec.pre[4]))
    resolved = certain
    at_res = jnp.where(resolved, lane, L)
    rec = rec._replace(q=_put_at(at_res, rec.q, q), accept=_put_at(at_res, rec.accept, accept))

    # what is left
    left = valid & ~resolved & (a.k < stop[a.cell])
    n_left = jnp.sum(left, dtype=jnp.int32)
    keep = _indices(left, size)
    pend = jnp.where(keep < size, lane[jnp.minimum(keep, size - 1)], L)
    return Round(p, pend, n_left, stop, rec, state.rounds + 1, state.waves + waves)


def _more(state: Round, floor):
    return state.n_pend > floor


def _run_rounds(state: Round, att, count, member, fix, t, opt: Opt):
    """Rounds until nothing is pending, on shrinking static lanes."""
    L = att.k.shape[0]
    sizes = [max(L // s, 1) for s in opt.lanes.shrink]
    body = functools.partial(_round, att=att, count=count, member=member, fix=fix, t=t, opt=opt)
    for level, size in enumerate(sizes):
        if level:
            state = state._replace(pend=state.pend[:size])  # packed: nothing is lost
        floor = sizes[level + 1] if level + 1 < len(sizes) else 0
        state = lax.while_loop(functools.partial(_more, floor=floor), body, state)
    return state


# --- one pass -----------------------------------------------------------------


def _layout(state: Pass, fix: Fixed, L):
    """The attempts of the cells that fit in ``L`` lanes; ``(Attempts, n_lanes, taken)``."""
    n_cells = fix.n.shape[0]
    left = jnp.where(state.count >= 2, jnp.maximum(fix.n - state.start, 0), 0)
    taken = jnp.cumsum(left) <= L
    m = jnp.where(taken, left, 0)
    off = jnp.cumsum(m) - m
    total = jnp.sum(m, dtype=jnp.int32)
    ids = jnp.arange(1, n_cells + 1, dtype=jnp.int32)
    mark = jnp.zeros(L, jnp.int32).at[jnp.where(m > 0, off, L)].max(ids, mode="drop")
    cell = jnp.maximum(lax.cummax(mark) - 1, 0)
    lane = jnp.arange(L, dtype=jnp.int32)
    k = jnp.minimum(state.start[cell] + lane - off[cell], fix.a_max - 1).astype(jnp.int32)
    count = state.count[cell]
    u_i, u_j, u_accept, u_third = C.pick_draws(fix.d, k, cell)
    i, j, _ = C.pick(u_i, u_j, u_third, count)
    valid = lane < total
    none = state.p.v.shape[0]
    pi = jnp.where(valid, state.member[fix.base[cell] + i], none)
    pj = jnp.where(valid, state.member[fix.base[cell] + j], none)
    return Attempts(cell, k, pi, pj, u_accept), total, taken


def _empty_record(p, L, capture):
    zero = jnp.zeros(L)
    no = jnp.zeros(L, bool)
    v = jnp.zeros((L, 3))
    one = jax.tree.map(functools.partial(_zero_rows, L), p.internal)
    post = (v, v, one, one)
    pre = (*post, jnp.full(L, NONE, jnp.int32)) if capture else ()
    return Record(zero, no, no, zero, post, pre)


def _zero_rows(L, a):
    return jnp.zeros((L, *a.shape[1:]), a.dtype)


def _rewrite(before: C.Particles, att: Attempts, rec: Record, keep):
    """``before`` plus the plain collisions of the lanes ``keep``, last writer per particle."""
    n_rows = before.v.shape[0]
    wrote = keep & rec.accept & ~rec.reacts
    key = jnp.where(wrote, att.k, -1)
    last = jnp.full(n_rows, -1, jnp.int32)
    last = last.at[att.pi].max(key, mode="drop").at[att.pj].max(key, mode="drop")
    p = before
    for side, idx in enumerate((att.pi, att.pj)):
        mine = wrote & (att.k == C._fill(last, idx))
        at = jnp.where(mine, idx, n_rows)
        p = p._replace(
            v=_put_at(at, p.v, rec.post[side]),
            internal=_scatter(p.internal, at, rec.post[2 + side]),
        )
    return p


def _apply_stop(after, before, att, rec, keep, any_stop):
    return lax.cond(
        any_stop, functools.partial(_rewrite, before, att, rec, keep), functools.partial(_id, after)
    )


def _id(x):
    return x


def _record_lanes(ev: Events, att, rec, keep, none):
    """Dense event record of the resolved lanes of a pass (reaction attempts excluded)."""
    a_max, n_cells = ev.active.shape
    flat = jnp.where(keep, att.k * n_cells + att.cell, a_max * n_cells)
    put = functools.partial(_put_flat, flat, a_max * n_cells)
    return ev._replace(
        active=put(ev.active, keep),
        pi=put(ev.pi, att.pi),
        pj=put(ev.pj, att.pj),
        pk=put(ev.pk, jnp.full(att.k.shape, none, jnp.int32)),
        accept=put(ev.accept, rec.accept),
        reaction=put(ev.reaction, jnp.full(att.k.shape, NONE, jnp.int32)),
    )


def _add_code(code: Code, weight, pi, pj, pk, outcome, n_part):
    """Add attempts; ``pk`` is ``None`` when there is no third row (slot ``n_part``)."""
    n_born = code.born.shape[0]
    rows = [(pi, 16), (pj, 4)] + ([] if pk is None else [(pk, 2)])
    total = code.total + jnp.sum(weight * outcome)
    if pk is None:
        total = total + 2 * n_part * jnp.sum(weight)
    at, late = [], []
    for row, factor in rows:
        born = (row >= n_part) & (row < n_part + n_born)
        known = jnp.where(born, 0, jnp.minimum(row, n_part)).astype(jnp.int64)
        total = total + factor * jnp.sum(weight * known)
        at.append(jnp.where(born, row - n_part, n_born))
        late.append(factor * weight)
    return Code(total, code.born.at[jnp.concatenate(at)].add(jnp.concatenate(late), mode="drop"))


def _lane_code(code, att, rec, keep, n_part):
    weight = jnp.where(keep, C.attempt_weight(att.cell, att.k), 0)
    none = jnp.full(keep.shape, NONE, jnp.int32)
    return _add_code(code, weight, att.pi, att.pj, None, C.outcome_code(rec.accept, none), n_part)


def _tally_pass(tot: Totals, att, rec, seen, keep, fix: Fixed):
    """Diagnostics: ``seen`` lanes had their pair tested; ``keep`` also excludes the reaction."""
    n_cells = fix.n.shape[0]
    sigma = fix.sigma[att.cell]
    cell = jnp.where(seen, att.cell, n_cells)
    qmax = tot.qmax.at[cell].max(rec.q, mode="drop")
    violations = tot.violations + jnp.sum(seen & (rec.q > sigma), dtype=jnp.int32)
    tested = seen & (rec.q > 0.0)
    ratio = jnp.where(tested, sigma / jnp.where(tested, rec.q, 1.0), jnp.inf)
    hit = keep & rec.accept
    total = jnp.where(hit, rec.total, 0.0)
    d = tot.diag
    d = d._replace(
        collisions=d.collisions + jnp.sum(hit, dtype=jnp.int32),
        above_one=d.above_one + jnp.sum(total > 1.0, dtype=jnp.int32),
        max_probability=jnp.maximum(d.max_probability, jnp.max(total)),
    )
    return tot._replace(
        qmax=qmax, violations=violations, margin=jnp.minimum(tot.margin, jnp.min(ratio)), diag=d
    )


def _capture_lanes(full, att, rec, keep, count, species):
    """ReactPairs rows of the resolved lanes (post values meaningful where accepted)."""
    a_max, n_cells = full.accept.shape
    flat = jnp.where(keep, att.k * n_cells + att.cell, a_max * n_cells)
    put = functools.partial(_put_flat, flat, a_max * n_cells)
    hit = rec.accept
    si, sj = C._fill(species, att.pi), C._fill(species, att.pj)
    three = jnp.stack([si, sj, jnp.full(si.shape, NONE, jnp.int32)], axis=-1)
    return full._replace(
        count=put(full.count, count[att.cell]),
        third=put(full.third, jnp.where(hit, rec.pre[4], NONE)),
        species=put(full.species, three),
        species_post=put(full.species_post, three),
        total=put(full.total, jnp.where(hit, rec.total, 0.0)),
        vi=put(full.vi, rec.pre[0]),
        vj=put(full.vj, rec.pre[1]),
        int_i=jax.tree.map(put, full.int_i, rec.pre[2]),
        int_j=jax.tree.map(put, full.int_j, rec.pre[3]),
        vi_post=put(full.vi_post, rec.post[0]),
        vj_post=put(full.vj_post, rec.post[1]),
        int_i_post=jax.tree.map(put, full.int_i_post, rec.post[2]),
        int_j_post=jax.tree.map(put, full.int_j_post, rec.post[3]),
    )


def _put_flat(flat, size, dense, value):
    shape = dense.shape
    out = dense.reshape((size, *shape[2:])).at[flat].set(value.astype(dense.dtype), mode="drop")
    return out.reshape(shape)


def _reaction_step(state: Pass, stop, fix: Fixed, t, opt: Opt):
    """The reacting attempt of each cell that has one: the body of the scan, one slot wide."""
    rx, cfg = opt.rx, opt.cfg
    n_cells = fix.n.shape[0]
    a_max = fix.a_max
    at = _indices(stop < INF, min(opt.lanes.reactions, n_cells))  # the rest next pass
    sel = at < n_cells
    cells = jnp.minimum(at, n_cells - 1)
    a = jnp.where(sel, stop[cells], a_max)
    d = C.draws_at(fix.d, jnp.minimum(a, a_max - 1), cells)
    before_count = state.count[cells]
    base, sigma = fix.base[cells], fix.sigma[cells]
    carry = C.Carry(state.p, state.member, before_count, state.used, *(None,) * 5)
    n = jnp.where(sel, fix.n[cells], 0)
    s = C._select(carry, a, d, n, base, sigma, t, rx, cfg)
    per_volume = jnp.broadcast_to(fix.per_volume, state.count.shape)[cells]
    reaction, total, wants, merges = C._react(s, before_count, per_volume, d, t, rx, cfg)
    n_part = state.p.v.shape[0] - opt.lanes.born
    provisional = jnp.arange(n_part, n_part + opt.lanes.born, dtype=jnp.int32)
    n_free = jnp.minimum(fix.n_free, opt.lanes.born)
    new, granted = C.claim(wants, state.used, provisional, n_free, state.p.v.shape[0])
    reaction = jnp.where(wants & ~granted, NONE, reaction)
    out = C.collide_pair(t, rx, cfg, reaction, s.species, s.v, s.internal, d)
    p, pk = C._commit(state.p, s, out, merges, new)
    member, after_count, waits = C.update_members(
        state.member, base, before_count, fix.room[cells], s.j, merges, granted, new
    )
    count = state.count.at[at].set(after_count, mode="drop")
    start = state.start.at[at].set((a + 1).astype(jnp.int32), mode="drop")
    born = state.born.at[jnp.where(granted, new - n_part, opt.lanes.born)].set(
        (a * n_cells + cells).astype(jnp.int32), mode="drop"
    )
    deficit = C._deficit(t, s, rx, reaction)
    events = (s.accept, wants & ~granted, waits, total > 1.0, deficit)
    # stored first: fused into the sums, the whole disposal would run on the few GPU threads a
    # reduction gets
    total, *events = (materialise(x) for x in (total, *events))
    tot = state.tot._replace(diag=C._tally(state.tot.diag, reaction, total, events))

    weight = jnp.where(s.active, C.attempt_weight(cells, a), 0)
    code = _add_code(
        state.code, weight, *s.slots[:2], pk, C.outcome_code(s.accept, reaction), n_part
    )
    ev = state.ev
    if opt.capture:
        third = jnp.where(s.offered, s.species[2], NONE)
        before = jnp.stack([*s.species[:2], jnp.where(merges, third, NONE)], axis=-1)
        row = C.ReactPairs(
            s.slots[0], s.slots[1], pk, s.accept, reaction, total, before_count, third,
            before, jnp.stack(out.species, axis=-1), *s.v, *out.v, *s.internal, *out.internal,
        )  # fmt: skip
        ev = _record_reaction(ev, row, s, a, cells)
    return state._replace(
        p=p,
        member=member,
        count=count,
        start=start,
        used=state.used + jnp.sum(granted, dtype=jnp.int32),
        born=born,
        tot=tot,
        ev=ev,
        code=code,
    )


def _record_reaction(ev: Events, row: C.ReactPairs, s, a, cells):
    a_max, n_cells = ev.active.shape
    flat = jnp.where(s.active, a * n_cells + cells, a_max * n_cells)
    put = functools.partial(_put_flat, flat, a_max * n_cells)
    return Events(
        put(ev.active, s.active),
        put(ev.pi, row.pi),
        put(ev.pj, row.pj),
        put(ev.pk, row.pk),
        put(ev.accept, row.accept),
        put(ev.reaction, row.reaction),
        jax.tree.map(put, ev.full, row),
    )


def _no_reaction(state: Pass):
    return state


def _pass(state: Pass, fix: Fixed, t, opt: Opt, L):
    """The cells' next segments, on ``L`` attempt lanes."""
    n_cells = fix.n.shape[0]
    att, total, taken = _layout(state, fix, L)
    first = Round(
        state.p,
        jnp.arange(L, dtype=jnp.int32),
        total,
        jnp.full(n_cells, INF),
        _empty_record(state.p, L, opt.capture),
        jnp.int32(0),
        jnp.int32(0),
    )
    end = _run_rounds(first, att, state.count, state.member, fix, t, opt)
    stop = end.stop
    any_stop = jnp.any(stop < INF)
    limit = stop[att.cell]
    seen = (jnp.arange(L) < total) & (att.k <= limit)
    keep = seen & (att.k < limit)
    p = _apply_stop(end.p, state.p, att, end.rec, keep, any_stop)
    tot = _tally_pass(state.tot, att, end.rec, seen, keep, fix)
    tot = tot._replace(
        passes=tot.passes + 1, rounds=tot.rounds + end.rounds, waves=tot.waves + end.waves
    )
    code = _lane_code(state.code, att, end.rec, keep, state.p.v.shape[0] - opt.lanes.born)
    ev = state.ev
    if opt.capture:
        ev = _record_lanes(ev, att, end.rec, keep, state.p.v.shape[0])
        full = _capture_lanes(ev.full, att, end.rec, keep, state.count, state.p.species)
        ev = ev._replace(full=full)
    start = jnp.where(stop < INF, stop, jnp.where(taken, fix.n, state.start))
    state = state._replace(p=p, tot=tot, ev=ev, code=code, start=start)
    if opt.rx is None or opt.rx.n_reactions == 0:
        return state
    return lax.cond(
        any_stop, functools.partial(_reaction_step, stop=stop, fix=fix, t=t, opt=opt), _no_reaction,
        state,
    )  # fmt: skip


def _unfinished(state: Pass, n):
    return jnp.any((state.start < n) & (state.count >= 2))


# --- the step -----------------------------------------------------------------


def _extend(a, extra):
    return jnp.concatenate([a, jnp.zeros((extra, *a.shape[1:]), a.dtype)])


def _empty_full(p, a_max, n_cells):
    """A ``ReactPairs`` as the scan returns it for slots that did nothing (masked in tests)."""
    shape = (a_max, n_cells)
    ints = jnp.full(shape, NONE, jnp.int32)
    v = jnp.zeros((*shape, 3))
    one = jax.tree.map(functools.partial(_dense_like, shape), p.internal)
    triple = jnp.full((*shape, 3), NONE, jnp.int32)
    return C.ReactPairs(
        ints, ints, ints, jnp.zeros(shape, bool), ints, jnp.zeros(shape), ints, ints,
        triple, triple, v, v, v, v, v, v, one, one, one, one, one, one,
    )  # fmt: skip


def _dense_like(shape, a):
    return jnp.zeros((*shape, *a.shape[1:]), a.dtype)


def _relabel(p: C.Particles, born, used, free, n_part):
    """Provisional rows to the dead slots the scan would have used; ``(Particles, lookup)``."""
    extra = born.shape[0]
    order = jnp.argsort(jnp.where(jnp.arange(extra) < used, born, INF))
    rank = jnp.zeros(extra, jnp.int32).at[order].set(jnp.arange(extra, dtype=jnp.int32))
    real = jnp.where(jnp.arange(extra) < used, free[jnp.minimum(rank, n_part - 1)], n_part)
    real = real.astype(jnp.int32)
    out = jax.tree.map(functools.partial(_move, real, n_part), p)
    none = n_part + extra
    lookup = jnp.concatenate(
        [jnp.arange(n_part, dtype=jnp.int32), real, jnp.array([n_part], jnp.int32)]
    )
    assert lookup.shape[0] == none + 1
    return out, lookup


def _move(real, n_part, a):
    return a[:n_part].at[real].set(a[n_part:], mode="drop")


def _start(p, member, counts, sigma, rx, lanes, a_max, capture):
    n_cells, none = counts.shape[0], p.v.shape[0]
    shape = (a_max, n_cells)
    ev = None
    if capture:
        no, empty = jnp.zeros(shape, bool), jnp.full(shape, none, jnp.int32)
        full = _empty_full(p, a_max, n_cells)
        ev = Events(no, empty, empty, empty, no, jnp.full(shape, NONE, jnp.int32), full)
    size = max(1, rx.n_reactions if rx is not None else 0)
    zero = jnp.int32(0)
    diag = C.ChemDiagnostics(
        jnp.zeros(size, jnp.int32), zero, zero, zero, zero, jnp.float64(0.0), zero
    )
    tot = Totals(sigma, zero, jnp.float64(jnp.inf), diag, zero, zero, zero)
    start, born = jnp.zeros(n_cells, jnp.int32), jnp.zeros(lanes.born, jnp.int32)
    code = Code(jnp.int64(0), jnp.zeros(lanes.born, jnp.int64))
    return Pass(p, member, counts.astype(jnp.int32), start, zero, born, tot, ev, code)


def _diagnostics(tot: Totals, n, a_max, checksum, fnum, sigma, stats):
    chem, zero = tot.diag._asdict(), jnp.int32(0)
    if stats:
        chem |= {"passes": tot.passes, "rounds": tot.rounds, "waves": tot.waves}
    bad = ~jnp.isfinite(fnum) | (fnum <= 0) | ~jnp.isfinite(sigma)
    return Diagnostics(
        attempts_clipped=jnp.sum(jnp.maximum(n - a_max, 0)),
        max_attempts=jnp.max(n),
        majorant_violations=tot.violations,
        min_majorant_margin=tot.margin,
        decision_checksum=checksum,
        wall_recrossed=zero,
        inflow_injected=zero,
        inflow_shortfall=jnp.float64(0.0),
        configuration_invalid=jnp.any(bad).astype(jnp.int32),
        chem=chem,
    )


def collide(
    state,
    table,
    cstate,
    grid,
    sp,
    params,
    static,
    cell_temp,
    step,
    base_key,
    chem,
    cfg,
    lanes: Lanes = DEFAULT_LANES,
    capture=False,
    stats=False,
):
    """:func:`jax_dsmc.chem.collide.collide` with ``lanes``.  ``stats``
    adds the pass, round and fixed-point counts to ``Diagnostics.chem``."""
    t, rx = chem
    C._check(static, t, cfg)
    n_cells = table.counts.shape[0]
    volume = cell_volume(grid)
    sigma = C.collision_cap(state, table, t, cfg, rx is not None and rx.n_reactions > 0)
    n, remainder = C._attempts(
        table.counts, sigma, volume, cstate, params, static, step, base_key
    )  # fmt: skip
    a_max = static.A_max
    member, base = C.member_lists(table, static.N, cfg.spare_rows)
    free, n_free = C.dead_slots(table)
    p = jax.tree.map(functools.partial(_extend, extra=lanes.born), C.load(state, t, cfg))
    has_volume = volume > 0.0
    per_volume = jnp.where(has_volume, params.fnum / jnp.where(has_volume, volume, 1.0), 0.0)
    fix = Fixed(
        jnp.minimum(n, a_max).astype(jnp.int32),
        base,
        table.counts + cfg.spare_rows,
        sigma,
        per_volume,
        n_free,
        C.keyed(t, rx, cfg, step, base_key),
        a_max,
    )
    init = _start(p, member, table.counts, sigma, rx, lanes, a_max, capture)
    opt = Opt(rx, cfg, lanes, capture)
    most = a_max * n_cells  # a lane holds at least one whole cell, and never needs more than all
    first = _pass(init, fix, t, opt, min(max(lanes.attempts, a_max), most))
    again = functools.partial(_pass, fix=fix, t=t, opt=opt, L=min(max(lanes.again, a_max), most))
    end = lax.while_loop(functools.partial(_unfinished, n=fix.n), again, first)
    p, lookup = _relabel(end.p, end.born, end.used, free, static.N)
    slots = lookup[static.N : static.N + lanes.born]
    checksum = C.checksum(end.code.total + jnp.sum(end.code.born * slots), state, table, n)
    diag = _diagnostics(end.tot, n, a_max, checksum, params.fnum, sigma, stats)
    vremax = jnp.maximum(cstate.vremax, end.tot.qmax[:, None, None])
    result = (C.store(state, p), CollideState(vremax, remainder), diag)
    if not capture:
        return result
    ev = end.ev
    pi, pj, pk = (lookup[x] for x in (ev.pi, ev.pj, ev.pk))
    pairs = ev.full._replace(pi=pi, pj=pj, pk=pk, accept=ev.accept, reaction=ev.reaction)
    return (*result, pairs, sigma)
