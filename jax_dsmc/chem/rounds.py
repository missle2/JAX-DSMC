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
(their writes are undone from the records), and the next *pass* executes the reaction with the
scan's own kernels and redoes the rest of those cells.  Lanes are static; whatever does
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
from jax_dsmc.chem.capture import Events as TakenEvents
from jax_dsmc.chem.capture import Reactions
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
    events: int = 0  # capture="events": accepted collisions kept per step (0: N // 2)
    reacting: int = 0  # ... and reactions (0: 2 born)


DEFAULT_LANES = Lanes()


class Attempts(NamedTuple):
    """The attempts of one pass, ``[L]``: fixed while the pass runs."""

    cell: jax.Array
    k: jax.Array
    pi: jax.Array
    pj: jax.Array
    accept_u: jax.Array


class Log(NamedTuple):
    """What the attempts did, written during the rounds: few wide writes, not many narrow ones."""

    q: jax.Array  # f64[L], minus the rate where accepted (an accepted pair has a positive one)
    hit: jax.Array | None  # f64[L, w] of accepted attempts: `_pack`; None in an inert gas
    pre: tuple  # capture "pairs" only: (v_i, v_j, int_i, int_j) before any attempt,
    post: tuple  # after an accepted one,
    third: jax.Array | None  # and the third body's species


class Record(NamedTuple):
    """The same read back, ``[L]``."""

    q: jax.Array
    accept: jax.Array
    reacts: jax.Array
    total: jax.Array
    pre: tuple  # (v_i, v_j, int_i, int_j) where accepted; with capture, everywhere
    post: tuple
    third: jax.Array | None


class Round(NamedTuple):
    p: C.Particles
    pend: jax.Array  # i32[size] lane ids
    n_pend: jax.Array
    stop: jax.Array  # i32[C] first reacting attempt found
    rec: Log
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


class EventLog(NamedTuple):
    """The accepted collisions so far, packed: the rows of ``capture.Events``, written block by
    block.  Each array has one block of spare rows, so that a block written past the end is
    harmless; the counts say how many rows there would be."""

    n: jax.Array
    ints: jax.Array  # i32[E + block, 5]: cell, k, pi, pj, reaction
    vals: jax.Array  # f64[E + block, w]: v_i, v_j, int_i, int_j after
    n_react: jax.Array
    react_ints: jax.Array  # i32[R + block, 6]: row, slot, species after (3), third
    react_vals: jax.Array  # f64[R + block, w]: x, v_k, int_k after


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
    stop: jax.Array  # i32[C] the reacting attempt that ended the last pass, or INF
    used: jax.Array
    born: jax.Array  # i32[P] key k * C + cell of each provisional row
    tot: Totals
    ev: Events | EventLog | None  # with capture only: copying it every pass is slow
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
    capture: str  # "": nothing, "pairs": every attempt slot, "events": accepted ones, compact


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


def _first(blocks, pair, k, n_rows):
    """``T``: per particle the first blocking attempt; ``pair``: the rows of I, then of J."""
    key = jnp.where(blocks, k, INF)
    return jnp.full(n_rows, INF).at[pair].min(_join(key, key), mode="drop")


def _not_after(first, pair, k):
    """Attempts not later than ``first`` of either of their particles."""
    t = first.at[pair].get(mode="fill", fill_value=INF).reshape(2, -1)
    return jnp.all(k <= t, axis=0)


class Fixpoint(NamedTuple):
    blocks: jax.Array
    sure: jax.Array
    changed: jax.Array
    waves: jax.Array


def _spread(state: Fixpoint, accept, pair, k, n_rows):
    sure = _not_after(_first(state.blocks, pair, k, n_rows), pair, k)
    new = accept | ~sure
    return Fixpoint(new, sure, jnp.any(new != state.blocks), state.waves + 1)


def _changed(state: Fixpoint):
    return state.changed


def _certain(accept, valid, pi, pj, k, n_rows):
    """Which lanes are certain, and the number of fixed-point iterations."""
    body = functools.partial(_spread, accept=accept, pair=_join(pi, pj), k=k, n_rows=n_rows)
    end = lax.while_loop(_changed, body, Fixpoint(accept, accept, True, 0))
    return valid & end.sure, end.waves  # the last iteration changed nothing: `sure` is final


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
    rec: Log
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
    if rec.hit is not None:
        rec = rec._replace(hit=_put_at(m_lane, rec.hit, _pack((reacts, total, *v, *internal))))
    if opt.capture:
        # read back what was written: the record holds the particles' values bit for bit, which a
        # second evaluation of the collision, fused differently, does not
        _, v_after, int_after = _pairs_of(p, wi, wj)
        rec = rec._replace(post=_scatter(rec.post, m_lane, (*v_after, *int_after)))
    if opt.capture == "pairs":
        rec = rec._replace(third=_put_at(m_lane, rec.third, jnp.where(offered, sk, NONE)))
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
    if opt.capture == "pairs":  # rejected too: the score of a rejection needs their velocities
        _, v, internal = _pairs_of(state.p, pi, pj)
        rec = rec._replace(pre=_scatter(rec.pre, jnp.where(certain, lane, L), (*v, *internal)))
    at_res = jnp.where(certain, lane, L)
    rec = rec._replace(q=_put_at(at_res, rec.q, jnp.where(accept, -q, q)))

    # what is left
    left = valid & ~certain & (a.k < stop[a.cell])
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


def _pack(tree):
    """The leaves ``[m]`` or ``[m, n]`` side by side as f64 columns (exact: the integers are
    levels and flags)."""
    leaves = [x.astype(jnp.float64) for x in jax.tree.leaves(tree)]
    return jnp.concatenate([x.reshape(x.shape[0], -1) for x in leaves], axis=1)


def _unpack(rows, like):
    """``rows`` as the tree ``like`` that `_pack` was given."""
    leaves, treedef = jax.tree.flatten(like)
    out, at = [], 0
    for x in leaves:
        n = int(np.prod(x.shape[1:]))
        out.append(rows[:, at : at + n].reshape(-1, *x.shape[1:]).astype(x.dtype))
        at += n
    return jax.tree.unflatten(treedef, out)


def _hit_like(p, L):
    """The shape of what `_commit_chunk` packs: reacts, total, v and internal of I and J."""
    v = jnp.zeros((L, 3))
    one = jax.tree.map(functools.partial(_zero_rows, L), p.internal)
    return jnp.zeros(L, bool), jnp.zeros(L), v, v, one, one


def _reacting(opt: Opt):
    return opt.rx is not None and opt.rx.n_reactions > 0


def _empty_log(p, L, opt: Opt):
    like = _hit_like(p, L)
    hit = jnp.zeros((L, _pack(like).shape[1])) if _reacting(opt) else None
    if opt.capture != "pairs":
        return Log(jnp.zeros(L), hit, (), like[2:] if opt.capture else (), None)
    return Log(jnp.zeros(L), hit, like[2:], like[2:], jnp.full(L, NONE, jnp.int32))


def _read_log(log: Log, p, L):
    reacts, total, *pre = _hit_like(p, L)
    if log.hit is not None:
        reacts, total, *pre = _unpack(log.hit, (reacts, total, *pre))
    accept = log.q < 0.0
    return Record(jnp.abs(log.q), accept, reacts, total, log.pre or tuple(pre), log.post, log.third)


def _zero_rows(L, a):
    return jnp.zeros((L, *a.shape[1:]), a.dtype)


def _undo(p: C.Particles, att: Attempts, rec: Record, late):
    """``p`` without the collisions of the lanes ``late``: a particle gets back what it had before
    the first of them (its earlier collisions stay).  No second copy of the arrays is needed."""
    n_rows = p.v.shape[0]
    wrote = late & rec.accept & ~rec.reacts
    both = _join(att.pi, att.pj)
    first = _first(wrote, both, att.k, n_rows)
    mine = _join(wrote, wrote) & (
        _join(att.k, att.k) == first.at[both].get(mode="fill", fill_value=INF)
    )
    both = jnp.where(mine, both, n_rows)
    v_i, v_j, int_i, int_j = rec.pre
    old = jax.tree.map(_join, int_i, int_j)
    return p._replace(
        v=_put_at(both, p.v, _join(v_i, v_j)), internal=_scatter(p.internal, both, old)
    )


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
        third=put(full.third, jnp.where(hit, rec.third, NONE)),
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


def _reaction_step(state: Pass, fix: Fixed, t, opt: Opt):
    """The reacting attempt of each cell that has one: the body of the scan, one slot wide."""
    stop = state.stop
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
    out = C.collide_pair(t, rx, cfg, C.performed(cfg, reaction), s.species, s.v, s.internal, d)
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
        what = (merges, reaction, total, before_count, pk, a, cells)
        ev = _capture_reactions(ev, p, s, out, *what, opt)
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


def _capture_reactions(ev, p, s, out, merges, reaction, total, count, pk, a, cells, opt: Opt):
    """The attempts of :func:`_reaction_step` in the record of either kind."""
    if opt.capture == "events":
        return _log_reactions(ev, p, s, out, C.performed(opt.cfg, reaction), pk, a, cells)
    third = jnp.where(s.offered, s.species[2], NONE)
    before = jnp.stack([*s.species[:2], jnp.where(merges, third, NONE)], axis=-1)
    row = C.ReactPairs(
        s.slots[0], s.slots[1], pk, s.accept, reaction, total, count, third,
        before, jnp.stack(out.species, axis=-1), *s.v, *out.v, *s.internal, *out.internal,
    )  # fmt: skip
    return _record_reaction(ev, row, s, a, cells)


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


def _block(rows, at, block):
    """``block`` written at row ``at`` of an :class:`EventLog` array."""
    at = jnp.minimum(at, rows.shape[0] - block.shape[0])
    return lax.dynamic_update_slice(rows, block.astype(rows.dtype), (at, jnp.int32(0)))


def _packed_rows(mask, tree):
    """``tree`` with the rows of ``mask`` in front, and their number."""
    size = mask.shape[0]
    at = jnp.minimum(_indices(mask, size), size - 1)
    return _take(tree, at), jnp.sum(mask, dtype=jnp.int32)


def _log_lanes(ev: EventLog, att, rec, hit):
    """Append the resolved accepted collisions of a pass."""
    none = jnp.full(att.k.shape, NONE, jnp.int32)
    ints = jnp.stack([att.cell, att.k, att.pi, att.pj, none], axis=1)
    (ints, vals), n = _packed_rows(hit, (ints, _pack(rec.post)))
    return ev._replace(
        n=ev.n + n, ints=_block(ev.ints, ev.n, ints), vals=_block(ev.vals, ev.n, vals)
    )


def _log_reactions(ev: EventLog, p, s, out, reaction, pk, a, cells):
    """Append the collisions of :func:`_reaction_step`, reacting ones also to the short list;
    ``p``: the particles after them."""
    size = cells.shape[0]
    ints = jnp.stack([cells, a, *s.slots[:2], reaction], axis=1)
    _, v, internal = _pairs_of(p, *s.slots[:2])  # as written; a destroyed J kept its last state
    vals = _pack((*v, *internal))
    reacts = s.accept & (reaction >= 0)
    row = ev.n + prefix_count(s.accept) - 1
    third = jnp.where(s.offered, s.species[2], NONE)
    short = jnp.stack([row, pk, *out.species, third], axis=1)
    short_vals = _pack((C._fill(p.x, s.slots[0]), *C._read(p, pk)[1:]))
    (ints, vals), n = _packed_rows(s.accept, (ints, vals))
    (short, short_vals), n_react = _packed_rows(reacts, (short, short_vals))
    assert short.shape[0] == size
    return EventLog(
        ev.n + n,
        _block(ev.ints, ev.n, ints),
        _block(ev.vals, ev.n, vals),
        ev.n_react + n_react,
        _block(ev.react_ints, ev.n_react, short),
        _block(ev.react_vals, ev.n_react, short_vals),
    )


def _pass(state: Pass, fix: Fixed, t, opt: Opt, L):
    """The cells' next segments, on ``L`` attempt lanes."""
    n_cells = fix.n.shape[0]
    att, total, taken = _layout(state, fix, L)
    first = Round(
        state.p,
        jnp.arange(L, dtype=jnp.int32),
        total,
        jnp.full(n_cells, INF),
        _empty_log(state.p, L, opt),
        jnp.int32(0),
        jnp.int32(0),
    )
    end = _run_rounds(first, att, state.count, state.member, fix, t, opt)
    stop, rec = end.stop, _read_log(end.rec, state.p, L)
    limit = stop[att.cell]
    seen = (jnp.arange(L) < total) & (att.k <= limit)
    keep = seen & (att.k < limit)
    p = _undo(end.p, att, rec, (jnp.arange(L) < total) & ~seen) if _reacting(opt) else end.p
    tot = _tally_pass(state.tot, att, rec, seen, keep, fix)
    tot = tot._replace(
        passes=tot.passes + 1, rounds=tot.rounds + end.rounds, waves=tot.waves + end.waves
    )
    code = _lane_code(state.code, att, rec, keep, state.p.v.shape[0] - opt.lanes.born)
    ev = state.ev
    if opt.capture == "events":
        ev = _log_lanes(ev, att, rec, keep & rec.accept)
    elif opt.capture:
        ev = _record_lanes(ev, att, rec, keep, state.p.v.shape[0])
        full = _capture_lanes(ev.full, att, rec, keep, state.count, state.p.species)
        ev = ev._replace(full=full)
    start = jnp.where(stop < INF, stop, jnp.where(taken, fix.n, state.start))
    return state._replace(p=p, tot=tot, ev=ev, code=code, start=start, stop=stop)


def _again(state: Pass, fix: Fixed, t, opt: Opt, L):
    """The reactions that ended the last pass, then the next one.  In this order no branch is
    needed: a ``lax.cond`` around the reactions would copy the particle arrays."""
    if _reacting(opt):
        state = _reaction_step(state, fix, t, opt)
    return _pass(state, fix, t, opt, L)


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


def _event_sizes(lanes: Lanes, n_part):
    return lanes.events or max(1, n_part // 2), lanes.reacting or 2 * lanes.born


def _empty_events(p, lanes: Lanes, block):
    n_part = p.v.shape[0] - lanes.born
    size, reacting = _event_sizes(lanes, n_part)
    one = _pack(jax.tree.map(functools.partial(_zero_rows, 1), p.internal)).shape[1]
    rows, short = size + block, reacting + lanes.reactions
    zero = jnp.int32(0)
    return EventLog(
        zero, jnp.zeros((rows, 5), jnp.int32), jnp.zeros((rows, 6 + 2 * one)),
        zero, jnp.zeros((short, 6), jnp.int32), jnp.zeros((short, p.x.shape[1] + 3 + one)),
    )  # fmt: skip


def _masked(used, a, fill):
    return jnp.where(used.reshape(used.shape + (1,) * (a.ndim - 1)), a, fill)


def _events(ev: EventLog, p, lookup, sigma, n_att, lanes: Lanes, n_part, reacting):
    """The log as :class:`capture.Events`, provisional slots replaced by the final ones."""
    size, size_r = _event_sizes(lanes, n_part)
    used = jnp.arange(size) < ev.n
    cell, k, pi, pj, reaction = (ev.ints[:size, c] for c in range(5))
    zeros = functools.partial(_zero_rows, 0)
    v, one = jnp.zeros((0, 3)), jax.tree.map(zeros, p.internal)
    vals = _unpack(_masked(used, ev.vals[:size], 0.0), (v, v, one, one))
    short, on = None, jnp.arange(size_r) < ev.n_react
    if reacting:
        ints = ev.react_ints[:size_r]
        x, v_k, int_k = _unpack(_masked(on, ev.react_vals[:size_r], 0.0), (zeros(p.x), v, one))
        slot = jnp.where(on, lookup[ints[:, 1]], n_part)
        row = jnp.where(on, ints[:, 0], size)
        short = Reactions(
            row, slot, _masked(on, ints[:, 2:5], NONE), _masked(on, ints[:, 5], NONE), x, v_k, int_k
        )
    lost = jnp.maximum(ev.n - size, 0) + jnp.maximum(ev.n_react - size_r, 0)
    return TakenEvents(
        jnp.minimum(ev.n, size), jnp.where(used, cell, n_att.shape[0]), jnp.where(used, k, 0),
        jnp.where(used, lookup[pi], n_part), jnp.where(used, lookup[pj], n_part), *vals,
        jnp.where(used, reaction, NONE), short, sigma, n_att, lost,
    )  # fmt: skip


def _start(p, member, counts, sigma, rx, lanes, a_max, capture, block):
    n_cells, none = counts.shape[0], p.v.shape[0]
    shape = (a_max, n_cells)
    ev = _empty_events(p, lanes, block) if capture == "events" else None
    if capture == "pairs":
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
    stop = jnp.full(n_cells, INF)
    code = Code(jnp.int64(0), jnp.zeros(lanes.born, jnp.int64))
    return Pass(p, member, counts.astype(jnp.int32), start, stop, zero, born, tot, ev, code)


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
    adds the pass, round and fixed-point counts to ``Diagnostics.chem``.  ``capture="events"``
    returns, in place of the dense ``(ReactPairs, sigma)`` of ``capture=True``, one compact
    :class:`~jax_dsmc.chem.capture.Events` (sizes: ``Lanes.events``, ``Lanes.reacting``)."""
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
    capture = capture if isinstance(capture, str) else ("pairs" if capture else "")
    most = a_max * n_cells  # a lane holds at least one whole cell, and never needs more than all
    wide, narrow = (min(max(size, a_max), most) for size in (lanes.attempts, lanes.again))
    init = _start(p, member, table.counts, sigma, rx, lanes, a_max, capture, max(wide, narrow))
    opt = Opt(rx, cfg, lanes, capture)
    first = _pass(init, fix, t, opt, wide)
    again = functools.partial(_again, fix=fix, t=t, opt=opt, L=narrow)
    end = lax.while_loop(functools.partial(_unfinished, n=fix.n), again, first)
    p, lookup = _relabel(end.p, end.born, end.used, free, static.N)
    slots = lookup[static.N : static.N + lanes.born]
    checksum = C.checksum(end.code.total + jnp.sum(end.code.born * slots), state, table, n)
    diag = _diagnostics(end.tot, n, a_max, checksum, params.fnum, sigma, stats)
    vremax = jnp.maximum(cstate.vremax, end.tot.qmax[:, None, None])
    result = (C.store(state, p), CollideState(vremax, remainder), diag)
    if not capture:
        return result
    if capture == "events":
        events = _events(end.ev, end.p, lookup, sigma, fix.n, lanes, static.N, _reacting(opt))
        return (*result, events)
    ev = end.ev
    pi, pj, pk = (lookup[x] for x in (ev.pi, ev.pj, ev.pk))
    pairs = ev.full._replace(pi=pi, pj=pj, pk=pk, accept=ev.accept, reaction=ev.reaction)
    return (*result, pairs, sigma)
