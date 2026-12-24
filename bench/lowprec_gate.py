#!/usr/bin/env python3
"""Gate for packed fixed-point particle storage (one A100, minutes).  sparta_jax is not modified.

    python3 bench/lowprec_gate.py --out $RESULTS_DIR/lowprec            # the job (parts A E F D B C)
    python3 bench/lowprec_gate.py --smoke --out /tmp/lowprec            # 10K particles, any backend

Storages of the reflecting-box step (move, sort, collide):
    today    sim3d.run as it is (fp64)
    f64one   fp64, boundary-hit and alive counts in one reduction with the move
    f32      fp32 velocity, position = fp32 fraction of the particle's cell (State.cell)
    p32v64   position 3 x 10 bits (fraction of the cell), velocity 3 x 21 bits, +-32 v0
    p32v32   position 3 x 10 bits, velocity 11/11/10 bits, +-8 v0
v0 = sqrt(2kT/m).  Packed tricks: time-coherent displacement rounding (``coherent``), momentum
exact in integers, mean energy corrected for the rounding variance (``sheppard``).

Parts: A speed, B accuracy over seeds, C energy drift over 10k steps, D position error against
fp64, E the sphere deck's contended histograms, F bits needed next to a wall.  ``--decks``,
``--sizes`` and ``--variants`` narrow part A (``SPEED``: also ways to keep the hit / alive counters
in the move's kernel); ``--hlo`` saves each compiled part-A program.  Every result is
one JSON row, appended (and printed) as soon as it exists.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import math
import os
import sys
import time
from typing import NamedTuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import sparta_jax  # noqa: E402, F401  (x64)
from sparta_jax import decks as D  # noqa: E402
from sparta_jax import geometry3d as G3  # noqa: E402
from sparta_jax import rng  # noqa: E402
from sparta_jax import sim3d as S  # noqa: E402

F32, I32, U32, U64 = jnp.float32, jnp.int32, jnp.uint32, jnp.uint64
TUNED = {"collide_mode": "prefix", "sort": "full"}  # bench/configs/pm-gpu.json, collide
PB = 10  # position bits per axis
PN = 1 << PB
SUB = 16  # sub-lattice bits of the displacement: S in 2^-26 cells, |move| < 32 cells per step
ONE_M = float(np.nextafter(np.float32(1), np.float32(0)))  # largest fp32 below 1
VBITS = {"p32v64": (21, 21, 21), "p32v32": (11, 11, 10)}
VRANGE = {"p32v64": 32.0, "p32v32": 8.0}  # in v0


class Variant(NamedTuple):
    name: str
    store: str  # f64one | f32 | p32v64 | p32v32
    coherent: bool = True
    sheppard: bool = True
    count: str = "sum2"  # hit / alive counters: see COUNTS
    fold: bool = False  # packed: mirrors in closed form instead of three select passes


V_F64 = Variant("f64one", "f64one")
V_F32 = Variant("f32", "f32")
V_64 = Variant("p32v64", "p32v64")
V_32 = Variant("p32v32", "p32v32")
# XLA splits the move into two kernels that pass 10 boolean arrays when it feeds a counter (A100,
# job 63800652: p32v64 64 bytes per particle-step instead of 32, 2.0x slower).  Ways to count:
#   sum2     one variadic reduction with the move (split)
#   nocount  none: the ceiling
#   pack     hits and alive in one int64 sum
#   lag      hits stored as int8 (-1 dead), summed at the next step from the stored array (free only:
#            it borrows State.order)
COUNTS = ("nocount", "pack", "lag")
# today-store: sim3d.run with Config.hits = "store" (hits kept in the State, summed in the move)
SPEED = {"today": None, "today-store": None, "f64one": V_F64, "f32": V_F32, "p32v64": V_64, "p32v32": V_32}  # None: sim3d.run
for _v in (V_F64, V_64, V_32):
    SPEED |= {f"{_v.name}-{c}": _v._replace(name=f"{_v.name}-{c}", count=c) for c in COUNTS}
for _v in (V_64, V_32):
    SPEED |= {f"{_v.name}-fold{t}": _v._replace(name=f"{_v.name}-fold{t}", fold=True, count=c)
              for t, c in (("", "sum2"), ("-pack", "pack"), ("-lag", "lag"))}


def spacing(store):
    """Velocity lattice spacing per axis, in v0."""
    return tuple(2.0 * VRANGE[store] / (1 << b) for b in VBITS[store])


# ---------------------------------------------------------------------------------------------
# packing
# ---------------------------------------------------------------------------------------------


def pack_v(iv, store):
    bits = VBITS[store]
    T = U64 if store == "p32v64" else U32
    w, sh = jnp.zeros(iv[0].shape, T), 0
    for a in range(3):
        w = w | ((iv[a] + (1 << (bits[a] - 1))).astype(T) << T(sh))
        sh += bits[a]
    return w


def unpack_v(w, store):
    bits = VBITS[store]
    T = w.dtype.type
    out, sh = [], 0
    for b in bits:
        out.append(((w >> T(sh)) & T((1 << b) - 1)).astype(I32) - (1 << (b - 1)))
        sh += b
    return out


def pack_x(k):
    return k[0].astype(U32) | (k[1].astype(U32) << np.uint32(PB)) | (k[2].astype(U32) << np.uint32(2 * PB))


def unpack_x(w):
    return [((w >> np.uint32(PB * a)) & np.uint32(PN - 1)).astype(I32) for a in range(3)]


def clip_v(iv, store):
    """Symmetric range (a mirror stays exact); returns the clipped ints and whether any clipped."""
    m = [(1 << (b - 1)) - 1 for b in VBITS[store]]
    out = [jnp.clip(iv[a], -m[a], m[a]) for a in range(3)]
    return out, (out[0] != iv[0]) | (out[1] != iv[1]) | (out[2] != iv[2])


def to_store(st: S.State, cfg: S.Config, store):
    """fp64 State -> the storage's State (unused fields None).  Copies first, so the source
    survives the donating runs (jit may return an unchanged input's own buffer)."""
    return _to_store(jax.tree.map(jnp.copy, st), cfg, store)


@functools.partial(jax.jit, static_argnames=("cfg", "store"))
def _to_store(st: S.State, cfg: S.Config, store):
    if store == "f64one":
        return st
    g = S._unravel_local(jnp.minimum(st.cell, cfg.ncell_local - 1), cfg)
    pos, vel = (st.x, st.y, st.z), (st.vx, st.vy, st.vz)
    f = [(pos[a] - cfg.lo[a]) / cfg.h[a] - g[a] for a in range(3)]
    st = st._replace(vremax=st.vremax.astype(F32), remain=st.remain.astype(F32))
    if store == "f32":
        f = [jnp.clip(q.astype(F32), 0.0, F32(ONE_M)) for q in f]
        v = [q.astype(F32) for q in vel]
        return st._replace(x=f[0], y=f[1], z=f[2], vx=v[0], vy=v[1], vz=v[2])
    k = [jnp.clip(jnp.floor(q * PN).astype(I32), 0, PN - 1) for q in f]
    d = spacing(store)
    iv = [jnp.round(vel[a] / (cfg.vscale * d[a])).astype(I32) for a in range(3)]
    iv, _ = clip_v(iv, store)
    return st._replace(x=pack_x(k), y=None, z=None, vx=pack_v(iv, store), vy=None, vz=None)


@functools.partial(jax.jit, static_argnames=("cfg", "store"))
def from_store(st: S.State, cfg: S.Config, store):
    """(positions, velocities) in SI fp64."""
    if store == "f64one":
        return [st.x, st.y, st.z], [st.vx, st.vy, st.vz]
    g = S._unravel_local(jnp.minimum(st.cell, cfg.ncell_local - 1), cfg)
    if store == "f32":
        f = [q.astype(jnp.float64) for q in (st.x, st.y, st.z)]
        v = [q.astype(jnp.float64) for q in (st.vx, st.vy, st.vz)]
    else:
        f = [(q + 0.5) / PN for q in unpack_x(st.x)]
        d = spacing(store)
        v = [q * (cfg.vscale * d[a]) for a, q in enumerate(unpack_v(st.vx, store))]
    return [cfg.lo[a] + (g[a] + f[a]) * cfg.h[a] for a in range(3)], v


# ---------------------------------------------------------------------------------------------
# move
# ---------------------------------------------------------------------------------------------


def sum2(a, b):
    """Two int32 sums as one variadic reduction (one kernel with its producers)."""
    z = jnp.int32(0)
    return jax.lax.reduce((a.astype(I32), b.astype(I32)), (z, z), lambda p, q: (p[0] + q[0], p[1] + q[1]), (0,))


def counted(st, nb, alive, V):
    """(state, wall hits, alive) by the variant's counter."""
    hits = jnp.where(alive, nb, 0)
    if V.count == "sum2":
        return st, *sum2(hits, alive)
    if V.count == "pack":
        t = jnp.sum((hits.astype(jnp.int64) << 32) | alive.astype(jnp.int64))
        return st, (t >> 32).astype(I32), (t & 0xFFFFFFFF).astype(I32)
    if V.count == "lag":  # this step's numbers are summed at the next step (run shifts them back)
        return st._replace(order=jnp.where(alive, nb, -1).astype(jnp.int8)), *lagged(st.order)
    return st, jnp.int32(0), jnp.int32(0)


def lagged(h):
    return sum2(jnp.maximum(h, 0), h >= 0)


def _fold(g, k, iv, n):
    """Three _mirror passes in closed form: cell, sub-cell position, velocity, hits (|move| < 3 boxes)."""
    q = jnp.floor_divide(g, n)
    r, odd = g - q * n, (q & 1) == 1
    return jnp.where(odd, n - 1 - r, r), jnp.where(odd, PN - 1 - k, k), jnp.where(odd, -iv, iv), jnp.abs(q)


def _mirror(g, n):
    """One reflection pass on integer cell indices."""
    below, above = g < 0, g >= n
    return jnp.where(below, -1 - g, jnp.where(above, 2 * n - 1 - g, g)), below | above


def move(st: S.State, dt, istep, cfg: S.Config, V: Variant):
    """Straight move in the reflecting box: (state, wall hits, alive)."""
    Cl = cfg.ncell_local
    alive = st.cell < Cl
    keep = lambda new, old: jnp.where(alive, new, old)  # noqa: E731
    if V.store == "f64one":
        xn, vn, _e, nb, _o = S._straight((st.x, st.y, st.z), (st.vx, st.vy, st.vz), dt, cfg)
        g = S._end_cell(xn, cfg)
        cell = keep(S._gid(g, cfg), st.cell).astype(I32)
        st, hits, na = counted(st, nb, alive, V)
        return st._replace(x=keep(xn[0], st.x), y=keep(xn[1], st.y), z=keep(xn[2], st.z), vx=keep(vn[0], st.vx),
                           vy=keep(vn[1], st.vy), vz=keep(vn[2], st.vz), cell=cell), hits, na
    g0 = S._unravel_local(jnp.minimum(st.cell, Cl - 1), cfg)
    g, nb = [], jnp.zeros(st.cell.shape, I32)
    if V.store == "f32":
        pos, vel, fs, vs = (st.x, st.y, st.z), (st.vx, st.vy, st.vz), [], []
        for a in range(3):
            y = pos[a] + (dt / cfg.h[a]).astype(F32) * vel[a]
            fl = jnp.floor(y)
            y = jnp.minimum(y - fl, F32(ONE_M))  # -tiny + 1 rounds to 1
            ga, va = g0[a] + fl.astype(I32), vel[a]
            for _ in range(3):
                ga, m = _mirror(ga, cfg.n[a])
                y, va, nb = jnp.where(m, F32(ONE_M) - y, y), jnp.where(m, -va, va), nb + m
            g.append(ga)
            fs.append(y)
            vs.append(va)
        new = dict(x=keep(fs[0], st.x), y=keep(fs[1], st.y), z=keep(fs[2], st.z), vx=keep(vs[0], st.vx),
                   vy=keep(vs[1], st.vy), vz=keep(vs[2], st.vz))
    else:
        ks, ivs, d = unpack_x(st.x), unpack_v(st.vx, V.store), spacing(V.store)
        slot = jnp.arange(st.cell.shape[0], dtype=U32)
        for a in range(3):
            # displacement in 2^-(PB+SUB) cells; the coherent rounding is
            # floor(S n + phi) - floor(S (n - 1) + phi), exact in wrapping integers
            c = (dt * (cfg.vscale * d[a] / cfg.h[a] * float(1 << (PB + SUB)))).astype(F32)
            s = jnp.round(ivs[a].astype(F32) * c).astype(I32)
            if V.coherent:
                phi = (slot * np.uint32((0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D)[a])) >> np.uint32(32 - SUB)
                acc = (s.astype(U32) * (istep - 1).astype(U32) + phi) & np.uint32((1 << SUB) - 1)
                acc = acc.astype(I32)
            else:
                acc = 1 << (SUB - 1)
            p = ks[a] + ((s + acc) >> SUB)
            ga, k, iv = g0[a] + (p >> PB), p & (PN - 1), ivs[a]
            if V.fold:
                ga, k, iv, m = _fold(ga, k, iv, cfg.n[a])
                nb = nb + m
            for _ in range(0 if V.fold else 3):
                ga, m = _mirror(ga, cfg.n[a])
                k, iv, nb = jnp.where(m, PN - 1 - k, k), jnp.where(m, -iv, iv), nb + m
            g.append(ga)
            ks[a], ivs[a] = k, iv
        new = dict(x=keep(pack_x(ks), st.x), vx=keep(pack_v(ivs, V.store), st.vx))
    cell = keep(S._gid(g, cfg), st.cell).astype(I32)
    st, hits, na = counted(st, nb, alive, V)
    return st._replace(cell=cell, **new), hits, na


# ---------------------------------------------------------------------------------------------
# collide: sim3d's "prefix" NTC in fp32, on either storage
# ---------------------------------------------------------------------------------------------


def uniform32(key, ctr):
    """Top 24 bits of rng.uniform's integer: fp32 in [0, 1 - 2^-24]."""
    z = rng.mix64(key + (jnp.asarray(ctr).astype(U64) + np.uint64(1)) * rng.GOLDEN)
    return (z >> np.uint64(40)).astype(F32) * F32(2.0**-24)


def scatter_vss(du, dv, dw, vr2, u3, u4, cfg):
    """CollideVSS post-collision relative velocity (fp32)."""
    vr, d2 = jnp.sqrt(vr2), dv * dv + dw * dw
    big = d2 > 0.0
    d = jnp.sqrt(jnp.where(big, d2, 1.0))
    q = 2.0 * u4 ** F32(1.0 / cfg.alpha)  # 1 + cos chi
    cosx, sinx = q - 1.0, jnp.sqrt(q * (2.0 - q))
    eps = u3 * F32(2.0 * math.pi)
    se, ce = jnp.sin(eps), jnp.cos(eps)
    ua = jnp.where(big, cosx * du + sinx * d * se, cosx * du)
    vb = jnp.where(big, cosx * dv + sinx * (vr * dw * ce - du * dv * se) / d, sinx * du * ce)
    wc = jnp.where(big, cosx * dw - sinx * (vr * dv * ce + du * dw * se) / d, sinx * du * se)
    return ua, vb, wc


def attempt(vel, vremax, cells, act, k, st, npc, seed, istep, cfg, V):
    """Attempt k in each cell of ``cells``: (vel, vremax, accepted, clipped)."""
    Cl, N = cfg.ncell_local, cfg.capacity
    key = rng.step_key(seed, istep, S.S_COLL)
    ctr = S._ctr(cells, 5, 0) + jnp.asarray(k, U64) * np.uint64(5 * Cl)
    u = [uniform32(key, ctr + np.uint64(q)) for q in range(5)]
    n = npc[cells]
    nf = n.astype(F32)
    i = jnp.minimum((nf * u[0]).astype(I32), n - 1)
    j = jnp.minimum(((nf - 1.0) * u[1]).astype(I32), n - 2)
    j = j + (j >= i)
    base = st.start[cells]
    pi, pj = (st.order[jnp.clip(base + q, 0, N - 1)] for q in (i, j))
    packed = V.store != "f32"
    if packed:
        a, b = unpack_v(vel[0][pi], V.store), unpack_v(vel[0][pj], V.store)
        dl = spacing(V.store)
        P = [a[q] + b[q] for q in range(3)]
        g = [(a[q] - b[q]).astype(F32) * F32(dl[q]) for q in range(3)]  # in v0
        pref = F32(cfg.prefactor * cfg.vscale ** (2.0 * (1.0 - cfg.omega)))
    else:
        a, b = [q[pi] for q in vel], [q[pj] for q in vel]
        g = [a[q] - b[q] for q in range(3)]
        pref = F32(cfg.prefactor)
    vr2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2]
    vre = vr2 ** F32(1.0 - cfg.omega) * pref
    vm = vremax[cells]
    vm = jnp.where(act, jnp.maximum(vre, vm), vm)
    accept = act & (vm > 0.0) & (vre / jnp.where(vm > 0.0, vm, 1.0) >= u[2])
    gn = scatter_vss(*g, vr2, u[3], u[4], cfg)
    clipped = jnp.zeros(cells.shape, bool)
    if packed:
        if V.sheppard:  # rounding adds sum(dl^2) / 3 to |g|^2 on average: take it out first
            s2 = F32(sum(q * q for q in dl) / 3.0)
            sc = jnp.sqrt(jnp.maximum(vr2 - s2, 0.0) / jnp.where(vr2 > 0.0, vr2, 1.0))
            gn = [q * sc for q in gn]
        an = [jnp.floor(0.5 * (P[q].astype(F32) + gn[q] * F32(1.0 / dl[q])) + 0.5).astype(I32) for q in range(3)]
        bn = [P[q] - an[q] for q in range(3)]  # momentum exact
        an, c1 = clip_v(an, V.store)
        bn, c2 = clip_v(bn, V.store)
        clipped = accept & (c1 | c2)
        an, bn = [pack_v(an, V.store)], [pack_v(bn, V.store)]
    else:
        cm = [0.5 * (a[q] + b[q]) for q in range(3)]
        an, bn = [cm[q] + 0.5 * gn[q] for q in range(3)], [cm[q] - 0.5 * gn[q] for q in range(3)]
    vel = tuple(S._put_pair(v, accept, pi, pj, p, q, cfg) for v, p, q in zip(vel, an, bn, strict=True))
    vremax = vremax.at[jnp.where(act, cells, Cl)].set(vm, mode="drop")
    return vel, vremax, accept, clipped


def collide(st: S.State, dt, seed, istep, consts, cfg: S.Config, V: Variant):
    """sim3d.collide (prefix mode, no unroll) with fp32 cell arithmetic."""
    Cl = cfg.ncell_local
    npc = st.start[1 : Cl + 1] - st.start[:Cl]
    nf = npc.astype(F32)
    att = 0.5 * nf * (nf - 1.0) * st.vremax * dt.astype(F32) * F32(cfg.fnum) / consts.volume.astype(F32) + st.remain
    fl = jnp.floor(att)
    live = npc > 1
    natt = jnp.where(live, fl, 0.0).astype(I32)
    remain = jnp.where(live, att - fl, st.remain)
    kmax = jnp.max(natt)
    by_count, m_of_k = S._prefix_order(natt, Cl)
    sizes = S._prefix_sizes(Cl, cfg.collide_ladder)
    stops = S._prefix_stops(m_of_k, kmax, sizes)
    vel = (st.vx,) if V.store != "f32" else (st.vx, st.vy, st.vz)
    # carry[4] must be k: sim3d._prefix_cond reads it
    carry = (vel, st.vremax, jnp.int32(0), jnp.int32(0), jnp.int32(0))

    def body(c, size, reps):
        vel, vremax, nc, ncl, k = c
        cells = by_count[:size]
        n, ok, clip = natt[cells], 0, 0
        for r in range(reps):
            vel, vremax, a, b = attempt(vel, vremax, cells, k + r < n, k + r, st, npc, seed, istep, cfg, V)
            ok, clip = ok + a.astype(I32), clip + b.astype(I32)
        return vel, vremax, nc + S._isum(ok), ncl + S._isum(clip), k + reps

    for b, size in enumerate(sizes):
        reps = cfg.collide_tail if b == len(sizes) - 1 else 1
        carry = jax.lax.while_loop(
            functools.partial(S._prefix_cond, stop=stops[b]), functools.partial(body, size=size, reps=reps), carry
        )
    vel, vremax, nc, ncl, _k = carry
    st = st._replace(vx=vel[0], vremax=vremax, remain=remain)
    if V.store == "f32":
        st = st._replace(vy=vel[1], vz=vel[2])
    return st, S._isum(natt), nc, ncl


def step(st, istep, dt, seed, consts, cfg, V):
    st, hits, alive = move(st, dt, istep, cfg, V)
    natt = nc = ncl = jnp.int32(0)
    if cfg.collide:
        st = S.sort_full(st, cfg)
        if V.store == "f64one":
            st, natt, nc = S.collide(st, dt, seed, istep, consts, cfg)
        else:
            st, natt, nc, ncl = collide(st, dt, seed, istep, consts, cfg, V)
    else:
        st = st._replace(start=st.start.at[cfg.ncell_local].set(alive))
    return st, {"np": alive, "nattempt": natt, "ncoll": nc, "nbound": hits, "nclip": ncl}


@functools.partial(jax.jit, static_argnames=("cfg", "nsteps", "V"), donate_argnames=("st",))
def run(st, step0, dt, seed, consts, cfg, nsteps, V):
    steps = jnp.asarray(step0, I32) + 1 + jnp.arange(nsteps, dtype=I32)
    dt, seed = jnp.asarray(dt, jnp.float64), jnp.asarray(seed, U64)
    order = st.order
    if V.count == "lag":
        st = st._replace(order=jnp.zeros(order.shape, jnp.int8))
    st, stats = jax.lax.scan(lambda s, i: step(s, i, dt, seed, consts, cfg, V), st, steps)
    if V.count == "lag":
        for k, last in zip(("nbound", "np"), lagged(st.order), strict=True):
            stats[k] = jnp.concatenate([stats[k][1:], last[None]])
        st = st._replace(order=order)
    return st, stats


def advance(st, step0, dt, seed, consts, cfg, nsteps, V):
    """``V`` None: today's sim3d.run."""
    if V is None:
        st, stats = S.run(st, step0, dt, seed, consts, cfg, nsteps)
        return st, {k: getattr(stats, k) for k in ("np", "nattempt", "ncoll", "nbound")}
    return run(st, step0, dt, seed, consts, cfg, nsteps, V)


@functools.partial(jax.jit, static_argnames=("cfg", "store"))
def moments(st, cfg, store):
    """fp64: mean v^2 / (1.5 v0^2) (1 at the deck's temperature), kurtosis of the peculiar
    components (1 for a Maxwellian), variance / mean of the cell counts."""
    _x, v = from_store(st, cfg, store)
    al = st.cell < cfg.ncell_local
    n = jnp.sum(al)
    w = [jnp.where(al, q / cfg.vscale, 0.0) for q in v]
    e = sum(jnp.sum(q * q) for q in w) / n
    k4 = sum(jnp.sum(q**4) for q in w) / (3 * n)
    c = jnp.zeros(cfg.ncell_local + 1, I32).at[jnp.minimum(st.cell, cfg.ncell_local)].add(1)[:-1].astype(jnp.float64)
    return {"T": e / 1.5, "kurt": k4 / (3.0 * (e / 3.0) ** 2), "count_var": jnp.var(c) / jnp.mean(c)}


# ---------------------------------------------------------------------------------------------
# the parts
# ---------------------------------------------------------------------------------------------


class Out:
    def __init__(self, d):
        os.makedirs(d, exist_ok=True)
        self.path, self.t0 = os.path.join(d, "rows.jsonl"), time.perf_counter()

    def __call__(self, part, **kw):
        row = {"part": part, "device": jax.devices()[0].device_kind, "jax": jax.__version__, "job": os.environ.get("SLURM_JOB_ID", ""), **kw}
        with open(self.path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[{time.perf_counter() - self.t0:6.1f} s] {part} " + " ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in kw.items()), flush=True)


def start(deck_name, n, seed):
    """Created and equilibrated (the deck's 30 steps) fp64 state."""
    deck = D.make(deck_name, *D.size_xyz(n))
    geo = G3.build(deck)
    cfg, consts, geo = S.make(deck, geo, **TUNED)
    st = S.create_particles(cfg, consts, geo, deck.temp, deck.vstream, seed)
    st, _ = S.run(S.reset_vremax(st, cfg), 0, deck.runs[0].dt, seed, consts, cfg, 30)
    return deck, cfg, consts, S.reset_vremax(st, cfg)


def host(stats):
    return {k: int(np.asarray(v, np.int64).sum()) for k, v in stats.items() if k != "np"}


def part_a(out, a):
    for n in a.sizes:
        for name in a.decks:
            deck, cfg0, consts, st0 = start(name, n, 1)
            dt, base = deck.runs[-1].dt, None
            for vname in a.variants:
                V = SPEED[vname]
                if V is not None and name != "free" and (V.store == "f64one" or V.count == "lag"):
                    continue
                store = "f64one" if V is None else V.store
                st, best, s0 = to_store(st0, cfg0, store), math.inf, 30
                cfg = cfg0
                if vname == "today-store":
                    cfg = dataclasses.replace(cfg0, hits="store")
                    st = st._replace(hits=jnp.zeros(cfg.capacity, jnp.int8))
                for rep in range(4):  # the first compiles
                    jax.block_until_ready(st)
                    t = time.perf_counter()
                    st, stats = advance(st, s0, dt, 1, consts, cfg, a.steps_a, V)
                    jax.block_until_ready((st, stats))
                    if rep:
                        best = min(best, time.perf_counter() - t)
                    s0 += a.steps_a
                if (V is None or V.count != "nocount") and int(np.asarray(stats["np"])[-1]) != deck.n_particles:
                    raise RuntimeError(f"{V}: particle count changed")
                mps = deck.n_particles * a.steps_a / best / 1e6
                base = mps if vname == "today" else base
                out("A", deck=name, n=n, variant=vname, mpsps=mps, speedup=mps / base if base else None,
                    ns_per_step_particle=1e3 / mps, **host(stats))
                if a.hlo:
                    args = (st, s0, dt, 1, consts, cfg, a.steps_a)
                    low = S.run.lower(*args) if V is None else run.lower(*args, V)
                    with open(os.path.join(a.out, f"hlo_{name}_{n}_{vname}.txt"), "w") as fh:
                        fh.write(low.compile().as_text())
                del st, stats
            del st0


def part_b(out, a):
    runs = {}
    for seed in range(1, a.seeds + 1):
        deck, cfg, consts, st0 = start("collide", a.n_acc, seed)
        for V in (None, V_F32, V_64, V_32):
            store = "f64one" if V is None else V.store
            st = to_store(st0, cfg, store)
            m0 = jax.device_get(moments(st, cfg, store))
            st, stats = advance(st, 30, deck.runs[-1].dt, seed, consts, cfg, a.steps_b, V)
            m, tot = jax.device_get(moments(st, cfg, store)), host(stats)
            r = {"dT": float(m["T"] / m0["T"] - 1), "kurt": float(m["kurt"]), "count_var": float(m["count_var"]),
                 "coll_rate": tot["ncoll"] / (deck.n_particles * a.steps_b), "att_rate": tot["nattempt"] / (deck.n_particles * a.steps_b)}
            nm = V.name if V else "today"
            runs.setdefault(nm, []).append(r)
            out("B", seed=seed, variant=nm, nclip=tot.get("nclip", 0), **r)
    for nm in list(runs)[1:]:  # paired by seed (same start state)
        for q in runs[nm][0]:
            d = np.array([x[q] - y[q] for x, y in zip(runs[nm], runs["today"], strict=True)])
            se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else 0.0
            out("B-summary", variant=nm, quantity=q, diff=float(d.mean()), se=float(se), t=float(d.mean() / se) if se else 0.0,
                today=float(np.mean([y[q] for y in runs["today"]])), seeds=len(d))


def part_c(out, a):
    deck, cfg, consts, st0 = start("collide", a.n_acc, 1)
    for V in (V_32._replace(name="p32v32-nocorr", sheppard=False), V_32, V_64, V_F32):
        st = to_store(st0, cfg, V.store)
        T0, nround = float(moments(st, cfg, V.store)["T"]), 0
        for c in range(a.chunks_c):
            st, stats = advance(st, 30 + c * a.steps_b, deck.runs[-1].dt, 1, consts, cfg, a.steps_b, V)
            tot = host(stats)
            nround += 2 * tot["ncoll"]
            pred = 0.0
            if V.store in VBITS and not V.sheppard:  # sum(dl^2) / 12 per rounding over 3/2 v0^2
                pred = nround / deck.n_particles * sum(q * q for q in spacing(V.store)) / 12.0 / 1.5
            if c in (0, a.chunks_c // 2 - 1, a.chunks_c - 1):
                out("C", variant=V.name, steps=(c + 1) * a.steps_b, dT=float(moments(st, cfg, V.store)["T"]) / T0 - 1,
                    predicted=pred, nclip=tot["nclip"])


def part_d(out, a):
    deck, cfg, consts, st0 = start("free", a.n_acc, 1)
    dt, nst = deck.runs[-1].dt, a.steps_b
    for V in (V_64, V_64._replace(name="p32v64-plainround", coherent=False), V_F32):
        st = to_store(st0, cfg, V.store)
        x0, v0 = from_store(st, cfg, V.store)  # fp64 run from exactly the stored state
        ref = jax.tree.map(jnp.copy, st0)._replace(x=x0[0], y=x0[1], z=x0[2], vx=v0[0], vy=v0[1], vz=v0[2])
        # from_store's arrays are donated below: keep what the wall-crossing count needs
        far = [jnp.floor((x0[q] - cfg.lo[q] + v0[q] * (dt * nst)) / (cfg.hi[q] - cfg.lo[q])) for q in range(3)]
        ref, _ = S.run(ref, 0, dt, 1, consts, cfg, nst)
        st, _ = advance(st, 0, dt, 1, consts, cfg, nst, V)
        x, _v = from_store(st, cfg, V.store)
        xr = (ref.x, ref.y, ref.z)
        al = np.asarray(st.cell) < cfg.ncell_local
        e = np.stack([np.asarray((x[q] - xr[q]) / cfg.h[q]) for q in range(3)])[:, al] * PN  # in delta
        nowall = np.stack([np.asarray(q) == 0 for q in far])[:, al]
        out("D", variant=V.name, steps=nst, rms_delta=float(np.sqrt((e**2).mean())), mean_delta=float(e.mean()),
            max_delta_no_wall=float(np.abs(e[nowall]).max()), max_delta=float(np.abs(e).max()),
            cell_differs=float((np.asarray(st.cell) != np.asarray(ref.cell))[al].mean()))


def timed(fn, *args, reps=40):
    f = jax.jit(fn)
    r = jax.block_until_ready(f(*args))
    best = math.inf
    for _ in range(3):
        t = time.perf_counter()
        for _ in range(reps):
            r = f(*args)
        jax.block_until_ready(r)
        best = min(best, (time.perf_counter() - t) / reps)
    return r, best * 1e3


def part_e(out, a):
    """The sphere deck's sizes at 4M (cluster logs: capacity 4907008, 3.958M alive, 409600
    cells, 0.0153 attempts per particle-step), random cells."""
    N, Cl, alive = a.sphere
    r = np.random.default_rng(0)
    key = np.full(N, Cl, np.int32)
    key[r.permutation(N)[:alive]] = r.integers(0, Cl, alive)
    key = jnp.asarray(key)
    natt = jnp.asarray(r.poisson(0.0153 * alive / Cl, Cl), I32)

    def starts(counts):
        return jnp.concatenate([jnp.zeros(1, I32), jnp.cumsum(counts, dtype=I32)])

    def now(key):
        return starts(jnp.zeros(Cl + 1, I32).at[key].add(1))

    def fixed(key):  # dead slots out of range: dropped, and the last end is N
        c = jnp.zeros(Cl, I32).at[jnp.where(key < Cl, key, Cl)].add(1, mode="drop")
        return jnp.concatenate([starts(c), jnp.full(1, N, I32)])

    def hist(natt):
        h = jnp.zeros(65, I32).at[jnp.minimum(natt, 64)].add(1)
        return Cl - jnp.cumsum(h, dtype=I32)[:64]

    def search(neg_sorted):  # collide already sorts the counts, descending
        return jnp.searchsorted(neg_sorted, -jnp.arange(64, dtype=I32), side="left").astype(I32)

    def compare(neg_sorted):  # the same search without its 19-pass loop
        return jnp.searchsorted(neg_sorted, -jnp.arange(64, dtype=I32), side="left", method="compare_all").astype(I32)

    def dropzero(natt):  # most cells have no attempt: drop them instead of counting them in one bucket
        h = jnp.zeros(64, I32).at[jnp.where(natt > 0, jnp.minimum(natt, 64) - 1, 64)].add(1, mode="drop")
        return jnp.cumsum(h[::-1], dtype=I32)[::-1]  # cells with more than k attempts

    def pack(natt):  # collide's sorted keys
        return jnp.sort(((-natt).astype(jnp.int64) << 32) | jnp.arange(len(natt), dtype=jnp.int64))

    def edges(packed):  # what sim3d does now: read off where the sorted count drops
        return S._prefix_counts((-(packed >> 32)).astype(I32))

    def order64(natt):  # cells by attempt count: the int64 keys sim3d sorted before
        p = pack(natt)
        return (p & 0xFFFFFFFF).astype(I32), edges(p)

    def order32(natt):
        return S._prefix_order(natt, natt.shape[0])

    neg = jnp.sort(-natt)
    big = jnp.asarray(r.poisson(1.0, a.cells_big), I32)  # the collide deck at 33M: 1 attempt per cell
    for what, f, g, x, y in (("cell starts", now, fixed, key, key), ("attempt counts, search", hist, search, natt, neg),
                             ("attempt counts, compare_all", hist, compare, natt, neg),
                             ("attempt counts, drop zeros", hist, dropzero, natt, natt),
                             ("attempt counts, edges", hist, edges, natt, pack(natt)),
                             ("collide 33M, compare_all", hist, compare, big, jnp.sort(-big)),
                             ("collide 33M, edges", hist, edges, big, pack(big)),
                             ("cells by count, uint32 keys", order64, order32, natt, natt),
                             ("collide 33M, cells by count, uint32 keys", order64, order32, big, big)):
        Cl = len(x) if x is not key else a.sphere[1]
        (p, tp), (q, tq) = timed(f, x), timed(g, y)
        out("E", what=what, now_ms=tp, fixed_ms=tq, identical=all(np.array_equal(u, v) for u, v in zip(jax.tree.leaves(p), jax.tree.leaves(q), strict=True)))


def part_f(out, a):
    deck = D.make("sphere", *D.size_xyz(a.n_wall))
    geo = G3.build_cached(deck)
    cfg, consts, geo = S.make(deck, geo)
    M, bits, B = len(geo.cut.gid), (10, 21, 31), 250_000
    lo = jnp.asarray(geo.grid.cell_box(geo.grid.unravel(geo.cut.gid))[0])
    xout, h = jnp.asarray(geo.cut.xout), jnp.asarray(cfg.h)

    @jax.jit
    def batch(i):
        k = rng.step_key(99, i, 0)
        q = jnp.arange(B, dtype=jnp.int64)
        row = jnp.minimum((rng.uniform(k, 4 * q) * M).astype(I32), M - 1)
        f = [rng.uniform(k, 4 * q + 1 + c) for c in range(3)]
        test = lambda f: S._outside_cell([lo[row, c] + f[c] * h[c] for c in range(3)], xout[row], row, consts, cfg)  # noqa: E731
        flow = test(f)
        ins = [jnp.sum(flow & ~test([(jnp.floor(p * 2.0**b) + 0.5) / 2.0**b for p in f])) for b in bits]
        return jnp.sum(flow), jnp.stack(ins)

    nb = max(1, a.points_f // B)
    res = [jax.device_get(batch(i)) for i in range(nb)]
    inside = np.sum([r[1] for r in res], axis=0)
    dens = nb * B / (M * float(np.prod(cfg.h)))
    for b, c in zip(bits, inside, strict=True):
        # flux of points across the wall: E|e.n| / 2, e uniform in a cube of side delta
        pred = dens * float(geo.surf.area.sum()) * 0.5 * math.sqrt(2 / math.pi / 12) * cfg.h[0] / 2.0**b
        out("F", bits=b, points=nb * B, in_flow=int(sum(int(r[0]) for r in res)), inside=int(c), predicted=pred)


PARTS = {"A": part_a, "B": part_b, "C": part_c, "D": part_d, "E": part_e, "F": part_f}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--parts", default="AEFDBC")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--decks", nargs="+", default=["free", "collide"], choices=["free", "collide"])
    p.add_argument("--sizes", nargs="+", type=int, help="particles of part A (default 4096000 32768000)")
    p.add_argument("--variants", nargs="+", default=["today", "f64one", "f32", "p32v64", "p32v32"], choices=list(SPEED))
    p.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="sim3d.Config settings of parts A-D")
    p.add_argument("--hlo", action="store_true", help="save each compiled part-A program in --out")
    a = p.parse_args()
    sizes = a.sizes
    a.sizes, a.steps_a, a.n_acc, a.steps_b, a.seeds, a.chunks_c = (4_096_000, 32_768_000), 200, 4_096_000, 1000, 4, 10
    a.sphere, a.n_wall, a.points_f = (4_907_008, 409_600, 3_958_000), 16_384_000, 20_000_000
    a.cells_big = 3_276_800
    if a.smoke:
        a.cells_big = 5000
        a.sizes, a.steps_a, a.n_acc, a.steps_b, a.seeds, a.chunks_c = (10_000,), 10, 10_000, 50, 2, 2
        a.sphere, a.n_wall, a.points_f = (12_000, 1000, 9_700), 10_000, 250_000
    a.sizes = sizes or a.sizes
    for kv in a.set:
        k, v = kv.split("=")
        TUNED[k] = type(S.Config.__dataclass_fields__[k].default)(v)
    out, failed = Out(a.out), []
    for c in a.parts:
        try:
            PARTS[c](out, a)
        except Exception as e:  # one part must not cost the others; the job still exits non-zero
            import traceback

            traceback.print_exc()
            failed.append(c)
            out(c, error=repr(e)[:300])
    print("failed parts:", failed or "none", flush=True)
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
