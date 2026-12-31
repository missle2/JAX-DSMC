"""The simulations behind ``gas_gates``: homogeneous boxes, the diffusion cell, the inflow tube.

Each returns, per seed, a dictionary of numpy arrays with the estimators of the SPARTA deck it is
compared with.  A box is 1-D with specular ends (the gas is uniform, so only the number per cell
matters); it runs through ``simulate.run`` with ``rounds.collide``.
"""

from __future__ import annotations

import dataclasses
import functools
import sys
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "sparta"), str(HERE / "reference")]

import cases  # noqa: E402
import shock_tube as st  # noqa: E402

from jax_dsmc import initialize, simulate  # noqa: E402
from jax_dsmc.boundary import BC, Faces  # noqa: E402
from jax_dsmc.chem import energy, rounds, sparta_files  # noqa: E402
from jax_dsmc.chem.tables import build_species  # noqa: E402
from jax_dsmc.constants import K_BOLTZ  # noqa: E402
from jax_dsmc.inflow import InflowParams  # noqa: E402
from jax_dsmc.rng import STAGE_INIT, key_for, key_for_slot  # noqa: E402
from jax_dsmc.state import FlowParams, GridSpec, ParticleState, SimParams, SimStatic  # noqa: E402
from jax_dsmc.validation import require_valid  # noqa: E402

LENGTH = 1.0e-4
LEVELS = 64
"""Vibrational levels of the histograms; the last one holds all higher levels."""
WIDE = rounds.Lanes(reactions=1024)
"""Lanes for boxes where most cells react in most steps (any size gives the same result)."""
CAP = 1.6
"""``cap_margin`` of the hot and reacting runs.  At the default 1.2 a box with several collisions
per particle and step meets the odd pair above its cap, which fails the run.  Any margin without
such a pair gives the same law."""


class Box(NamedTuple):
    setup: st.Setup
    fraction: tuple
    temps: tuple  # translational, rotational, vibrational
    n_start: int
    every: int
    samples: int


def species_of(names, species_file, vss_file, reactions=None, vib_file=None):
    """``(SpeciesTable, ReactionData | None)`` from files in ``data`` or ``sparta/data``."""
    paths = [_data(f) for f in (species_file, vss_file)]
    vib = None if vib_file is None else _data(vib_file)
    data = sparta_files.read_species(*paths, names, vib)
    rx = None if reactions is None else sparta_files.read_reactions(_data(reactions), data)
    return build_species(data), rx


def _data(name):
    local = HERE / "sparta" / "data" / name
    return local if local.exists() else HERE / "data" / name


def make_box(
    chem, cfg, *, npart, fnum, nrho, ncell, dt, fraction, temps, steps, every, headroom=1.0
):
    """A box of ``npart`` particles at number density ``nrho``."""
    t, cfg = chem[0], dataclasses.replace(cfg, cap_margin=CAP)
    volume = npart * fnum / nrho
    grid = GridSpec(jnp.zeros(1), jnp.array([LENGTH]), (ncell,), jnp.float64(volume / LENGTH))
    params = SimParams(jnp.float64(dt), jnp.full(ncell, float(fnum)), jnp.float64(0.0))
    # a generous bound on the attempts of one cell; clipping fails the run
    mass, diam = np.asarray(t.vss.mass).min(), np.asarray(t.vss.diam).max()
    speed = 8.0 * np.sqrt(K_BOLTZ * max(temps) / mass)
    per = npart * headroom / ncell
    a_max = int(64 + per * nrho * np.pi * diam**2 * speed * dt)
    static = SimStatic(int(npart * headroom), 1, t.n_species, 1, a_max, 4, every)
    flow = FlowParams(jnp.float64(nrho), jnp.float64(temps[0]), jnp.zeros(3), jnp.array(fraction))
    setup = st.Setup(grid, chem, params, static, flow, cfg)
    return Box(setup, tuple(fraction), tuple(temps), npart, every, steps // every)


def box_state(key, box: Box):
    """A uniform gas: species drawn from the fractions, energies at the box's temperatures."""
    (t, _), static, cfg = box.setup.chem, box.setup.static, box.setup.cfg
    k = key_for(key, 0, STAGE_INIT)
    alive = jnp.arange(static.N) < box.n_start
    x = LENGTH * jax.random.uniform(key_for_slot(k, 0), (static.N, 1), jnp.float64)
    u = jax.random.uniform(key_for_slot(k, 2), (static.N,), jnp.float64)
    species = jnp.sum(u[:, None] >= jnp.cumsum(jnp.array(box.fraction))[:-1], axis=1)
    species = species.astype(jnp.int32)
    sigma = jnp.sqrt(K_BOLTZ * box.temps[0] / t.vss.mass[species])
    v = jax.random.normal(key_for_slot(k, 1), (static.N, 3), jnp.float64) * sigma[:, None]
    draws = jax.random.uniform(
        key_for_slot(k, 3), (static.N, energy.n_uniforms_sample(t, cfg)), jnp.float64
    )
    temp_rot, temp_vib = (jnp.full(static.N, float(x)) for x in box.temps[1:])
    inner = energy.sample_internal(t, cfg, species, temp_rot, draws, temp_vib)
    return ParticleState(
        x=x,
        v=jnp.where(alive[:, None], v, 0.0),
        species=species,
        alive=alive,
        logh_acc=jnp.zeros(static.N),
        erot=inner.erot,
        evib=inner.evib,
        vlevel=inner.vlevel,
    )


def _ratio(a, b):
    return jnp.where(b > 0, a / jnp.where(b > 0, b, 1.0), 0.0)


def observe(state, setup, histogram):
    """One sample, with SPARTA's estimators: per-cell values averaged over the cells."""
    t = setup.chem[0]
    tally = st.cell_tallies(state, setup)
    mass, rotdof = jnp.asarray(t.vss.mass), jnp.asarray(t.rotdof, jnp.float64)
    count, mv2 = tally[..., 0], tally[..., 4]
    total = count.sum()
    cell_n = count.sum(1)
    momentum = tally[..., 1:4].sum(1)
    thermal = mv2.sum(1) - _ratio((momentum**2).sum(1), (count * mass).sum(1))
    by_species = tally.sum(0)
    n_s = by_species[:, 0]
    drift = _ratio((by_species[:, 1:4] ** 2).sum(1), n_s * mass)
    out = {
        "Np": total,
        "count": n_s,
        "c_temp": _ratio(mv2.sum(), 3.0 * K_BOLTZ * total),
        "c_Ttrans": _ratio(thermal, 3.0 * K_BOLTZ * cell_n).mean(),
        "c_Trot": _ratio(2.0 * tally[..., 5].sum(1), K_BOLTZ * (count * rotdof).sum(1)).mean(),
        "c_evib": _ratio(tally[..., 6].sum(), total),
        "c_evib_s": _ratio(tally[..., 6], count).mean(0),
        "t_tr_s": _ratio(by_species[:, 4] - drift, 3.0 * K_BOLTZ * n_s),
        "t_rot_s": _ratio(2.0 * by_species[:, 5], K_BOLTZ * rotdof * n_s),
        "e_vib_s": _ratio(by_species[:, 6], n_s),
    }
    if histogram:
        level = jnp.minimum(state.vlevel, LEVELS - 1)
        modes = level.shape[1]
        row = state.species[:, None] * modes + jnp.arange(modes)
        hist = jnp.zeros((t.n_species * modes, LEVELS))
        hist = hist.at[row, level].add(jnp.where(state.alive[:, None], 1.0, 0.0))
        out["levels"] = hist.reshape(t.n_species, modes, LEVELS)
    return out


def _sample(carry, index, key, box, collide, histogram):
    state, cstate = carry
    setup = box.setup
    (state, cstate), (_, diag) = simulate.run(
        state,
        cstate,
        setup.grid,
        setup.chem[0].vss,
        setup.params,
        setup.static,
        key,
        bc=BC.SPECULAR,
        emit_moments="none",
        step0=index * box.every,
        collide_fn=collide,
        collision_params=setup.chem,
    )
    out = observe(state, setup, histogram)
    out["Ncoll"] = diag.chem["collisions"][-1]
    return (state, cstate), (out, diag)


def box_run(key, box: Box, lanes, histogram):
    """One seed: the samples ``[samples, ...]`` (row 0 is the initial state) and diagnostics."""
    setup = box.setup
    state = box_state(key, box)
    cstate = initialize.initial_collide_state(
        setup.flow, setup.grid, setup.chem[0].vss, setup.static
    )
    collide = functools.partial(rounds.collide, cfg=setup.cfg, lanes=lanes)
    first = observe(state, setup, histogram)
    first["Ncoll"] = jnp.int32(0)
    step = functools.partial(_sample, key=key, box=box, collide=collide, histogram=histogram)
    _, (rest, diag) = jax.lax.scan(step, (state, cstate), jnp.arange(box.samples))
    samples = jax.tree.map(_prepend, first, rest)
    return samples, diag


def _prepend(a, rest):
    return jnp.concatenate([a[None].astype(rest.dtype), rest])


def _take(i, a):
    return np.asarray(a)[i]


def batched(one, seeds):
    """``one(key)`` for each seed: one compiled program, side by side if more than one."""
    keys = jax.vmap(jax.random.key)(jnp.asarray(seeds))
    out = one[len(seeds) > 1](keys if len(seeds) > 1 else keys[0])
    if len(seeds) == 1:
        out = jax.tree.map(_batch_axis, out)
    return out


def _batch_axis(a):
    return a[None]


def compiled(function):
    """``(jit, jit of vmap)`` of ``function(key)``; a batch of one is not vmapped."""
    return jax.jit(function), jax.jit(jax.vmap(function))


def run_box(box: Box, seeds, fn):
    """Per seed: the samples, with ``reactions`` summed over the run.  ``fn``: :func:`compiled`."""
    samples, diag = batched(fn, seeds)
    require_valid(diag)
    reactions = np.asarray(diag.chem["reactions"]).sum((1, 2))
    extra = {
        "above_one": np.asarray(diag.chem["above_one"]).sum((1, 2)),
        "checksum": np.asarray(diag.decision_checksum).reshape(len(seeds), -1),
        "collisions": np.asarray(diag.chem["collisions"]).sum((1, 2)),
    }
    return [
        jax.tree.map(functools.partial(_take, i), samples)
        | {k: a[i] for k, a in extra.items()}
        | {"reactions": reactions[i]}
        for i in range(len(seeds))
    ]


# --- the diffusion cell -------------------------------------------------------------------


class Cell(NamedTuple):
    grid: GridSpec
    sp: object
    params: SimParams
    static: SimStatic
    flow: FlowParams
    res: InflowParams
    chem: tuple
    capacity: int
    n_start: int
    every: int
    warm: int
    samples: int


def make_cell(name, scale=1.0):
    """Bird's diffusion cell of the SPARTA case ``name``; ``scale`` shortens the run."""
    v = cases.CASES[name]["vars"]
    chem = species_of((v["spA"], v["spB"]), "arhe.species", "arhe.vss")
    n_start = round(v["nrho"] * 0.01 / v["fnum"])
    grid = GridSpec(jnp.zeros(1), jnp.array([1.0]), (v["nx"],), jnp.float64(0.01))
    params = SimParams(jnp.float64(v["dt"]), jnp.full(v["nx"], v["fnum"]), jnp.float64(0.0))
    a_max = 48 if v["spB"] == "He" else 128  # each slot costs time; 48 clipped 6 in argon
    static = SimStatic(int(1.4 * n_start), 1, 2, 1, a_max, 4, v["every"])
    flow = FlowParams(
        jnp.float64(v["nrho"]), jnp.float64(v["temp"]), jnp.zeros(3), jnp.array([0.5, 0.5])
    )
    fraction = jnp.array([[1.0, 0.0], [0.0, 1.0]])
    res = InflowParams.uniform(1, v["nrho"], v["temp"], fraction=fraction)
    mean_speed = np.sqrt(8.0 * K_BOLTZ * v["temp"] / (np.pi * np.asarray(chem[0].vss.mass).min()))
    flux = v["nrho"] * mean_speed / 4.0 * 0.01 * v["dt"] / v["fnum"]
    capacity = int(2 * flux + 32)
    warm = max(1, int(v["eq"] * scale) // v["every"])
    samples = max(1, int(v["steps"] * scale) // v["every"])
    return Cell(
        grid, chem[0].vss, params, static, flow, res, chem, capacity, n_start, v["every"],
        warm, samples,
    )  # fmt: skip


def _cell_advance(carry, index, key, cell: Cell, collide):
    state, cstate = carry
    (state, cstate), (_, diag) = simulate.run(
        state,
        cstate,
        cell.grid,
        cell.sp,
        cell.params,
        cell.static,
        key,
        step0=index * cell.every,
        faces=Faces((BC.INFLOW, BC.INFLOW)),
        res=cell.res,
        capacity=cell.capacity,
        emit_moments="none",
        collide_fn=collide,
        collision_params=None if collide is None else cell.chem,
    )
    return (state, cstate), diag


def _cell_sums(state, cell: Cell):
    """Sums over the particles of one step, ``f64[C, 2, 5]``: count, velocity, squared speed."""
    n_cells = cell.grid.n[0]
    index = jnp.clip((state.x[:, 0] * n_cells).astype(jnp.int32), 0, n_cells - 1)
    at = jnp.where(state.alive, index * 2 + state.species, 2 * n_cells)
    row = jnp.column_stack([jnp.ones(cell.static.N), state.v, jnp.sum(state.v**2, axis=1)])
    tally = jnp.zeros((2 * n_cells + 1, 5)).at[at].add(row, mode="drop")
    return tally[:-1].reshape(n_cells, 2, 5)


def _cell_profiles(sums, cell: Cell):
    """``compute grid species nrho u`` and ``thermal/grid``, ``f64[C, 5]``, from the sums of the
    whole window as ``fix ave/grid`` forms them: a mean velocity per step, averaged over the
    steps, would count the steps in which the cell holds none of the species as zeros."""
    count = sums[..., 0]
    mass = cell.sp.mass
    u = _ratio(sums[..., 1], count)
    momentum = (sums[..., 1:4] * mass[:, None]).sum(1)
    thermal = (sums[..., 4] * mass).sum(1) - _ratio((momentum**2).sum(1), (count * mass).sum(1))
    temp = _ratio(thermal, 3.0 * K_BOLTZ * count.sum(1))
    density = count * cell.params.fnum[0] * cell.grid.n[0] / 0.01 / cell.samples
    return jnp.stack([density[:, 0], u[:, 0], density[:, 1], u[:, 1], temp], axis=1)


def _cell_sample(carry, index, advance, cell: Cell):
    inner, total = carry
    inner, diag = advance(inner, index)
    total = total + _cell_sums(inner[0], cell)
    return (inner, total), diag


def _cell_block(inner, total, start, key, cell: Cell, collide, n, add):
    """``n`` samples of ``every`` steps from sample ``start``, adding the profiles if ``add``."""
    advance = functools.partial(_cell_advance, key=key, cell=cell, collide=collide)
    index = start + jnp.arange(n)
    if add:
        step = functools.partial(_cell_sample, advance=advance, cell=cell)
        (inner, total), diag = jax.lax.scan(step, (inner, total), index)
    else:
        inner, diag = jax.lax.scan(advance, inner, index)
    return inner, total, diag


def run_cell(cell: Cell, seeds, use_rounds=False, block=400):
    """Per seed: the profiles of the sampled window, and the particle count at the end."""
    collide = None
    if use_rounds:
        collide = functools.partial(rounds.collide, cfg=energy.ChemStatic(rotate="no"))
    keys = jax.vmap(jax.random.key)(jnp.asarray(seeds))
    start = functools.partial(
        initialize.initial_state, flow=cell.flow, grid=cell.grid, sp=cell.sp,
        static=cell.static, n_alive=cell.n_start,
    )  # fmt: skip
    cstate = initialize.initial_collide_state(cell.flow, cell.grid, cell.sp, cell.static)
    cstate = jax.tree.map(functools.partial(st._copies, n=len(seeds)), cstate)
    inner = (jax.vmap(start)(keys), cstate)
    total = jnp.zeros((len(seeds), cell.grid.n[0], 2, 5))
    done = 0
    for add, length in ((False, cell.warm), (True, cell.samples)):
        fns = {}
        for first in range(0, length, block):
            n = min(block, length - first)
            if n not in fns:
                one = functools.partial(_cell_block, cell=cell, collide=collide, n=n, add=add)
                fns[n] = jax.jit(jax.vmap(one, in_axes=(0, 0, None, 0)))
            inner, total, diag = fns[n](inner, total, done, keys)
            require_valid(diag)
            done += n
    total = np.asarray(jax.vmap(functools.partial(_cell_profiles, cell=cell))(total))
    alive = np.asarray(inner[0].alive.sum(1))
    x = (np.arange(cell.grid.n[0]) + 0.5) / cell.grid.n[0]
    return [{"grid": total[i], "x": x, "Np": alive[i]} for i in range(len(seeds))]


# --- the reacting tube with inflow and outflow ---------------------------------------------


class Tube(NamedTuple):
    setup: st.Setup
    res: InflowParams
    v: dict
    capacity: int
    n_start: int
    warm: int
    window: int


def make_tube(scale=1.0, particles=1.0):
    """The SPARTA case ``inflow_tube``; ``scale`` shortens the run, ``particles`` thins the gas."""
    v = dict(cases.CASES["inflow_tube"]["vars"])
    v["fnum"] = v["fnum"] / particles
    chem = species_of(cases.NAMES, "air.species", "air.vss", "air.tce")
    grid = GridSpec(jnp.zeros(1), jnp.array([v["lx"]]), (v["nx"],), jnp.float64(1e-4))
    n_start = round(v["nrho"] * v["lx"] * 1e-4 / v["fnum"])
    a_max = 400
    static = SimStatic(int(1.8 * n_start), 1, len(cases.NAMES), 1, a_max, 4, 1)
    params = SimParams(jnp.float64(v["dt"]), jnp.full(v["nx"], v["fnum"]), jnp.float64(0.0))
    fraction = jnp.array(st.FRACTION)
    drift = jnp.array([v["vx"], 0.0, 0.0])
    flow = FlowParams(jnp.float64(v["nrho"]), jnp.float64(v["temp"]), drift, fraction)
    res = InflowParams.uniform(1, v["nrho"], v["temp"], drift, fraction=fraction)
    cfg = energy.ChemStatic(rotate="smooth", vibrate="discrete", cap_margin=CAP)
    setup = st.Setup(grid, chem, params, static, flow, cfg)
    speed = v["vx"] + np.sqrt(2.0 * K_BOLTZ * v["temp"] / 4.65e-26)
    capacity = int(1.5 * v["nrho"] * speed * 1e-4 * v["dt"] / v["fnum"] + 32)
    warm, window = (max(1, int(v[k] * scale)) for k in ("eq", "window"))
    return Tube(setup, res, v, capacity, n_start, warm, window)


def entrant_energy(key, species, temp, chem, cfg):
    """``internal_fn``: equilibrium internal energy at the reservoir temperature."""
    t = chem[0]
    u = jax.random.uniform(key, (*species.shape, energy.n_uniforms_sample(t, cfg)), jnp.float64)
    out = energy.sample_internal(t, cfg, species, jnp.full(species.shape, temp), u)
    return out.erot, out.evib, out.vlevel


def tube_state(key, tube: Tube):
    """The tube filled with the reservoir gas, as SPARTA's ``create_particles``."""
    s = tube.setup
    return initialize.initial_state(
        key, s.flow, s.grid, s.chem[0].vss, s.static, n_alive=tube.n_start,
        internal_fn=functools.partial(entrant_energy, cfg=s.cfg), internal_params=s.chem,
    )  # fmt: skip


def tube_step(carry, step, key, tube: Tube):
    """One step, adding the cell tallies once the warm-up is over."""
    state, cstate, tally = carry
    s = tube.setup
    (state, cstate), (_, diag) = simulate.run(
        state,
        cstate,
        s.grid,
        s.chem[0].vss,
        s.params,
        s.static,
        key,
        step0=step,
        faces=Faces((BC.INFLOW, BC.OUTFLOW)),
        res=tube.res,
        capacity=tube.capacity,
        emit_moments="none",
        collide_fn=functools.partial(rounds.collide, cfg=s.cfg),
        collision_params=s.chem,
        internal_fn=functools.partial(entrant_energy, cfg=s.cfg),
    )
    add = functools.partial(st._add_tally, setup=s)
    tally = jax.lax.cond(step >= tube.warm, add, st._same, tally, state)
    return (state, cstate, tally), jax.tree.map(st._first, diag)


def tube_block(state, cstate, tally, start, key, tube: Tube, n):
    step = functools.partial(tube_step, key=key, tube=tube)
    carry, diag = jax.lax.scan(step, (state, cstate, tally), start + jnp.arange(n))
    return *carry, diag


def run_tube(tube: Tube, seeds, block=250):
    """Per seed: the 5-cell profiles and reaction counts of the window, entrants of the run."""
    s = tube.setup
    keys = jax.vmap(jax.random.key)(jnp.asarray(seeds))
    state = jax.vmap(functools.partial(tube_state, tube=tube))(keys)
    cstate = initialize.initial_collide_state(s.flow, s.grid, s.chem[0].vss, s.static)
    cstate = jax.tree.map(functools.partial(st._copies, n=len(seeds)), cstate)
    tally = jnp.zeros((len(seeds), s.grid.n[0], s.static.S, 7))
    total, fns = tube.warm + tube.window, {}
    reactions = injected = 0
    for start in range(0, total, block):
        n = min(block, total - start)
        if n not in fns:
            one = functools.partial(tube_block, tube=tube, n=n)
            fns[n] = jax.jit(jax.vmap(one, in_axes=(0, 0, 0, None, 0)))
        state, cstate, tally, diag = fns[n](state, cstate, tally, start, keys)
        require_valid(diag)
        sampled = (np.arange(start, start + n) >= tube.warm)[None, :, None]
        reactions = reactions + (np.asarray(diag.chem["reactions"]) * sampled).sum(1)
        injected = injected + np.asarray(diag.inflow_injected).sum(1)
    v = tube.v | {"window": tube.window}
    tally, alive = np.asarray(tally), np.asarray(state.alive.sum(1))
    return [
        st.profiles(tally[i], s, v)
        | {"reactions": reactions[i], "injected": injected[i], "Np": alive[i]}
        for i in range(len(seeds))
    ]
