"""Air shock tube, inert or reacting, against the SPARTA case of the same name (gate F4a).

    python -m examples.chem.shock_tube reacting --seeds 16 --output /tmp/tube.json

Conditions, cells, particles, timestep and species order are those of
``examples/chem/sparta/cases.py``: 79 % N2 and 21 % O2, hot and dense on the left (1e23 m^-3,
15,000 K), cold and thin on the right (1e22 m^-3, 300 K), specular ends, 1 microsecond.  The
profiles use SPARTA's estimators: ratios of tallies pooled over the last ``window`` steps in each
cell, then averaged over 5 cells.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import os
import sys
import time
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "sparta"), os.path.join(HERE, "reference")]

import cases  # noqa: E402  (the SPARTA cases: one definition for both codes)
import compare  # noqa: E402

from jax_dsmc import initialize, sampling, simulate  # noqa: E402
from jax_dsmc.boundary import BC  # noqa: E402
from jax_dsmc.chem import energy, rounds, sparta_files  # noqa: E402
from jax_dsmc.chem.tables import build_species  # noqa: E402
from jax_dsmc.constants import K_BOLTZ  # noqa: E402
from jax_dsmc.rng import STAGE_INIT, key_for, key_for_slot  # noqa: E402
from jax_dsmc.state import (  # noqa: E402
    FlowParams,
    GridSpec,
    ParticleState,
    SimParams,
    SimStatic,
    mass_column,
)
from jax_dsmc.validation import require_valid  # noqa: E402

FRACTION = (0.79, 0.21, 0.0, 0.0, 0.0)
"""Of ``cases.NAMES``: N2, O2, N, O, NO."""
SMOOTH = 5
PROFILES = ("nrho", "u", "t_rot", "temp", "t_vib", *(f"nrho_{n}" for n in cases.NAMES))


class Setup(NamedTuple):
    grid: GridSpec
    chem: tuple
    params: SimParams
    static: SimStatic
    flow: FlowParams
    cfg: energy.ChemStatic


def variables(name, scale=1):
    """The case's inputs; ``scale`` lengthens the tube (cells and particles alike) for timing."""
    v = cases.CASES[name]["vars"]
    return v | {"lx": v["lx"] * scale, "nx": v["nx"] * scale}


def build(name, a_max, headroom=1.4, scale=1):
    v = variables(name, scale)
    data = Path(HERE) / "data"
    species = sparta_files.read_species(data / "air.species", data / "air.vss", cases.NAMES)
    reactions = None
    if v["chem"] == "yes":
        reactions = sparta_files.read_reactions(data / "air.tce", species)
    grid = GridSpec(jnp.zeros(1), jnp.array([v["lx"]]), (v["nx"],), jnp.float64(1e-4))
    start = round((v["nhi"] + v["nlo"]) * 0.5 * v["lx"] * 1e-4 / v["fnum"])
    n_part = round(start * (headroom if reactions else 1.0))
    static = SimStatic(n_part, 1, len(cases.NAMES), 1, a_max, 4, v["window"])
    params = SimParams(jnp.float64(v["dt"]), jnp.full(v["nx"], v["fnum"]), jnp.float64(0.0))
    flow = FlowParams(
        jnp.float64(v["nhi"]), jnp.float64(v["thi"]), jnp.zeros(3), jnp.array(FRACTION)
    )
    cfg = energy.ChemStatic(rotate="smooth", vibrate="discrete")
    return Setup(grid, (build_species(species), reactions), params, static, flow, cfg)


def initial_state(key, setup, v):
    """The two gases, each with a fixed particle count, uniform in its half of the tube."""
    (t, _), static, cfg = setup.chem, setup.static, setup.cfg
    half = 0.5 * v["lx"]
    n_hot, n_cold = (round(n * half * 1e-4 / float(v["fnum"])) for n in (v["nhi"], v["nlo"]))
    k = key_for(key, 0, STAGE_INIT)
    index = jnp.arange(static.N)
    hot = index < n_hot
    alive = index < n_hot + n_cold
    x = half * jax.random.uniform(key_for_slot(k, 0), (static.N, 1), jnp.float64)
    x = jnp.where(hot[:, None], x, half + x)
    temp = jnp.where(hot, v["thi"], v["tlo"])
    u = jax.random.uniform(key_for_slot(k, 2), (static.N,), jnp.float64)
    species = jnp.where(u < FRACTION[0], 0, 1).astype(jnp.int32)
    mass = mass_column(t.vss.mass[species])
    vel = sampling.sample_maxwellian(
        key_for_slot(k, 1), static.N, temp[:, None], mass, jnp.zeros(3)
    )
    draws = jax.random.uniform(
        key_for_slot(k, 3), (static.N, energy.n_uniforms_sample(t, cfg)), jnp.float64
    )
    internal = energy.sample_internal(t, cfg, species, temp, draws)
    return ParticleState(
        x=jnp.where(alive[:, None], x, 0.0),
        v=jnp.where(alive[:, None], vel, 0.0),
        species=species,
        alive=alive,
        logh_acc=jnp.zeros(static.N),
        erot=internal.erot,
        evib=internal.evib,
        vlevel=internal.vlevel,
    )


def advance(state, cstate, step0, key, setup, n_steps, lanes=rounds.DEFAULT_LANES, stats=False):
    """``n_steps`` steps; the state and the stacked diagnostics."""
    grid, chem, params, static, _, cfg = setup
    (state, cstate), (_, diag) = simulate.run(
        state,
        cstate,
        grid,
        chem[0].vss,
        params,
        dataclasses.replace(static, n_steps=n_steps),
        key,
        bc=BC.SPECULAR,
        emit_moments="none",
        step0=step0,
        collide_fn=functools.partial(rounds.collide, cfg=cfg, lanes=lanes, stats=stats),
        collision_params=chem,
    )
    return state, cstate, diag


def cell_tallies(state, setup):
    """Raw sums of one snapshot, ``f64[C, S, 7]``: count, momentum (3), m v^2, erot, evib."""
    grid, (t, _), _, static, _, _ = setup
    n_cells = grid.n[0]
    cell = jnp.clip((state.x[:, 0] / grid.hi[0] * n_cells).astype(jnp.int32), 0, n_cells - 1)
    m = t.vss.mass[state.species]
    row = jnp.column_stack(
        [
            jnp.ones(static.N),
            m[:, None] * state.v,
            m * jnp.sum(state.v**2, axis=1),
            state.erot,
            state.evib,
        ]
    )
    row = jnp.where(state.alive[:, None], row, 0.0)
    out = jnp.zeros((n_cells * static.S, row.shape[1]))
    return out.at[cell * static.S + state.species].add(row).reshape(n_cells, static.S, -1)


def window(state, cstate, step0, key, setup, first_tally):
    """``static.window`` steps, one compiled program for the whole run: the state, the summed
    diagnostics to check, and the tallies summed over the steps from ``first_tally`` on."""
    step = functools.partial(_tallied_step, key=key, setup=setup, first_tally=first_tally)
    zero = jnp.zeros((setup.grid.n[0], setup.static.S, 7))
    n = setup.static.n_steps
    (state, cstate, tally), diag = jax.lax.scan(
        step, (state, cstate, zero), step0 + jnp.arange(n, dtype=jnp.int32)
    )
    return state, cstate, diag, tally


def _tallied_step(carry, step, key, setup, first_tally):
    state, cstate, tally = carry
    state, cstate, diag = advance(state, cstate, step, key, setup, 1)
    tally = jax.lax.cond(
        step >= first_tally, functools.partial(_add_tally, setup=setup), _same, tally, state
    )
    return (state, cstate, tally), jax.tree.map(_first, diag)


def _add_tally(tally, state, setup):
    return tally + cell_tallies(state, setup)


def _same(tally, _state):
    return tally


def _ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def profiles(tally, setup, v):
    """SPARTA's ``compute grid``, ``thermal/grid`` and ``tvib/grid`` of the pooled tallies."""
    t = setup.chem[0]
    mass, theta = np.asarray(t.vss.mass), np.asarray(t.vibtemp)[:, 0]
    count = tally[..., 0]
    total = count.sum(1)
    rho = (count * mass).sum(1)
    momentum = tally[..., 1:4].sum(1)
    thermal = tally[..., 4].sum(1) - _ratio((momentum**2).sum(1), rho)
    density = float(v["fnum"]) / (v["lx"] / v["nx"] * 1e-4) / v["window"]
    has = np.array(t.vibdof) > 0
    safe = np.where(has, theta, 1.0)
    level = _ratio(tally[..., 6], count * K_BOLTZ * safe) * has
    t_vib = np.where(level > 0, safe / np.log1p(1.0 / np.where(level > 0, level, 1.0)), 0.0)
    out = {
        "nrho": total * density,
        "u": _ratio(momentum[:, 0], rho),
        "t_rot": _ratio(2.0 * tally[..., 5].sum(1), K_BOLTZ * (count * np.array(t.rotdof)).sum(1)),
        "temp": _ratio(thermal, 3.0 * K_BOLTZ * total),
        "t_vib": _ratio((t_vib * count).sum(1), (count * has).sum(1)),
    }
    out |= {f"nrho_{n}": count[:, s] * density for s, n in enumerate(cases.NAMES)}
    return {k: a.reshape(-1, SMOOTH).mean(1) for k, a in out.items()}


def _copies(a, n):
    return jnp.broadcast_to(a, (n, *a.shape))


def _alone(state, cstate, step, keys, one):
    """``one`` for a batch of one seed, without ``vmap``: its loops then stop when it is done."""
    first = jax.tree.map(_first, (state, cstate, keys))
    return jax.tree.map(functools.partial(_copies, n=1), one(first[0], first[1], step, first[2]))


def _first(a):
    return a[0]


def simulate_batch(seeds, setup, v, block):
    """Runs side by side.  Per seed: the profiles, the final particle count, reaction totals, collisions with total P above 1, audit."""
    keys = jax.vmap(jax.random.key)(jnp.asarray(seeds))
    state = jax.jit(jax.vmap(functools.partial(initial_state, setup=setup, v=v)))(keys)
    cstate = initialize.initial_collide_state(
        setup.flow, setup.grid, setup.chem[0].vss, setup.static
    )
    cstate = jax.tree.map(functools.partial(_copies, n=len(seeds)), cstate)
    tallies = jax.jit(jax.vmap(functools.partial(cell_tallies, setup=setup)))
    before = np.asarray(tallies(state))
    reactions = above = 0
    for step in range(0, v["steps"], v["window"]):
        state, cstate, diag, tally = block(state, cstate, step, keys)
        require_valid(diag)
        reactions = reactions + np.asarray(diag.chem["reactions"]).sum(1)
        above = above + np.asarray(diag.chem["above_one"]).sum(1)
    after, tally = np.asarray(tallies(state)), np.asarray(tally)
    alive = np.asarray(state.alive.sum(1))
    return [
        (
            profiles(tally[i], setup, v),
            int(alive[i]),
            reactions[i],
            int(above[i]),
            conservation(before[i], after[i], reactions[i], setup),
        )
        for i in range(len(seeds))
    ]


def conservation(before, after, reactions, setup):
    """Atom changes (N, O) and the relative energy change once reaction heats are removed."""
    per_n, per_o = np.array([2, 0, 1, 0, 1]), np.array([0, 2, 0, 1, 1])
    change = after[..., 0].sum(0) - before[..., 0].sum(0)
    energies = [0.5 * a[..., 4].sum() + a[..., 5:].sum() for a in (before, after)]
    rx = setup.chem[1]
    heat = 0.0 if rx is None else float(np.sum(reactions * np.asarray(rx.heat)))
    return {
        "nitrogen_atoms": float(change @ per_n),
        "oxygen_atoms": float(change @ per_o),
        "energy": float((energies[1] - energies[0] - heat) / energies[0]),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("chemistry", choices=("inert", "reacting"))
    p.add_argument("--seeds", type=int, default=16)
    p.add_argument("--batch", type=int, default=1, help="seeds run side by side")
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--merge", type=Path, nargs="+", help="compare these outputs; run nothing")
    p.add_argument("--attempts", type=int, default=0, help="A_max; clipping raises")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args(argv)
    name = f"shock_tube_{args.chemistry}"
    if args.merge:
        report(name, merged(args.merge))
        return
    v = cases.CASES[name]["vars"]
    setup = build(name, args.attempts or 384)
    steps = functools.partial(window, setup=setup, first_tally=v["steps"] - v["window"])
    if args.batch == 1:
        block = jax.jit(functools.partial(_alone, one=steps))
    else:
        block = jax.jit(jax.vmap(steps, in_axes=(0, 0, None, 0)))
    t0, runs = time.time(), []
    end = args.first_seed + args.seeds
    for first in range(args.first_seed, end, args.batch):
        seeds = range(first, min(first + args.batch, end))
        for seed, run in zip(seeds, simulate_batch(list(seeds), setup, v, block), strict=True):
            runs.append(run)
            audit = " ".join(f"{k} {x:.2e}" for k, x in run[4].items())
            print(f"seed {seed}: N {run[1]}, {time.time() - t0:.0f} s; {audit}", flush=True)
    ours = {k: np.array([r[0][k] for r in runs]) for k in PROFILES}
    if setup.chem[1] is not None:
        counts = np.array([r[2] for r in runs], float)
        ours |= {f: counts[:, i] for i, f in enumerate(setup.chem[1].formula)}
        ours["particles"] = np.array([r[1] for r in runs], float)
        print("collisions with total P above 1, per run:", np.mean([r[3] for r in runs]))
    if args.output:
        samples = {k: a.tolist() for k, a in ours.items()}
        args.output.write_text(json.dumps({"case": name, "samples": samples}) + "\n")
    if len(runs) > 1:
        report(name, ours)


def report(name, ours):
    """Verdicts against the SPARTA results file of the case."""
    table = Path(HERE) / "sparta" / "results" / f"{name}.json"
    reference = compare.load_table(table, "grid")
    reference = {k: reference[k] for k in PROFILES if np.any(reference[k]["mean"])}
    if "particles" in ours:
        reference |= compare.load_table(table, "gas_tally")
        stats = compare.load_table(table, "stats")["Np"]
        reference["particles"] = {k: stats[k][-1] for k in ("mean", "sem")}
    print(compare.format_report(compare.compare(ours, reference)))


def merged(paths):
    parts = [json.loads(q.read_text())["samples"] for q in paths]
    return {k: np.concatenate([np.array(q[k]) for q in parts]) for k in parts[0]}


if __name__ == "__main__":
    main()
