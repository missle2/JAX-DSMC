"""Wall-parameter gradients in collisional flows: the reverse sweep against finite differences.

    python3 -m examples.chem.wall_ensemble --case couette --seeds 256 --batch 8 --out f.json

Cases: ``couette`` (N2 and O between moving walls; reward: shear stress), ``fourier`` (walls at two
temperatures; heat flux), ``catalytic`` (the same slab with recombining atoms at the walls; heat
flux with the reactions' heat, and O arriving), ``circle`` (hypersonic reacting air past the body of
``examples/chem/circle.py``; drag and heat).

A seed: ``warm`` steps, then ``steps`` captured ones that collect the reward.  The wall parameters
are changed **from the start of the captured part only**, in the finite differences and in the
sweep alike, so both are the derivative of the same transient response.  Finite differences are
central, with common random numbers, at ``h`` and ``h / 2``.  Agreement: within 2 standard errors,
and a standard error of at most 5 % of the gradient, else "inconclusive".
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import time
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from examples.chem import circle
from jax_dsmc import initialize, sampling, simulate
from jax_dsmc.boundary import BC, Faces
from jax_dsmc.chem import backward, energy, fields, rounds, sparta_files, track, walls
from jax_dsmc.chem import wall_adjoint as wa
from jax_dsmc.chem.capture import Population, internal_of
from jax_dsmc.chem.tables import build_species
from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.rng import STAGE_INIT, key_for, key_for_slot
from jax_dsmc.sampling import mass_column
from jax_dsmc.state import FlowParams, GridSpec, ParticleState, SimParams, SimStatic

jax.config.update("jax_enable_x64", True)

NAMES = ("N2", "O2", "O")
COUNTERS = ("attempts_clipped", "majorant_violations")
CHEM_COUNTERS = ("slot_overflow", "list_overflow", "pool_overflow")
GROUPS = {"all": slice(None), "body": slice(4, None)}
CATALYTIC = """O --> O2
E S 0.3 8.215e-19

O --> NULL
R S 0.3 0.0
"""


class Param(NamedTuple):
    name: str  # a key of wall_adjoint.parameters
    index: tuple
    h: float


class Problem(NamedTuple):
    setup: circle.Setup
    fraction: tuple
    warm: int
    reward: wa.Reward  # per captured step
    labels: tuple
    params: tuple


def _tally_weights(n_surfaces, n_species, columns):
    """``f64[E, 16 + S, R]`` from a list of ``{(surface or group, column): weight}``."""
    out = np.zeros((n_surfaces, track.N_TALLY + n_species, len(columns)))
    for r, column in enumerate(columns):
        for (where, k), weight in column.items():
            out[GROUPS.get(where, where), k, r] = weight
    return wa.Reward(jnp.asarray(out))


def slab(case, cells=20, per_cell=60, kn=0.1, tau=0.25, warm=600, steps=300):
    """A gas of ``NAMES`` at ``Kn = kn`` between two diffuse walls."""
    data = Path(circle.HERE) / "data"
    species = sparta_files.read_species(data / "air.species", data / "air.vss", NAMES)
    t = build_species(species)
    fraction = (0.6, 0.0, 0.4) if case != "catalytic" else (0.5, 0.2, 0.3)
    temp, nrho = 1000.0, 1e21
    mass = float(np.asarray(species.mass) @ np.array(fraction))
    area = np.pi * float(np.asarray(species.diam).mean()) ** 2 * (273.15 / temp) ** 0.24
    path = 1.0 / (np.sqrt(2.0) * nrho * area)
    height, speed = path / kn, np.sqrt(8.0 * K_BOLTZ * temp / (np.pi * mass))
    dt = min(tau * path, 0.3 * height / cells) / speed
    live = cells * per_cell
    fnum = nrho * height / live
    grid = GridSpec(jnp.zeros(1), jnp.array([height]), (cells,), jnp.float64(1.0))
    chem = None
    if case == "catalytic":
        file = Path("/tmp") / f"wall_ensemble_{live}.surf"
        file.write_text(CATALYTIC)
        chem = sparta_files.read_surface_reactions(file, species)
    wall_temp = {"couette": (1000.0, 1000.0), "fourier": (800.0, 1600.0)}.get(case, (800.0,) * 2)
    drift = jnp.zeros((2, 3)).at[:, 1].set(jnp.array([-0.5, 0.5]) * speed * (case == "couette"))
    wall = walls.WallInput(t, jnp.array(wall_temp), jnp.float64(0.8), chem, None, drift)
    cfg = energy.ChemStatic(vibrate="no", cap_margin=1.6)
    tracker = track.Tracker(walls.SurfaceWall.build(t, cfg), lane=live, born=64)
    static = SimStatic(live, 1, len(NAMES), 1, int(40 + 8 * tau * per_cell), 4, steps)
    sim = SimParams(jnp.float64(dt), jnp.full(cells, fnum), jnp.float64(0.0))
    v = {"nrho": nrho, "temp": temp, "vstream": 0.0}
    setup = circle.Setup(
        v, grid, None, Faces.uniform(BC.DIFFUSE, 1), (t, None), cfg, sim, static, None, wall,
        tracker, 0, None, jnp.zeros(walls.n_reactions(chem)),
    )  # fmt: skip
    gain = 1.0 / (dt * steps * temp * K_BOLTZ * live / height)
    hits = height / (path * live * steps)
    columns, labels, knobs = _aims(case, gain, gain / speed, hits)
    reward = _tally_weights(2, len(NAMES), columns)
    return Problem(setup, fraction, warm, reward, labels, tuple(knobs))


def _aims(case, shear_unit, heat_unit, hits_unit):
    """Rewards (of the first wall; ``O``: atoms arriving at both), their names, parameters."""
    heat = {(0, wa.ETOT): heat_unit}
    knobs = [Param("temp", (0,), 40.0), Param("temp", (1,), 40.0), Param("acc", (), 0.1)]
    if case == "fourier":
        return [heat], ("heat",), knobs
    if case == "couette":
        shear = {(0, wa._column("force") + 1): shear_unit}
        return (
            [shear, heat],
            ("shear", "heat"),
            [Param("velocity", (0, 1), 60.0), Param("velocity", (1, 1), 60.0), *knobs],
        )
    atoms = {("all", track.N_TALLY + NAMES.index("O")): hits_unit}
    more = [Param("prob", (0,), 0.1), Param("prob", (1,), 0.1), Param("heat", (0,), 1e-19)]
    return [heat, atoms], ("heat", "O"), [*more, *knobs]


def body(steps=60, warm=300, nx=None, particles=1.0):
    """The reacting circle; reward: drag and total heat over the body."""
    setup = circle.build("both", nx, particles)
    n_surfaces, n_species = setup.tracker.n_elements(setup.grid, setup.mesh), setup.static.S
    v = setup.v
    flow = v["fnum"] / (v["dt"] * steps)
    dynamic = 0.5 * v["nrho"] * 4.65e-26 * v["vstream"] ** 2
    columns = [
        {("body", wa._column("force")): flow / dynamic},
        {("body", wa.ETOT): flow / (dynamic * v["vstream"])},
    ]
    knobs = (Param("temp", (), 100.0), Param("acc", (), -0.1), Param("prob", (0,), 0.1),
             Param("prob", (2,), 0.1), Param("heat", (0,), 2e-19))  # fmt: skip
    setup = setup._replace(static=dataclasses.replace(setup.static, n_steps=steps))
    wall = dataclasses.replace(setup.walls, acc=jnp.float64(0.9))
    reward = _tally_weights(n_surfaces, n_species, columns)
    return Problem(
        setup._replace(walls=wall), circle.FRACTION, warm, reward, ("drag", "heat"), knobs
    )


def initial_state(problem: Problem, key):
    """A uniform gas at rest (slab), or the circle's free stream."""
    setup = problem.setup
    if setup.mesh is not None:
        return circle.initial_state(key, setup, setup.v["temp"], setup.v["vstream"])
    (t, _), n, temp = setup.chem, setup.static.N, setup.v["temp"]
    k = key_for(key, 0, STAGE_INIT)
    x = setup.grid.hi * jax.random.uniform(key_for_slot(k, 0), (n, 1), jnp.float64)
    u = jax.random.uniform(key_for_slot(k, 2), (n,), jnp.float64)
    edges = jnp.cumsum(jnp.array(problem.fraction))[:-1]
    species = jnp.sum(u[:, None] >= edges, axis=1).astype(jnp.int32)
    mass = mass_column(t.vss.mass[species])
    v = sampling.sample_maxwellian(key_for_slot(k, 1), n, jnp.float64(temp), mass, jnp.zeros(3))
    draws = jax.random.uniform(
        key_for_slot(k, 3), (n, energy.n_uniforms_sample(t, setup.cfg)), jnp.float64
    )
    e = energy.sample_internal(t, setup.cfg, species, temp, draws)
    return ParticleState(x, v, species, jnp.ones(n, bool), jnp.zeros(n), erot=e.erot, evib=e.evib)


def advance(setup, carry, step0, n_steps, key, capture):
    state, cstate, wcarry = carry
    more = {}
    if setup.res is not None:
        inner = functools.partial(circle.entrant_internal, cfg=setup.cfg)
        more = {"res": setup.res, "capacity": setup.capacity, "internal_fn": inner}
    return simulate.run(
        state, cstate, setup.grid, setup.chem[0].vss, setup.params,
        dataclasses.replace(setup.static, n_steps=n_steps), key, faces=setup.faces,
        mesh=setup.mesh, emit_moments="none", step0=step0, capture=capture,
        collide_fn=functools.partial(rounds.collide, cfg=setup.cfg), collision_params=setup.chem,
        move_fn=setup.tracker, move_params=setup.walls, move_state=wcarry, **more,
    )  # fmt: skip


def trouble(diag):
    names = [k for k in diag.chem if k in CHEM_COUNTERS or (k[:5] == "wall_" and "overflow" in k)]
    parts = [getattr(diag, k) for k in COUNTERS] + [diag.chem[k] for k in names]
    return sum(jnp.sum(p) for p in parts)


def warm_up(problem: Problem, key):
    """The state in which the captured part starts."""
    setup, v = problem.setup, problem.setup.v
    state = initial_state(problem, key)
    flow = FlowParams(
        jnp.float64(v["nrho"]), jnp.float64(v["temp"]), jnp.array([v["vstream"], 0.0, 0.0]),
        jnp.array(problem.fraction),
    )  # fmt: skip
    cstate = initialize.initial_collide_state(flow, setup.grid, setup.chem[0].vss, setup.static)
    wcarry = setup.tracker.start(setup.walls, setup.grid, setup.mesh, state)
    carry, (_, diag, _) = advance(setup, (state, cstate, wcarry), 0, problem.warm, key, False)
    return carry, trouble(diag)


def _moved(problem: Problem, eps):
    """The setup with every wall parameter moved by ``eps`` (one entry per knob) times its step."""
    values = wa.parameters(problem.setup.walls)
    for e, p in zip(eps, problem.params, strict=True):
        values[p.name] = values[p.name].at[p.index].add(e * p.h)
    return problem.setup._replace(walls=wa.with_parameters(problem.setup.walls, values))


def objective(problem: Problem, carry, key, eps):
    setup = _moved(problem, eps)
    _, (_, diag, tally) = advance(setup, carry, problem.warm, setup.static.n_steps, key, False)
    return jnp.einsum("mes,esr->r", tally, problem.reward.tally), trouble(diag)


def gradient(problem: Problem, opt, wall_map, carry, key):
    """``(d J / d eps f64[P, R], trouble, growth)`` by the sweep."""
    setup = problem.setup
    (t, rx), n_steps = setup.chem, setup.static.n_steps
    (state, _, _), (_, diag, _, rec) = advance(setup, carry, problem.warm, n_steps, key, True)
    wm = wa.WallMap(
        setup.walls, problem.reward, setup.grid, setup.mesh, setup.params.dt, setup.cfg,
        setup.faces, scatter="sum",
    )  # fmt: skip
    part = backward.Walls(wm)
    field = backward.Fitted(t, setup.grid, fields.FieldConfig(), attempts=setup.static.A_max)
    if wall_map:
        field = backward.WallMapped(field, part)
    gas = backward.Gas.of(t, rx, setup.cfg, setup.grid, setup.params)
    end = Population(state.x, state.v, state.species, internal_of(state), state.alive)
    start = backward.start(end, jnp.zeros((setup.static.N, len(problem.labels))), gas, opt, part)
    back, out = backward.backward(
        rec, start, gas, setup.grid, field, jax.random.fold_in(key, 77), opt, walls=part
    )
    grads = back.total.walls
    rows = [p.h * grads[p.name][(slice(None), *p.index)] for p in problem.params]
    return jnp.stack(rows), trouble(diag) + back.lost, backward.growth(out.rms, n_steps // 4)


def one_seed(problem: Problem, opt, wall_map, seed):
    key = jax.random.key(seed)
    carry, bad = warm_up(problem, key)
    grad, more, growth = gradient(problem, opt, wall_map, carry, key)
    eye = jnp.eye(len(problem.params))
    # the two steps of every knob, one after the other
    moves = jnp.concatenate([s * eye for s in (1.0, -1.0, 0.5, -0.5)])
    j, lost = jax.lax.map(functools.partial(objective, problem, carry, key), moves)
    up, down, up2, down2 = j.reshape(4, len(problem.params), -1)
    fd = jnp.stack([(up - down) / 2.0, up2 - down2])
    return {"adjoint": grad, "fd": fd[0], "fd_half": fd[1], "growth": growth,
            "trouble": bad + more + jnp.sum(lost)}  # fmt: skip


def table(problem: Problem, seeds):
    lines = []
    for i, p in enumerate(problem.params):
        for r, label in enumerate(problem.labels):
            row = {"param": f"{p.name}{list(p.index)}", "reward": label}
            for name in ("adjoint", "fd", "fd_half"):
                x = np.array([s[name][i][r] for s in seeds])
                row[name] = [float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size))]
            (a, sa), (f, sf) = row["adjoint"], row["fd"]
            se = float(np.hypot(sa, sf))
            row["z"] = (a - f) / max(se, 1e-300)
            small = se <= 0.05 * abs(f)
            good = "agree" if abs(row["z"]) <= 2.0 else "DIFFER"
            row["verdict"] = good if small or good == "DIFFER" else "inconclusive"
            lines.append(row)
            print(f"{row['param']:>16} {label:>6}  adjoint {a:+.4e}({sa:.1e})  fd {f:+.4e}({sf:.1e})"
                  f"  half {row['fd_half'][0]:+.4e}  z {row['z']:+.1f} {row['verdict']}")  # fmt: skip
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--case", choices=("couette", "fourier", "catalytic", "circle"))
    parser.add_argument("--no-wall-map", action="store_true")
    for name, value in (("seeds", 8), ("batch", 4), ("seed0", 0), ("warm", 0), ("steps", 0),
                        ("nx", 0), ("per_cell", 0), ("substeps", 4), ("partners", 8)):  # fmt: skip
        parser.add_argument(f"--{name}", type=int, default=value)
    parser.add_argument("--fraction", type=float, default=1.0, help="circle: of the particles")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    names = ("warm", "steps", "nx") if args.case == "circle" else ("warm", "steps", "per_cell")
    over = {k: getattr(args, k) for k in names if getattr(args, k)}
    problem = (
        body(**over, particles=args.fraction) if args.case == "circle" else slab(args.case, **over)
    )
    opt = backward.Options(args.substeps, args.partners, 0)
    run = jax.jit(jax.vmap(functools.partial(one_seed, problem, opt, not args.no_wall_map)))
    out = Path(args.out) if args.out else None
    seeds = json.loads(out.read_text())["seeds"] if out and out.exists() else []
    for first in range(len(seeds), args.seeds, args.batch):
        start = time.time()
        got = jax.tree.map(np.asarray, run(args.seed0 + first + jnp.arange(args.batch)))
        seeds += [{k: a[b].tolist() for k, a in got.items()} for b in range(args.batch)]
        print(f"{len(seeds)} seeds, {time.time() - start:.1f} s, trouble {got['trouble'].sum()}, "
              f"growth {got['growth'].max():.2f}", flush=True)  # fmt: skip
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"args": vars(args), "seeds": seeds}))
    table(problem, seeds)


if __name__ == "__main__":
    main()
