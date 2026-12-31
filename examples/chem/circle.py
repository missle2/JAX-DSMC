"""Hypersonic partly dissociated air over a circle against SPARTA (gate F5), and the sticking
wall (F5b).

    python -m examples.chem.circle inert --seeds 16 --output circle_inert.json
    python -m examples.chem.circle sticking --seeds 16 --output circle_sticking.json
    python -m examples.chem.circle --merge circle_inert.json [...]

Conditions, grid, particle weight, time step, sampling and species order are those of
``examples/chem/sparta/decks/in.circle`` and ``cases.py`` (``circle_{inert,gas,surface,both}``).
``--particles`` and ``--nx`` make a coarse pilot, which is not comparable with the reference.

Criteria, fixed before any run.  A scalar (drag, heat flow, energy flows, hits by species,
reaction counts) passes within 2 combined standard errors with each standard error at most 1 %
(2 % for heat); a surface distribution or a 10 x 10 field passes when 90 % of its entries do
(``reference/compare.py``).  Lift, and ``evib`` flow (both near zero against their noise), are
printed and not judged.  A quantity that is exactly zero in SPARTA must be exactly zero here.

``sticking``: a closed specular box with the circle as a sticking wall (gas at the wall
temperature, sticking probability ``s``, mean residence ``tau``).  Passes: (1) the mean attached
count over the sampled steps equals ``s J tau`` within 2 standard errors, ``J`` the measured hit
rate; (2) after sticking is switched off, the attached fraction left after ``k`` steps is
``exp(-k dt / tau)`` within 2 binomial standard errors at three times; (3) gas plus attached
plus wall tally conserves number and energy to 1e-10.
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
from jax_dsmc.boundary import BC, Faces  # noqa: E402
from jax_dsmc.chem import energy, rounds, sparta_files, surface, track, walls  # noqa: E402
from jax_dsmc.chem.tables import build_species  # noqa: E402
from jax_dsmc.constants import K_BOLTZ  # noqa: E402
from jax_dsmc.grid import cell_bounds, collision_cell  # noqa: E402
from jax_dsmc.inflow import InflowParams  # noqa: E402
from jax_dsmc.mesh import cut  # noqa: E402
from jax_dsmc.mesh import surface as mesh_surface  # noqa: E402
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

CASES = ("inert", "gas", "surface", "both")
FRACTION = (0.70, 0.10, 0.05, 0.14, 0.01)
"""Of ``cases.NAMES``: N2, O2, N, O, NO."""
CAPACITY = 1.3e5 / 54000.0
"""Particle slots over the initial count."""
FIELDS = ("nrho", "u", "v", "t_rot", "temp", *(f"nrho_{n}" for n in cases.NAMES))
BLOCK = 100
"""Steps of one compiled program."""
CAP = 2.4
"""``cap_margin`` of the collision cap.  At the default 1.2 the flow past the circle met one pair
above its cap in about a thousand steps, which fails the run, and at 1.6 one in 13 seeds of 3000
steps (10 % above).  Any margin without such a pair gives the same law."""
REACH = 2
"""Cells a particle may cross in a step while it is next to the surface.  With 1, the fastest atoms
(one in some ten thousand steps) could outrun the list of nearby elements, which fails the run."""
TOTALS = ("hits", "drag", "lift", "ke", "erot", "evib", "echem", "heat")
SURF = tuple(f"f_sav[{i}]" for i in range(1, 9))
NOT_JUDGED = ("lift", "evib", "f_sav[3]", "f_sav[6]")
STICK = {"s": 0.5, "tau": 20e-6, "temp": 1000.0, "steps": 600, "decay": 60, "eq": 200}


class Setup(NamedTuple):
    v: dict
    grid: GridSpec
    mesh: object
    faces: Faces
    chem: tuple
    cfg: energy.ChemStatic
    params: SimParams
    static: SimStatic
    res: InflowParams
    walls: walls.WallInput
    tracker: track.Tracker
    capacity: int
    polygon: np.ndarray
    wstate0: object


def polygon():
    """``data.circle`` scaled by 0.1 about the origin, as the deck's ``read_surf``."""
    body = mesh_surface.read_sparta_surf(str(Path(HERE) / "sparta" / "data" / "data.circle"), 2)
    return mesh_surface.make_surface(np.asarray(body.points) * 0.1, np.asarray(body.elements))


def clip(points, axis, bound, keep_above):
    """One half-plane of Sutherland-Hodgman."""
    out = []
    for p, q in zip(points, np.roll(points, -1, axis=0), strict=True):
        inside = [(z[axis] >= bound) == keep_above or z[axis] == bound for z in (p, q)]
        if inside[0]:
            out.append(p)
        if inside[0] != inside[1]:
            out.append(p + (bound - p[axis]) / (q[axis] - p[axis]) * (q - p))
    return np.array(out).reshape(-1, 2)


def flow_areas(grid, loop):
    """Exact flow area of every cell outside the polygon ``loop`` (ordered vertices)."""
    lower, upper = (np.asarray(a) for a in cell_bounds(grid))
    out = np.prod(upper - lower, axis=1)
    for c, (lo, hi) in enumerate(zip(lower, upper, strict=True)):
        p = loop
        for axis in (0, 1):
            p = clip(p, axis, lo[axis], True) if len(p) else p
            p = clip(p, axis, hi[axis], False) if len(p) else p
        if len(p) > 2:
            x, y = p[:, 0], p[:, 1]
            out[c] -= 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return np.maximum(out, 0.0)


def build_mesh(nx):
    body = polygon()
    grid = GridSpec(jnp.zeros(2), jnp.ones(2), (nx, nx), jnp.float64(1.0))
    mesh = cut.build_mesh(body, grid, radius=REACH)
    if int(mesh.n_sub):
        raise ValueError("split cells: the exact areas below are of whole cells")
    loop = np.asarray(body.points)
    mesh = dataclasses.replace(mesh, volume=jnp.asarray(flow_areas(grid, loop)))
    return mesh, cut.with_volume(grid, mesh), loop


def build(case, nx=None, particles=1.0, a_max=1024):
    v = cases.CASES[f"circle_{case if case in CASES else 'inert'}"]["vars"]
    v = v | {"nx": nx or v["nx"], "fnum": v["fnum"] / particles}
    data = Path(HERE) / "data"
    species = sparta_files.read_species(data / "air.species", data / "air.vss", cases.NAMES)
    t = build_species(species)
    reactions = (
        sparta_files.read_reactions(data / "air.tce", species) if v["gas"] == "yes" else None
    )
    surf = None
    if v["surf"] == "yes":
        path = Path(HERE) / "sparta" / "data" / "air_circle.surf"
        surf = sparta_files.read_surface_reactions(path, species)
    cfg = energy.ChemStatic(rotate="smooth", vibrate="discrete", cap_margin=CAP)
    mesh, grid, loop = build_mesh(v["nx"])
    n0 = v["nrho"] / v["fnum"]
    n_part = 8 * round(n0 * CAPACITY / 8)
    faces = Faces((BC.INFLOW, BC.OUTFLOW, BC.INFLOW, BC.INFLOW))
    res = InflowParams.uniform(
        2, v["nrho"], v["temp"], vstream=[v["vstream"], 0.0, 0.0], fraction=np.array(FRACTION)
    )
    params = SimParams(jnp.float64(v["dt"]), jnp.full(v["nx"] ** 2, v["fnum"]), jnp.float64(0.0))
    static = SimStatic(n_part, 2, len(cases.NAMES), 1, a_max, 4, v["every"])
    wall_in = walls.WallInput(t, jnp.float64(v["twall"]), chem=surf)
    model = walls.SurfaceWall.build(t, cfg)
    tracker = track.Tracker(model, lane=max(1024, n_part // 32), born=max(256, n_part // 256))
    capacity = round(1.6 * v["nrho"] * v["vstream"] * v["dt"] / v["fnum"]) + 32
    wstate0 = jnp.zeros(walls.n_reactions(surf))
    return Setup(
        v, grid, mesh, faces, (t, reactions), cfg, params, static, res, wall_in, tracker, capacity,
        loop, wstate0,
    )  # fmt: skip


def outside_polygon(x, loop):
    """Outside the convex polygon."""
    edge = np.roll(loop, -1, axis=0) - loop
    centre = loop.mean(axis=0)
    normal = np.c_[edge[:, 1], -edge[:, 0]]
    normal *= np.sign(np.sum(normal * (loop - centre), axis=1))[:, None]
    normal = jnp.asarray(normal)
    return jnp.any(jnp.sum((x[:, None, :] - loop[None]) * normal[None], axis=2) > 0.0, axis=1)


def initial_state(key, setup, temp, vstream):
    """The free stream in the flow region."""
    (t, _), v, cfg, n = setup.chem, setup.v, setup.cfg, setup.static.N
    k = key_for(key, 0, STAGE_INIT)
    x = jax.random.uniform(key_for_slot(k, 0), (n, 2), jnp.float64)
    alive = (jnp.arange(n) < round(v["nrho"] / v["fnum"])) & outside_polygon(x, setup.polygon)
    cumulative = jnp.cumsum(jnp.array(FRACTION))[:-1]
    u = jax.random.uniform(key_for_slot(k, 2), (n,), jnp.float64)
    species = jnp.sum(u[:, None] >= cumulative, axis=1).astype(jnp.int32)
    mass = mass_column(t.vss.mass[species])
    drift = jnp.array([vstream, 0.0, 0.0])
    vel = sampling.sample_maxwellian(key_for_slot(k, 1), n, jnp.float64(temp), mass, drift)
    draws = jax.random.uniform(
        key_for_slot(k, 3), (n, energy.n_uniforms_sample(t, cfg)), jnp.float64
    )
    e = energy.sample_internal(t, cfg, species, temp, draws)
    return ParticleState(
        x, vel, species, alive, jnp.zeros(n), erot=e.erot, evib=e.evib, vlevel=e.vlevel
    )  # fmt: skip


def entrant_internal(key, species, temp, chem, cfg):
    t = chem[0]
    u = jax.random.uniform(key, (species.shape[0], energy.n_uniforms_sample(t, cfg)), jnp.float64)
    return energy.sample_internal(t, cfg, species, temp, u)


def advance(state, cstate, wcarry, step0, key, setup, n_steps):
    """``n_steps`` steps of the flow past the circle."""
    (state, cstate, wcarry), (_, diag, tally) = simulate.run(
        state,
        cstate,
        setup.grid,
        setup.chem[0].vss,
        setup.params,
        dataclasses.replace(setup.static, n_steps=n_steps),
        key,
        faces=setup.faces,
        mesh=setup.mesh,
        res=setup.res,
        capacity=setup.capacity,
        emit_moments="none",
        step0=step0,
        collide_fn=functools.partial(rounds.collide, cfg=setup.cfg),
        collision_params=setup.chem,
        internal_fn=functools.partial(entrant_internal, cfg=setup.cfg),
        move_fn=setup.tracker,
        move_params=setup.walls,
        move_state=wcarry,
    )
    return state, cstate, wcarry, diag, tally


def cell_tallies(state, setup):
    """Raw sums of one snapshot per cell and species, ``f64[C S, 6]``: count, momentum (3),
    ``m v^2``, rotational energy."""
    t = setup.chem[0]
    n_cells, n_species = setup.v["nx"] ** 2, setup.static.S
    cell = collision_cell(state.x, setup.grid)
    at = jnp.where(state.alive, cell * n_species + state.species, n_cells * n_species)
    m = t.vss.mass[state.species]
    row = jnp.column_stack(
        [jnp.ones_like(m), m[:, None] * state.v, m * jnp.sum(state.v**2, axis=1), state.erot]
    )
    return jnp.zeros((n_cells * n_species, 6)).at[at].add(row, mode="drop")


def _ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def cell_fields(tallies, setup, n_samples):
    """SPARTA's ``compute grid`` and ``thermal/grid`` of the tallies pooled over the samples
    (``fix ave/grid`` sums them before forming the ratios), ``f64[C, 10]``."""
    t = setup.chem[0]
    mass, dof = np.asarray(t.vss.mass), np.array(t.rotdof, float)
    raw = np.asarray(tallies).reshape(setup.v["nx"] ** 2, setup.static.S, 6)
    count = raw[..., 0]
    total = count.sum(1)
    rho = count @ mass
    momentum = raw[..., 1:4].sum(1)
    mean_v = _ratio(momentum, rho[:, None] * np.ones((1, 3)))
    thermal = raw[..., 4].sum(1) - np.sum(momentum * mean_v, axis=1)
    volume = np.asarray(setup.grid.volume)
    density = _ratio(np.full(volume.shape, setup.v["fnum"] / n_samples), volume)
    t_rot = _ratio(2.0 * raw[..., 5].sum(1), K_BOLTZ * (count @ dof))
    temp = np.where(total > 1, _ratio(thermal, 3.0 * K_BOLTZ * total), 0.0)
    return np.column_stack(
        [total * density, mean_v[:, 0], mean_v[:, 1], t_rot, temp, count * density[:, None]]
    )


class Sums(NamedTuple):
    cells: jax.Array
    rows: jax.Array
    reactions: jax.Array


def _sample(carry, step, key, setup):
    state, cstate, wcarry, sums = carry
    every = setup.v["every"]
    state, cstate, wcarry, diag, tally = advance(state, cstate, wcarry, step, key, setup, every)
    reactions = sums.reactions
    if setup.chem[1] is not None:
        reactions = reactions + diag.chem["reactions"].sum(0)
    sums = Sums(sums.cells + cell_tallies(state, setup), sums.rows + tally.sum(0), reactions)
    return (state, cstate, wcarry, sums), diag


def block(state, cstate, wcarry, step0, key, setup):
    """:data:`BLOCK` steps, one compiled program for the whole run, with the block's sums."""
    (t, rx), every = setup.chem, setup.v["every"]
    n_elements = setup.tracker.n_elements(setup.grid, setup.mesh)
    zero = Sums(
        jnp.zeros((setup.v["nx"] ** 2 * t.n_species, 6)),
        jnp.zeros((n_elements, track.N_TALLY + t.n_species)),
        jnp.zeros(1 if rx is None else rx.n_reactions, jnp.int64),
    )
    steps = step0 + every * jnp.arange(BLOCK // every, dtype=jnp.int32)
    (state, cstate, wcarry, sums), diag = jax.lax.scan(
        functools.partial(_sample, key=key, setup=setup), (state, cstate, wcarry, zero), steps
    )
    return state, cstate, wcarry, sums, jax.tree.map(_flat, diag)


def _flat(a):
    return a.reshape((-1, *a.shape[2:]))


def block_means(cell_mean, setup, m=10):
    """Means of the cells of each of ``m x m`` blocks, as ``cases.profile_circle``."""
    lower, upper = (np.asarray(a) for a in cell_bounds(setup.grid))
    nx = setup.v["nx"]
    ix, iy = np.minimum((0.5 * (lower + upper) * nx).astype(int) * m // nx, m - 1).T
    size = np.bincount(iy * m + ix, minlength=m * m)
    return {
        n: np.bincount(iy * m + ix, cell_mean[:, i], minlength=m * m) / size
        for i, n in enumerate(FIELDS)
    }


def summaries(sums, reactions_surf, n_alive, setup, n_steps, n_samples):
    """The quantities of the reference file, of one seed.  Counts of simulated particles are
    given at the reference's particle weight."""
    tally = track.unpack_tally(sums.rows[4:])
    s = tally.surf
    flow = setup.v["fnum"] / setup.v["dt"] / n_steps
    per_element = [
        np.asarray(s.nflux_in) / n_steps,
        *(np.asarray(a) * flow for a in (s.force[:, 0], s.force[:, 1], s.ke, s.erot, s.evib)),
        np.asarray(s.echem) * flow,
        np.asarray(s.etot) * flow,
    ]
    out = {name: a.tolist() for name, a in zip(SURF, per_element, strict=True)}
    out |= {name: float(a.sum()) for name, a in zip(TOTALS, per_element, strict=True)}
    by_species = np.asarray(tally.species).sum(0) / n_steps
    out |= {f"hits_{n}": float(by_species[i]) for i, n in enumerate(cases.NAMES)}
    out["particles"] = float(n_alive)
    scale = setup.v["fnum"] / cases.CASES["circle_inert"]["vars"]["fnum"]
    for name in ("hits", *(f"hits_{n}" for n in cases.NAMES), "particles"):
        out[name] *= scale
    out[SURF[0]] = [x * scale for x in out[SURF[0]]]
    fields = block_means(cell_fields(sums.cells, setup, n_samples), setup)
    out |= {name: a.tolist() for name, a in fields.items()}
    rx, sr = setup.chem[1], setup.walls.chem
    reactions_surf = np.asarray(reactions_surf) * scale
    if rx is not None:
        counts = np.asarray(sums.reactions) * scale
        out |= {f"gas:{f}": float(c) for f, c in zip(rx.formula, counts, strict=True)}
    if sr is not None:
        out |= {f"surf:{f}": float(c) for f, c in zip(sr.formula, reactions_surf, strict=True)}
        out["surf:all"] = float(np.sum(reactions_surf))
    return out


def _add(a, b):
    return a + b


def run_seed(seed, setup, run_block, eq, steps):
    key = jax.random.key(seed)
    state = initial_state(key, setup, setup.v["temp"], setup.v["vstream"])
    flow = FlowParams(
        jnp.float64(setup.v["nrho"]), jnp.float64(setup.v["temp"]),
        jnp.array([setup.v["vstream"], 0.0, 0.0]), jnp.array(FRACTION),
    )  # fmt: skip
    cstate = initialize.initial_collide_state(flow, setup.grid, setup.chem[0].vss, setup.static)
    wcarry = setup.tracker.start(setup.walls, setup.grid, setup.mesh, state)
    sums, before = None, None
    hits = attempts = 0
    for step in range(0, eq + steps, BLOCK):
        if step == eq:
            before = np.asarray(wcarry.model)
        state, cstate, wcarry, s, diag = run_block(state, cstate, wcarry, step, key)
        require_valid(diag)
        if step >= eq:
            sums = s if sums is None else jax.tree.map(_add, sums, s)
            hits = max(hits, int(diag.chem["wall_hits"].max()))
            attempts = max(attempts, int(diag.max_attempts.max()))
    reactions = np.asarray(wcarry.model) - before
    n_samples = steps // setup.v["every"]
    n_alive = int(state.alive.sum())
    out = summaries(sums, reactions, n_alive, setup, steps, n_samples)
    return out, {"max_wall_hits_per_step": hits, "max_attempts": attempts}


# --- sticking ----------------------------------------------------------------------------


def build_sticking(nx=None, particles=1.0):
    setup = build("inert", nx, particles)
    t = setup.chem[0]
    sw = surface.StickingWall(jnp.full(5, STICK["s"]), jnp.full(5, STICK["tau"]))
    wall_in = walls.WallInput(t, jnp.float64(STICK["temp"]), sticking=sw)
    n = setup.static.N
    tracker = track.Tracker(
        walls.StickingWallModel.build(t, setup.cfg), lane=max(2048, n // 8), born=64
    )
    faces = Faces.uniform(BC.SPECULAR, 2)
    return setup._replace(walls=wall_in, tracker=tracker, faces=faces, res=None, capacity=0)


def _held_count(carry, step, key, setup):
    state, cstate, wcarry = carry
    state, cstate, wcarry, diag, tally = advance(state, cstate, wcarry, step, key, setup, 1)
    held = jnp.sum(wcarry.held >= 0)
    out = (held, tally[0], jax.tree.map(_first, diag))
    return (state, cstate, wcarry), out


def _first(a):
    return a[0]


def sticking_block(state, cstate, wcarry, step0, key, setup):
    steps = step0 + jnp.arange(20, dtype=jnp.int32)
    carry, (held, rows, diag) = jax.lax.scan(
        functools.partial(_held_count, key=key, setup=setup), (state, cstate, wcarry), steps
    )
    return (*carry, held, rows.sum(0), diag)


def gas_energy(state, wcarry, setup):
    """``(number, energy)`` of the particles not attached."""
    on = np.asarray(state.alive) & (np.asarray(wcarry.held) < 0)
    m = np.asarray(setup.chem[0].vss.mass)[np.asarray(state.species)]
    e = 0.5 * m * np.sum(np.asarray(state.v) ** 2, axis=1)
    e = e + np.asarray(state.erot) + np.asarray(state.evib)
    return on.sum(), e[on].sum()


def run_sticking_seed(seed, setup, decaying, run_block, run_decay, eq, steps):
    """One seed: fill and steady state with ``setup``, then the decay with sticking off."""
    key = jax.random.key(seed)
    state = initial_state(key, setup, STICK["temp"], 0.0)
    flow = FlowParams(
        jnp.float64(setup.v["nrho"]), jnp.float64(STICK["temp"]), jnp.zeros(3), jnp.array(FRACTION)
    )  # fmt: skip
    cstate = initialize.initial_collide_state(flow, setup.grid, setup.chem[0].vss, setup.static)
    wcarry = setup.tracker.start(setup.walls, setup.grid, setup.mesh, state)
    n0, e0 = gas_energy(state, wcarry, setup)
    held, hits, wall_n, wall_e = [], [], 0.0, 0.0
    for step in range(0, eq + steps, 20):
        state, cstate, wcarry, h, rows, diag = run_block(state, cstate, wcarry, step, key)
        require_valid(diag)
        tally = track.unpack_tally(np.asarray(rows)).surf
        wall_n += tally.nflux.sum()
        wall_e += tally.etot.sum()
        if step >= eq:
            held.append(np.asarray(h))
            hits.append(tally.nflux_in.sum())
    n1, e1 = gas_energy(state, wcarry, setup)
    start = int(np.sum(np.asarray(wcarry.held) >= 0))
    left = []
    for i in range(STICK["decay"] // 20):
        step = eq + steps + 20 * i
        state, cstate, wcarry, h, _, diag = run_decay(state, cstate, wcarry, step, key)
        require_valid(diag)
        left.append(int(h[-1]))
    s, dt, tau = STICK["s"], setup.v["dt"], STICK["tau"]
    expected = s * np.sum(hits) / (steps * dt) * tau
    return {
        "steady_ratio": float(np.mean(np.concatenate(held)) / expected),
        "number_balance": float((n1 - n0 + wall_n) / n0),
        "energy_balance": float((e1 - e0 + wall_e) / e0),
        "held_at_switch": start,
        "held_after": left,
    }


def sticking_report(samples):
    ratio = np.array(samples["steady_ratio"])
    sem = ratio.std(ddof=1) / np.sqrt(len(ratio)) if len(ratio) > 1 else np.nan
    rows = [("attached / (s J tau) - 1", ratio.mean() - 1.0, 2 * sem)]
    start = np.sum(samples["held_at_switch"])
    after = np.sum(samples["held_after"], axis=0)
    for i, count in enumerate(after):
        p = np.exp(-20 * (i + 1) * 1e-6 / STICK["tau"])
        limit = 2 * np.sqrt(p * (1 - p) / start)
        rows.append((f"fraction left after {20 * (i + 1)} steps - exp", count / start - p, limit))
    for name in ("number_balance", "energy_balance"):
        rows.append((name, float(np.max(np.abs(samples[name]))), 1e-10))
    print(f"{'sticking gate':<40}{'value':>12}{'limit':>12}  verdict")
    for name, value, limit in rows:
        verdict = "inconclusive" if np.isnan(limit) else "pass" if abs(value) <= limit else "fail"
        print(f"{name:<40}{value:>12.2e}{limit:>12.2e}  {verdict}")


# --- report ------------------------------------------------------------------------------


def reference_of(case):
    path = Path(HERE) / "sparta" / "results" / f"circle_{case}.json"
    with open(path) as fh:
        table = json.load(fh)
    ref = {k: table["derived"][k] for k in (*TOTALS, *(f"hits_{n}" for n in cases.NAMES))}
    ref |= {k: table["surf"][k] for k in SURF}
    ref |= {k: table["grid"][k] for k in FIELDS}
    ref |= {f"gas:{k}": v for k, v in table["gas_tally"].items()}
    ref |= {f"surf:{k}": v for k, v in table["surface_tally"].items()}
    stats = table["stats"]["Np"]
    ref["particles"] = {k: stats[k][-1] for k in ("mean", "sem")}
    return ref


def report(case, samples):
    """Verdicts against SPARTA."""
    ref = reference_of(case)
    ours = {k: np.array(v, float) for k, v in samples.items()}
    n = len(ours["drag"])
    print(f"circle_{case}: {n} seeds")
    for name in ("drag", "lift", "heat", "ke", "erot", "evib", "echem", "hits", "particles"):
        mean = ours[name].mean()
        sem = ours[name].std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
        r = ref[name]
        print(
            f"  {name:<10}{mean:>14.6g} +- {sem:<10.3g} SPARTA {r['mean']:>14.6g} +- "
            f"{r['sem']:<10.3g}{(mean / r['mean'] - 1) * 100 if r['mean'] else 0.0:>8.2f} %"
        )
    if n < 2:
        print("one seed: no verdicts")
        return
    zero = [k for k, r in ref.items() if not np.any(r["mean"]) and not np.any(r["sem"])]
    judged = {k: r for k, r in ref.items() if k not in NOT_JUDGED and k not in zero}
    kinds = {"drag": "drag", "f_sav[2]": "drag", "heat": "heat_flux", "f_sav[8]": "heat_flux"}
    rows = compare.compare(ours, judged, kinds)
    print(compare.format_report(rows))
    bad = [k for k in zero if k in ours and np.any(ours[k] != 0)]
    print("zero in SPARTA but not here:", bad or "none")
    count = {w: sum(r["verdict"] == w for r in rows.values()) for w in ("pass", "fail")}
    print(f"{count['pass']} pass, {count['fail']} fail, {len(rows) - sum(count.values())} other")


def merged(paths):
    parts = {}
    for path in paths:
        data = json.loads(path.read_text())
        parts.setdefault(data["case"], []).append(data["samples"])
    return {case: {k: [x for p in ps for x in p[k]] for k in ps[0]} for case, ps in parts.items()}


def show(case, samples):
    if case == "sticking":
        sticking_report(samples)
    else:
        report(case, samples)


def write(path, case, args, seeds, samples, info):
    tmp = path.with_suffix(".tmp")
    data = {
        "case": case,
        "nx": args.nx,
        "particles": args.particles,
        "eq": args.eq,
        "steps": args.steps,
        "seeds": seeds,
        "info": info,
        "samples": samples,
    }
    tmp.write_text(json.dumps(data) + "\n")
    tmp.replace(path)


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("case", nargs="?", choices=(*CASES, "sticking"))
    p.add_argument("--seeds", type=int, default=16)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--eq", type=int, default=None, help="default: the deck's")
    p.add_argument("--steps", type=int, default=None, help="sampled steps, default: the deck's")
    p.add_argument("--nx", type=int, default=None, help="coarse pilot: cells per side")
    p.add_argument("--particles", type=float, default=1.0, help="coarse pilot: particle fraction")
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--merge", type=Path, nargs="+", help="compare these outputs; run nothing")
    return p.parse_args(argv)


def runner(args):
    """``seed -> (sample, info)`` of the case."""
    if args.case == "sticking":
        args.eq = STICK["eq"] if args.eq is None else args.eq
        args.steps = STICK["steps"] if args.steps is None else args.steps
        setup = build_sticking(args.nx, args.particles)
        off = surface.StickingWall(jnp.zeros(5), jnp.full(5, STICK["tau"]))
        decaying = setup._replace(walls=dataclasses.replace(setup.walls, sticking=off))
        run_block = jax.jit(functools.partial(sticking_block, setup=setup))
        run_decay = jax.jit(functools.partial(sticking_block, setup=decaying))
        one = functools.partial(
            run_sticking_seed, setup=setup, decaying=decaying, run_block=run_block,
            run_decay=run_decay, eq=args.eq, steps=args.steps,
        )  # fmt: skip
        return functools.partial(_with_info, one=one)
    setup = build(args.case, args.nx, args.particles)
    v = setup.v
    args.eq = v["eq"] if args.eq is None else args.eq
    args.steps = v["steps"] if args.steps is None else args.steps
    if args.eq % BLOCK or args.steps % BLOCK or args.steps < BLOCK:
        raise SystemExit(f"--eq and --steps must be multiples of {BLOCK}")
    run_block = jax.jit(functools.partial(block, setup=setup))
    return functools.partial(
        run_seed, setup=setup, run_block=run_block, eq=args.eq, steps=args.steps
    )


def _with_info(seed, one):
    return one(seed), {}


def main(argv=None):
    args = arguments(argv)
    if args.merge:
        for case, samples in merged(args.merge).items():
            show(case, samples)
        return
    if args.case is None:
        raise SystemExit("give a case or --merge")
    one = runner(args)
    samples, seeds, info, invalid, t0 = {}, [], [], [], time.time()
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        start = time.time()
        try:
            sample, extra = one(seed)
        except RuntimeError as error:  # of `require_valid`: the other seeds still count
            invalid.append(seed)
            print(f"seed {seed} INVALID, left out: {error}", flush=True)
            continue
        for k, value in sample.items():
            samples.setdefault(k, []).append(value)
        seeds.append(seed)
        info.append(extra | {"seconds": time.time() - start})
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write(args.output, args.case, args, seeds, samples, info)
        print(f"seed {seed}: {time.time() - start:.1f} s ({time.time() - t0:.0f} s)", flush=True)
    if samples:
        show(args.case, samples)
    if invalid:
        raise SystemExit(f"invalid seeds: {invalid}")


if __name__ == "__main__":
    main()
