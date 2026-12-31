"""Gradients of the reacting adjoint against finite differences: 0-D reactors and a short tube.

    python3 -m examples.chem.adjoint_box pilot --case dissociation --seeds 32
    python3 -m examples.chem.adjoint_box both  --case dissociation --seeds 512 --batch 16 --out f.json

A box run holds ``cells`` independent reactors (no transport), so one seed averages over them.  The
tube has a mixture flowing in on the left and a diffuse wall on the right that destroys particles.  The
rewards are read off the final state (:func:`rewards`).  A parameter is moved as ``theta_0 + eps
scale``; every derivative is with respect to ``eps``.  Finite differences are central, with common
random numbers (the draws are functions of seed, step, attempt and cell) at two steps, ``h`` and
``h / 2``.  ``pilot`` measures the variance of both and states the seeds that bring the standard
error to 5 % of the gradient.  Results are written after every batch, seed by seed, and a run with
the same ``--out`` continues where the last one stopped.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_dataclass

from jax_dsmc import simulate
from jax_dsmc.boundary import BC, Faces
from jax_dsmc.chem import (
    backward,
    capture,
    energy,
    fields,
    pair_params,
    rounds,
    source_adjoint,
    surface,
    track,
    wall_adjoint,
    walls,
)  # fmt: skip
from jax_dsmc.chem import sparta_files as sf
from jax_dsmc.chem.energy import ChemStatic
from jax_dsmc.chem.tables import ReactionData, SpeciesData, build_species
from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.inflow import InflowParams
from jax_dsmc.rng import STAGE_INIT, key_for, key_for_slot
from jax_dsmc.state import (
    CollideState,
    FlowParams,
    GridSpec,
    ParticleState,
    SimParams,
    SimStatic,
    static_field,
)

jax.config.update("jax_enable_x64", True)

DATA = Path(__file__).resolve().parent / "data"
SIDE = 1.0e-3


@dataclass(frozen=True)
class Param:
    """``name``: a key of ``pair_params.to_inputs``, or ``"swap"`` (initial mole fraction moved from
    species ``index[1]`` to ``index[0]``).  ``"inflow.x"`` and ``"wall.x"``: entries of the tube's
    inflow (``nrho``, ``temp``, ``vstream``, ``swap``) and wall (``temp``, ``acc``, ``destroy``)."""

    name: str
    index: tuple
    scale: float
    h: float

    @property
    def label(self):
        return f"{self.name}{list(self.index)}"


@dataclass(frozen=True)
class Case:
    species: tuple
    fraction: tuple
    temps: tuple  # x, y and z, rotation, vibration, K
    params: tuple
    rewards: tuple
    reactions: str = ""
    cfg: ChemStatic = ChemStatic(vibrate="no", cap_margin=1.6)  # noqa: RUF009
    nrho: float = 1.0e22
    per_cell: int = 100
    cells: int = 10
    steps: int = 8
    tau: float = 0.25  # collisions per particle and step, roughly
    relax: tuple = ()  # (species, rotrel, vibrel) replacing the file's
    tube: tuple = ()  # (inflow speed m/s, wall temperature K, accommodation, probability)


class Inputs(NamedTuple):
    """What the parameters move."""

    data: SpeciesData
    rx: ReactionData | None
    fraction: jax.Array  # initial
    inflow: dict | None  # nrho, temp f64[2], vstream f64[2, 3], fraction f64[2, S], by face
    wall: dict | None  # temp, acc, destroy


def _rel(name, *index, scale=None, h=0.1):
    return Param(name, index, scale or 0.0, h)


ELASTIC = ChemStatic(rotate="no", cap_margin=1.6)
LEVELS = ChemStatic(vibrate="discrete", cap_margin=1.6)
DISSOCIATE = """
O2 + N2 --> O + O + N2
D A 1.0 8.197e-19 5.0e-9 -1.5 -8.197e-19

O2 + O2 --> O + O + O2
D A 1.0 8.197e-19 5.0e-9 -1.5 -8.197e-19

O2 + O --> O + O + O
D A 1.0 8.197e-19 5.0e-9 -1.5 -8.197e-19
"""
EXCHANGE = """
N2 + O --> NO + N
E A 0.0 5.175e-19 1.0e-11 -1.0 -5.175e-19

NO + N --> N2 + O
E A 0.0 0.0 4.059e-11 -1.359 5.175e-19
"""
RECOMBINE = """
O + N --> NO + atom
R A 1.0 0.0 4.0e-40 -0.5 1.043e-18

O + N --> NO + mol
R A 1.0 0.0 8.0e-40 -0.5 1.043e-18
"""
AIR = """
N2 + O --> NO + N
E A 0.0 5.175e-19 1.0e-11 -1.0 -5.175e-19

NO + N --> N2 + O
E A 0.0 0.0 4.059e-11 -1.359 5.175e-19

NO + O --> O2 + N
E A 0.0 2.684e-19 2.0e-12 -1.0 -2.684e-19

O2 + N --> NO + O
E A 0.0 0.0 1.840e-14 -0.546 2.684e-19

O2 + N2 --> O + O + N2
D A 1.0 8.197e-19 5.0e-9 -1.5 -8.197e-19
"""
"""The Zeldovich exchanges and one dissociation; the exchanges are 4 to 10 times as fast as
in ``air.tce``, so that a run of twenty steps has enough of them."""


def _trace(x):
    """Air with N and NO at mole fraction ``x`` each: they appear and vanish by reactions only."""
    return Case(
        ("N2", "O2", "O", "NO", "N"), (0.7 - 2 * x, 0.15, 0.15, x, x), (15000.0, 15000.0, 15000.0, 0.0),
        (_rel("a", 0, h=0.4), _rel("a", 1, h=0.4), _rel("a", 3, h=0.4), _rel("ea_tied", 0),
         _rel("diam", 4), _rel("swap", 4, 0, scale=x, h=0.4), _rel("swap", 3, 0, scale=x, h=0.4)),
        ("count:N", "count:NO", "kinetic:N", "kinetic:N2"), reactions=AIR, per_cell=200, cells=20,
        steps=20,
    )  # fmt: skip


CASES = {
    "trace10": _trace(0.1),
    "trace1": _trace(0.01),
    "inert": Case(
        ("N2", "O"), (0.6, 0.4), (3000.0, 600.0, 0.0, 0.0),
        (_rel("diam", 0), _rel("diam", 1), _rel("omega", 0, scale=1.0, h=0.05), _rel("alpha", 0, h=0.2),
         _rel("tref", 0, h=0.2), _rel("swap", 0, 1, scale=1.0, h=0.1)),
        ("axial:N2", "axial:O", "kinetic:O"), cfg=ELASTIC, steps=6,
    ),
    "relaxation": Case(
        ("O2", "N"), (0.7, 0.3), (5000.0, 5000.0, 500.0, 500.0),
        (_rel("rotrel", 0), _rel("vibrel", 0, 0), _rel("diam", 0)),
        ("erot", "evib"), cfg=LEVELS, relax=(("O2", 0.2, 0.05),),
    ),
    "dissociation": Case(
        ("O2", "N2", "O"), (0.5, 0.4, 0.1), (18000.0, 18000.0, 18000.0, 0.0),
        (_rel("a", 1, h=0.4), _rel("b", 1, scale=1.0, h=0.02), _rel("ea_tied", 1), _rel("diam", 0),
         _rel("swap", 0, 1, scale=1.0, h=0.1)),
        ("count:O2", "kinetic:N2"), reactions=DISSOCIATE,
    ),
    "exchange": Case(
        ("N2", "O", "NO", "N"), (0.35, 0.35, 0.15, 0.15), (15000.0, 15000.0, 15000.0, 0.0),
        (_rel("a", 0, h=0.4), _rel("b", 0, scale=1.0, h=0.05), _rel("ea_tied", 0), _rel("heat", 1, h=0.2),
         _rel("a", 1, h=0.4), _rel("swap", 0, 1, scale=1.0, h=0.1)),
        ("count:N", "kinetic:N2"), reactions=EXCHANGE,
    ),
    "recombination": Case(
        ("O", "N", "NO"), (0.35, 0.35, 0.3), (4000.0, 4000.0, 4000.0, 0.0),
        (_rel("a", 0, h=0.4), _rel("a", 1, h=0.4), _rel("b", 0, scale=1.0, h=0.05), _rel("heat", 0),
         _rel("swap", 0, 1, scale=1.0, h=0.1)),
        ("count:NO", "kinetic:O"), reactions=RECOMBINE, nrho=1.0e25,
        cfg=ChemStatic(vibrate="no", cap_margin=1.6, recomb_boost=1.0),
    ),
    "tube": Case(
        ("O2", "N2", "O"), (0.5, 0.4, 0.1), (12000.0, 12000.0, 12000.0, 0.0),
        (_rel("inflow.nrho", 0), _rel("inflow.temp", 0), _rel("inflow.vstream", 0, 0, h=0.2),
         _rel("inflow.swap", 0, 0, 1, scale=1.0, h=0.1), _rel("wall.temp", h=0.2),
         _rel("wall.acc"), _rel("wall.destroy", h=0.2), _rel("a", 1, h=0.4), _rel("diam", 0),
         _rel("swap", 0, 1, scale=1.0, h=0.1)),
        ("count:O2", "kinetic:N2", "wall:nflux", "wall:etot"), reactions=DISSOCIATE,
        tube=(2000.0, 1000.0, 0.8, 0.3), cells=4, steps=12,
    ),
}  # fmt: skip


# --- the inputs --------------------------------------------------------------------


def tables(case: Case):
    """``(SpeciesData, ReactionData | None)`` of a case, primitives."""
    data = sf.read_species(DATA / "air.species", DATA / "air.vss", case.species)
    for name, rot, vib in case.relax:
        s = case.species.index(name)
        data = dataclasses.replace(
            data, rotrel=data.rotrel.at[s].set(rot), vibrel=data.vibrel.at[s].set(vib)
        )
    if not case.reactions:
        return data, None
    with tempfile.NamedTemporaryFile("w", suffix=".tce", delete=False) as f:
        f.write(case.reactions)
    try:
        return data, sf.read_reactions(f.name, data)
    finally:
        os.unlink(f.name)


def make_inputs(case: Case) -> Inputs:
    data, rx = tables(case)
    fraction = jnp.array(case.fraction)
    if not case.tube:
        return Inputs(data, rx, fraction, None, None)
    speed, temp, acc, destroy = map(float, case.tube)
    inflow = InflowParams.uniform(1, case.nrho, case.temps[0], [speed, 0.0, 0.0], fraction)
    entries = {k: getattr(inflow, k) for k in ("nrho", "temp", "vstream", "fraction")}
    wall = {"temp": jnp.float64(temp), "acc": jnp.float64(acc), "destroy": jnp.float64(destroy)}
    return Inputs(data, rx, fraction, entries, wall)


OF_REACTIONS = ("a", "b", "ea", "heat")


def base_value(p: Param, inputs: Inputs):
    part, _, name = p.name.rpartition(".")
    if part:
        name = "fraction" if name == "swap" else name
        return getattr(inputs, part)[name][p.index[:-1] if name == "fraction" else p.index]
    if name == "swap":
        return inputs.fraction[p.index[0]]
    if name == "ea_tied":
        return inputs.rx.ea[p.index]
    return getattr(inputs.rx if name in OF_REACTIONS else inputs.data, name)[p.index]


def scale_of(p: Param, inputs):
    """What ``eps = 1`` adds to the parameter: ``scale``, or the parameter itself."""
    return p.scale or jnp.abs(base_value(p, inputs))


def moved(p: Param, eps, inputs: Inputs) -> Inputs:
    """The inputs with the parameter moved by ``eps`` scales."""
    step = eps * scale_of(p, inputs)
    part, _, name = p.name.rpartition(".")
    if part:
        own = dict(getattr(inputs, part))
        if name == "swap":
            face, s, loser = p.index
            own["fraction"] = own["fraction"].at[face, s].add(step).at[face, loser].add(-step)
        else:
            own[name] = own[name].at[p.index].add(step)
        return inputs._replace(**{part: own})
    if name == "swap":
        s, loser = p.index
        return inputs._replace(fraction=inputs.fraction.at[s].add(step).at[loser].add(-step))
    if name in (*OF_REACTIONS, "ea_tied"):
        rx, name = inputs.rx, name.removesuffix("_tied")
        if p.name == "ea_tied":
            rx = dataclasses.replace(rx, heat=rx.heat.at[p.index].add(-step))
        value = getattr(rx, name).at[p.index].add(step)
        return inputs._replace(rx=dataclasses.replace(rx, **{name: value}))
    value = getattr(inputs.data, name).at[p.index].add(step)
    return inputs._replace(data=dataclasses.replace(inputs.data, **{name: value}))


@dataclass(frozen=True)
class Setup:
    case: Case
    static: SimStatic
    dt: float
    fnum: float
    side: float

    @property
    def grid(self):
        c = self.case.cells
        area = self.case.per_cell * self.fnum / self.case.nrho / self.side
        return GridSpec(jnp.zeros(1), jnp.array([self.side * c]), (c,), jnp.float64(area))

    @property
    def capacity(self):
        """Rows for the particles entering in a step."""
        return 2 * self.case.per_cell if self.case.tube else 0

    @property
    def params(self):
        fnum = jnp.full(self.case.cells, self.fnum)
        return SimParams(jnp.float64(self.dt), fnum, jnp.float64(0.0))


def make_setup(case: Case) -> Setup:
    data, rx = tables(case)
    mass = float(np.asarray(data.mass) @ np.array(case.fraction))
    temp = (case.temps[0] + 2.0 * case.temps[1]) / 3.0
    diam = float(np.asarray(data.diam).mean()) * (273.15 / temp) ** 0.135
    speed = np.sqrt(16.0 * K_BOLTZ * temp / (np.pi * mass))
    dt = case.tau / (case.nrho * np.pi * diam**2 * speed)
    live = case.per_cell * case.cells
    size = live if rx is None or "D" not in rx.kind else int(1.6 * live)
    size = int(2.5 * live) if case.tube else size
    side = 1.5 * speed * dt if case.tube else SIDE
    a_max = int(40 + (24.0 if case.tube else 6.0) * case.tau * case.per_cell)  # denser at the wall
    static = SimStatic(size, 1, len(case.species), 1, a_max, 4, case.steps)
    return Setup(case, static, float(dt), 1.0e10, float(side))


# --- the forward --------------------------------------------------------------------


def initial(setup: Setup, t, fraction, key):
    """``per_cell`` particles in every cell; species, velocities and energies from the seed."""
    case, n = setup.case, setup.static.N
    k = key_for(key, 0, STAGE_INIT)
    alive = jnp.arange(n) < case.per_cell * case.cells
    cell = jnp.minimum(jnp.arange(n) // case.per_cell, case.cells - 1)
    x = setup.side * (cell + jax.random.uniform(key_for_slot(k, 0), (n,), jnp.float64))[:, None]
    u = jax.random.uniform(key_for_slot(k, 1), (n,), jnp.float64)
    species = jnp.sum(u[:, None] >= jnp.cumsum(fraction)[:-1], axis=1).astype(jnp.int32)
    temp = jnp.array([case.temps[0], case.temps[1], case.temps[1]])
    sigma = jnp.sqrt(K_BOLTZ * temp / t.vss.mass[species][:, None])
    v = sigma * jax.random.normal(key_for_slot(k, 2), (n, 3), jnp.float64)
    width = energy.n_uniforms_sample(t, case.cfg)
    draws = jax.random.uniform(key_for_slot(k, 3), (n, width), jnp.float64)
    cold = [jnp.full(n, max(x, 1.0)) for x in case.temps[2:]]
    inner = energy.sample_internal(t, case.cfg, species, cold[0], draws, cold[1])
    inner = [None if a is None else a * _wide(alive, a) for a in inner]
    return ParticleState(
        x, jnp.where(alive[:, None], v, 0.0), species, alive, jnp.zeros(n), *inner
    )  # fmt: skip


def _wide(mask, a):
    return mask.reshape(mask.shape + (1,) * (a.ndim - 1))


def rewards(setup: Setup, mass, pop: capture.Population):
    """``f64[N, R]``: every particle's share of the rewards, per initial particle.

    ``count:s``: number; ``kinetic:s``, ``axial:s``: energies (all, along x) over ``k T``;
    ``erot``, ``evib``: over ``k T``; ``wall:nflux``, ``wall:etot``: :func:`wall_reward`."""
    case = setup.case
    m, kt = mass[pop.species], K_BOLTZ * case.temps[1]
    inner = capture.full_internal(pop.internal, m.shape[0])
    columns = []
    for name in case.rewards:
        if name.startswith("wall:"):
            columns.append(jnp.zeros_like(m))
            continue
        what, _, who = name.partition(":")
        value = {
            "count": jnp.ones_like(m),
            "kinetic": 0.5 * m * jnp.sum(pop.v**2, axis=1) / kt,
            "axial": m * pop.v[:, 0] ** 2 / kt,
            "erot": inner.erot / kt,
            "evib": inner.evib / kt,
        }[what]
        mine = pop.alive if not who else pop.alive & (pop.species == case.species.index(who))
        columns.append(jnp.where(mine, value, 0.0))
    return jnp.stack(columns, axis=1) / (case.per_cell * case.cells)


def wall_reward(setup: Setup):
    """Cotangent of a step's packed wall tally: ``wall:nflux`` counts the particles that stay in the
    wall, ``wall:etot`` the energy it takes over ``k T``, per initial particle."""
    case = setup.case
    out = np.zeros((2, 16 + len(case.species), len(case.rewards)))
    each = 1.0 / (case.per_cell * case.cells)
    for r, name in enumerate(case.rewards):
        if name == "wall:nflux":
            out[:, 0, r] = each
        if name == "wall:etot":
            out[:, 15, r] = each / (K_BOLTZ * case.temps[1])
    return jnp.asarray(out)


LANES = rounds.Lanes(reactions=1024, commit=1 << 10)


FACES = Faces((BC.INFLOW, BC.DIFFUSE))


def _entrant_energy(key, species, temp, tables, cfg):
    t = tables[0]
    u = jax.random.uniform(key, (species.shape[0], energy.n_uniforms_sample(t, cfg)), jnp.float64)
    return energy.sample_internal(t, cfg, species, temp, u)


def wall_params(inputs: Inputs, t) -> walls.WallInput:
    w = inputs.wall
    chem = surface.GlobalReaction(w["destroy"], jnp.float64(0.0))
    return walls.WallInput(t, w["temp"], w["acc"], chem=chem)


def _tube(setup: Setup, inputs: Inputs, t, state):
    """The keywords of ``simulate.run`` for inflow and wall."""
    cfg, params = setup.case.cfg, wall_params(inputs, t)
    tracker = track.Tracker(walls.SurfaceWall.build(t, cfg), lane=setup.static.N, born=1)
    return {
        "faces": FACES, "res": InflowParams(**inputs.inflow), "capacity": setup.capacity,
        "internal_fn": functools.partial(_entrant_energy, cfg=cfg),
        "move_fn": tracker, "move_params": params,
        "move_state": tracker.start(params, setup.grid, None, state),
    }  # fmt: skip


def forward(setup: Setup, inputs: Inputs, key, record=False):
    """``(state0, (state, diagnostics, wall tally or None, record or None))``."""
    t = build_species(inputs.data)
    state = initial(setup, t, inputs.fraction, key)
    zero = jnp.zeros((setup.case.cells, 1, 1))
    collide = functools.partial(rounds.collide, cfg=setup.case.cfg, lanes=LANES)
    extra = _tube(setup, inputs, t, state) if setup.case.tube else {"collide_only": True}
    carry, (_, diag, *rest) = simulate.run(
        state, CollideState(zero, zero), setup.grid, t.vss, setup.params, setup.static, key,
        emit_moments="none", collide_fn=collide, collision_params=(t, inputs.rx),
        capture=record, **extra,
    )  # fmt: skip
    tally = rest[0] if setup.case.tube else None
    return state, (carry[0], diag, tally, rest[-1] if record else None)


BAD = (
    "attempts_clipped", "majorant_violations", "inflow_shortfall", "inflow_candidate_overflow",
    "inflow_storage_overflow",
)  # fmt: skip


def trouble(diag):
    """Counters that must be zero, summed."""
    parts = [getattr(diag, k) for k in BAD]
    parts += [value for name, value in diag.chem.items() if name.endswith("overflow")]
    return sum(jnp.sum(p) for p in parts)


def _population(state):
    return capture.Population(
        state.x, state.v, state.species, capture.internal_of(state), state.alive
    )  # fmt: skip


def objective(setup: Setup, inputs: Inputs, key):
    """``(J f64[R], trouble)`` of one seed."""
    _, (end, diag, tally, _) = forward(setup, inputs, key)
    j = jnp.sum(rewards(setup, inputs.data.mass, _population(end)), axis=0)
    if tally is not None:
        j = j + jnp.einsum("kes,esr->r", tally, wall_reward(setup))
    return j, trouble(diag)


# --- the adjoint ----------------------------------------------------------------------


@register_dataclass
@dataclass(frozen=True)
class RewardField:
    """The reward of the final state as a field: the exact value in the last step's collisions."""

    mass: jax.Array
    setup: Setup = static_field()  # noqa: RUF009

    def value(self, p):
        on = p.species >= 0
        pop = capture.Population(p.x, p.v, jnp.maximum(p.species, 0), p.internal, on)
        return rewards(self.setup, self.mass, pop)


def field_of(name, setup: Setup, t, wall=None):
    """``fit``, ``means`` or ``reward``; ``fit:levels=2,guard=8``: options of ``FieldConfig``;
    ``+walls`` at the end: the walls are known to the field."""
    if name.endswith("+walls"):
        inner = field_of(name.removesuffix("+walls"), setup, t)
        return inner if wall is None else backward.WallMapped(inner, wall)
    if name == "means":
        return backward.Means(t.n_species)
    if name == "reward":
        return backward.Known(RewardField(t.vss.mass, setup))
    pairs = [part.split("=") for part in name.partition(":")[2].split(",") if part]
    gamma = float(dict(pairs).get("gamma", 0.0))
    pairs = [p for p in pairs if p[0] != "gamma"]
    options = {k: type(getattr(fields.FieldConfig, k))(v) for k, v in pairs}
    return backward.Fitted(
        t,
        setup.grid,
        fields.FieldConfig(**options),
        attempts=setup.static.A_max,
        gamma=gamma,
    )


def parts_of(setup: Setup, inputs: Inputs, t):
    """``(Walls, Inflow)`` of the sweep, or ``(None, None)``."""
    case, grid = setup.case, setup.grid
    if not case.tube:
        return None, None
    reward = wall_adjoint.Reward(wall_reward(setup))
    wm = wall_adjoint.WallMap(
        wall_params(inputs, t), reward, grid, None, jnp.float64(setup.dt), case.cfg, FACES
    )
    source = source_adjoint.FluxSource(grid, jnp.float64(setup.fnum), jnp.float64(setup.dt), (0,))
    design = source_adjoint.inflow_design(InflowParams(**inputs.inflow), t)
    return backward.Walls(wm), backward.Inflow(source, design, t, case.cfg)


def gradient(setup: Setup, opt, field_name, inputs: Inputs, key):
    """``(dJ / d eps f64[P, R], trouble, growth)`` of one seed."""
    data, case, t = inputs.data, setup.case, build_species(inputs.data)
    state0, (end, diag, _, rec) = forward(setup, inputs, key, record=True)
    gas = backward.Gas.of(t, inputs.rx, case.cfg, setup.grid, setup.params)
    final = _population(end)
    ends = parts_of(setup, inputs, t)
    k_back = jax.random.fold_in(key, 77)
    field = field_of(field_name, setup, t, ends[0])
    carry = backward.start(final, rewards(setup, data.mass, final), gas, opt, *ends, field)
    carry, out = backward.backward(
        rec, carry, gas, setup.grid, field, k_back, opt, walls=ends[0], inflow=ends[1]
    )
    grads = pair_params.to_inputs(data, carry.total.gas)
    grads["swap"] = _composition(setup, t, inputs.fraction, state0, carry.lam)
    if case.tube:
        grads |= {f"wall.{k}": g for k, g in carry.total.walls.items()}
        grads |= {f"inflow.{k}": g for k, g in carry.total.inflow._asdict().items()}
    rows = [_contract(p, grads, scale_of(p, inputs)) for p in case.params]
    growth = backward.growth(out.rms, max(1, case.steps // 4))
    return jnp.stack(rows), trouble(diag) + carry.lost, growth


def _contract(p: Param, grads, scale):
    if p.name.endswith("swap"):
        *face, s, loser = p.index
        g = grads["inflow.fraction"][:, face[0]] if face else grads["swap"]
        return scale * (g[:, s] - g[:, loser])
    return scale * grads[p.name][(slice(None), *p.index)]


def _composition(setup: Setup, t, fraction, state0, lam):
    """``f64[R, S]``: derivative with respect to each initial fraction (chem_adjoint.tex, eq.
    composition, free)."""
    case = setup.case
    flow = FlowParams(jnp.float64(case.nrho), jnp.float64(1.0), jnp.zeros(3), fraction)
    design = source_adjoint.initial_design(flow, t)
    count = jnp.array([float(case.per_cell * case.cells)])
    length = jnp.array([[setup.side * case.cells]])
    source = source_adjoint.StartSource(count, jnp.zeros((1, 1)), length)
    births = source_adjoint.initial_births(state0)
    g = source_adjoint.gradient(t, case.cfg, source, design, births, lam)
    return g.fraction[:, 0]


# --- statistics --------------------------------------------------------------------------


def runners(setup: Setup, inputs, opt, field_name):
    """Compiled, vmapped over seeds: ``(gradient, objective(p, eps))``."""
    grad = jax.jit(jax.vmap(functools.partial(gradient, setup, opt, field_name, inputs)))
    one = jax.jit(jax.vmap(functools.partial(objective, setup), in_axes=(None, 0)))
    return grad, one


def fd_batch(one, inputs, params, keys):
    """``f64[2, P, B, R]``: central differences at ``h`` and ``h / 2``; and the trouble."""
    out, bad = np.zeros((2, len(params), keys.shape[0], 0)), 0
    rows = []
    for part in (1.0, 0.5):
        for p in params:
            ends = [one(moved(p, s * part * p.h, inputs), keys) for s in (1.0, -1.0)]
            bad += sum(int(e[1].sum()) for e in ends)
            rows.append(np.asarray(ends[0][0] - ends[1][0]) / (2.0 * part * p.h))
    out = np.stack(rows).reshape(2, len(params), keys.shape[0], -1)
    return out, bad


def summary(case: Case, store, target=0.05):
    """A table of means, standard errors and the seeds wanted."""
    lines = []
    for i, p in enumerate(case.params):
        for r, reward in enumerate(case.rewards):
            row = {"param": p.label, "reward": reward}
            for name in ("adjoint", "fd", "fd_half"):
                x = np.array([s[name][i][r] for s in store["seeds"] if name in s])
                if x.size > 1:
                    row[name] = [float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size)), x.size]
            if "adjoint" in row and "fd" in row:
                a, f = row["adjoint"], row["fd"]
                se = float(np.hypot(a[1], f[1]))
                row["difference"], row["z"] = a[0] - f[0], (a[0] - f[0]) / max(se, 1e-300)
                row["resolved"] = se <= target * abs(f[0])
            for name in ("adjoint", "fd", "fd_half"):
                if name in row:
                    mean, sem, n = row[name]
                    row[f"seeds_{name}"] = _count(n, sem / target, abs(mean))
            lines.append(row)
    return lines


def _count(n, wanted, mean):
    """Seeds that bring the standard error to the target; -1: no gradient seen."""
    return int(np.ceil(n * (wanted / mean) ** 2)) if mean > 1e-6 * wanted else -1


def show(rows):
    for r in rows:
        text = f"{r['param']:>14} {r['reward']:>12}"
        for name in ("adjoint", "fd", "fd_half"):
            if name in r:
                text += f"  {name} {r[name][0]:+.4e}({r[name][1]:.1e})"
        if "z" in r:
            text += f"  z {r['z']:+.1f} {'' if r['resolved'] else 'inconclusive'}"
        text += f"  seeds adj {r.get('seeds_adjoint', '-')} fd {r.get('seeds_fd', '-')}"
        print(text, flush=True)


def write(path, store):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(f"{path}.tmp")
        tmp.write_text(json.dumps(store))
        tmp.replace(path)


def run(args):
    case = CASES[args.case]
    over = {k: getattr(args, k) for k in ("cells", "per_cell", "steps") if getattr(args, k)}
    case = dataclasses.replace(case, **over)
    setup = make_setup(case)
    inputs = make_inputs(case)
    opt = backward.Options(
        args.substeps, args.partners, args.partners, nodes="staged", boundary=args.boundary
    )
    grad, one = runners(setup, inputs, opt, args.field)
    store = {"args": vars(args), "dt": setup.dt, "seeds": []}
    if args.out and Path(args.out).exists():
        store = json.loads(Path(args.out).read_text())
    start = time.time()
    for first in range(len(store["seeds"]), args.seeds, args.batch):
        keys = jax.vmap(jax.random.key)(args.seed0 + first + jnp.arange(args.batch))
        batch = [{} for _ in range(args.batch)]
        if args.mode != "fd":
            g, bad, growth = grad(keys)
            store["trouble"] = store.get("trouble", 0) + int(bad.sum())
            print("adjoint", time.time() - start, "s", flush=True)
            store["growth"] = max(store.get("growth", 0.0), float(growth.max()))
            for b, entry in enumerate(batch):
                entry["adjoint"] = np.asarray(g[b]).tolist()
        if args.mode != "adjoint":
            d, bad = fd_batch(one, inputs, case.params, keys)
            store["trouble"] = store.get("trouble", 0) + bad
            print("differences", time.time() - start, "s", flush=True)
            for b, entry in enumerate(batch):
                entry["fd"], entry["fd_half"] = d[0, :, b].tolist(), d[1, :, b].tolist()
        store["seeds"] += batch
        store["seconds"] = time.time() - start
        store["summary"] = summary(case, store)
        write(args.out, store)
    show(store["summary"])
    memory = jax.local_devices()[0].memory_stats() or {}
    print("peak memory, GB", memory.get("peak_bytes_in_use", 0) / 1e9)
    print("trouble", store["trouble"], "growth", store.get("growth"), "s", store.get("seconds"))
    return store


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=("both", "adjoint", "fd", "pilot"))
    parser.add_argument("--case", default="all", help="one, several with commas, or all")
    parser.add_argument("--field", default="fit+walls", help="see field_of")
    parser.add_argument("--boundary", choices=("carry", "reset"), default="carry")
    for name, value in (
        ("seeds", 8), ("batch", 8), ("seed0", 0), ("substeps", 4), ("partners", 8),
        ("cells", 0), ("per_cell", 0), ("steps", 0),
    ):  # fmt: skip
        parser.add_argument(f"--{name}", type=int, default=value)
    parser.add_argument("--out", default="", help="% stands for the case")
    args = parser.parse_args()
    names, out = (tuple(CASES) if args.case == "all" else args.case.split(",")), args.out
    for name in names:
        args.case, args.out = name, out.replace("%", name)
        print(f"--- {name}", flush=True)
        run(args)


if __name__ == "__main__":
    main()
