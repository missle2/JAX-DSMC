"""SPARTA's ``examples/surf_react_adsorb`` beam and circle decks with the adsorbing wall.

    python3 -m examples.chem.adsorb_case --cases all --seeds 16 --out OUT.json
    python3 -m examples.chem.adsorb_case --cases circle_gs --seeds 2 --scale 20 --steps 200
    python3 -m examples.chem.adsorb_case --make-reference          # needs SPARTA, seconds

The reference (``adsorb_reference.json``) is SPARTA run on the decks of ``sparta/decks`` with
extra outputs: coverage counts, ``compute surf`` sums over the elements and the reaction total,
every 10 steps.  64 seeds; the first 16 are those of ``sparta/results/adsorb_*.json`` and give the
same trajectories.

Two more cases (``cover1_gs_ps``, ``cover2_gs_ps``) are this code's own decks: the circle with so
few sites that the coverage is of order one, AA and DA with free-site factors (one Kisliuk),
Langmuir-Hinshelwood and Eley-Rideal, desorption, ``nsync`` 50 and 20.  Asked of every case: at
least 90 % of the checkpoints; the number that fails is set beside 4.55 % of them.

Pass criterion, fixed before any comparison: each checkpoint (final particle counts, coverage,
reaction totals, and the time means of the histories) agrees within 2 combined standard errors.
The histories are also reported (largest and share of |z| > 2 over the output times).

Excluded from the count, still printed (``EXCLUDED``): three checkpoints of ``beam_gs_ps``.  The
slab's side faces lie on box faces, and the point SPARTA draws for sublimated carbon can be one
ulp outside both (y = 11.000000000000002).  Its move then clips the path back to the box face,
which is also the slab's: a hit from outside.  With the box 1e-6 wider there are none.  These are
``react C(g) --> C(b)`` (nothing else makes it) and the time means of the energy flux (the side
triangles are 22 times smaller than the top ones), where the stray hits exceed one standard error
of the reference; elsewhere they are at most 0.3.

``--scale s`` multiplies ``fnum`` by ``s`` (``s`` times fewer particles) and ``--steps``
shortens the run: both are for trying the code, and then nothing is compared.

Exit status 1: a run was invalid (something did not fit) or a case did not finish.
"""

from __future__ import annotations

import argparse
import functools
import importlib
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from jax_dsmc import initialize, simulate
from jax_dsmc.boundary import BC, Faces
from jax_dsmc.chem import adsorb as ads
from jax_dsmc.chem import adsorb_wall, sparta_files, track
from jax_dsmc.chem.energy import ChemStatic, Internal
from jax_dsmc.chem.surface import NONE, Outgoing
from jax_dsmc.chem.tables import build_species
from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.mesh import cut
from jax_dsmc.mesh import surface as mesh_surface
from jax_dsmc.state import (
    Diagnostics,
    FlowParams,
    GridSpec,
    ParticleState,
    SimParams,
    SimStatic,
)
from jax_dsmc.validation import require_valid

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "sparta", "data", "adsorb")
DECKS = os.path.join(HERE, "sparta", "decks")
REFERENCE = os.path.join(HERE, "adsorb_reference.json")
OUT = os.path.join(HERE, "..", "mesh", "cluster", "logs", "chemfwd", "adsorb.json")
STRIDE = 10  # steps between outputs, SPARTA's ``stats 10``
REFERENCE_SEEDS = 64
EVERY = 100  # ``fix emit ... nevery``
DT = 1e-4
SURFACE_SPECIES = ("O", "CO")
CLL = (300.0, 0.5, 0.5, 0.5, 0.5)
FLUX = ("n", "ke", "etot", "fx", "fy", "fz")

SHAPES = {
    "beam": {
        "deck": "in.adsorb.beam.surf",
        "species": ("O", "CO", "CO2", "O2", "C"),
        "surf": "base_plate.surf",
        "dim": 3,
        "box": ((-11.0, -11.0, 0.0), (11.0, 11.0, 10.0)),
        "cells": (2, 2, 2),
        "faces": (BC.OUTFLOW,) * 6,
        "fnum": 1e6,
        "max_cover": 6.022e18,
        "steps": 1000,
        "capacity": 40000,
        "lane": 16384,
        "born": 2048,
        "max_births": 16384,
        "ps": "sample-PS_2.surf",
        "ps_alone": "sample-PS_2.surf",
    },
    "circle": {
        "deck": "in.adsorb.circle",
        "species": ("O", "CO", "CO2", "C"),
        "surf": "data.circle",
        "dim": 2,
        "box": ((0.0, 0.0), (10.0, 10.0)),
        "cells": (20, 20),
        "faces": (BC.OUTFLOW, BC.OUTFLOW, BC.SPECULAR, BC.SPECULAR),
        "fnum": 1e-3,
        "max_cover": 6.022e9,
        "steps": 500,
        "capacity": 40000,
        "lane": 4096,
        "born": 1024,
        "max_births": 4096,
        "ps": "sample-PS_1.surf",
        "ps_alone": "sample-PS_2.surf",
    },
}
MODES = ("gs", "ps", "gs_ps")
CASES = tuple(f"{shape}_{mode}" for shape in SHAPES for mode in MODES)
# the circle with few sites: coverage of order one (decks in.adsorb.cover*)
for _name, _nsync in (("cover1", 50), ("cover2", 20)):
    SHAPES[_name] = SHAPES["circle"] | {
        "deck": f"in.adsorb.{_name}",
        "species": ("O", "CO", "CO2", "C", "O2"),
        "mixture": {"O": 0.5, "O2": 0.5},
        "gs": f"{_name}-GS.surf",
        "ps": "cover-PS.surf",
        "max_cover": 1.3,
        "nsync": _nsync,
        "steps": 1000,
        "capacity": 60000,
        "max_births": 8192,
    }
    CASES = (*CASES, f"{_name}_gs_ps")
# checkpoints SPARTA's stray hits reach by more than one of its standard errors (see above)
STRAY = "SPARTA hits from sublimated carbon starting one ulp outside a side face"
EXCLUDED = {
    ("beam_gs_ps", "reaction_totals", "C(g) --> C(b)"): STRAY,
    ("beam_gs_ps", "time_mean", "flux ke"): STRAY,
    ("beam_gs_ps", "time_mean", "flux etot"): STRAY,
}


# --- the emitters of the decks ------------------------------------------------------


class Source(NamedTuple):
    """The particles of every emission, drawn on the host; ``M`` emissions of ``R`` rows."""

    x: jax.Array  # f64[M, R, D]
    v: jax.Array  # f64[M, R, 3]
    species: jax.Array  # i32[M, R], -1: none
    left: jax.Array  # f64[M, R], s


class Params(NamedTuple):
    wall: adsorb_wall.AdsorbParams
    source: Source


@dataclass(frozen=True)
class SourcedWall(track.WallModel):
    """The adsorbing wall, which also releases the deck's emitted particles.

    A birth of step ``k``'s end flies in step ``k + 1``, SPARTA's ``fix emit`` at the start of
    ``ntimestep = k + 2``.
    """

    wall: adsorb_wall.AdsorbWall
    n_uniforms: int

    def start(self, params, n_elements):
        return self.wall.start(params.wall, n_elements)

    def hit(self, params, wstate, hits):
        return self.wall.hit(params.wall, wstate, hits)

    def finish(self, params, wstate, step, key):
        wstate, births = self.wall.finish(params.wall, wstate, step, key)
        source = params.source
        m, rows = source.species.shape
        index = jnp.clip((step + 2) // EVERY - 1, 0, m - 1)
        species = jnp.where((step + 2) % EVERY == 0, source.species[index], NONE)
        species = jnp.where((step + 2) // EVERY <= m, species, NONE)
        zero = jnp.zeros(rows)
        out = Outgoing(species, source.v[index], _cold(rows))
        past = 2 * source.x.shape[2] + params.wall.corners.shape[0]  # not tallied
        new = track.Births(
            out, source.x[index], source.left[index], jnp.full(rows, past, jnp.int32),
            jnp.stack([zero, zero, zero], axis=1), jnp.full(rows, NONE, jnp.int32),
        )  # fmt: skip
        if births is None:
            return wstate, new
        return wstate, jax.tree.map(_join, births, new)


def _cold(n):
    return Internal(jnp.zeros(n), jnp.zeros(n))


def _join(a, b):
    return jnp.concatenate([a, b])


def beam_source(rng, emissions, scale, species_mass):
    """``fix emit/face/file`` on the two circular patches: 4000 tries each, ``T = 1e-4`` K."""
    tries = round(4000 / scale)
    rows = 2 * tries
    x = np.empty((emissions, rows, 3))
    v = np.array([0.0, 1000.0, -1000.0]) + np.sqrt(K_BOLTZ * 1e-4 / species_mass) * rng.normal(
        size=(emissions, rows, 3)
    )
    centre = np.repeat([6.0, -6.0], tries)
    offset = rng.uniform(-1.0, 1.0, (emissions, rows, 2))
    x[..., 0] = centre + offset[..., 0]
    x[..., 1] = -10.0 + offset[..., 1]
    x[..., 2] = 10.0
    species = np.where(np.sum(offset**2, axis=-1) <= 1.0, 0, NONE)
    return x, v, species


def circle_source(rng, emissions, scale, species_mass):
    """``fix emit/face air xlo n 10000``: SPARTA's flux-weighted sampler at ``u = 100``.

    ``species_mass``: one mass, or one per particle ``[M, R]``.
    """
    rows = round(10000 / scale)
    size = (emissions, rows)
    vm = np.sqrt(2.0 * K_BOLTZ * 273.15 / np.broadcast_to(species_mass, size))
    s = 100.0 / vm.reshape(-1)
    root = np.sqrt(s * s + 2.0)
    beta = np.empty(emissions * rows)
    todo = np.arange(beta.size)
    while todo.size:
        b = 6.0 * rng.random(todo.size) - 3.0
        si, ri = s[todo], root[todo]
        f = 2.0 * (b + si) / (si + ri) * np.exp(0.5 + 0.5 * si * (si - ri) - b * b)
        ok = (b + si >= 0.0) & (f >= rng.random(todo.size))
        beta[todo[ok]] = b[ok]
        todo = todo[~ok]
    radius = vm * np.sqrt(-np.log1p(-rng.random(size)))
    angle = 2.0 * np.pi * rng.random(size)
    v = np.stack(
        [beta.reshape(size) * vm + 100.0, radius * np.sin(angle), radius * np.cos(angle)], axis=-1
    )
    x = np.stack([np.zeros(size), 10.0 * rng.random(size)], axis=-1)
    return x, v, np.zeros(size, int)


def source(shape, seed, scale, masses) -> Source:
    """``masses``: of the species in the deck's order."""
    rng = np.random.default_rng([seed, 17])
    c = SHAPES[shape]
    emissions = c["steps"] // EVERY
    if "mixture" in c:  # ``perspecies no``: each particle's species by number fraction
        ids = [c["species"].index(n) for n in c["mixture"]]
        size = (emissions, round(10000 / scale))
        kind = rng.choice(ids, size, p=list(c["mixture"].values()))
        x, v, _ = circle_source(rng, emissions, scale, masses[kind])
        species = kind
    else:
        draw = beam_source if shape == "beam" else circle_source
        x, v, species = draw(rng, emissions, scale, masses[0])
    left = DT * rng.random(species.shape)
    return Source(
        jnp.asarray(x), jnp.asarray(v), jnp.asarray(species, jnp.int32), jnp.asarray(left)
    )


# --- setting up a case ----------------------------------------------------------------


def species(names):
    """SPARTA's species file.  The decks have no collisions, so the VSS numbers are unused."""
    with tempfile.NamedTemporaryFile("w", suffix=".vss") as fh:
        fh.write("".join(f"{n} 3e-10 0.75 273.15 1.0\n" for n in names))
        fh.flush()
        data = sparta_files.read_species(os.path.join(DATA, "air.species"), fh.name, names)
    return data, build_species(data)


class Case(NamedTuple):
    name: str
    shape: str
    scale: float
    grid: GridSpec
    mesh: object
    faces: Faces
    model: SourcedWall
    wall: adsorb_wall.AdsorbParams
    vss: object
    tracker: track.Tracker
    static: SimStatic


def build(name, scale=1.0, flight="full") -> Case:
    shape, mode = name.split("_", 1)
    c = SHAPES[shape]
    data, table = species(c["species"])
    body = mesh_surface.read_sparta_surf(os.path.join(DATA, c["surf"]), c["dim"])
    lo, hi = (jnp.asarray(q) for q in c["box"])
    grid = GridSpec(lo, hi, c["cells"], jnp.float64(1.0))
    mesh = cut.build_mesh(body, grid)
    grid = cut.with_volume(grid, mesh)
    gs = None if mode == "ps" else os.path.join(DATA, c.get("gs", "sample-GS_2.surf"))
    ps = None
    if mode != "gs":
        ps = os.path.join(DATA, c["ps" if mode == "gs_ps" else "ps_alone"])
    wall, params = adsorb_wall.make_wall(
        data, table, body, SURFACE_SPECIES, gs=gs, ps=ps, fnum=c["fnum"] * scale,
        max_cover=c["max_cover"], temp=1000.0, surface_model=ads.CLL, surface_coeff=CLL, dt=DT, nsync=c.get("nsync", 1),
        cfg=ChemStatic(rotate="no"), max_births=c["max_births"], flight=flight,
    )  # fmt: skip
    model = SourcedWall(wall, wall.n_uniforms)
    tracker = track.Tracker(model, lane=c["lane"], born=c["born"])
    static = SimStatic(c["capacity"], c["dim"], len(c["species"]), 1, 1, 1, STRIDE)
    return Case(name, shape, scale, grid, mesh, Faces(c["faces"]), model, params, table.vss,
                tracker, static)  # fmt: skip


def no_collisions(state, table, cstate, grid, sp, params, static, temp, k, base_key, _params):
    """The collision step of a deck without ``collide``."""
    zero = jnp.int32(0)
    diag = Diagnostics(
        zero, zero, zero, jnp.float64(jnp.inf), jnp.float64(0.0), zero, zero, jnp.float64(0.0)
    )
    return state, cstate, diag


class Chunk(NamedTuple):
    """One output: what is read from ``STRIDE`` steps."""

    counts: jax.Array  # particles by species at the end
    covered: jax.Array  # adsorbed particles by surface species
    nscoll: jax.Array  # surface collisions of the last step
    flux: jax.Array  # FLUX, mean over the steps
    reactions: jax.Array  # since the start


def _chunk(carry, step0, key, case, params):
    state, cstate, wcarry = carry
    n_cells = int(np.prod(case.grid.n))
    sim = SimParams(jnp.float64(DT), jnp.full(n_cells, 1.0), jnp.float64(0.0))
    (state, cstate, wcarry), (_, diag, rows) = simulate.run(
        state, cstate, case.grid, case.vss, sim, case.static, key, step0=step0,
        faces=case.faces, mesh=case.mesh, collide_fn=no_collisions, move_fn=case.tracker,
        move_params=params, move_state=wcarry, emit_moments="none",
    )  # fmt: skip
    tally = track.unpack_tally(rows)
    first = 2 * len(case.grid.n)
    body = jax.tree.map(functools.partial(_body_rows, first=first), tally.surf)
    area = params.wall.sites.area
    rate = params.wall.sites.fnum / DT
    flux = jnp.stack(
        [
            jnp.mean(jnp.sum(body.nflux_in, axis=1)),
            jnp.mean(jnp.sum(body.ke / area, axis=1)) * rate,
            jnp.mean(jnp.sum(body.etot / area, axis=1)) * rate,
            *jnp.mean(jnp.sum(body.force, axis=1), axis=0) * rate,
        ]
    )
    wall = wcarry.model
    n_species = case.vss.mass.shape[0]
    out = Chunk(
        jnp.sum(state.alive[:, None] & (state.species[:, None] == jnp.arange(n_species)), axis=0),
        jnp.sum(wall.coverage.count, axis=0),
        jnp.sum(body.nflux_in[-1]),
        flux,
        jnp.concatenate([wall.gs_events, wall.ps_events]),
    )
    bad = jnp.stack([wall.births_lost, wall.over_capacity])
    return (state, cstate, wcarry), out, diag, bad


def _body_rows(a, first):
    """The element rows of a tally ``[steps, ids, ...]`` (box faces come first)."""
    return a[:, first:]


def start(case: Case, seed):
    params = Params(case.wall, source(case.shape, seed, case.scale, np.asarray(case.vss.mass)))
    n = SHAPES[case.shape]["capacity"]
    centre = 0.5 * (case.grid.lo + case.grid.hi)
    state = ParticleState(
        jnp.tile(centre, (n, 1)), jnp.zeros((n, 3)), jnp.zeros(n, jnp.int32),
        jnp.zeros(n, bool), jnp.zeros(n),
    )  # fmt: skip
    n_species = case.vss.mass.shape[0]
    flow = FlowParams(
        jnp.float64(1.0), jnp.float64(273.15), jnp.zeros(3), jnp.ones(n_species) / n_species
    )
    cstate = initialize.initial_collide_state(flow, case.grid, case.vss, case.static)
    wcarry = case.tracker.start(params, case.grid, case.mesh, state)
    return (state, cstate, wcarry), params


def run_seed(case: Case, step, seed, steps):
    """The histories of one seed; raises on anything that did not fit."""
    carry, params = start(case, seed)
    key = jax.random.key(seed)
    outs = []
    for first in range(0, steps, STRIDE):
        carry, out, diag, bad = step(carry, first, key, params=params)
        require_valid(diag)
        lost, over = np.asarray(bad)
        if lost or over:
            raise RuntimeError(f"{lost} desorbed particles did not fit; {over} syncs over capacity")
        outs.append(jax.device_get(out))
    return Chunk(*(np.stack(q) for q in zip(*outs, strict=True)))


def stepper(case: Case):
    return jax.jit(functools.partial(_chunk, case=case))


# --- series and the comparison ----------------------------------------------------------


def formulas(case: Case):
    ps = () if case.wall.ps is None else case.wall.ps.formula
    return (*case.wall.gs.formula, *ps)


def series(case: Case, run: Chunk):
    """``{name: f64[T]}``, the names of the reference."""
    names = SHAPES[case.shape]["species"]
    out = {"Np": run.counts.sum(axis=1), "Nscoll": run.nscoll}
    out |= {f"count {n}": run.counts[:, i] for i, n in enumerate(names)}
    out |= {f"covered {n}": run.covered[:, i] for i, n in enumerate(SURFACE_SPECIES)}
    out |= {f"flux {n}": run.flux[:, i] for i, n in enumerate(FLUX)}
    out["reactions"] = run.reactions.sum(axis=1)
    return out


def stats(samples):
    x = np.asarray(samples, float)
    sem = x.std(axis=0, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.zeros(x.shape[1:])
    return {"mean": x.mean(axis=0).tolist(), "sem": sem.tolist()}


def summary(name, runs):
    """Histories, final values, time means and reaction totals over the seeds; for the coverage
    cases also the coverage at every hundredth step."""
    keys = list(runs[0]["series"])
    out = {}
    if name.startswith("cover"):
        length = len(runs[0]["series"]["covered O"])
        out["at"] = {
            f"covered O @{(i + 1) * STRIDE}": stats([r["series"]["covered O"][i] for r in runs])
            for i in range(EVERY // STRIDE - 1, length, EVERY // STRIDE)
        }
    return out | {
        "history": {k: stats([r["series"][k] for r in runs]) for k in keys},
        "final": {k: stats([r["series"][k][-1] for r in runs]) for k in keys},
        "time_mean": {k: stats([np.mean(r["series"][k]) for r in runs]) for k in keys},
        "reaction_totals": {
            k: stats([r["totals"].get(k, 0.0) for r in runs]) for k in runs[0]["totals"]
        },
    }


def z_score(mine, ref):
    mean = np.asarray(mine["mean"]) - np.asarray(ref["mean"])
    sem = np.hypot(mine["sem"], ref["sem"])
    same = np.abs(mean) <= 1e-9 * np.maximum(np.abs(ref["mean"]), 1e-30)
    return np.where(same, 0.0, mean / np.where(sem > 0, sem, 1e-300))


def compare(name, mine, ref):
    """Print the table of one case; returns ``(failed, checked)``."""
    print(f"\n{name}: {'quantity':<44}{'here':>13}{'SPARTA':>13}{'z':>8}")
    failed = checked = 0
    for block in ("final", "time_mean", "reaction_totals", "at"):
        for k, want in ref.get(block, {}).items():
            got = mine[block].get(k, {"mean": 0.0, "sem": 0.0})
            if block != "reaction_totals" and want["mean"] == 0.0 and got["mean"] == 0.0:
                continue
            z = float(z_score(got, want))
            reason = EXCLUDED.get((name, block, k))
            checked += reason is None
            failed += reason is None and abs(z) > 2.0
            verdict = "FAIL" if abs(z) > 2.0 else "pass"
            if reason:
                verdict = f"excluded ({verdict}): {reason}"
            label = f"{block[:5]} {k}"
            print(f"  {label:<50}{got['mean']:>13.6g}{want['mean']:>13.6g}{z:>8.2f}  {verdict}")
    print("  histories: largest |z|, share of output times with |z| > 2 (about 0.05 by chance)")
    for k, want in ref["history"].items():
        if np.any(want["mean"]) or np.any(mine["history"][k]["mean"]):
            z = np.abs(z_score(mine["history"][k], want))
            print(f"    {k:<20}{z.max():>8.2f}{np.mean(z > 2):>8.2f}")
    share = (checked - failed) / checked
    print(
        f"  {name}: {checked - failed}/{checked} checkpoints pass ({share:.0%}, 90 % asked); "
        f"{failed} fail, {0.0455 * checked:.1f} expected by chance"
    )
    return failed, checked


def write(path, results):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        json.dump(results, fh)
    os.replace(path + ".tmp", path)


def run_case(name, args, results, reference):
    case = build(name, args.scale, args.flight)
    step = stepper(case)
    steps = args.steps or SHAPES[case.shape]["steps"]
    reduced = args.scale != 1.0 or steps != SHAPES[case.shape]["steps"]
    runs = []
    for i in range(args.seeds):
        seed = args.seed0 + i
        begin = time.time()
        out = run_seed(case, step, seed, steps)
        totals = dict(zip(formulas(case), out.reactions[-1].tolist(), strict=True))
        runs.append({"seed": seed, "series": series(case, out), "totals": totals})
        head = {"seeds": i + 1, "scale": args.scale, "steps": steps}
        results[name] = head | summary(name, runs)
        write(args.out, results)
        print(f"{name} seed {seed}: {time.time() - begin:.1f} s", flush=True)
    if reduced or args.seeds < 2 or name not in reference:
        print(f"{name}: not compared (reduced run, one seed, or no reference)")
    else:
        results[name]["failed"], results[name]["checked"] = compare(
            name, results[name], reference[name]
        )
        write(args.out, results)


# --- the SPARTA reference ---------------------------------------------------------------


def sparta_deck(name, case: Case):
    """The deck with coverage, ``compute surf`` and reaction-total outputs."""
    shape, mode = name.split("_", 1)
    with open(os.path.join(DECKS, f"{SHAPES[shape]['deck']}.{mode}")) as fh:
        text = fh.read()
    rid = next(w.split()[1] for w in text.splitlines() if w.startswith("surf_react "))
    names = SHAPES[shape]["species"]
    columns = " ".join(f"s_nstick_species[{i + 1}]" for i in range(len(SURFACE_SPECIES)))
    flux = " ".join(f"c_surfsum[{i + 1}]" for i in range(len(FLUX)))
    extra = [
        f"compute cov reduce sum {columns}",
        f"compute cs surf all all {' '.join(FLUX)}",
        f"fix fs ave/surf all 1 {STRIDE} {STRIDE} c_cs[*]",
        f"compute surfsum reduce sum {' '.join(f'f_fs[{i + 1}]' for i in range(len(FLUX)))}",
        f"stats_style step np nscoll c_count[*] c_cov[*] {flux} sr_{rid}[2]",
    ]
    lines = [w for w in text.splitlines() if not w.startswith("stats_style")]
    at = next(i for i, w in enumerate(lines) if w.startswith("run "))
    keys = ["Np", "Nscoll", *(f"count {n}" for n in names)]
    keys += [f"covered {n}" for n in SURFACE_SPECIES] + [f"flux {n}" for n in FLUX]
    return "\n".join([*lines[:at], *extra, *lines[at:]]) + "\n", [*keys, "reactions"]


def make_reference(cases, work):
    sparta = importlib.import_module("examples.chem.sparta.run")  # only needed here
    data = sparta.stage_data(work)
    out = {}
    if os.path.exists(REFERENCE):  # cases not asked for are kept
        with open(REFERENCE) as fh:
            out = json.load(fh)
    for name in cases:
        case = build(name)
        text, keys = sparta_deck(name, case)
        deck = os.path.join(work, f"in.{name}")
        with open(deck, "w") as fh:
            fh.write(text)
        runs = []
        for i in range(REFERENCE_SEEDS):
            seed = 12345 + 1000 * i
            spec = {"deck": deck, "vars": {}}
            done = sparta.run_seed(name, spec, seed, work, data)
            log = os.path.join(done, "log.sparta")
            columns = list(sparta.read_stats(log).values())
            table = dict(zip(keys, columns[1:], strict=True))
            table = {k: v[1:] for k, v in table.items()}  # without step 0
            runs.append({"series": table, "totals": sparta.read_tallies(log)[1]})
        for r in runs:
            r["totals"].pop("all", None)
        names = list(dict.fromkeys(k for r in runs for k in r["totals"]))
        for r in runs:
            r["totals"] = {k: r["totals"].get(k, 0.0) for k in names}
        out[name] = {
            "seeds": REFERENCE_SEEDS,
            "sparta_commit": sparta.commit(),
            **summary(name, runs),
        }
        print(name, "done", flush=True)
    write(REFERENCE, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cases", nargs="+", default=["all"], help=f"all, or of {CASES}")
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=0, help="0: the deck's")
    ap.add_argument("--flight", choices=("full", "sampled"), default="full")
    ap.add_argument("--make-reference", action="store_true")
    ap.add_argument("--work", default="/tmp/chem/adsorb/reference")
    args = ap.parse_args()
    cases = CASES if args.cases == ["all"] else args.cases
    if args.make_reference:
        make_reference(cases, args.work)
        return
    reference = {}
    if os.path.exists(REFERENCE):
        with open(REFERENCE) as fh:
            reference = json.load(fh)
    results, invalid = {}, []
    for name in cases:
        try:
            run_case(name, args, results, reference)
        except RuntimeError as error:
            invalid.append(name)
            print(f"{name}: INVALID: {error}", flush=True)
    done = [r for r in results.values() if "checked" in r]
    failed = sum(r["failed"] for r in done)
    checked = sum(r["checked"] for r in done)
    print(f"\n{len(done)} cases compared: {checked - failed}/{checked} checkpoints pass")
    print(f"invalid: {invalid or 'none'}")
    sys.exit(1 if invalid else 0)


if __name__ == "__main__":
    main()
