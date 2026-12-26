"""H2/O2 ignition with ``rounds.collide``: 0-D constant-volume boxes, against SPARTA.

    python3 -m examples.chem.h2o2.reactor box2500 --seeds 16 --reference REF.json \
        --output examples/mesh/cluster/logs/chemfwd/h2o2_box2500.json

``REF.json`` comes from ``examples.chem.h2o2.sparta_ref`` (the same species, VSS, vibration and
TCE files).  The driver of the tube (``tube.py``) is this one with another case.

All seeds of a batch run side by side as separate segments of one long 1-D domain.  A particle
never leaves its segment (periodic in a box, two specular ends in the tube), cells never cross a
segment, and every cell draws its own random numbers, so the segments are independent runs.

Pass criterion, fixed before any comparison: per quantity, at least 90 % of the entries (output
times after the start, blocks) within 2 combined standard errors of SPARTA, and both standard
errors at most 1 % of the largest reference value (else ``inconclusive``):
``examples/chem/reference/compare.py``.  The time to consume half of the H2 (boxes) passes
within 2 combined standard errors.  The continuum ODE is printed for the trend only.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import sys
import time
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "reference")]

import compare  # noqa: E402

from jax_dsmc import sampling, sort  # noqa: E402
from jax_dsmc.chem import energy, rounds, sparta_files  # noqa: E402
from jax_dsmc.chem.tables import build_species  # noqa: E402
from jax_dsmc.constants import K_BOLTZ  # noqa: E402
from jax_dsmc.rng import STAGE_INIT, key_for, key_for_slot  # noqa: E402
from jax_dsmc.state import (  # noqa: E402
    CollideState,
    GridSpec,
    ParticleState,
    SimParams,
    SimStatic,
    mass_column,
)
from jax_dsmc.validation import require_valid  # noqa: E402

NAMES = ("H2", "H", "O2", "O", "OH", "H2O", "HO2", "H2O2", "AR")
ATOMS = {
    "H": np.array([2, 1, 0, 0, 1, 2, 1, 2, 0]),
    "O": np.array([0, 0, 2, 1, 1, 1, 2, 2, 0]),
    "AR": np.array([0, 0, 0, 0, 0, 0, 0, 0, 1]),
}
STOICH = {"H2": 2 / 3, "O2": 1 / 3}
SEEDED = {"H2": 0.50, "O2": 0.25, "H": 0.05, "AR": 0.20}
"""Tube gas: the 5 % of H atoms cut the induction time at 2500 K from 2.3 us to 0.4 us."""
RBOOST = 100.0
"""Both codes.  The default 1000 loses recombination rate to P > 1 at 1e24 m^-3 (README)."""


class Case(NamedTuple):
    cells: int
    dx: float
    area: float
    periodic: bool
    temps: tuple  # left and right half, K
    nrho: tuple  # left and right half, m^-3
    mix: dict
    ppc: float  # particles per cell of the left half
    dt: float
    every: int  # steps between outputs
    outputs: int
    window: int  # steps pooled before an output
    blocks: int
    headroom: float = 1.35


def box(temp, dt, every, outputs):
    """The box of ``in.ignite``: 1e-15 m^3, 64 cells, 20,000 particles at 1e24 m^-3."""
    n = 1.0e24
    return Case(
        64, 2.5e-6, 6.25e-12, True, (temp, temp), (n, n), STOICH, 312.5, dt, every, outputs, 1, 1
    )


CASES = {
    "box2000": box(2000.0, 4.0e-10, 750, 40),  # 12 us
    "box2500": box(2500.0, 2.0e-10, 500, 40),  # 4 us
    "box3000": box(3000.0, 2.0e-10, 500, 20),  # 2 us
    # 0.5 mm closed tube, equal pressure, hot left half; 1 us in 5 outputs
    "tube": Case(
        cells=500,
        dx=1.0e-6,
        area=1.0e-6,
        periodic=False,
        temps=(2500.0, 2000.0),
        nrho=(1.0e24, 1.25e24),
        mix=SEEDED,
        ppc=200.0,
        dt=2.0e-10,
        every=1000,
        outputs=5,
        window=100,
        blocks=50,
    ),
}


class Ctx(NamedTuple):
    grid: GridSpec
    chem: tuple
    params: SimParams
    static: SimStatic
    cfg: energy.ChemStatic
    lanes: rounds.Lanes
    length: float  # of one segment
    periodic: bool
    replicas: int


def fnum_of(case):
    return case.nrho[0] * case.dx * case.area / case.ppc


def per_side(case):
    """Particles of one segment's left and right halves."""
    left = round(case.ppc * case.cells / 2)
    return left, round(left * case.nrho[1] / case.nrho[0])


def load_tables():
    species = sparta_files.read_species(
        HERE / "h2o2.species", HERE / "h2o2.vss", NAMES, vib_path=HERE / "h2o2.vib"
    )
    return build_species(species), sparta_files.read_reactions(HERE / "h2o2.tce", species)


def build(case, replicas, lanes=None):
    cells = case.cells * replicas
    length = case.cells * case.dx
    grid = GridSpec(jnp.zeros(1), jnp.array([length * replicas]), (cells,), jnp.float64(case.area))
    size = round(sum(per_side(case)) * case.headroom) * replicas
    static = SimStatic(size, 1, len(NAMES), 1, 4000, 4, case.every)
    params = SimParams(jnp.float64(case.dt), jnp.full(cells, fnum_of(case)), jnp.float64(0.0))
    cfg = energy.ChemStatic(rotate="smooth", vibrate="discrete", recomb_boost=RBOOST, spare_rows=32)
    if lanes is None:  # any size gives the same result
        lanes = rounds.Lanes(
            attempts=_power(size // 2), again=_power(size // 16), commit=_power(size // 32),
            born=_power(size // 32), reactions=_power(cells // 2),
        )  # fmt: skip
    return Ctx(grid, load_tables(), params, static, cfg, lanes, length, case.periodic, replicas)


def _power(n):
    return 1 << max(10, int(n).bit_length())


def initial_state(key, case, ctx):
    """Every segment: a fixed number of particles per half, uniform, random species."""
    (t, _), static, cfg = ctx.chem, ctx.static, ctx.cfg
    left, right = per_side(case)
    block = static.N // ctx.replicas
    k = key_for(key, 0, STAGE_INIT)
    live = (left + right) * ctx.replicas
    # live particles first; the dead slots at the end serve every segment
    index = jnp.arange(static.N)
    alive = index < live
    segment = jnp.minimum(index // (left + right), ctx.replicas - 1)
    hot = (index % (left + right)) < left
    u_x = jax.random.uniform(key_for_slot(k, 0), (static.N,), jnp.float64)
    x = ctx.length * (segment + 0.5 * u_x + jnp.where(hot, 0.0, 0.5))
    temp = jnp.where(hot, case.temps[0], case.temps[1])
    fraction = jnp.array([case.mix.get(n, 0.0) for n in NAMES])
    u = jax.random.uniform(key_for_slot(k, 2), (static.N,), jnp.float64)
    edges = jnp.cumsum(fraction / fraction.sum())[:-1]
    species = jnp.searchsorted(edges, u, side="right").astype(jnp.int32)
    mass = mass_column(t.vss.mass[species])
    vel = sampling.sample_maxwellian(
        key_for_slot(k, 1), static.N, temp[:, None], mass, jnp.zeros(3)
    )
    draws = jax.random.uniform(
        key_for_slot(k, 3), (static.N, energy.n_uniforms_sample(t, cfg)), jnp.float64
    )
    internal = energy.sample_internal(t, cfg, species, temp, draws)
    internal = jax.tree.map(functools.partial(_keep, alive), internal)
    assert block * ctx.replicas == static.N
    return ParticleState(
        x=jnp.where(alive, x, 0.0)[:, None],
        v=jnp.where(alive[:, None], vel, 0.0),
        species=jnp.where(alive, species, 0),
        alive=alive,
        logh_acc=jnp.zeros(static.N),
        erot=internal.erot,
        evib=internal.evib,
        vlevel=internal.vlevel,
    )


def _keep(alive, a):
    return jnp.where(alive.reshape((-1,) + (1,) * (a.ndim - 1)), a, 0)


def move(state, ctx):
    """One flight, inside the particle's own segment (a new particle starts where its parent is)."""
    x, v = state.x[:, 0], state.v
    lo = jnp.floor(x / ctx.length) * ctx.length
    y = (x + v[:, 0] * ctx.params.dt - lo) / ctx.length
    fold = jnp.floor(y)
    frac = y - fold
    if not ctx.periodic:
        odd = jnp.mod(fold, 2.0) != 0.0
        frac = jnp.where(odd, 1.0 - frac, frac)
        v = v.at[:, 0].set(jnp.where(odd & state.alive, -v[:, 0], v[:, 0]))
    x = lo + jnp.clip(frac, 0.0, 1.0 - 1e-12) * ctx.length
    return dataclasses.replace(state, x=jnp.where(state.alive, x, 0.0)[:, None], v=v)


def cell_tallies(state, ctx):
    """Raw sums of one snapshot, ``f64[C, S, 7]``: count, momentum (3), m v^2, erot, evib."""
    n_cells, n_s = ctx.grid.n[0], ctx.static.S
    dx = ctx.grid.hi[0] / n_cells
    cell = jnp.clip((state.x[:, 0] / dx).astype(jnp.int32), 0, n_cells - 1)
    m = ctx.chem[0].vss.mass[state.species]
    row = jnp.column_stack(
        [
            jnp.ones(ctx.static.N),
            m[:, None] * state.v,
            m * jnp.sum(state.v**2, axis=1),
            state.erot,
            state.evib,
        ]
    )
    at = jnp.where(state.alive, cell * n_s + state.species, n_cells * n_s)
    out = jnp.zeros((n_cells * n_s, row.shape[1]))
    return out.at[at].add(row, mode="drop").reshape(n_cells, n_s, -1)


def step(carry, k, key, ctx, first_tally, stats):
    state, cstate, tally = carry
    state = move(state, ctx)
    table = sort.build_table(state, ctx.grid)
    state, cstate, diag = rounds.collide(
        state, table, cstate, ctx.grid, ctx.chem[0].vss, ctx.params, ctx.static,
        jnp.zeros(ctx.grid.n[0]), k, key, ctx.chem, ctx.cfg, lanes=ctx.lanes, stats=stats,
    )  # fmt: skip
    tally = jax.lax.cond(
        k >= first_tally, functools.partial(_add_tally, ctx=ctx), _same, tally, state
    )
    return (state, cstate, tally), diag


def _add_tally(tally, state, ctx):
    return tally + cell_tallies(state, ctx)


def _same(tally, _state):
    return tally


def chunk(state, cstate, step0, key, ctx, window, stats=False):
    """``static.n_steps`` steps: the state, the stacked diagnostics and the tallies pooled over
    the last ``window`` of them."""
    n = ctx.static.n_steps
    body = functools.partial(step, key=key, ctx=ctx, first_tally=step0 + n - window, stats=stats)
    zero = jnp.zeros((ctx.grid.n[0], ctx.static.S, 7))
    (state, cstate, tally), diag = jax.lax.scan(
        body, (state, cstate, zero), step0 + jnp.arange(n, dtype=jnp.int32)
    )
    return state, cstate, diag, tally / window


def cell_fields(tally, t, density):
    """SPARTA's per-cell quantities from tallies ``[..., C, S, 7]``: ``nrho_*``, ``u``,
    ``temp`` (thermal), ``t_rot``, ``evib`` (per particle).  ``density`` = fnum / volume."""
    mass, rotdof = np.asarray(t.vss.mass), np.asarray(t.rotdof)
    count = tally[..., 0]
    total = count.sum(-1)
    rho = (count * mass).sum(-1)
    momentum = tally[..., 1:4].sum(-2)
    drift = (momentum**2).sum(-1) / np.where(rho > 0, rho, 1.0)
    dof = (count * rotdof).sum(-1)
    safe = np.where(total > 0, total, 1.0)
    out = {f"nrho_{n}": count[..., s] * density for s, n in enumerate(NAMES)}
    out["u"] = momentum[..., 0] / np.where(rho > 0, rho, 1.0)
    out["temp"] = (tally[..., 4].sum(-1) - drift) / (3.0 * K_BOLTZ * safe)
    out["t_rot"] = 2.0 * tally[..., 5].sum(-1) / (K_BOLTZ * np.where(dof > 0, dof, 1.0))
    out["evib"] = tally[..., 6].sum(-1) / safe
    return out


def vibrational_temperature(evib, nrho, theta, modes):
    """``T`` at which the mixture ``nrho[S, ...]`` in equilibrium holds ``evib`` per particle."""
    x = nrho / np.maximum(nrho.sum(0), 1e-300)
    real = np.arange(theta.shape[1]) < modes[:, None]
    lo, hi = np.full(evib.shape, 1.0), np.full(evib.shape, 1.0e5)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        ratio = np.where(real, theta, 1.0) / mid[..., None, None]
        per = np.where(real, K_BOLTZ * theta / np.expm1(np.minimum(ratio, 500.0)), 0.0).sum(-1)
        value = (np.moveaxis(x, 0, -1) * per).sum(-1)
        lo, hi = np.where(value < evib, mid, lo), np.where(value < evib, hi, mid)
    return 0.5 * (lo + hi)


def block_profiles(fields, t, blocks):
    """Block means of per-cell fields (cells last), with ``t_vib`` from the block's ``evib``
    and composition.  The same function for both codes."""
    out = {k: a.reshape(*a.shape[:-1], blocks, -1).mean(-1) for k, a in fields.items()}
    nrho = np.stack([out[f"nrho_{n}"] for n in NAMES])
    modes = np.asarray(t.vibdof) // 2
    out["t_vib"] = vibrational_temperature(out.pop("evib"), nrho, np.asarray(t.vibtemp), modes)
    return out


def profiles(tally, case, ctx):
    """``{quantity: [replica, block]}`` of pooled tallies ``[R C, S, 7]``."""
    t = ctx.chem[0]
    tally = np.asarray(tally).reshape(ctx.replicas, case.cells, len(NAMES), 7)
    density = fnum_of(case) / (case.dx * case.area)
    out = block_profiles(cell_fields(tally, t, density), t, case.blocks)
    if case.periodic:  # a box has one temperature; no flow to report
        out.pop("u")
    return out


def totals(tally, ctx):
    """``(atoms {name: [R]}, energy of all segments)`` of a snapshot's tallies."""
    tally = np.asarray(tally).reshape(ctx.replicas, -1, len(NAMES), 7)
    count = np.rint(tally[..., 0].sum(1))
    atoms = {name: count @ per for name, per in ATOMS.items()}
    return atoms, float(0.5 * tally[..., 4].sum() + tally[..., 5:].sum())


def audit(first, last, reactions, ctx):
    """Atom changes per segment (must be 0) and the relative energy error over all of them."""
    (atoms0, e0), (atoms1, e1) = first, last
    heat = float(np.sum(reactions * np.asarray(ctx.chem[1].heat)))
    out = {f"atoms_{n}": float(np.max(np.abs(atoms1[n] - atoms0[n]))) for n in ATOMS}
    out["energy"] = float((e1 - e0 - heat) / e0)
    return out


def valid_audit(a):
    return all(a[f"atoms_{n}"] == 0.0 for n in ATOMS) and abs(a["energy"]) < 1e-5


def run_batch(seeds, case, ctx, block, snapshot, result, output):
    """One batch of segments; appends to ``result`` and rewrites ``output`` after each output."""
    key = jax.random.key(seeds[0])
    state = jax.jit(functools.partial(initial_state, case=case, ctx=ctx))(key)
    cstate = CollideState(jnp.zeros((ctx.grid.n[0], 1, 1)))
    tally = np.asarray(snapshot(state))
    first = totals(tally, ctx)
    record = {"seeds": list(seeds), "times": [0.0], "samples": {}}
    for name, a in profiles(tally, case, ctx).items():
        record["samples"][name] = [[row] for row in a.tolist()]
    result["batches"].append(record)
    reactions, start = 0, time.time()
    for i in range(case.outputs):
        state, cstate, diag, tally = block(state, cstate, i * case.every, key)
        require_valid(diag)
        reactions = reactions + np.asarray(diag.chem["reactions"]).sum(0)
        for name, a in profiles(tally, case, ctx).items():
            for seed, row in zip(record["samples"][name], a.tolist(), strict=True):
                seed.append(row)
        record["times"].append((i + 1) * case.every * case.dt)
        record["reactions_per_seed"] = (reactions / ctx.replicas).tolist()
        record["audit"] = audit(first, totals(snapshot(state), ctx), reactions, ctx)
        record["above_one"] = int(np.sum(diag.chem["above_one"]))
        output.write_text(json.dumps(result) + "\n")
        print(
            f"t {record['times'][-1] * 1e6:.3f} us, {time.time() - start:.0f} s, "
            f"particles/seed {int(state.alive.sum()) / ctx.replicas:.0f}; {record['audit']}",
            flush=True,
        )
        if not valid_audit(record["audit"]):
            raise SystemExit("INVALID: atoms or energy not conserved")


def merged(result):
    """``(times, {quantity: [seed, time, block]})`` over the batches, at the common times."""
    batches = result["batches"]
    n = min(len(b["times"]) for b in batches)
    samples = {
        k: np.concatenate([np.array([s[:n] for s in b["samples"][k]]) for b in batches])
        for k in batches[0]["samples"]
    }
    return np.array(batches[0]["times"][:n]), samples


def half_time(times, h2):
    """Time at which each seed's H2 (``[seed, time, 1]``) has fallen to half; NaN if it has not."""
    out = []
    for row in h2[..., 0]:
        below = np.flatnonzero(row <= 0.5 * row[0])
        i = below[0] if below.size else 0
        ok = i > 0
        out.append(
            np.interp(0.5 * row[0], row[i - 1 : i + 1][::-1], times[i - 1 : i + 1][::-1])
            if ok
            else np.nan
        )
    return np.array(out)


def report(result, reference):
    """Print the pass/fail table of ``result`` against ``reference``; returns the rows."""
    times, ours = merged(result)
    ref_times, ref = merged(reference)
    if min(len(ours["temp"]), len(ref["temp"])) < 2:
        print("no comparison: at least two seeds of each code are needed")
        return {}
    n = min(len(times), len(ref_times))
    if not np.allclose(times[:n], ref_times[:n], rtol=1e-6) or n < 2:
        raise SystemExit(f"output times differ: {times[:n]} and {ref_times[:n]}")
    flat_ours, flat_ref = {}, {}
    for name, a in ref.items():
        if not np.any(a[:, 1:n]):
            continue
        x = ours[name][:, 1:n].reshape(len(ours[name]), -1)
        y = a[:, 1:n].reshape(len(a), -1)
        flat_ours[name], (mean, sem) = x, compare.summarise(y)
        flat_ref[name] = {"mean": mean, "sem": sem}
    if result["case"] != "tube":
        th = half_time(times[:n], ours["nrho_H2"][:, :n])
        tr = half_time(ref_times[:n], ref["nrho_H2"][:, :n])
        if not (np.isfinite(th).all() and np.isfinite(tr).all()):
            print("t_half_H2: not reached by every seed, not compared")
        else:
            flat_ours["t_half_H2"] = th
            mean, sem = compare.summarise(tr)
            flat_ref["t_half_H2"] = {"mean": mean, "sem": sem}
    rows = compare.compare(flat_ours, flat_ref)
    print(f"\n{result['case']}: {len(ours['temp'])} JAX seeds, {len(ref['temp'])} SPARTA seeds,"
          f" {n - 1} output times to {times[n - 1] * 1e6:.3f} us")  # fmt: skip
    print(compare.format_report(rows))
    if "t_half_H2" in rows:
        for label, x in (("JAX", flat_ours["t_half_H2"]), ("SPARTA", tr)):
            sem = x.std(ddof=1) / np.sqrt(len(x))
            print(f"  t_half_H2 {label}: {x.mean() * 1e6:.4f} +- {sem * 1e6:.4f} us")
    report_reactions(result, reference)
    return rows


def report_reactions(result, reference):
    """The busiest reactions per seed, for information (the JAX count has no per-seed spread)."""
    ref = [b for b in reference["batches"] if "reaction_counts" in b]
    if not ref or "reactions_per_seed" not in result["batches"][0]:
        return
    if len(merged(result)[0]) != len(merged(reference)[0]):
        return
    counts = [c for b in ref for c in b["reaction_counts"]]
    ours = np.mean([b["reactions_per_seed"] for b in result["batches"]], axis=0)
    names = load_tables()[1].formula
    theirs = {f: np.array([c.get(f, 0.0) for c in counts]) for f in dict.fromkeys(names)}
    total = {}
    for f, x in zip(names, ours, strict=True):
        total[f] = total.get(f, 0.0) + x
    print(f"reactions per seed (informational): {'JAX':>10}{'SPARTA':>10}{'SPARTA sem':>12}")
    for f in sorted(total, key=total.get, reverse=True)[:14]:
        sem = theirs[f].std(ddof=1) / np.sqrt(len(counts)) if len(counts) > 1 else 0.0
        print(f"  {f:34s}{total[f]:10.1f}{theirs[f].mean():10.1f}{sem:12.1f}")


def report_ode(result):
    """The continuum ``tce`` model beside the box (trend only: see README)."""
    import ignition  # noqa: PLC0415  (needs scipy; only for this print)

    case = CASES[result["case"]]
    times, ours = merged(result)
    n0 = case.nrho[0]
    sol = ignition.ignite(ignition.load_all(), case.mix, case.temps[0], n0, times[-1])
    names = list(ignition.load_all()[0])
    print("t(us)  % of initial particles JAX/ODE: H2 H O2 O OH H2O;  T JAX/ODE")
    for i in range(0, len(times), max(1, len(times) // 10)):
        cells = []
        for s in ("H2", "H", "O2", "O", "OH", "H2O"):
            ode = np.interp(times[i], sol.t, sol.y[names.index(s)]) / n0
            cells.append(f"{100 * ours[f'nrho_{s}'][:, i, 0].mean() / n0:5.2f}/{100 * ode:5.2f}")
        temp = np.interp(times[i], sol.t, sol.y[-1])
        print(f"{times[i] * 1e6:6.3f}", *cells, f"{ours['temp'][:, i, 0].mean():.0f}/{temp:.0f}")


def arguments(argv, cases, description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("case", choices=cases, nargs="?", default=cases[0])
    p.add_argument("--seeds", type=int, default=16)
    p.add_argument("--batch", type=int, default=16, help="seeds run side by side")
    p.add_argument("--first-seed", type=int, default=1)
    p.add_argument("--outputs", type=int, help="stop after this many outputs")
    p.add_argument("--every", type=int, help="steps between outputs")
    p.add_argument("--reference", type=Path, help="SPARTA results of sparta_ref.py")
    p.add_argument("--compare-only", action="store_true", help="read --output, run nothing")
    p.add_argument("--output", type=Path, required=True)
    return p.parse_args(argv)


def with_overrides(case, args):
    case = case._replace(outputs=args.outputs or case.outputs, every=args.every or case.every)
    return case._replace(window=min(case.window, case.every))


def simulate(args, case):
    """Run all batches, writing ``args.output`` as it goes."""
    result = {"case": args.case, "code": "jax", "batches": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    built = {}
    end = args.first_seed + args.seeds
    for first in range(args.first_seed, end, args.batch):
        seeds = range(first, min(first + args.batch, end))
        if len(seeds) not in built:
            ctx = build(case, len(seeds))
            ctx_chunk = ctx._replace(static=dataclasses.replace(ctx.static, n_steps=case.every))
            built[len(seeds)] = (
                ctx,
                jax.jit(functools.partial(chunk, ctx=ctx_chunk, window=case.window)),
                jax.jit(functools.partial(cell_tallies, ctx=ctx)),
            )
        ctx, block, snapshot = built[len(seeds)]
        print(f"seeds {seeds.start}..{seeds.stop - 1}: capacity {ctx.static.N}", flush=True)
        run_batch(seeds, case, ctx, block, snapshot, result, args.output)
    return result


def main(argv=None, cases=("box2500", "box3000", "box2000"), description=__doc__):
    args = arguments(argv, list(cases), description.split("\n", 1)[0])
    case = with_overrides(CASES[args.case], args)
    if args.compare_only:
        result = json.loads(args.output.read_text())
    else:
        result = simulate(args, case)
    if case.periodic:
        report_ode(result)
    if args.reference:
        report(result, json.loads(args.reference.read_text()))


if __name__ == "__main__":
    main()
