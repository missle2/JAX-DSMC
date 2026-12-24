"""Viscosity and conductivity of an inert mixture from slab flows, against theory and SPARTA.

    python -m examples.chem.mixture couette_arhe63 --seeds 8
    python -m examples.chem.mixture fourier_arhe63 --seeds 8

The gas, walls, Knudsen number (0.04), cells (0.2 mean free paths), particles (40 per cell) and
timestep are those of the SPARTA case of the same name (``examples/chem/sparta/cases.py``), so
the two codes' numbers compare directly; the slab is 1-D here.  Couette: two diffuse walls slide
in opposite directions; the viscosity is the momentum flux over the velocity gradient of the
middle half.  Fourier: walls at 193 and 353 K; the conductivity is the energy flux over the
temperature gradient.  Three estimates, scaled to the case's nominal temperature by ``T^omega``:

``wall``       from the wall tallies;
``snapshot``   from the velocities after the collisions, over all cells -- what SPARTA's deck sums;
``middle``     the snapshot over the middle half, plus the flux it misses.

The snapshot is the flux at the start of a flight.  A particle flies ``dt`` through the gradient
before it collides again, so over the step it carries ``<v_y^2> dt / 2`` times the gradient more:
``p dt / 2`` in the viscosity and ``5/2 k p (sum_s x_s / m_s) dt / 2`` in the conductivity
(uniform composition assumed) -- 7 % of argon's viscosity at this timestep.

Reference: first Chapman-Enskog mixture viscosity (``examples/chem/reference/bird.py``), and for
a pure monatomic gas ``k = 15/4 (k_B / m) mu``.  Finite-``Kn`` slabs lie slightly off both.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "sparta"))

import cases  # noqa: E402  (the SPARTA cases: one definition for both codes)

from jax_dsmc import initialize, simulate  # noqa: E402
from jax_dsmc.boundary import BC, Faces, WallParams  # noqa: E402
from jax_dsmc.chem import sparta_files  # noqa: E402
from jax_dsmc.chem.tables import build_species  # noqa: E402
from jax_dsmc.constants import K_BOLTZ  # noqa: E402
from jax_dsmc.state import FlowParams, GridSpec, SimParams, SimStatic  # noqa: E402
from jax_dsmc.validation import require_valid  # noqa: E402

BLOCK = 200
"""Steps per compiled call."""


def build(name, a_max):
    """Grid, tables, parameters, static sizes, flow and walls of a SPARTA slab case."""
    v = cases.CASES[name]["vars"]
    files = []
    for f in (v["spfile"], v["vssfile"]):
        folder = os.path.join(HERE, "sparta" if f.startswith("arhe") else "", "data")
        files.append(os.path.join(folder, f))
    pure = v["fracA"] == 1.0
    names = (v["spA"],) if pure else (v["spA"], v["spB"])
    sp = build_species(sparta_files.read_species(*files, names)).vss
    fraction = None if pure else jnp.array([v["fracA"], 1.0 - v["fracA"]])
    grid = GridSpec(jnp.zeros(1), jnp.array([v["ly"]]), (v["ny"],), jnp.float64(v["lx"]))
    n_part = round(v["nrho"] * v["lx"] * v["ly"] / v["fnum"])
    static = SimStatic(n_part, 1, len(names), 1, a_max, 4, BLOCK)
    params = SimParams(jnp.float64(v["dt"]), jnp.full(v["ny"], float(v["fnum"])), jnp.float64(0.0))
    mean_temp = 0.5 * (v["tlo"] + v["thi"])
    flow = FlowParams(jnp.float64(v["nrho"]), jnp.float64(mean_temp), jnp.zeros(3), fraction)
    wall = WallParams.uniform(1, v["tlo"]).with_temp(0, 1, v["thi"])
    for side, sign in ((0, -1.0), (1, 1.0)):
        wall = wall.with_wall_velocity(0, side, [0.0, sign * v["uwall"], 0.0])
    return grid, sp, params, static, flow, wall


def raw_moments(m, mass):
    """Density-type moments of a step, ``f64[C, 6]``: number, mass, streamwise momentum, energy
    and the wall-normal fluxes of streamwise momentum and of energy.  Unlike the central
    moments they average over steps without a small-sample bias."""
    rho = mass * m.nrho if m.rho is None else m.rho
    stress = m.P + rho[..., None, None] * m.u[..., :, None] * m.u[..., None, :]
    energy = 0.5 * jnp.trace(stress, axis1=-2, axis2=-1)
    flux = m.q[..., 0] + jnp.einsum("...j,...j->...", m.P[..., 0, :], m.u) + m.u[..., 0] * energy
    return jnp.stack([m.nrho, rho, rho * m.u[..., 1], energy, stress[..., 0, 1], flux], axis=-1)


def block(state, cstate, step0, key, setup):
    """``BLOCK`` steps of one seed: the state, the mean moments and wall transfers per step."""
    grid, sp, params, static, wall = setup
    (state, cstate), (m, diag, tally) = simulate.run(
        state,
        cstate,
        grid,
        sp,
        params,
        static,
        key,
        step0=step0,
        faces=Faces((BC.DIFFUSE, BC.DIFFUSE)),
        wall=wall,
        emit_surface=True,
    )
    walls = jnp.stack([tally.momentum[..., 1], tally.energy], axis=-1)
    return state, cstate, jnp.mean(raw_moments(m, sp.mass[0]), 0), jnp.mean(walls, 0), diag


def slope_and_centre(y, f):
    """Slope and mean of a profile over the middle half of the slab."""
    middle = np.abs(y - 0.5) < 0.25
    return np.polyfit(y[middle] - 0.5, f[middle], 1)[0], f[middle].mean()


def transport(name, moments, walls, inverse_mass):
    """The three estimates and the centre temperature of one seed from its window averages;
    ``inverse_mass``: the mean of ``1 / m`` over the gas's molecules."""
    v = cases.CASES[name]["vars"]
    number, rho, momentum, energy, shear, heat = moments.T
    y = (np.arange(len(number)) + 0.5) / len(number)
    u = momentum / rho
    temp = (2.0 * energy - momentum**2 / rho) / (3.0 * K_BOLTZ * number)
    couette = name.startswith("couette")
    gradient = slope_and_centre(y, u if couette else temp)[0]
    centre = slope_and_centre(y, temp)[1]
    scale = (0.5 * (v["tlo"] + v["thi"]) / centre) ** v["omega"]
    flux = shear if couette else heat
    pressure = slope_and_centre(y, number)[1] * K_BOLTZ * centre
    flight = 0.5 * v["dt"] * pressure
    if not couette:
        flight *= 2.5 * K_BOLTZ * inverse_mass
    per_area = v["fnum"] / (v["dt"] * v["lx"])
    at_wall = 0.5 * abs(walls[0] - walls[1])[0 if couette else 1] * per_area
    return {
        "middle": (flight - slope_and_centre(y, flux)[1] / gradient) * scale,
        "snapshot": -flux.mean() / gradient * scale,
        "wall": at_wall / abs(gradient) * scale,
        "centre_temperature": centre,
    }


def measure(name, seeds=8, equilibrate=8000, steps=20000, a_max=128, first_seed=0):
    """Run ``seeds`` copies side by side; per-seed coefficients as arrays."""
    grid, sp, params, static, flow, wall = build(name, a_max)
    keys = jax.vmap(jax.random.key)(jnp.arange(first_seed, first_seed + seeds))
    start = functools.partial(initialize.initial_state, flow=flow, grid=grid, sp=sp, static=static)
    state = jax.vmap(start)(keys)
    cstate = initialize.initial_collide_state(flow, grid, sp, static)
    cstate = jax.tree.map(functools.partial(_copies, n=seeds), cstate)
    setup = (grid, sp, params, static, wall)
    advance = jax.jit(jax.vmap(functools.partial(block, setup=setup), in_axes=(0, 0, None, 0)))
    moments = walls = 0.0
    total = (equilibrate + steps) // BLOCK
    warm = equilibrate // BLOCK
    for b in range(total):
        state, cstate, m, w, diag = advance(state, cstate, b * BLOCK, keys)
        require_valid(diag)
        if b >= warm:
            moments, walls = moments + np.asarray(m), walls + np.asarray(w)
    window = total - warm
    fraction = np.ones(1) if flow.fraction is None else np.asarray(flow.fraction)
    inverse_mass = float(np.sum(fraction / np.asarray(sp.mass)))
    rows = [
        transport(name, moments[i] / window, walls[i] / window, inverse_mass) for i in range(seeds)
    ]
    return {k: np.array([row[k] for row in rows]) for k in rows[0]}


def _copies(a, n):
    return jnp.broadcast_to(a, (n, *a.shape))


def theory(name):
    """Chapman-Enskog value, or ``None`` where only SPARTA is a reference."""
    values = cases.CASES[name]["theory"](cases.CASES[name], None)
    return next(iter(values.values()), None)


def main(argv=None):
    slabs = [name for name in cases.CASES if name.startswith(("couette_", "fourier_"))]
    p = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    p.add_argument("case", choices=slabs)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--equilibrate", type=int, default=8000)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--attempts", type=int, default=128, help="A_max; clipping raises")
    p.add_argument("--output", type=Path, default=None, help="write a JSON summary here")
    args = p.parse_args(argv)
    t0 = time.time()
    result = measure(
        args.case, args.seeds, args.equilibrate, args.steps, args.attempts, args.first_seed
    )
    reference = theory(args.case)
    summary = {"case": args.case, "theory": reference, "seeds": args.seeds, "steps": args.steps}
    summary["equilibrate"], summary["elapsed_s"] = args.equilibrate, round(time.time() - t0, 1)
    for name, values in result.items():
        error = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else float("nan")
        summary[name] = {"mean": float(values.mean()), "standard_error": float(error)}
        ratio = f"  / theory {values.mean() / reference:.4f}" if reference else ""
        ratio = "" if name == "centre_temperature" else ratio
        print(f"{args.case} {name}: {values.mean():.5g} +- {error:.2g}{ratio}")
    print(f"{summary['elapsed_s']} s")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
