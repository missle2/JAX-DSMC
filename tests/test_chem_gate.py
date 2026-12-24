"""Merge gate of the chemistry branch: with one species and no chemistry, the forward and the
gradient are **bitwise** what main's code gives on fixed seeds.

The reference (``tests/chem_gate_reference.json``) holds a hash of every output array of a few
short runs, written from main's unmodified code (c4c17a8a).  Bits depend on the CPU, the jaxlib
and the platform, so the file records them and the comparison is skipped unless all match.  To
write a reference on another machine, check out main's ``jax_dsmc/`` and run

    python -m tests.test_chem_gate --write

Never rewrite it from this branch's code: that would make the gate compare the code to itself.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import platform
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from examples import ensemble_relaxation  # noqa: E402
from examples.mesh import forward as mesh_forward  # noqa: E402
from jax_dsmc import ensemble_backward, initialize, simulate  # noqa: E402
from jax_dsmc import species_data as sd  # noqa: E402
from jax_dsmc.adjoint import trajectory_surrogate  # noqa: E402
from jax_dsmc.boundary import BC, Faces, WallParams  # noqa: E402
from jax_dsmc.collide import species_params  # noqa: E402
from jax_dsmc.inflow import InflowParams  # noqa: E402
from jax_dsmc.state import FlowParams, GridSpec, SimParams, SimStatic  # noqa: E402

REFERENCE = Path(__file__).with_name("chem_gate_reference.json")
NRHO, TEMP = 1.0e20, 300.0


def _cpu_model():
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
    except OSError:
        return platform.processor()
    return next((line.split(":", 1)[1].strip() for line in lines if "model name" in line), "")


def environment():
    return {
        "backend": jax.default_backend(),
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "machine": platform.machine(),
        "cpu": _cpu_model(),
    }


def argon():
    g = sd.ARGON
    pair = [jnp.array([[x]]) for x in (g.diam, g.omega, g.tref, g.alpha)]
    return species_params(jnp.array([g.mass]), *pair)


def _setup(hi, n, n_part, steps, npc_volume=None, **static):
    """Grid, parameters and a uniform initial state; ``n_part * 0.75`` slots alive."""
    dim = len(n)
    grid = GridSpec(jnp.zeros(dim), jnp.asarray(hi, jnp.float64), tuple(n))
    cells = int(np.prod(n))
    alive = (3 * n_part) // 4
    volume = float(np.prod(hi)) if npc_volume is None else npc_volume
    fnum = NRHO * volume / alive
    flow = FlowParams(jnp.float64(NRHO), jnp.float64(TEMP), jnp.array([50.0, 20.0, 0.0]))
    params = SimParams(jnp.float64(2.0e-6), jnp.full(cells, fnum), jnp.float64(0.0))
    st = SimStatic(n_part, dim, 1, 1, 64, 4, steps, **static)
    return grid, flow, params, st


def _run(case, seed, **kw):
    grid, flow, params, st = case
    sp, key = argon(), jax.random.key(seed)
    state = initialize.initial_state(key, flow, grid, sp, st, n_alive=(3 * st.N) // 4)
    cstate = initialize.initial_collide_state(flow, grid, sp, st)
    return jax.jit(
        functools.partial(
            simulate.run, grid=grid, sp=sp, params=params, static=st, base_key=key, **kw
        )
    )(state, cstate)


def thermal_box(sort="full", majorant="thermal"):
    case = _setup([0.04, 0.04], (6, 6), 1200, 12, sort=sort, majorant_mode=majorant)
    return _run(case, 3, capture=True)


def specular_remainder():
    return _run(_setup([0.04], (12,), 600, 12, count_scheme="remainder"), 4, bc=BC.SPECULAR)


def inflow_tube(score_mode="paper"):
    case = _setup([0.06, 0.02], (12, 3), 1500, 12)
    faces = Faces((BC.INFLOW, BC.INFLOW, BC.PERIODIC, BC.PERIODIC))
    res = InflowParams.uniform(2, NRHO, TEMP, [400.0, 0.0, 0.0])
    kw = {"faces": faces, "res": res, "capacity": 160, "score_mode": score_mode}
    return _run(case, 5, wall=WallParams.uniform(2, TEMP), capture=True, **kw)


def diffuse_walls():
    grid, flow, params, st = _setup([0.02, 0.04], (3, 10), 1500, 12)
    params = dataclasses.replace(params, epsilon=jnp.float64(1.0e-7))
    faces = Faces((BC.PERIODIC, BC.PERIODIC, BC.DIFFUSE, BC.DIFFUSE))
    wall = WallParams.uniform(2, 350.0, acc=0.8)
    wall = wall.with_wall_velocity(1, 1, jnp.array([150.0, 0.0, 0.0]))
    kw = {"faces": faces, "wall": wall, "capture": True, "emit_surface": True}
    return _run((grid, flow, params, st), 6, **kw)


def mesh_circle(tracker, record="full"):
    """The 2-D circle of ``examples/mesh/forward.py`` with few particles and long steps."""
    grid, mesh, sp, params, st, faces, res, wall, *_ = mesh_forward.build(
        "circle", "polygon", tracker, "Ar", 0.7, 2
    )
    st = dataclasses.replace(st, N=4000, n_steps=10, A_max=32, record=record)
    params = dataclasses.replace(params, fnum=params.fnum * 30.0, dt=jnp.float64(4.0e-4))
    key = jax.random.key(8)
    flow = FlowParams(jnp.float64(1.0), jnp.float64(273.15), jnp.array([100.0, 0.0, 0.0]))
    state = initialize.initial_state(key, flow, grid, sp, st, n_alive=2600)
    outside = jnp.sum((state.x - 5.0) ** 2, axis=1) > 3.01**2
    state = dataclasses.replace(state, alive=state.alive & outside)
    cstate = initialize.initial_collide_state(flow, grid, sp, st)
    fixed = {"grid": grid, "sp": sp, "params": params, "static": st, "base_key": key}
    rules = {"faces": faces, "wall": wall, "res": res, "capacity": 400, "mesh": mesh}
    run = functools.partial(
        simulate.run, **fixed, **rules, emit_moments="none", capture=True, emit_surface=True
    )
    return jax.jit(run)(state, cstate)


def _tube_objective(theta, key):
    """A trajectory-scored objective whose gradient reaches the reservoir, the wall, the
    species mass and diameter, and the timestep."""
    grid, flow, params, st = _setup([0.03, 0.02], (6, 2), 500, 5)
    g = sd.ARGON
    pair = [jnp.array([[x]]) for x in (g.diam * theta["diam"], g.omega, g.tref, g.alpha)]
    sp = species_params(jnp.array([g.mass * theta["mass"]]), *pair)
    params = dataclasses.replace(params, dt=params.dt * theta["dt"])
    flow = dataclasses.replace(flow, temp=flow.temp * theta["temp"])
    faces = Faces((BC.INFLOW, BC.OUTFLOW, BC.DIFFUSE, BC.SPECULAR))
    res = InflowParams.uniform(2, NRHO * theta["nrho"], TEMP * theta["temp"], [400.0, 0.0, 0.0])
    wall = WallParams.uniform(2, 350.0 * theta["wall"], acc=0.8)
    state = initialize.initial_state(key, flow, grid, sp, st, n_alive=350)
    cstate = initialize.initial_collide_state(flow, grid, sp, st)
    rules = {"faces": faces, "wall": wall, "res": res, "capacity": 80}
    (out, _), _ = simulate.run(
        state, cstate, grid, sp, params, st, key, score_mode="trajectory", **rules
    )
    value = jnp.sum(jnp.where(out.alive, jnp.sum(out.v**2, axis=1), 0.0)) * 1.0e-7
    return trajectory_surrogate(value, out.logh_acc[0])


def trajectory_gradient():
    names = ("diam", "mass", "dt", "temp", "nrho", "wall")
    theta = {k: jnp.float64(1.0) for k in names}
    return jax.jit(jax.value_and_grad(_tube_objective))(theta, jax.random.key(9))


def ensemble_gradient():
    """The device ensemble adjoint on a small relaxation (its default pull-back)."""
    cfg = {"particles": 256, "steps": 4, "attempts": 512, "dt": 0.2, "majorant": "certified"}
    saved = {k: getattr(ensemble_backward, k) for k in dir(ensemble_backward) if k.isupper()}
    ensemble_backward.configure("virtual", 2, 4, "staged", ensemble_backward.CELL_BASIS)
    try:
        value, gradient, diag = ensemble_relaxation.ensemble_gradient(
            "diameter", jax.random.key(10), cfg, 16, device=True
        )
    finally:
        for name, setting in saved.items():
            setattr(ensemble_backward, name, setting)
    return np.float64(value), np.float64(gradient), diag


CASES = {
    "thermal_box": thermal_box,
    "thermal_box_partition_certified": functools.partial(thermal_box, "partition", "certified"),
    "specular_remainder": specular_remainder,
    "inflow_paper": inflow_tube,
    "inflow_trajectory": functools.partial(inflow_tube, "trajectory"),
    "diffuse_walls": diffuse_walls,
    "circle_lane": functools.partial(mesh_circle, "lane"),
    "circle_stencil_lean": functools.partial(mesh_circle, "stencil", "lean"),
    "trajectory_gradient": trajectory_gradient,
    "ensemble_gradient": ensemble_gradient,
}


def hashes(tree):
    """``{leaf path: sha256 prefix of dtype, shape and bytes}``."""
    out = {}
    for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
        a = np.asarray(leaf)
        head = f"{a.dtype}{a.shape}".encode()
        out[jax.tree_util.keystr(path)] = hashlib.sha256(head + a.tobytes()).hexdigest()[:16]
    return out


@pytest.mark.parametrize("name", list(CASES))
def test_single_species_is_bitwise_main(name):
    reference = json.loads(REFERENCE.read_text())
    here = environment()
    if here != reference["environment"]:
        pytest.skip(f"reference written on {reference['environment']}, this is {here}")
    got, want = hashes(CASES[name]()), reference["cases"][name]
    assert got.keys() == want.keys(), "the output pytree changed"
    differ = [k for k in want if got[k] != want[k]]
    assert not differ, f"{len(differ)} of {len(want)} arrays differ from main: {differ[:8]}"


def write():
    cases = {}
    for name, case in CASES.items():
        result = case()
        cases[name] = hashes(result)
        if cases[name] != hashes(case()):
            raise RuntimeError(f"{name} is not reproducible within one process")
        finite = all(
            np.isfinite(np.asarray(a)).all()
            for a in jax.tree.leaves(result)
            if np.issubdtype(np.asarray(a).dtype, np.floating)
        )
        print(name, len(cases[name]), "arrays; all finite:", finite, flush=True)
    text = json.dumps({"environment": environment(), "cases": cases}, indent=0)
    REFERENCE.write_text(text + "\n")


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        sys.exit("usage: python -m tests.test_chem_gate --write   (from main's code only)")
    write()
