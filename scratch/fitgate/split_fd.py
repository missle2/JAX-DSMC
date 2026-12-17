"""The wall / volume split of a shape FD (2026-11-28): where is c10_spec's +11 % radius excess?

A shape change reaches the forward through two channels: the wall (hits, reflections, tallies)
and the collision cells' flow volumes ``grid.volume`` (every NTC probability scales as 1 / V_c).
The adjoint splits the same way -- its ``volume`` term is the pull-back through ``grid.volume``,
every other term the wall's -- so with common random numbers

    FD_wall = [J(p + h, V(p)) - J(p - h, V(p))] / 2h     the body moved, the volumes frozen
    FD_vol  = [J(p, V(p + h)) - J(p, V(p - h))] / 2h     the body fixed, the volumes moved
    FD_tot  = [J(p + h, V(p + h)) - J(p - h, V(p - h))] / 2h   (the gate's own FD; additivity)

against the adjoint's (total - volume) and volume.  The old volume gate (volume_gate.py) scaled
whole sets of cells uniformly -- the ``cut`` set alone was FD noise -- while a radius change
moves volume almost only in the cut cells, with the geometry's own pattern: this is that
pattern's test.  ``--parameter`` defaults to the gate's (radius for c10_spec; mode2 for
c10_spec_m2, which closes: the control).  Rows to ``splitfd_<gate>_s<a>-<b>.jsonl``.

    PYTHONPATH=. python3 scratch/fitgate/split_fd.py --gate c10_spec --seeds 0 8

2026-11-28, after the first run: at h = 0.1 the split is not a derivative -- 8 sliver cells
reach V = 0 at p0 + h with the body still at p0 (their particles see unbounded attempt rates),
8 empty cells gain flow at p0 - h with V frozen at 0, and wall + vol missed tot by 0.055 +-
0.012.  ``--linear``: the volume channel alone, linearised on the adjoint's own pattern
r_c = (dV_c/dp) / V_c (the smoothed volumes' jvp, shape.volume_cotangent's: it matches the
forward's small-h secants class by class), perturbed LINEARLY IN 1 / V_c (NTC's attempt means are
linear in it, and the response is at rate dt ~ 0.006):

    V_c(+-h) = V_c / (1 -+ h r_c)          ("w", over the cells with h |r_c| <= LIN_MAX)
    V_c(+-h) = V_c (1 +- h r_c)            ("v", the same set: the curvature check)

at two (h, set)s: (0.05, every cell but the slivers, |r| ~ 55 -- the adjoint gives them ~0) and
(0.1, the 52 cells with |r| <= 4).  The adjoint's prediction for each set is sum_c wv_c r_c
over it, wv the ratemaps' g_c V_c (control-independent: the forward's).  Rows to
``splitlin_<gate>_s<a>-<b>.jsonl``.  Result: the volume channel closes (radius w0.05 -0.070 +-
0.010, v0.05 -0.081 +- 0.012, w0.1 -0.053 +- 0.007 against -0.080 / -0.080 / -0.042) -- the
excess is the wall's.

``--switch`` (2026-11-28): the FD of what the adjoint differentiates -- the state at the
capture's start held fixed.  The forward runs at p0 to ``switch`` steps before the end, then
at p0 +- h from that state (EM.forward's warm start, the same absolute steps and keys), for
the last L in :data:`SWITCH_LAGS` steps (300: c10_spec's capture, 1000: c10_spec_h1000's).  The
particles the moved body covers are pushed out along the normal (``_pushed``: O(h) of them
moved O(h), an O(h^2) change; removing them, ``_carried``'s rule, would be O(h)).  If the FD at
L = 1000 reads the h1000 adjoint (0.553-0.565) the adjoint is right for its horizon and the
excess is in the pre-capture state; if it reads the full FD (0.507) the bug is in the
captured dynamics.  Rows to ``splitsw_<gate>_s<a>-<b>.jsonl``.

swh (2026-11-29): the switched FD's own step.  shiftw put the shift route's over-price at
0.022 +- 0.003 of the radius's 0.047 excess (flat in eps), velfd closed the velocity route, and
volh put the volume channel's FD at -0.110 at h 0.1 against -0.077 as h -> 0 (the adjoint's);
the switched FD ran at h 0.1 only, with O(h) particles pushed O(h) at +h alone (an O(h) bias,
not cancelled by the central difference).  ``--h 0.05`` / ``0.025``, radius: rows to
``splitsw_<gate>_h<h>_s<a>-<b>.jsonl``; ``--report`` pools by h.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
import variant_gate as V  # noqa: E402
import volume_gate as VG  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc import shape  # noqa: E402
from jax_dsmc.grid import num_cells  # noqa: E402
from jax_dsmc.mesh import levelset as levelset_mod  # noqa: E402

jax.config.update("jax_enable_x64", True)
_BUILD = EM.build
SWAP = {}
LIN_MAX = 0.7  # the largest relative change of a perturbed cell's 1 / V
LIN_RUNS = ((0.05, "w"), (0.05, "v"), (0.1, "w"))
SWITCH_LAGS = (300, 1000)
_CARRIED = EM._carried


def build_swapped(cfg, parameter, value, steps, body=None):
    """``EM.build`` with ``grid.volume`` replaced by ``SWAP["volume"]`` when set."""
    out = _BUILD(cfg, parameter, value, steps, body)
    if "volume" in SWAP:
        grid = out[0]
        if SWAP["volume"].shape != grid.volume.shape:
            raise ValueError("collision-cell layout changed with the control")
        out = (dataclasses.replace(grid, volume=SWAP["volume"]), *out[1:])
    return out


def volume_at(cfg, parameter, value):
    return jnp.asarray(_BUILD(cfg, parameter, value, 1)[0].volume)


def _smoothed_volumes(theta, cfg, parameter, grid, ls, x, cell, area, width):
    coef = EM._coef_of(theta, cfg, parameter, grid)
    phi = levelset_mod.value(dataclasses.replace(ls, coef=coef), x)
    flow = 0.5 * (1.0 + jnp.tanh(phi / width))
    return jax.ops.segment_sum(area * flow, cell, num_segments=num_cells(grid))


def volume_pattern(cfg, parameter, p0, *, geometry=None):
    """``(V0, r)``: the forward's volumes at ``p0`` and ``r_c = (dV_c/dp) / V_c`` of the
    adjoint's smoothed volumes (0 where ``V0 = 0``)."""
    grid, mesh = _BUILD(cfg, parameter, p0, 1)[:2] if geometry is None else geometry
    ls = mesh.body
    width = ls.h / 4.0
    cells = shape._near_surface_cells(ls, grid, width)
    x, cell, area = shape._cell_samples(jnp.asarray(cells[cells >= 0]), grid, 32)
    f = functools.partial(_smoothed_volumes, cfg=cfg, parameter=parameter, grid=grid, ls=ls,
                          x=x, cell=cell, area=area, width=width)  # fmt: skip
    _v, dv = jax.jvp(f, (jnp.float64(p0),), (jnp.float64(1.0),))
    v0 = np.asarray(grid.volume)
    return v0, np.where(v0 > 0.0, np.asarray(dv) / np.where(v0 > 0.0, v0, 1.0), 0.0)


def linear_volumes(v0, r, h, form):
    """``{+1, -1: V}``, the perturbed cells ``h |r| <= LIN_MAX``, the rest at ``V0``."""
    hr = np.where(np.abs(h * r) <= LIN_MAX, h * r, 0.0)
    if form == "w":
        return {s: jnp.asarray(v0 / (1.0 - s * hr)) for s in (1, -1)}
    return {s: jnp.asarray(v0 * (1.0 + s * hr)) for s in (1, -1)}


def _pushed(state, cstate, mesh, fresh, grid):
    """``EM._carried`` with the covered particles pushed out along the normal (a Newton step
    on the level set, twice) instead of removed; any still inside are then removed."""
    x = state.x
    for _ in range(2):
        phi, g = levelset_mod.value_and_grad(mesh.body, x)
        step = jnp.where(phi < 0.0, (1e-9 - phi) / jnp.sum(g * g, axis=-1), 0.0)
        x = x + step[:, None] * g
    return _CARRIED(dataclasses.replace(state, x=x), cstate, mesh, fresh, grid)


def objective_switched(cfg, parameter, value, key, lag, restart):
    """The windowed objective of the run at ``value`` warm-started from ``restart`` (the
    state ``lag`` steps before the end)."""
    run = {**cfg, "restart_steps": lag - cfg["steps"]}
    _a, _b, diag, _r, tallies, st = EM.forward(run, parameter, value, key, False, restart=restart)
    EM._check(diag)
    scale_r = float(st["params"].fnum[0]) / (cfg["window"] * float(st["params"].dt))
    return EM.objective_value(cfg, tallies, st["static"].D, scale_r)


def main_switch(args, cfg, parameter, seed_start, p0, h):
    EM._carried = _pushed
    tag = f"_h{h:g}" if args.h else ""
    out = VG.OUT_DIR / f"splitsw_{args.gate}{tag}_s{args.seeds[0]}-{args.seeds[1]}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(line)["seed"] for line in out.read_text().splitlines()}
    for seed in range(*args.seeds):
        if seed in done:
            continue
        key = jax.random.key(seed_start + seed)
        t0 = time.time()
        row = {"gate": args.gate, "parameter": parameter, "seed": seed, "h": h}
        for lag in SWITCH_LAGS:
            switch = cfg["warmup"] + cfg["steps"] - lag
            pre = {**cfg, "warmup": switch - 1, "steps": 1}
            restart = EM.forward(pre, parameter, p0, key, False)[-1]["final"]
            covered = int(jnp.sum(restart[0].alive & levelset_mod.inside(
                EM.build(cfg, parameter, p0 + h, 1)[1].body, restart[0].x)))  # fmt: skip
            jp = objective_switched(cfg, parameter, p0 + h, key, lag, restart)
            jm = objective_switched(cfg, parameter, p0 - h, key, lag, restart)
            row[f"fd_L{lag}"] = (jp - jm) / (2 * h)
            row[f"j_L{lag}"] = [jp, jm]
            row[f"covered_L{lag}"] = covered
        row["seconds"] = time.time() - t0
        print(json.dumps(row), flush=True)
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")


def report_switch(gate):
    """The switched FD by step h (every run of the gate), per lag."""
    rows = {}
    for p in sorted(VG.OUT_DIR.glob(f"splitsw_{gate}_s*.jsonl")) + sorted(
        VG.OUT_DIR.glob(f"splitsw_{gate}_h*_s*.jsonl")
    ):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            rows.setdefault(r["h"], {})[r["seed"]] = r
    print(f"{gate}: switched FD (state at the capture's start fixed) by step h")
    for h in sorted(rows, reverse=True):
        for lag in SWITCH_LAGS:
            x = np.array([r[f"fd_L{lag}"] for r in rows[h].values()])
            cov = np.mean([r[f"covered_L{lag}"] for r in rows[h].values()])
            print(f"  h {h:5.3f} L{lag}: {x.mean():+.4f} +- {x.std(ddof=1) / len(x) ** 0.5:.4f} "
                  f"({len(x)} seeds, {cov:.0f} covered at +h)")  # fmt: skip


def objective_with(cfg, parameter, value, key, volume):
    SWAP["volume"] = volume
    try:
        return VG.objective(cfg, parameter, value, key)
    finally:
        SWAP.clear()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--seeds", type=int, nargs=2, help="first, end (exclusive)")
    ap.add_argument("--report", action="store_true", help="the switched FD by h")
    ap.add_argument("--h", type=float, default=None, help="FD step (default: the gate's first)")
    ap.add_argument("--linear", action="store_true", help="the linearised volume channel")
    ap.add_argument("--switch", action="store_true", help="the FD from the captured start")
    args = ap.parse_args(argv)
    if args.report:
        return report_switch(args.gate)
    cfg, parameter, fd_steps, seed_start, _rows = V.gate_config(args.gate)
    h = args.h or fd_steps[0]
    p0 = float(EM.nominal(cfg, parameter))
    if args.linear:
        return main_linear(args, cfg, parameter, seed_start, p0)
    if args.switch:
        return main_switch(args, cfg, parameter, seed_start, p0, h)
    EM.build = build_swapped
    vols = {s: volume_at(cfg, parameter, p0 + s * h) for s in (-1.0, 0.0, 1.0)}
    dv = np.asarray(vols[1.0] - vols[-1.0])
    print(f"{args.gate} {parameter} h {h}: {int(np.sum(dv != 0))} cells change volume, "
          f"sum dV/dp {dv.sum() / (2 * h):+.4g}", flush=True)  # fmt: skip
    out = VG.OUT_DIR / f"splitfd_{args.gate}_s{args.seeds[0]}-{args.seeds[1]}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(line)["seed"] for line in out.read_text().splitlines()}
    for seed in range(*args.seeds):
        if seed in done:
            continue
        key = jax.random.key(seed_start + seed)
        t0 = time.time()
        j = {
            "wall+": objective_with(cfg, parameter, p0 + h, key, vols[0.0]),
            "wall-": objective_with(cfg, parameter, p0 - h, key, vols[0.0]),
            "vol+": objective_with(cfg, parameter, p0, key, vols[1.0]),
            "vol-": objective_with(cfg, parameter, p0, key, vols[-1.0]),
            "tot+": objective_with(cfg, parameter, p0 + h, key, vols[1.0]),
            "tot-": objective_with(cfg, parameter, p0 - h, key, vols[-1.0]),
        }
        row = {"gate": args.gate, "parameter": parameter, "seed": seed, "h": h,
               "fd_wall": (j["wall+"] - j["wall-"]) / (2 * h),
               "fd_vol": (j["vol+"] - j["vol-"]) / (2 * h),
               "fd_tot": (j["tot+"] - j["tot-"]) / (2 * h),
               "objectives": j, "seconds": time.time() - t0}  # fmt: skip
        print(json.dumps(row), flush=True)
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")


def main_linear(args, cfg, parameter, seed_start, p0):
    v0, r = volume_pattern(cfg, parameter, p0)
    runs = {f"{form}{h:g}": linear_volumes(v0, r, h, form) for h, form in LIN_RUNS}
    for h, form in LIN_RUNS:
        n = int(np.sum((np.abs(h * r) <= LIN_MAX) & (r != 0.0)))
        print(f"{args.gate} {parameter} {form}{h:g}: {n} cells perturbed", flush=True)
    EM.build = build_swapped
    out = VG.OUT_DIR / f"splitlin_{args.gate}_s{args.seeds[0]}-{args.seeds[1]}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(line)["seed"] for line in out.read_text().splitlines()}
    for seed in range(*args.seeds):
        if seed in done:
            continue
        key = jax.random.key(seed_start + seed)
        t0 = time.time()
        row = {"gate": args.gate, "parameter": parameter, "seed": seed, "lin_max": LIN_MAX}
        for h, form in LIN_RUNS:
            name = f"{form}{h:g}"
            jp = objective_with(cfg, parameter, p0, key, runs[name][1])
            jm = objective_with(cfg, parameter, p0, key, runs[name][-1])
            row[f"fd_{name}"] = (jp - jm) / (2 * h)
            row[f"j_{name}"] = [jp, jm]
        row["seconds"] = time.time() - t0
        print(json.dumps(row), flush=True)
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
