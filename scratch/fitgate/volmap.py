"""Where the hit map moves the cut-volume term (2026-12-04, after wallframe).

The wallframe hw rows move c10_spec's volume term from -0.0764 to -0.0912 (paired), against the
volume-only FD (volo) -0.0874 +- 0.0041 at h 0.05 that the backward without the map matched.  Per
seed, one forward and two backwards (cfg ``hit_map`` off / on, the same key), and per collision
cell the term's share ``g_c dV_c/dR`` (``g_c = shape.volume_weights``, ``dV_c/dR`` the jvp of
the smoothed cut volumes, scratch/fitgate/cutvol_pattern.py), binned by

* the cut fraction ``V0 / F`` (sliver cells: most approaching nodes leave the fit),
* the mapped fraction: approaching recorded states in the hit region over approaching ones,
* the approaching recorded states per step left in the fit (approaching minus mapped).

    PYTHONPATH=. bash ../run_locked.sh gpu python3 scratch/fitgate/volmap.py --seeds 0 2

Rows to examples/mesh/results/fitgate/volmap_<gate>_s<seed>.npz; the bin tables to stdout.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
import variant_gate as V  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc import ensemble_backward, ensemble_device, grid as grid_mod, shape  # noqa: E402
from jax_dsmc.mesh import levelset as levelset_mod  # noqa: E402

jax.config.update("jax_enable_x64", True)
OUT = Path("examples/mesh/results/fitgate")
CAP = {}
_VOLUME_TERM = EM._volume_term
_HIT_MAP = EM._hit_map


def grab_volume(dev, rec, grid, mesh):
    CAP["g"] = np.asarray(shape.volume_weights(dev.cell_collision, grid))
    return _VOLUME_TERM(dev, rec, grid, mesh)


def _step_counts(xs, grid, dt):
    """Per collision cell of one captured step: alive, approaching, mapped states."""
    x, v, alive, normal, dist = xs
    n_cells = grid.volume.shape[0]
    cell = grid_mod.collision_cell(x, grid)
    ok = alive & (cell >= 0) & (cell < n_cells)
    c = jnp.where(ok, cell, 0)
    un = jnp.sum(v * normal, axis=-1)
    near = jnp.any(normal != 0.0, axis=-1)
    appr = ok & near & (un < 0.0)
    mapped = ok & ensemble_device.hit_region(v, normal, dist, dt)
    z = jnp.zeros(n_cells)
    return jnp.stack([z.at[c].add(m.astype(jnp.float64)) for m in (ok, appr, mapped)])


def grab_hit_map(cfg, rec, grid, sided, tally_cot, steps, first, dt, wall, mass, dim):
    hm = _HIT_MAP(cfg, rec, grid, sided, tally_cot, steps, first, dt, wall, mass, dim)
    normals = shape.local_normals(rec, grid, *sided)
    body = functools.partial(_step_counts, grid=grid, dt=float(dt))
    counts = jax.lax.map(body, (rec.x, rec.v, rec.alive, normals, hm.dist))
    CAP["counts"] = np.asarray(jnp.sum(counts, axis=0))  # (3, C): alive, appr, mapped
    CAP["steps"] = int(rec.x.shape[0])
    return hm


def smoothed(theta, cfg, parameter, grid, ls, x, cell, area, width, n_cells):
    coef = EM._coef_of(theta, cfg, parameter, grid)
    phi = levelset_mod.value(dataclasses.replace(ls, coef=coef), x)
    flow = 0.5 * (1.0 + jnp.tanh(phi / width))
    return jax.ops.segment_sum(area * flow, cell, num_segments=n_cells)


def dvdr(cfg, parameter, grid, mesh):
    """``f64[C]``: the smoothed cut volumes' derivative in the control (the term's dV_c/dR)."""
    p0 = float(EM.nominal(cfg, parameter))
    ls = mesh.body
    width = ls.h / 4.0
    cells = shape._near_surface_cells(ls, grid, width)
    cells = cells[cells >= 0]
    x, cell, area = shape._cell_samples(jnp.asarray(cells), grid, 32)
    f = functools.partial(smoothed, cfg=cfg, parameter=parameter, grid=grid, ls=ls, x=x,
                          cell=cell, area=area, width=width,
                          n_cells=grid.volume.shape[0])  # fmt: skip
    _v, dv = jax.jvp(f, (jnp.float64(p0),), (jnp.float64(1.0),))
    return np.asarray(dv)


def table(title, key, edges, share, fmt="{:.3g}"):
    print(f"  by {title}")
    print(f"    {'bin':>17s} {'cells':>6s} {'off':>9s} {'on':>9s} {'on-off':>9s}")
    for a, b in zip(edges[:-1], edges[1:]):
        m = (key >= a) & (key < b)
        if not m.any():
            continue
        off, on = share["off"][m].sum(), share["on"][m].sum()
        lab = f"[{fmt.format(a)},{fmt.format(b)})"
        print(f"    {lab:>17s} {m.sum():6d} {off:+9.4f} {on:+9.4f} {on - off:+9.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", default="c10_spec")
    ap.add_argument("--seeds", type=int, nargs=2, default=(0, 1))
    ap.add_argument("--smoke", action="store_true", help="plumbing only (variant_gate's)")
    args = ap.parse_args(argv)
    cfg, parameter, _steps, seed_start, _rows = V.gate_config(args.gate)
    cfg = {k: v for k, v in cfg.items() if k not in ("frame_set", "no_fd")}
    name = args.gate
    if args.smoke:
        cfg = {**cfg, "fnum_scale": 16.0 * cfg["fnum_scale"], "warmup": 150, "steps": 40,
               "window": 20}  # fmt: skip
        name = f"{args.gate}_smoke"
    if not cfg.get("backward_normals", False):
        raise ValueError("the hit map needs backward_normals")
    value = float(EM.nominal(cfg, parameter))
    grid, mesh = EM.build(cfg, parameter, value, 1)[:2]
    v0 = np.asarray(grid.volume)
    full = v0.max()
    dv = dvdr(cfg, parameter, grid, mesh)
    EM._volume_term = grab_volume
    EM._hit_map = grab_hit_map
    EM.forward = functools.partial(V.cached_forward, EM.forward)
    ensemble_backward.configure("virtual", 4, 8, "staged", V.BASES["base"])
    OUT.mkdir(parents=True, exist_ok=True)
    for seed in range(*args.seeds):
        if (OUT / f"volmap_{name}_s{seed}.npz").exists():
            continue
        key = jax.random.key(seed_start + seed)
        share, total = {}, {}
        for tag, on in (("on", True), ("off", False)):  # "on" first: its counts
            t0 = time.time()
            CAP.pop("g", None)
            _t, _info, s = EM.shape_terms({**cfg, "hit_map": on}, key, None, parameter, 32,
                                          cfg.get("timing_band", 10.0), ("cell_pool_plane",))  # fmt: skip
            pick = EM.control_gradient(cfg, parameter, s["grid"], s["volume"])
            share[tag] = CAP["g"] * dv
            total[tag] = pick
            print(f"seed {seed} hit_map {tag}: volume {pick:+.5f}, per-cell sum "
                  f"{share[tag].sum():+.5f} ({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
        alive, appr, mapped = CAP["counts"]
        frac = np.where(appr > 0, mapped / np.maximum(appr, 1.0), 0.0)
        left = (appr - mapped) / CAP["steps"]
        np.savez(OUT / f"volmap_{name}_s{seed}.npz", v0=v0, dv=dv,
                 share_on=share["on"], share_off=share["off"], alive=alive, appr=appr,
                 mapped=mapped, steps=CAP["steps"], total_on=total["on"],
                 total_off=total["off"])  # fmt: skip
        touched = (dv != 0) & (v0 > 0)
        print(f"seed {seed}: on-off {total['on'] - total['off']:+.5f} over {touched.sum()} cells")
        sub = {k: x[touched] for k, x in share.items()}
        table("cut fraction V0/F", (v0 / full)[touched],
              [0, 0.05, 0.1, 0.2, 0.4, 0.7, 0.999, 1.01], sub)  # fmt: skip
        table("mapped fraction of approaching states", frac[touched],
              [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.01], sub)  # fmt: skip
        table("approaching states left in the fit / step", left[touched],
              [0, 1, 2, 4, 8, 16, 1e9], sub)  # fmt: skip
        d = share["on"] - share["off"]
        top = np.argsort(-np.abs(d))[:12]
        print("  top cells: idx V0/F dv g_off g_on mapped_frac left/step")
        for i in top:
            g_off = share["off"][i] / dv[i] if dv[i] else 0.0
            g_on = share["on"][i] / dv[i] if dv[i] else 0.0
            print(f"    {i:6d} {v0[i] / full:6.3f} {dv[i]:+9.4f} {g_off:+9.4f} {g_on:+9.4f} "
                  f"{frac[i]:5.2f} {left[i]:6.2f}")  # fmt: skip


if __name__ == "__main__":
    main()
