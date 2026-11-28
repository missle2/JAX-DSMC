"""The cut-volume term's dV_c/dR pattern against the forward's (2026-11-28).

The adjoint's volume term is sum_c g_c dV_c/dR with dV_c/dR from ``shape.volume_cotangent``: the
smoothed flow volume (tanh, half-width ls.h / 4) of each collision cell's samples, g_c = 0 where
the forward's V_c = 0.  Here that per-cell pattern (jvp in R) against the forward's sampled
volumes' secants at a few h, summed over classes of V0 / F."""
import functools
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
import variant_gate as V  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc import shape  # noqa: E402
from jax_dsmc.mesh import levelset as levelset_mod  # noqa: E402
from jax_dsmc.grid import num_cells  # noqa: E402

jax.config.update("jax_enable_x64", True)


def smoothed(theta, cfg, parameter, grid, ls, x, cell, area, width, n_cells):
    coef = EM._coef_of(theta, cfg, parameter, grid)
    phi = levelset_mod.value(dataclasses_replace(ls, coef), x)
    flow = 0.5 * (1.0 + jnp.tanh(phi / width))
    return jax.ops.segment_sum(area * flow, cell, num_segments=n_cells)


def dataclasses_replace(ls, coef):
    import dataclasses

    return dataclasses.replace(ls, coef=coef)


gate = sys.argv[1]
cfg, parameter, _f, _s, _r = V.gate_config(gate)
p0 = float(EM.nominal(cfg, parameter))
grid, mesh = EM.build(cfg, parameter, p0, 1)[:2]
v0 = np.asarray(grid.volume)
F = v0.max()
ls = mesh.body
width = ls.h / 4.0
cells = shape._near_surface_cells(ls, grid, width)
cells = cells[cells >= 0]
x, cell, area = shape._cell_samples(jnp.asarray(cells), grid, 32)
nc = num_cells(grid)
f = functools.partial(smoothed, cfg=cfg, parameter=parameter, grid=grid, ls=ls, x=x, cell=cell,
                      area=area, width=width, n_cells=nc)
vs, dvs = jax.jvp(f, (jnp.float64(p0),), (jnp.float64(1.0),))
vs, dvs = np.asarray(vs), np.asarray(dvs)
print(f"{gate} {parameter}: width {width:.4g}, cell F {F:.4g}, ls.h {ls.h:.4g}")
print(f"  smoothed dV/dR: all cells {dvs.sum():+.4f}, cells with V0>0 {dvs[v0 > 0].sum():+.4f}, "
      f"V0=0 cells (dropped) {dvs[v0 == 0].sum():+.4f}")
sec = {}
for h in (0.1, 0.05, 0.02):
    vp = np.asarray(EM.build(cfg, parameter, p0 + h, 1)[0].volume)
    vm = np.asarray(EM.build(cfg, parameter, p0 - h, 1)[0].volume)
    sec[h] = (vp - vm) / (2 * h)
    print(f"  secant h {h}: sum {sec[h].sum():+.4f}, over V0>0 {sec[h][v0 > 0].sum():+.4f}")
edges = [0, 1e-9, 0.05, 0.2, 0.5, 0.9, 0.999, 1.01]
print(f"  {'V0/F class':>14s} {'n':>4s} {'smoothed':>9s} " + " ".join(f"{'sec' + str(h):>9s}" for h in sec))
for a, b in zip(edges[:-1], edges[1:]):
    m = (v0 / F >= a) & (v0 / F < b) & ((dvs != 0) | (sec[0.1] != 0))
    if a == 0:
        m = (v0 == 0) & ((np.abs(dvs) > 1e-12) | (sec[0.1] != 0))
    print(f"  [{a:.3g},{b:.3g}) {m.sum():4d} {dvs[m].sum():+9.4f} " + " ".join(f"{sec[h][m].sum():+9.4f}" for h in sec))
np.savez("scratch/fitgate/out_cutvol_pattern.npz", v0=v0, dvs=dvs, **{f"sec{h}": s for h, s in sec.items()})
