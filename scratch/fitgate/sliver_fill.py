"""The sparse-cell zero in the other tangent slivers (2026-12-10, after volmap): with the hit map
the nose slivers' collision effect per particle matches their neighbours'; the side / rear
slivers still read ~0.  Per sliver cell (V0/F < 0.05), the volume-term share it would carry if
its collision effect per particle-step equalled the mean of its face neighbours' (hit map on),
for the radius and the cos 2 theta controls (dV_c/dtheta from the smoothed volumes' jvp).

    PYTHONPATH=. bash ../run_locked.sh cpu python3 scratch/fitgate/sliver_fill.py
"""
import sys

import numpy as np

sys.path.insert(0, "scratch/fitgate")
import variant_gate as V  # noqa: E402
import volmap as VM  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc import grid as grid_mod  # noqa: E402

RES = "examples/mesh/results/fitgate"
FD = {"radius": 0.5346, "mode2": -0.8909}
cfg, _p, *_ = V.gate_config("c10_spec")
p0 = float(EM.nominal(cfg, "radius"))
grid, mesh = EM.build(cfg, "radius", p0, 1)[:2]
z = [np.load(f"{RES}/volmap_c10_spec_s{s}.npz") for s in range(4)]
v0, dvr, st = z[0]["v0"], z[0]["dv"], int(z[0]["steps"])
F = v0.max()
alive = np.mean([zz["alive"] for zz in z], 0) / st
C = {t: np.mean([np.where(dvr != 0, -zz[f"share_{t}"] / np.where(dvr != 0, dvr, 1) * v0, 0)
                 for zz in z], 0) for t in ("off", "on")}  # fmt: skip
cfg2, p2, *_ = V.gate_config("c10_spec_m2")
grid2, mesh2 = EM.build(cfg2, p2, float(EM.nominal(cfg2, p2)), 1)[:2]
dvm = VM.dvdr(cfg2, p2, grid2, mesh2)
nc = grid_mod.num_cells(grid)
cent = np.asarray(grid_mod.cell_centers(grid))
dx = (np.asarray(grid.hi) - np.asarray(grid.lo)) / np.asarray(grid.n)
sliv = np.where((v0[:nc] > 0) & (v0[:nc] / F < 0.05))[0]
tot = {"radius": 0.0, "mode2": 0.0}
print("cell  x/dx  y/dx  V0/F  n/step  C/particle-step: on  neighbours  | added share radius  mode2")
for i in sliv:
    d = np.abs(cent[:nc] - cent[i]) / dx
    nb = np.where((np.abs(d.sum(1) - 1) < 1e-6) & (v0[:nc] / F > 0.1) & (alive[:nc] > 0))[0]
    per_nb = np.mean(C["on"][nb] / alive[nb]) if nb.size else 0.0
    c_fill = per_nb * alive[i]
    add = {}
    for ctl, dv in (("radius", dvr), ("mode2", dvm)):
        add[ctl] = -(c_fill - C["on"][i]) / v0[i] * dv[i]
        tot[ctl] += add[ctl]
    print(f"{i:4d} {cent[i, 0] / dx[0]:6.1f} {cent[i, 1] / dx[1]:5.1f} {v0[i] / F:5.3f} "
          f"{alive[i]:6.2f}  {C['on'][i] / max(alive[i], 1e-9) / st * 1e8:+8.3f}  "
          f"{per_nb / st * 1e8:+8.3f}   | {add['radius']:+.4f} {add['mode2']:+.4f}")
for ctl in tot:
    print(f"{ctl}: added {tot[ctl]:+.4f} = {tot[ctl] / abs(FD[ctl]):+.4f} of |switched FD|")
