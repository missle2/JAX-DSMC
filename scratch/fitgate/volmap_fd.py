"""volmap against volo (2026-12-04): the adjoint's volume-route prediction on volo's own
construction (pulse_fd.volonly_sets: V(R +- h), cells a larger body empties kept at V(R)), from
the volmap increments with the hit map off / on, linear in V (volo's report) and in 1 / V (NTC's
attempt means), split into the sliver cells (V0/F < 0.05) and the rest.

    PYTHONPATH=. python3 scratch/fitgate/volmap_fd.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scratch/fitgate")
import pulse_fd as P  # noqa: E402
import variant_gate as V  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402

RES = Path("examples/mesh/results/fitgate")
gate = "c10_spec"
cfg, parameter, *_ = V.gate_config(gate)
p0 = float(EM.nominal(cfg, parameter))
vols = {k: np.asarray(v) for k, v in P.volonly_sets(cfg, parameter, p0).items()}
z = [np.load(RES / f"volmap_{gate}_s{s}.npz") for s in range(4)]
v0, dv = z[0]["v0"], z[0]["dv"]
F = v0.max()
safe = np.where(v0 > 0, v0, 1.0)
# C_c (the cell's collision effect, = -g_c V0): share = g dv
C = {t: np.mean([np.where(dv != 0, -zz[f"share_{t}"] / np.where(dv != 0, dv, 1) * v0, 0.0)
                 for zz in z], axis=0) for t in ("off", "on")}  # fmt: skip
sliv = (v0 > 0) & (v0 / F < 0.05)
rows = [json.loads(x) for p in RES.glob("volo_c10_spec_s*.jsonl") for x in open(p)]
for i in np.where(sliv & (np.abs(C["on"]) > 0))[0]:
    print(f"cell {i}: V0/F {v0[i] / F:.3f}  V(R+.05)/F {vols[0.05, 1][i] / F:.3f}  "
          f"V(R-.05)/F {vols[0.05, -1][i] / F:.3f}  V(R+.025)/F {vols[0.025, 1][i] / F:.3f}  "
          f"V(R-.025)/F {vols[0.025, -1][i] / F:.3f}  C off {C['off'][i]:+.2e} on {C['on'][i]:+.2e}")
print(f"point derivative (sum share): off {np.mean([zz['share_off'].sum() for zz in z]):+.4f}  "
      f"on {np.mean([zz['share_on'].sum() for zz in z]):+.4f}")
for h in P.VOLO_H:
    x = np.array([r[f"fd_volo_{h}"] for r in rows if f"fd_volo_{h}" in r])
    vp, vm = vols[h, 1], vols[h, -1]
    lin = np.where(v0 > 0, -(vp - vm) / (2 * h) / safe, 0.0)  # d(V0/V) ~ -dV/V0
    inv = np.where(v0 > 0, (v0 / np.where(vp > 0, vp, 1) - v0 / np.where(vm > 0, vm, 1)) / (2 * h), 0.0)
    print(f"h {h}: volo FD {x.mean():+.4f} +- {x.std(ddof=1) / len(x) ** 0.5:.4f} ({len(x)} seeds)")
    for t in ("off", "on"):
        a, b = C[t] * lin, C[t] * inv
        print(f"   {t:3s}: linear-V {a.sum():+.4f} (slivers {a[sliv].sum():+.4f})   "
              f"1/V {b.sum():+.4f} (slivers {b[sliv].sum():+.4f})")
