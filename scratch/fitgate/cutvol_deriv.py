"""dV/dR at p0 (central, tiny step) per cut cell, relative to V0 (2026-11-28)."""
import sys

import jax
import numpy as np

sys.path.insert(0, "scratch/fitgate")
import variant_gate as V  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402

jax.config.update("jax_enable_x64", True)
gate = sys.argv[1]
cfg, parameter, _f, _s, _r = V.gate_config(gate)
p0 = float(EM.nominal(cfg, parameter))
for d in (1e-3, 1e-4):
    vp = np.asarray(EM.build(cfg, parameter, p0 + d, 1)[0].volume)
    vm = np.asarray(EM.build(cfg, parameter, p0 - d, 1)[0].volume)
    v0 = np.asarray(EM.build(cfg, parameter, p0, 1)[0].volume)
    dv = (vp - vm) / (2 * d)
    m = (v0 > 0) & (dv != 0)
    r = dv[m] / v0[m]
    print(f"d {d}: {m.sum()} cells, sum dV/dp {dv.sum():+.5f}, dV/V min {r.min():+.2f} "
          f"max {r.max():+.2f}; V0/F of the worst {v0[m][np.argmin(r)] / v0.max():.4f}; "
          f"cells V0=0 with dV!=0: {int(((v0 == 0) & (dv != 0)).sum())}")
    print("   sorted dV/V:", np.sort(r)[:12].round(2))
