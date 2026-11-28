"""Cut-cell volumes of a gate at p0 and p0 +- h: tiny cells, dV/V, sign changes (2026-11-28)."""
import sys

import jax
import numpy as np

sys.path.insert(0, "scratch/fitgate")
import variant_gate as V  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402

jax.config.update("jax_enable_x64", True)
gate = sys.argv[1]
cfg, parameter, fd_steps, _s, _r = V.gate_config(gate)
h = fd_steps[0]
p0 = float(EM.nominal(cfg, parameter))
vols = {s: np.asarray(EM.build(cfg, parameter, p0 + s * h, 1)[0].volume) for s in (-1, 0, 1)}
full = np.max(vols[0])
ch = np.nonzero((vols[1] != vols[0]) | (vols[-1] != vols[0]))[0]
print(gate, parameter, "h", h, "full cell volume", full, "changed", len(ch))
for c in ch[np.argsort(vols[0][ch])]:
    m, z, p = (vols[s][c] / full for s in (-1, 0, 1))
    curv = (p + m - 2 * z) / max(z, 1e-12)
    print(f"  cell {c:6d}  V-/F {m:.4f}  V0/F {z:.4f}  V+/F {p:.4f}  dV/V {(p - m) / 2 / max(z, 1e-12):+.3f}"
          f"  d2V/V {curv:+.3f}  1/V curvature {(1/p if p else np.inf) + (1/m if m else np.inf) - 2/z if z else np.nan:+.3g}")
