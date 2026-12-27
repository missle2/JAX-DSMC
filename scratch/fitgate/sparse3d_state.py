"""Warm states of the frozen 3-D bodies (and the 2-D disk) for sparse3d_operator.py."""

import sys

import jax
import numpy as np
from level_gate import configure
import variant_gate as gates

from examples import ensemble_mesh as em

case, scale = sys.argv[1], float(sys.argv[2])
if case.startswith("disk"):  # disk (specular M 10), diskdiff, diskM3 (the diffuse FD gates)
    gate = {"disk": "c10_spec", "diskdiff": "c10_diff", "diskM3": "c10_diff_M3_kn02"}[case]
    cfg, body = dict(gates.reference_config(gate)[0]), None
elif case == "spherediff":
    cfg, body = configure("sphere", "plane", False)
    cfg.update(acc=1.0, t_wall=273.15, a_max=96)
else:
    cfg, body = configure(case, "plane", False)
cfg.update(fnum_scale=scale, steps=1, window=1, hit_map=False, map_wall_partners=False)
state, _, diag, _, _, s = em.forward(
    cfg, "radius", em.nominal(cfg, "radius"), jax.random.key(7), False, body
)
g, m = s["grid"], s["mesh"].body
a = np.asarray(state.alive)
np.savez(
    f"scratch/fitgate/out/state_{case}_f{scale:g}.npz", x=np.asarray(state.x)[a],
    v=np.asarray(state.v)[a], lo=g.lo, hi=g.hi, n=g.n, volume=g.volume,
    coef=m.coef, blo=m.lo, bh=m.h, dt=float(s["params"].dt), nsub=int(g.n_sub),
)
print(case, scale, "alive", a.sum(), "per cell", a.sum() / np.prod(g.n), "sub", g.n_sub)
