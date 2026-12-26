"""Weight of the skeleton thickness penalty for the paper's runs, from saved DSMC bodies and
gradients: at minimum thicknesses of 1 and 2 collision cells, the penalty ``P``, the share of
the surface it flags (``S_c > 0.5``) and the weight (units of J_0) at which its filtered descent
(``F F^T``) removes the flagged surface as fast as the drag's moves it.

    PYTHONPATH=. python3 scratch/skeleton/weight.py {drag3d|drag2d} [iterate]
"""

import dataclasses
import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "examples/mesh")
import optimize as O  # noqa: E402

from jax_dsmc.mesh import levelset as L  # noqa: E402
from jax_dsmc.mesh import skeleton as K  # noqa: E402

RUNS = {
    "drag3d": ("sphere_long_kn0.5_M10_S1_ox_adam_drag_hz0_free_w300", (40, 75, 149), (0.2, 0.4)),
    "drag2d": (
        "circle_long_kn0.5_M10_S1_ox_adam_hz0_tan_sm8_free_g32_w500", (60, 120, 249), (0.5, 1.0),
    ),
}  # fmt: skip


def push(ls, g, x):
    _, d = L.value_and_grad(ls, x)
    return np.asarray(L.value(dataclasses.replace(ls, coef=jnp.asarray(g)), x) / L.safe_norm(d))


def main(name, only=None):
    tag, iterates, depths = RUNS[name]
    iterates = [int(only)] if only else iterates
    run = Path(O.RESULTS) / tag
    hist = json.loads((run / "history.json").read_text())
    cfg = dict(O.default_config(), **hist["config"])
    grid, ls0 = O.initial_levelset(cfg)
    lo, hi = np.asarray(grid.lo), np.asarray(grid.hi)
    j0 = hist["rows"][0]["objective"]
    for k in iterates:
        ls = dataclasses.replace(ls0, coef=jnp.asarray(np.load(run / f"coef_{k}.npy")))
        smooth = O.smoothing(cfg, ls, lo, hi)  # no volume projection: its sum needs ~8 GB in 3-D
        g = smooth.out(smooth.into(np.load(run / f"grad_{k}.npy").astype(float)))
        for depth in depths:
            s = K.SkeletonSettings(r_s=0.5 * depth)
            p, gp = K.penalty_and_gradient(ls, lo, hi, 1.0, s)
            gp = smooth.out(smooth.into(np.asarray(gp)))
            f = K.surface_fields(ls, lo, hi, s)
            on = np.abs(f["phi"]) < 0.5 * f["hv"]
            x = jnp.asarray(f["origin"] + f["hv"] * (np.argwhere(on) + 0.5))
            sc, ud, up = f["s_c"][on], push(ls, g, x), push(ls, gp, x)
            thin = sc > 0.5
            line = f"{name} {k:3d} J/J0 {hist['rows'][k]['objective'] / j0:.3f} t_min {depth}: P {p:.4f} flagged {thin.mean():.3f}"  # fmt: skip
            if thin.any():
                rms = [float(np.sqrt(np.mean(u[thin] ** 2))) for u in (ud, up)]
                line += (f"  weight {rms[0] / rms[1] / j0:.2f}  x {np.asarray(x)[thin, 0].min():.2f}"
                         f"..{np.asarray(x)[thin, 0].max():.2f} (body {np.asarray(x)[:, 0].min():.2f}"
                         f"..{np.asarray(x)[:, 0].max():.2f})  penalty push there {up[thin].mean() / rms[1]:+.2f}")  # fmt: skip
            print(line, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
