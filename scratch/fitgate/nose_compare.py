"""How much of the drag derivative comes from particles that bounce and hit the body again, on
different bodies?  Collisionless Mach 10 rays (specular): central difference minus the impulse at
fixed incoming states, d ln J, for the front of each body.

    bash ../run_locked.sh gpu env PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/nose_compare.py
"""

import dataclasses
import sys

import jax
import jax.numpy as jnp
import level_beam as B
import nose_reach as N
import numpy as np
from level_gate import directions

from jax_dsmc.mesh import flight
from jax_dsmc.mesh import levelset as ls

RUNS = "examples/mesh/results/optimize"
BODIES = {
    "gate drag body": None,
    "lift floor f2": f"{RUNS}/dlhp_a20_pen_f2/coef_120.npy",
    "lift floor f4": f"{RUNS}/dlhp_a20_pen_f4/coef_120.npy",
}
STEP_H, BATCHES, RAYS = 0.005, 8, 16384


def load(path):
    if path is None:
        return B.body_of("drag")
    origin, _ = ls.grid_for_box([-5.0, -2.0, -2.0], [5.0, 2.0, 2.0], 0.1)
    return ls.LevelSet(jnp.asarray(np.load(path)), jnp.asarray(origin), 0.1, n_sample=16)


def tip(body):
    x = np.asarray(ls.knots(body)).reshape(-1, 3)
    p = x[np.asarray(body.coef).ravel() < 0.05]
    return p[p[:, 0] <= p[:, 0].min() + 0.15].mean(0)


def main():
    for name in sys.argv[1:] or BODIES:
        body = load(BODIES[name])
        front = tip(body)
        long = dataclasses.replace(body, n_sample=32, grazing=0.01)
        body = dataclasses.replace(body, grazing=0.01)
        cot = jnp.zeros((4, 3, 2)).at[:, 0, 0].set(1.0)
        box = jnp.full(3, 50.0)
        near = (flight.Surface(long, ls.free_path(long), -box, box, 1.0, cot, 1.0, 1.0, 1.6),)
        for width in (0.5, 1.5):
            B.CENTRE, B.DISC, B.BACK = jnp.asarray(front), width, 0.6
            rows = []
            for b in range(BATCHES):
                x, d, sp = B.rays(jax.random.key(5000 + b), RAYS)
                pay = N.trace(body.coef, body, x, d, sp, (), False)[0]
                ends = {}
                for k in ("expand", "stretch"):
                    w = directions(body)[k]
                    p, m = (N.trace(body.coef + e * w, body, x, d, sp, (), False)[0].sum()
                            for e in (STEP_H, -STEP_H))  # fmt: skip
                    own, ahead = N.slope(body.coef, w, body, x, d, sp, near, 6)
                    ends[k] = (float(p - m) / (2 * STEP_H), float(own.sum()), float(ahead.sum()))
                rows.append([float(pay.sum()), *ends["expand"], *ends["stretch"]])
            q = np.array(rows)
            q[:, 1:] /= q[:, :1].mean()
            text = []
            for j, k in ((1, "expand"), (4, "stretch")):
                c = q[:, j] - q[:, j + 1]
                text.append(f"{k} FD {q[:, j].mean():+.2f} impulse {q[:, j + 1].mean():+.2f} "
                            f"carried {c.mean():+.3f}+-{c.std(ddof=1) / len(c) ** 0.5:.3f} "
                            f"next hit {q[:, j + 2].mean():+.3f}")  # fmt: skip
            print(f"{name:15s} tip {front.round(2)} disc {width}: " + " | ".join(text), flush=True)


if __name__ == "__main__":
    main()
