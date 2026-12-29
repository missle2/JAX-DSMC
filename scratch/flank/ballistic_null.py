"""Elastic pair followed by a possible diffuse hit on y=0. No DSMC steps.
PYTHONPATH=. JAX_PLATFORMS=cpu python scratch/flank/ballistic_null.py
"""

import jax
import jax.numpy as jnp
import numpy as np

from jax_dsmc import ensemble_device as ed
from jax_dsmc.boundary import WallParams
from jax_dsmc.ensemble_backward import CELL_BASIS
from jax_dsmc.mesh import flight
from jax_dsmc.mesh import levelset as ls


def pair(dt, terminal, project):
    # Shape-independent test: add terminal times (terminal momentum + wall
    # impulse) to unit drag. The change cancels in every elastic bracket.
    lo, hi = -jnp.ones(2), jnp.ones(2)
    origin, shape = ls.grid_for_box(lo, hi, 0.1)
    body = ls.from_values(np.indices(shape)[1] * 0.1 + origin[1], origin, 0.1, n_sample=16)
    # The pre-collision velocities are parallel to the wall. Rotate the
    # relative velocity from the x-z plane to y. The lower ray hits at t = 0.2.
    v = jnp.array([[1.3, 0.0, 0.4], [0.7, 0.0, -0.4], [1.0, 0.5, 0.0], [1.0, -0.5, 0.0]])
    vx = v[:2, 0]
    values = terminal * vx
    # All nodes are ballistic misses. Infer the smooth x-momentum component
    # there, allowing an arbitrary intercept. No terminal label in the fit.
    centered = vx - vx.mean()
    subtract = (centered @ values) / (centered @ centered) if project else 0.0
    weight = 1 + terminal - subtract
    cot = jnp.zeros((12, 3, 2)).at[:-1, 0, 0].set(weight)
    surf = flight.Surface(body, ls.free_path(body), lo, hi, dt, cot, 1.0, 0.0, 0.7, 0.5)
    wall = WallParams.uniform(2, 273.0, acc=1.0, n_models=1)
    x = jnp.tile(jnp.array([0.0, 0.1]), (4, 1))
    normal = jnp.tile(jnp.array([0.0, 1.0, 0.0]), (4, 1))
    table = (
        x[None, :2],
        v[None, :2],
        jnp.ones((1, 2), bool),
        (values - subtract * vx)[None],
    )
    scale = jnp.ones(5)
    field = ed._field(table, scale, CELL_BASIS, None, reference=flight.Index(0).bind(surf))
    hit = ed.HitMap(None, cot[0, :, 0], dt, wall, 1.0, None, surf)
    result = ed.mapped_query(
        field,
        jnp.zeros(4, int),
        x,
        v,
        normal,
        scale,
        32,
        CELL_BASIS,
        4096,
        None,
        None,
        hit,
        jax.random.key(0),
    )
    result += subtract * v[:, 0]
    return float(result[2:].sum() - result[:2].sum())


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    plain = pair(0.08, 0, False)
    shifted = pair(0.08, 1, False)
    restored = pair(0.08, 1, True)
    print(
        "elastic bracket: exact 1, drag",
        plain,
        "drag + conserved momentum",
        shifted,
        "after subtracting conserved part",
        restored,
    )
    np.testing.assert_allclose([plain, restored], [1, 1], atol=1e-9)
