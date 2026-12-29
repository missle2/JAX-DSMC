"""The skeleton measure's response to plates and wedges, with the published constants and with
those that leave tips free (``skeleton.settings``), for the thickness figure of section 6:

* ``skel_plate.csv`` (``t, published, free``): largest ``S_c`` on the faces of a plate of
  thickness ``t`` (in units of the limit), away from its ends;
* ``skel_wedge.csv`` (``angle, published, free``): largest ``S_c`` on the front half of a wedge.

    PYTHONPATH=. python3 examples/paper/figures/export_free_tips.py
"""

from functools import partial
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from jax_dsmc.mesh import levelset as L
from jax_dsmc.mesh import skeleton as K

OUT = Path("docs/paper/figures/data")
LO, HI, H = np.array([-5.0, -4.0]), np.array([5.0, 4.0]), 0.0625
SETTINGS = (K.settings(0.5), K.settings(0.5, 20.0))  # the limit is 1


def largest(values, region):
    """Largest ``S_c`` on the surface of the body ``values(x, y) < 0`` where ``region(x, y)``."""
    origin, shape = L.grid_for_box(LO, HI, H)
    template = L.LevelSet(coef=jnp.zeros(shape), lo=jnp.asarray(origin), h=H)
    x, y = np.asarray(L.knots(template)).T
    body = L.from_values(values(x, y).reshape(shape), origin, H)
    out = []
    for s in SETTINGS:
        f = K.surface_fields(body, LO, HI, s)
        x, y = K._centres(f["origin"], f["counts"], f["hv"]).T.reshape(2, *f["counts"])
        out.append(f["s_c"][(np.abs(f["phi"]) < H / 2) & region(x, y)].max())
    return out


def plate(t):
    return largest(lambda x, y: np.maximum(np.abs(x) - 4, np.abs(y) - t / 2),
                   lambda x, _: np.abs(x) < 2)  # fmt: skip


def wedge_values(x, y, a, reach):
    return np.maximum(np.abs(y) * np.cos(a) - (x + 3) * np.sin(a), x + 3 - reach)


def wedge(degrees):
    a, reach = np.radians(degrees), min(6.0, 2.5 / np.tan(np.radians(degrees)))
    side = partial(wedge_values, a=a, reach=reach)
    return largest(side, lambda x, _: x + 3 < reach / 2)


def main():
    for name, key, fn, values in (
        ("plate", "t", plate, (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5)),
        ("wedge", "angle", wedge, (10, 12.5, 15, 20, 25, 30, 40, 50)),
    ):
        rows = [(v, *fn(v)) for v in values]
        np.savetxt(OUT / f"skel_{name}.csv", rows, fmt="%.4g", delimiter=",",
                   header=f"{key},published,free", comments="")  # fmt: skip
        for r in rows:
            print(name, *(f"{q:.3f}" for q in r), flush=True)


if __name__ == "__main__":
    main()
