"""The thickness-penalty runs (cluster group ``paperthick``): per run the drag over the last 15
iterates, the body's pieces and the share of its surface thinner than one and two collision cells
(``S_c > 0.5``), at the last iterate.

    PYTHONPATH=. python3 scratch/skeleton/thick_report.py [tag ...]
"""

import dataclasses
import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from scipy import ndimage

sys.path.insert(0, "examples/mesh")
import optimize as O  # noqa: E402

from jax_dsmc.mesh import levelset as L  # noqa: E402
from jax_dsmc.mesh import skeleton as K  # noqa: E402

TAGS = ("paper2d_thick_w0", "paper2d_thick_w0.3", "paper2d_spec_hz_adam", "paper2d_thick_w3",
        "paper2d_thick_w1_t0.5")  # fmt: skip
LAST = 15


def main(tags):
    for tag in tags:
        run = Path(O.RESULTS) / tag
        if not (run / "history.json").exists():
            print(f"{tag}: missing")
            continue
        hist = json.loads((run / "history.json").read_text())
        rows, cfg = hist["rows"], dict(O.default_config(), **hist["config"])
        drag = np.array([r["objective"] for r in rows])  # without the penalty
        grid, ls = O.initial_levelset(cfg)
        ls = dataclasses.replace(ls, coef=jnp.asarray(np.load(run / f"coef_{len(rows) - 1}.npy")))
        cell = float((grid.hi[0] - grid.lo[0]) / grid.n[0])
        phi = np.asarray(L.value(ls, L.knots(ls))).reshape(ls.coef.shape)
        line = f"{tag:24s} {len(rows):3d} it  D/D0 {drag[-LAST:].mean() / drag[0]:.4f}"
        line += f"  pieces {ndimage.label(phi < 0)[1]}"
        for cells in (1, 2):
            f = K.surface_fields(ls, np.asarray(grid.lo), np.asarray(grid.hi),
                                 K.SkeletonSettings(r_s=0.5 * cells * cell))  # fmt: skip
            on = np.abs(f["phi"]) < 0.5 * f["hv"]
            line += f"  thinner than {cells} cell(s) {(f['s_c'][on] > 0.5).mean():.3f}"
        print(line, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or TAGS)
