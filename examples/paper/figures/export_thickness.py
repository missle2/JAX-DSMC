"""The thickness-penalty runs (cluster group ``paperthick``) for the paper: the final outlines
(``thickness_<tag>.csv``: x, y in metres, one closed curve) and the table rows
(``thickness_rows.tex``: weight, drag over the last 15 iterates, surface under one and two cells).

    PYTHONPATH=.:examples/mesh python3 examples/paper/figures/export_thickness.py
"""

import dataclasses
import json
from pathlib import Path

import contourpy
import jax.numpy as jnp
import numpy as np
import optimize

from jax_dsmc.mesh import levelset, skeleton

OUT = Path("docs/paper/figures/data")
RUNS = {
    "0": "paper2d_thick_w0",
    "0.3": "paper2d_thick_w0.3",
    "1": "paper2d_spec_hz_adam",
    "3": "paper2d_thick_w3",
}
LAST = 15


def main():
    rows = []
    for weight, tag in RUNS.items():
        run = Path(optimize.RESULTS) / tag
        history = json.loads((run / "history.json").read_text())
        cfg = {**optimize.default_config(), **history["config"]}
        drag = np.array([r["objective"] for r in history["rows"]])
        assert len(drag) == cfg["iterations"], tag
        grid, ls = optimize.initial_levelset(cfg)
        coef = jnp.asarray(np.load(run / f"coef_{len(drag) - 1}.npy"))
        ls = dataclasses.replace(ls, coef=coef)
        knots = levelset.knots(ls)
        x = np.asarray(knots).reshape((*coef.shape, 2))
        phi = np.asarray(levelset.value(ls, knots)).reshape(coef.shape)
        (line,) = contourpy.contour_generator(x[..., 0], x[..., 1], phi).lines(0.0)
        np.savetxt(OUT / f"thickness_{weight}.csv", line, fmt="%.4f", delimiter=",",
                   header="x,y", comments="")  # fmt: skip
        cell = float((grid.hi[0] - grid.lo[0]) / grid.n[0])
        shares = []
        for cells in (1, 2):
            settings = skeleton.SkeletonSettings(r_s=0.5 * cells * cell)
            f = skeleton.surface_fields(ls, np.asarray(grid.lo), np.asarray(grid.hi), settings)
            on = np.abs(f["phi"]) < 0.5 * f["hv"]
            shares.append(100 * float((f["s_c"][on] > 0.5).mean()))
        rows.append(f"{weight} & {drag[-LAST:].mean() / drag[0]:.3f} & "
                    f"{shares[0]:.1f} & {shares[1]:.1f}\\\\")  # fmt: skip
        print(rows[-1], "cell", cell, "x", line[:, 0].min(), line[:, 0].max(), flush=True)
    (OUT / "thickness_rows.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
