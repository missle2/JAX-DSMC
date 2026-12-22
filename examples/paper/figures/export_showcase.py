"""Data of the two 3-D showcase figures: per run ``show_<name>.csv`` (``iterate, drag, mean,
lift, liftmean, volume``: drag over the first iterate's, the lift over its floor, 15-iterate
running means), ``show_<name>_<k>.csv`` (``x, y`` of the body's section z = 0 at iterate k,
loops separated by nan) and ``show_<name>_iso.png`` / ``_top.png`` (ray-marched renderings).

    PYTHONPATH=.:scratch/sph3d:examples/mesh python3 examples/paper/figures/export_showcase.py
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import shape3d as S

REPO = Path(__file__).resolve().parents[3]
RUNS = {
    "drag": ("sphere_long_kn0.5_M10_S1_ox_adam_drag_hz0_free_w300", (0, 25, 50, 150)),
    "lift": ("dlhp_a20_pen_f2", (0, 25, 60, 120)),
}
WINDOW = [(-4.0, 4.0), (-2.0, 2.0), (-2.0, 2.0)]
ISO, UP = (-0.506, 0.469, 0.723), (0.0, 1.0, 0.0)
BODY = mpl.colors.LinearSegmentedColormap.from_list("body", ["#0d2f5c", "#2a78d6", "#dbe9fa"])
RUNNING = 15


def running(x):
    c = np.cumsum(np.r_[0.0, x])
    n = np.arange(1, len(x) + 1)
    first = np.maximum(n - RUNNING, 0)
    return (c[n] - c[first]) / (n - first)


def section(phi, grid):
    k = phi.shape[2] // 2
    x, y = (grid.lo[a] + grid.h * np.arange(grid.n[a]) for a in (0, 1))
    fig, ax = plt.subplots()
    loops = ax.contour(x, y, phi[:, :, k].T, levels=[0.0]).allsegs[0]
    plt.close(fig)
    return np.concatenate([np.r_[p, [[np.nan, np.nan]]] for p in loops])


def image(path, phi, grid, half, eye, up):
    shade = S.render(phi, grid.lo, grid.h, np.zeros(3), half, eye, up, pixel=0.0125)
    rgba = BODY(np.nan_to_num(shade))
    rgba[..., 3] = np.isfinite(shade)
    plt.imsave(path, rgba)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPO / "docs/paper/figures/data")
    out = ap.parse_args().out
    for name, (tag, iterates) in RUNS.items():
        run = REPO / "examples/mesh/results/optimize" / tag
        hist = json.loads((run / "history.json").read_text())
        table = hist["rows"]
        drag = np.array([r.get("drag", r["objective"]) for r in table])
        lift = np.array([r.get("lift", 0.0) / r.get("lift_target", 1.0) for r in table])
        volume = np.array([r["area"] for r in table]) / hist["config"].get("area_ref", 0.0) if (
            hist["config"].get("area_ref")) else np.array([r["area"] / table[0]["area"] for r in table])  # fmt: skip
        with (out / f"show_{name}.csv").open("w", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(["iterate", "drag", "mean", "lift", "liftmean", "volume"])
            w.writerows(np.stack([np.arange(len(drag)), drag / drag[0], running(drag) / drag[0],
                                  lift, running(lift), volume], 1))  # fmt: skip
        _, ls0 = S.O.initial_levelset(dict(S.O.default_config(), **hist["config"]))
        grid = S.PhiGrid(ls0, WINDOW, spacing=0.04)
        for k in iterates:
            phi = grid.phi(np.load(run / f"coef_{k}.npy"))
            np.savetxt(out / f"show_{name}_{k}.csv", section(phi, grid), delimiter=",",
                       header="x,y", comments="")  # fmt: skip
        print(name, S.body_stats(phi, grid.lo, grid.h), "drag", running(drag)[-1] / drag[0],
              "lift", running(lift)[-1], "volume", volume[-1])  # fmt: skip
        image(out / f"show_{name}_iso.png", phi, grid, (2.8, 1.3), ISO, UP)
        image(out / f"show_{name}_top.png", phi, grid, (2.8, 1.3), (0, 1, 0), (0, 0, -1))


if __name__ == "__main__":
    main()
