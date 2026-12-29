"""The paper's 2-D minimum-drag runs (cluster groups ``paperopt`` and ``paperseeds``; Mach 10,
Kn 0.5, specular walls, thickness weight 3) for the figures of section 6:

* ``p2d_<run>.csv`` (``iterate, value, mean``): J / J0 and its 9-iterate centred mean;
* ``p2d_shape_<run>.csv`` (``x, y``): the outline after the last iterate;
* ``p2d_runs.tex``: the rows of the table of repeated runs;
* ``cost.csv``: seconds per phase of a 2-D iterate (median) and of a 3-D gradient on either wall.

    PYTHONPATH=.:examples/mesh python3 examples/paper/figures/export_paper2d.py
"""

import dataclasses
import json
from pathlib import Path

import contourpy
import jax.numpy as jnp
import numpy as np
import optimize

from jax_dsmc.mesh import levelset

OUT = Path("docs/paper/figures/data")
LEVEL = Path("examples/mesh/results/fitgate/level_merged/density_f1_pool1")
RUNS = {  # name -> (tag, realisations per iterate, starting seed)
    "S1_r32": ("paper2d_thick_w3", 1, 32),
    "S1_r132": ("paper2d_spec_S1_r132", 1, 132),
    "S1_r232": ("paper2d_spec_S1_r232", 1, 232),
    "S2_r32": ("paper2d_spec_S2_r32", 2, 32),
    "S2_r132": ("paper2d_spec_S2_r132", 2, 132),
    "S4_r32": ("paper2d_spec_S4_r32", 4, 32),
    "S4_r132": ("paper2d_spec_S4_r132", 4, 132),
    "S8_r32": ("paper2d_spec_S8_r32", 8, 32),
    "band": ("paper2d_w3_spec_band_adam", 1, 32),
    # 2026-12-27: the step scaled at the surface and the penalty that leaves tips free
    "A": ("paper2d_nose_r32", 1, 32),
    "B": ("paper2d_nose_r132", 1, 132),
    "mma": ("paper2d_nose_mma", 1, 32),
}
SET = {32: "A", 132: "B", 232: "C"}
HALF = 4  # half width of the running mean
EARLY = slice(13, 28)
LATE = slice(120, 135)  # iterates every run has
PHASES = ("build", "warmup", "capture", "replay", "backward", "shape")


def outline(run, ls, last):
    coef = jnp.asarray(np.load(run / f"coef_{last}.npy"))
    ls = dataclasses.replace(ls, coef=coef)
    knots = levelset.knots(ls)
    x = np.asarray(knots).reshape((*coef.shape, 2))
    phi = np.asarray(levelset.value(ls, knots)).reshape(coef.shape)
    (line,) = contourpy.contour_generator(x[..., 0], x[..., 1], phi).lines(0.0)
    return line


def nose_width(line, behind=0.1):
    near = line[line[:, 0] < line[:, 0].min() + behind]
    return float(np.ptp(near[:, 1]))


def running(j):
    n = len(j)
    return np.array([j[max(0, i - HALF) : i + HALF + 1].mean() for i in range(n)])


def main():
    rows, ls = [], None
    for name, (tag, s, start) in RUNS.items():
        run = Path(optimize.RESULTS) / tag
        history = json.loads((run / "history.json").read_text())
        cfg = {**optimize.default_config(), **history["config"]}
        assert (cfg["seeds_per_iterate"], cfg["seed_start"]) == (s, start), tag
        assert (cfg["thickness_min"], cfg["mach"], cfg["knudsen"]) == (1.0, 10.0, 0.5), tag
        drag = np.array([r["objective"] for r in history["rows"]])
        j = drag / drag[0]
        np.savetxt(OUT / f"p2d_{name}.csv", np.c_[np.arange(len(j)), j, running(j)], fmt="%.5g",
                   delimiter=",", header="iterate,value,mean", comments="")  # fmt: skip
        if ls is None:  # every run has the same lattice
            _, ls = optimize.initial_levelset(cfg)
        line = outline(run, ls, len(j) - 1)
        np.savetxt(OUT / f"p2d_shape_{name}.csv", line, fmt="%.4f", delimiter=",",
                   header="x,y", comments="")  # fmt: skip
        width = nose_width(line)
        print(f"{name:8s} n {len(j)}  J20 {j[EARLY].mean():.3f}  J127 {j[LATE].mean():.3f}  "
              f"last15 {j[-15:].mean():.3f}  nose {width:.2f} m", flush=True)  # fmt: skip
        if name[0] == "S":  # the runs before 2026-12-27, until ``paperseeds`` is repeated
            rows.append(
                f"{s} & {SET[start]} & {j[EARLY].mean():.3f} & {j[LATE].mean():.3f} & "
                f"{width:.2f}\\\\"
            )
    (OUT / "p2d_runs.tex").write_text("\n".join(rows) + "\n")

    table = []  # the 3-D gradients start from an empty box, the 2-D iterate from a warm start
    hist = json.loads((Path(optimize.RESULTS) / RUNS["S1_r232"][0] / "history.json").read_text())
    med = [np.median([r["phase_seconds"][p] for r in hist["rows"][20:]]) for p in PHASES]
    table.append(("2-D", med, np.median([r["seconds"] for r in hist["rows"][20:]])))
    for label, stem in (("3-D specular", "sphere_flight_2560"),
                        ("3-D diffuse", "sphere_flight_diffuse_2560")):  # fmt: skip
        row = json.loads((LEVEL / f"{stem}.json").read_text())
        table.append((label, [row[f"seconds_{p}"] for p in PHASES], row["seconds"]))
    with (OUT / "cost.csv").open("w") as fh:
        fh.write("case," + ",".join(PHASES) + ",other,total\n")
        for label, parts, total in table:
            cells = [round(float(v), 1) for v in (*parts, max(total - sum(parts), 0.0), total)]
            fh.write(f"{label}," + ",".join(map(str, cells)) + "\n")
            print(label, cells, "backward share", round(parts[4] / total, 2))


if __name__ == "__main__":
    main()
