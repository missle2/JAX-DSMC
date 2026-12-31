"""Tables of the slab-gas study: bias and spread of the gradients per formulation.

python3 -m examples.interp.memory_study PER SEEDS [name ...]   (cells of PER particles)
"""

from __future__ import annotations

import sys
import time

import numpy as np

from examples.interp import memory_sweep as ms
from examples.interp import memory_toy as toy

O = ms.Options
R = O(keep=0.0)
W = O(keep=0.0, wall_draws=8)
CASES = {
    "main": O(),
    "reset": R,
    "own_loss": O(own_loss=True),
    "own+reset": O(own_loss=True, keep=0.0),
    "wall": O(wall_draws=8),
    "reset+wall": W,
    "quad": W._replace(top=2),
    "relax.1": W._replace(relax=0.1),
    "grid": W._replace(relax=1.0),
    "ema.8": W._replace(gamma=0.8, top=0),
    "ema.95": W._replace(gamma=0.95, top=0),
    "mem.8+lin": W._replace(gamma=0.8, top=1),
    "mem.9+lin": W._replace(gamma=0.9, top=1),
    "mem.95+lin": W._replace(gamma=0.95, top=1),
    "mem.95+lin+pred": W._replace(gamma=0.95, top=1, predict=True),
    "cub.9+lin": W._replace(gamma=0.9, top=1, memory_poly="cubic"),
    "cub.95+lin": W._replace(gamma=0.95, top=1, memory_poly="cubic"),
    "qrt.95+lin": W._replace(gamma=0.95, top=1, memory_poly="quartv"),
    "cub.95+mean": W._replace(gamma=0.95, top=0, memory_poly="cubic"),
    "couple1": W._replace(couple=1.0),
    "couple10": W._replace(couple=10.0),
    "couple100": W._replace(couple=100.0),
    "couple10 cubic": W._replace(couple=10.0, poly="cubic"),
    "ema.9+couple": W._replace(gamma=0.9, top=2, couple=10.0),
    "pool8": W._replace(pool=8),
    "pool8cub": W._replace(pool=8, poly="cubic"),
}
NAMES = ("nu", "t_left", "dens", "drift", "heat", "skew")


def line(name, out, exact, extra=""):
    cells = []
    for g in NAMES:
        a, e = out[g], exact[g]
        se = a.std(ddof=1) / np.sqrt(a.size)
        cells.append(f"{a.mean() - e:+.4f}({se:.4f}) {a.std(ddof=1):.3f}")
    print(f"{name:16s} " + " | ".join(cells) + " " + extra, flush=True)


def main():
    per, seeds = int(sys.argv[1]), int(sys.argv[2])
    names = sys.argv[3:] or list(CASES)
    m = toy.Model()
    exact = toy.exact(m)
    nodes = toy.velocity_grid(toy.Grid())
    print("exact", {k: round(exact["grad"][k], 4) for k in NAMES}, "bias(se) sd", flush=True)
    hist = ms.forward(m, per, seeds, key=7)
    line("exact values", ms.oracle(m, per, seeds, hist, exact, nodes), exact["grad"])
    for name in names:
        t = time.time()
        s = ms.Sweep(m, per, seeds, hist, CASES[name], exact)
        out = s.run(every=99, nodes=nodes)
        err = " ".join(f"{k}:{a:.3f}/{b:.3f}" for k, (a, b, _) in sorted(s.err.items()))
        line(name, out, exact["grad"], f"rms carried/field {err} t={time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
