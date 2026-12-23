"""Where on the 3-D gate bodies the adjoint's directional derivatives come from: contributions by
streamwise slab, for the low-density and the dense gradients."""

import json
from pathlib import Path

import numpy as np

ROOT = Path("examples/mesh/results/fitgate/level")
ORIGIN, H = np.array([-5.0, -2.0, -2.0]), 0.1

with np.load("scratch/fitgate/level_bodies.npz") as d:
    bodies = {k: d[k] for k in ("sphere", "drag", "ldfl")}
    print(str(d["config"])[:600])
for case, coef in bodies.items():
    # the spline lattice may carry margin knots: centre the grid on the box
    n = np.array(coef.shape)
    lo = -0.5 * (n - 1) * H
    x = np.stack(np.meshgrid(*[lo[a] + H * np.arange(n[a]) for a in range(3)], indexing="ij"), -1)
    inside = coef < 0
    span = [(x[..., a][inside].min(), x[..., a][inside].max()) for a in range(3)]
    thick = inside.sum(axis=(1, 2)) * H * H
    print(case, coef.shape, "extent", np.round(span, 2), "volume", round(inside.sum() * H**3, 3))
    w = {
        "expand": -np.ones_like(coef),
        "stretch": (x[..., 1] ** 2 + x[..., 2] ** 2 - 2 * x[..., 0] ** 2) / (1 + (x * x).sum(-1)),
    }
    edges = np.linspace(span[0][0] - 0.3, span[0][1] + 0.3, 9)
    slab = np.digitize(x[..., 0], edges)
    print("  frontal area by slab", [round(float(thick[(x[:, 0, 0, 0] >= a) & (x[:, 0, 0, 0] < b)].max(initial=0)), 2) for a, b in zip(edges[:-1], edges[1:])])
    for folder in ("study", "density_f1", "density_f0.33", "density_f2_pool1"):
        files = sorted((ROOT / folder).glob(f"{case}_flight_2*.npy"))
        if not files:
            continue
        g = np.mean([np.load(f).reshape(coef.shape) for f in files], axis=0)
        saved = np.mean([json.loads(f.with_suffix(".json").read_text())["values"]["expand"] for f in files])
        for name, v in w.items():
            parts = [float((g * v)[slab == i].sum()) for i in range(10)]
            print(f"  {folder:17s} {name:8s} total {sum(parts):+.3f} (saved expand {saved:+.3f})", np.round(parts, 2))
