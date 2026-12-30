"""Forward-only mesh sensitivity on fixed subsets of archived hits."""

from pair_window import profile, solve
from pathlib import Path
import json, sys
import numpy as np


def check(gate):
    root = Path("scratch/fitlab/cache_slim" if "spec" in gate else "/mnt/c/fitlab_incoming")
    p = root / (gate + "_s0.npz")
    m = json.loads(p.with_suffix(".json").read_text())
    with np.load(p) as z:
        st, x, v = (z["node_" + k] for k in ("step", "x", "v"))
        s, hx, hv, lam = (z["hit_" + k] for k in ("step", "x", "v", "lam"))
    steps = np.arange(12, 300, 25)
    sel = np.isin(s, steps)
    for kw in [
        {},
        dict(depth=3),
        dict(depth=12, points=72),
        dict(order=13),
        dict(points=96),
        dict(sectors=32),
    ]:
        plane, gas, fac = profile(m, st, x, v, **kw)
        hist = solve(plane, gas, 300, 200, set(steps))
        pred = np.empty((len(s), 3))
        for t in steps:
            h = s == t
            pred[h] = plane.sample(hist[299 - t], hx[h], hv[h])
        y = lam[sel, None] / fac
        err = np.sqrt(np.mean((pred[sel] - y) ** 2, 0) / np.mean(y * y))
        print(
            gate,
            kw,
            len(y),
            y.mean().round(3),
            pred[sel].mean(0).round(2),
            err.round(4),
            flush=True,
        )


if __name__ == "__main__":
    for g in sys.argv[1:]:
        check(g)
