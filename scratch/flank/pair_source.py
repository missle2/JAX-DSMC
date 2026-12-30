"""Compare predicted collision increments with saved hit_coll on the same rays."""

import json
import sys
from pathlib import Path
import numpy as np
from pair_window import profile, solve


def compare(gate, seed):
    root = Path("scratch/fitlab/cache_slim" if "spec" in gate else "/mnt/c/fitlab_incoming")
    path = root / (f"{gate}_s{seed}.npz")
    m = json.loads(path.with_suffix(".json").read_text())
    with np.load(path) as z:
        plane, gas, fac = profile(m, z["node_step"], z["node_x"], z["node_v"])
        s, x, v, c, n = (z["hit_" + k] for k in ("step", "x", "v", "coll", "normal"))
    steps = len(m["steps"])
    window = m["config"]["window"]
    hist = solve(plane, gas, steps, window, set(range(steps)))
    source = np.zeros((len(s), 3))
    for t in range(steps - 1):
        h = s == t
        free = plane.move(hist[steps - 2 - t], t + 1 >= steps - window)
        source[h] = plane.sample(hist[steps - 1 - t] - free, x[h], v[h])
    values = np.column_stack([c / fac, source])
    for name, sel in [("nose", n[:, 0] < -0.85), ("side", abs(n[:, 0]) < 0.5), ("all", s >= 0)]:
        for lo, hi in [(1, 11), (11, 101), (101, steps)]:
            a = values[sel & (steps - 1 - s >= lo) & (steps - 1 - s < hi)]
            print(gate, seed, name, lo, hi - 1, len(a), *a.mean(0), sep=",", flush=True)


if __name__ == "__main__":
    print("gate,seed,region,first,last,hits,measured,tag,pair,slab", flush=True)
    for gate in sys.argv[2:]:
        for seed in range(int(sys.argv[1])):
            compare(gate, seed)
