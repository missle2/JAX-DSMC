"""Replay the level-set-only reference on the same archived disk samples."""

import json, sys
import numpy as np
from pathlib import Path
from level_return import LevelReturn, Gas
from return_surface import Surface
from return_window import evaluate


def replay(gate, seed):
    root = Path("scratch/fitlab/cache_slim" if "spec" in gate else "/mnt/c/fitlab_incoming")
    path = root / f"{gate}_s{seed}.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    cfg = meta["config"]
    # Reconstruct the nominal spline once. The reference receives only the spline.
    h = 0.0625
    axis = np.arange(-5.25, 5.26, h)
    surf = Surface.from_samples(np.hypot(axis[:, None], axis[None, :]) - 3, [-0.25, -0.25], h, 16)
    sig = meta["scale"][2]
    tw = np.sqrt(1.380649e-23 * cfg["t_wall"] / 6.63e-26)
    m = LevelReturn(
        surf, meta["scale"][0], meta["dt"], cfg["mach"] * sig * np.sqrt(5 / 3), sig, tw, cfg["acc"]
    )
    fnum = 888452430108572 * 0.5 / cfg["knudsen"]
    factor = fnum * 6.63e-26 / (meta["dt"] * cfg["window"])
    steps = len(meta["steps"])
    sample = np.arange((seed * 7 + 12) % 25, steps, 25)
    estimator = Gas(m)
    with np.load(path) as data:
        st, x, v = (data["node_" + k] for k in ["step", "x", "v"])
    gas = []
    for t in range(0, steps, 10):
        left, right = np.searchsorted(st, [t, t + 10])
        gas.append(estimator.block(x[left:right], v[left:right], fnum, 10))
    del x, v, st
    hist = m.solve(gas, steps, cfg["window"], set(sample))
    print(gate, seed, "peak", max(np.max(abs(f)) for f in hist.values()), flush=True)

    def query(x, v, last):
        values = m.sample(hist[steps - 1 - last], x, v)
        return np.broadcast_to(values * factor, (len(v), 3))

    times, slopes, values = evaluate(path, 25, seed, query)
    path = Path(f"/tmp/level_pair_{gate}_{seed}.npz")
    np.savez(path, steps=times, slope=slopes[:, :, :2], values=values[:, :2])
    print(gate, seed, values.mean(0)[:2], np.diff(slopes.sum(0)[:, :2], axis=1).ravel(), flush=True)


if __name__ == "__main__":
    for seed in range(int(sys.argv[1])):
        for gate in sys.argv[2:]:
            replay(gate, seed)
