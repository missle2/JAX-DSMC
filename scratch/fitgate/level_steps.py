"""Compare raw gradients and constrained Adam proposals at each frozen shape."""

import csv
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import BSpline
from scipy.ndimage import convolve1d, gaussian_filter
from level_gate import configure, optimize as opt, CASES, MODES, OUT
from examples.mesh import optax_rules as ox


def volume_gradient(body, lo, hi):
    """Same 4^3 midpoint samples and tanh as body_volume, via separable cubic matrices."""
    a = np.asarray(body.coef)
    shape = np.ceil((hi - lo) / body.h).astype(int) * 4
    matrices = []
    for i, n in enumerate(shape):
        x = lo[i] + (hi[i] - lo[i]) * (np.arange(n) + 0.5) / n
        t = (x - float(body.lo[i])) / body.h
        matrices.append(BSpline.design_matrix(t, np.arange(a.shape[i] + 4) - 2, 3))

    def apply(a, m, i):
        z = np.moveaxis(a, i, 0)
        return np.moveaxis((m @ z.reshape(len(z), -1)).reshape(m.shape[0], *z.shape[1:]), 0, i)

    for i, m in enumerate(matrices):
        a = apply(a, m, i)
    cell = np.prod((hi - lo) / shape)
    u = np.tanh(a / (body.h / 2))
    area = 0.5 * (1 - u).sum() * cell
    grad = (u * u - 1) * (cell / body.h)
    for i, m in reversed(list(enumerate(matrices))):
        grad = apply(grad, m.T, i)
    return area, grad


def metrics(a, b):
    u, v = a.ravel(), b.ravel()
    return float(u @ v / np.linalg.norm(u) / np.linalg.norm(v)), float(
        np.linalg.norm(u - v) / np.linalg.norm(u)
    )


def compare(case):
    _, b = configure(case, "plane", False)
    label = "ldfl" if case == "ldfl" else "drag"
    p = Path(f"examples/mesh/results/optimize/sphere_long_kn0.5_M10_S1_ox_adam_{label}_free_w300")
    history = json.loads((p / "history.json").read_text())
    c = dict(history["config"], filter="band")
    k = 0 if case == "sphere" else len(history["rows"])
    np.testing.assert_array_equal(b.coef, np.load(p / f"coef_{k}.npy"))
    lo = np.array([-5.0, -2.0, -2.0])
    area, row = volume_gradient(b, lo, -lo)
    print(case, "volume", area, "target", history["area_target"], flush=True)
    ctx = ox.Context()
    tx = ox.build("ox_adam", ctx, c["step"])
    states = {"fresh": tx.init(b.coef)}
    if k:
        assert (p / "optax_state.npz").exists()
        states["saved"] = ox.load_state(p / "optax_state.npz", states["fresh"])
    # Evaluate the cardinal cubic at the knots once for all proposals.
    phi = np.asarray(b.coef)
    for axis in range(3):
        phi = convolve1d(phi, [1 / 6, 2 / 3, 1 / 6], axis=axis, mode="nearest")
    mask = np.abs(phi) <= c["band"] + b.h

    def smooth(g):
        return gaussian_filter(g * mask, sigma=c["smooth"], mode="nearest") * mask

    sm = opt.Smoothing(smooth, smooth)
    modes = list(MODES)
    if (OUT / "study" / f"{case}_legacy_2560.npy").exists():
        modes.insert(0, "legacy")
    sets = {
        m: np.stack([np.load(OUT / "study" / f"{case}_{m}_{i}.npy") for i in range(2560, 2564)])
        for m in modes
    }

    def propose(g):
        if c["area_mode"] == "floor":
            ga, g, _ = opt.floor_active(g, row, area, history["area_target"], False)
        else:
            ga = row
            g, _ = opt.constrained_gradient(g, row)
        return {
            "constrained": g,
            "filtered": sm.into(g),
            **{s: ox.step(tx, v, ctx, g, b, ga, c, sm)[0] for s, v in states.items()},
        }

    for seed in range(5):
        base = None
        for m, a in sets.items():
            g = a.mean(0) if seed == 4 else a[seed]
            vals = {"raw": g, **propose(g)}
            if base is None:
                base = vals
            for kind, v in vals.items():
                cos, change = metrics(base[kind], v)
                yield dict(
                    case=case,
                    mode=m,
                    reference=modes[0],
                    seed="mean" if seed == 4 else seed + 2560,
                    kind=kind,
                    cos=cos,
                    change=change,
                )


if __name__ == "__main__":
    results = [r for c in CASES for r in compare(c)]
    with Path("scratch/fitgate/figures/level_steps.csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    for r in results:
        if r["seed"] == "mean" and r["mode"] != "plane":
            print(r["case"], r["mode"], r["kind"], round(r["cos"], 5), round(r["change"], 4))
