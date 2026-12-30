"""Transport the measured collision increment along an outgoing characteristic.
Train only on separate histories. Targets are recorded physical drag adjoints.
"""

from pathlib import Path
import sys
import time
import numpy as np
import json
from return_window import evaluate
from return_replay import dot, turn


def radial_basis(distance, cell_width):
    """Use the collision-cell spacing. The 1/2 factor preserves the pilot ridge convention."""
    if not np.isfinite(cell_width) or cell_width <= 0:
        raise ValueError("Expected positive cell width")
    xi = np.maximum(distance, 0) / cell_width
    return np.column_stack([np.ones_like(xi), 0.5 * xi, np.exp(-5 * xi), np.exp(-20 * xi)])


def design(x, v, thermal, cell_width=0.5):
    r = np.linalg.norm(x - 5, axis=1)
    n = (x - 5) / r[:, None]
    s = np.arctan2(n[:, 1], n[:, 0])[:, None] * np.arange(1, 6)
    angle = np.column_stack([np.ones(len(n)), np.cos(s), np.sin(s)])
    radial = radial_basis(r - 3, cell_width)
    vn = dot(v[:, :2], n) / thermal
    vt = dot(v[:, :2], turn(n)) / thermal
    speed = np.linalg.norm(v, axis=1) / thermal
    U = np.column_stack(
        [
            np.ones(len(n)),
            np.tanh(vn / 2),
            np.tanh(vt / 2),
            v[:, 0] / thermal,
            np.tanh(abs(v[:, 2]) / 2),
            np.tanh(vn / 2) * np.tanh(vt / 2),
            speed,
        ]
    )
    return (angle[:, :, None, None] * radial[:, None, :, None] * U[:, None, None, :]).reshape(
        len(n), -1
    )


def train(paths, thermal, *, source_features=None, return_both=False):
    a = np.zeros((30, 308, 308))
    b = np.zeros((30, 308, 2))
    rng = np.random.default_rng(11)
    for p in paths:
        meta = json.loads(p.with_suffix(".json").read_text())
        h = meta["scale"][0]
        if h != meta["scale"][1]:
            raise ValueError("Disk pilot requires a square grid")
        with np.load(p) as z:
            x, v, y, c, s = (z["node_" + k] for k in ("x", "v", "lam", "coll", "step"))
        for j in range(30):
            lo, hi = np.searchsorted(s, [10 * j, 10 * j + 10])
            sel = rng.integers(lo, hi, size=30000)
            i = sel[dot(x[sel] - 5, v[sel, :2]) > 0]
            d = design(x[i], v[i], thermal, h)
            a[j] += d.T @ d
            b[j] += d.T @ np.stack([y[i], c[i]], 1)
    gram = a + 0.02 * np.eye(308)
    beta = np.linalg.solve(gram, b)
    if source_features is not None:
        full = beta.copy() if return_both else None
        keep = np.flatnonzero(source_features)
        beta[:, :, 1] = 0
        beta[:, keep, 1] = np.linalg.solve(gram[:, keep][:, :, keep], b[:, keep, 1:])[:, :, 0]
        if return_both:
            return full, beta
    return beta


def model(beta, dt, thermal, *, sources_only=False, cell_width=0.5):
    def query(x, v, last):
        # Lambda at a future point closes the sum. Taper the extrapolation
        # smoothly on approach to the edge of the recorded strip.
        result = []
        accum = np.zeros(len(v))
        for k in range(13):
            if k > last:
                if k in (4, 12) or (sources_only and k == 1):
                    result.append(accum.copy())
                continue
            p = x + k * dt * v[:, :2]
            rad = np.linalg.norm(p - 5, axis=1) - 3
            alpha = np.clip((0.58 - rad) / 0.18, 0, 1)
            val = design(p, v, thermal, cell_width) @ beta[(299 - last + k) // 10]
            val *= (alpha**2 * (3 - 2 * alpha))[:, None]
            if sources_only and k in (1, 4, 12):
                result.append(accum.copy())
            if not sources_only and k in (0, 4, 12):
                result.append(accum + val[:, 0])
            accum += val[:, 1]
        return np.stack(result, 1)

    return query


if __name__ == "__main__":
    stride = int(sys.argv[1])
    sources_only = "--sources-only" in sys.argv
    prefix = "retsource" if sources_only else "retmark"
    for gate in (g for g in sys.argv[2:] if g != "--sources-only"):
        paths = sorted(Path("/mnt/c/fitlab_incoming").glob(gate + "_s*.npz"))
        m = json.loads(paths[0].with_suffix(".json").read_text())
        thermal = np.sqrt(1.380649e-23 * m["config"]["t_wall"] / 6.63e-26)
        print(gate, flush=True)
        results = []
        for fold in [0, 1]:
            cache = Path(f"/tmp/return_beta_{gate}_{fold}.npy")
            beta = (
                np.load(cache)
                if sources_only and cache.exists()
                else train(paths[1 - fold :: 2], thermal)
            )
            if not sources_only or not cache.exists():
                np.save(cache, beta)
            predict = model(
                beta, m["dt"], thermal, sources_only=sources_only, cell_width=m["scale"][0]
            )
            for j in range(fold, len(paths), 2):
                t = time.time()
                steps, g, y = evaluate(paths[j], stride, j, predict)
                np.savez(f"/tmp/{prefix}_{gate}_{stride}_{j}.npz", steps=steps, slope=g, values=y)
                results.append(g.sum(0))
                print(
                    j,
                    round(time.time() - t, 2),
                    (results[-1][:, 3] - results[-1][:, 0]).round(4),
                    y.mean(0).round(9),
                    flush=True,
                )
        d = np.array(results)
        print("changes 1,4,12" if sources_only else "changes 0,4,12", flush=True)
        print((d[:, :, 1:] - d[:, :, :1]).mean(0), flush=True)
