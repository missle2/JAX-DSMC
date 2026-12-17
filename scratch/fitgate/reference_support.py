"""Protected invariant fit availability under random thinning of saved cut cells."""

from pathlib import Path
import argparse
import numpy as np


def probe(path, seed):
    rng = np.random.default_rng(110 + seed)
    with np.load(path) as data:
        time, x, v = [data[k] for k in ("k", "x", "v")]
    ij = np.floor(x * 2) + 0.5
    keep = (np.linalg.norm(abs(ij) + 0.5, axis=1) <= 6.6) & (
        np.linalg.norm(np.maximum(abs(ij) - 0.5, 0), axis=1) < 6
    )
    for step in np.unique(time):
        draw = rng.random(len(x))
        for factor in [1, 2, 4, 8, 16]:
            use = keep & (time == step) & (draw < 1 / factor)
            _, c = np.unique(ij[use], axis=0, return_inverse=True)
            n = x[use] / np.linalg.norm(x[use], axis=1, keepdims=True)
            norm = np.column_stack([np.bincount(c, weights=t) for t in n.T])
            vel = v[use]
            side = (norm[c] * vel[:, :2]).sum(1) > 0
            label = c * 2 + side
            f = np.column_stack((vel, (vel**2).sum(1)))
            count = np.maximum(np.bincount(label), 1)
            mean = np.column_stack([np.bincount(label, weights=t) / count for t in f.T])
            a = f - mean[label]
            centered = f - f.mean(0)
            g = a.T @ a
            bound = 1e-12 * max(np.trace(g), 1.0)
            ok = (
                min(np.linalg.eigvalsh(g)[0], np.linalg.eigvalsh(25 * g - centered.T @ centered)[0])
                > bound
            )
            yield factor, len(c), int(ok)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    for case in ("c25_spec_m2", "c10_spec", "c10_spec_M3_kn02", "c03_spec_m2"):
        results = np.array(
            [row for i in range(8) for row in probe(args.directory / f"{case}_s{i}.npz", i)]
        )
        for factor in [1, 2, 4, 8, 16]:
            subset = results[results[:, 0] == factor]
            print(case, factor, round(subset[:, 1].mean(), 1), subset[:, 2].sum(), len(subset))
