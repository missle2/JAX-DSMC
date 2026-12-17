"""Exactness, wall-side recovery, and a stress test of the protected estimator."""

import argparse
from pathlib import Path
import numpy as np
from projection import phi, amplification, coefficients, evaluate, MAX_GAIN
from projection_data import CASES


def check_beams():
    rng = np.random.default_rng(23)
    n = 128
    cells = np.repeat(np.arange(32), n)
    side = np.arange(len(cells)) % 2 == 0
    x = rng.random((len(cells), 2))
    noise = rng.normal(size=(len(cells), 3))
    normal = np.tile([1.0, 0.0], (32, 1))
    partner = (np.arange(len(cells)) ^ 1)[None]
    angles = rng.random((1, len(cells), 2))
    for spread in (3.0, 1.0, 0.01, 0.0001, 0.0):
        v = noise * spread
        v[:, 0] += np.where(side, 12.0, -12.0)
        labels = 2 * cells + side
        print("beam spread", spread, "amplification bound", amplification(v, labels))
        # A shared momentum + energy shift on top of arbitrary side levels.
        steps = rng.normal(size=(64,))[labels]
        target = np.column_stack((steps + phi(v) @ np.array([1.0, -0.7, 0.4, 0.1]), side))
        b = coefficients(v, target, cells, side)
        if spread < 3:
            np.testing.assert_array_equal(b[:, 3], 0.0)
            continue
        vals = target[:, None, :] - np.einsum("ni,nmij->nmj", phi(v), b[cells])
        np.testing.assert_allclose(vals[:, 3, 0], steps, atol=2e-11, rtol=0)
        vals[:, 0, 0] = steps
        _, (bracket, _, _, _) = evaluate(
            x.reshape(32, n, 2),
            v.reshape(32, n, 3),
            vals.reshape(32, n, 4, 2),
            np.ones((32, n), bool),
            normal,
            b,
            partner,
            angles,
        )
        error = np.max(abs(np.asarray(bracket[:, :, 3] - bracket[:, :, 0])))
        print("max bracket difference after adding invariant to step", error)
        assert error < 1e-9


def condition(path, limit):
    with np.load(path) as data:
        k, x, v = [data[key] for key in ("k", "x", "v")]
    ij = np.floor(2 * x).astype(int)
    keep = (np.linalg.norm(np.maximum(abs(ij), abs(ij + 1)), axis=1) <= 2 * limit) & (
        np.linalg.norm(np.maximum(abs(ij + 0.5) - 0.5, 0.0), axis=1) < 6
    )
    for step in np.unique(k):
        m = keep & (k == step)
        _, c = np.unique(ij[m], axis=0, return_inverse=True)
        n = x[m] / np.linalg.norm(x[m], axis=1)[:, None]
        mean = np.stack([np.bincount(c, weights=a) for a in n.T], axis=1)
        side = (v[m, :2] * mean[c]).sum(1) > 0
        yield amplification(v[m], 2 * c + side)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path, nargs="?")
    args = p.parse_args()
    check_beams()
    if args.directory:
        for case in CASES:
            gains = [
                g
                for s in range(8)
                for g in condition(
                    args.directory / f"{case}_s{s}.npz", 3.6 if case == "c10_diff_m2" else 3.3
                )
            ]
            print(case, "median, max", np.median(gains), max(gains))
            assert max(gains) < MAX_GAIN
