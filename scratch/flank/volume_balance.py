"""Measure the contraction of saved collision values with alternative volume derivatives."""

import argparse
import json
from pathlib import Path

import numpy as np


def moments(path):
    m = json.loads(path.with_suffix(".json").read_text())
    factor = 3 / m["objective"]
    with np.load(path) as z:
        i = (z["node_x"] * 2).astype(int)
        total = np.bincount(20 * i[:, 0] + i[:, 1], z["node_coll"], 400)
    return np.r_[factor * m["production"]["bump_side"]["volume"], total * (factor / 2)]


WIDTHS = (0.1, 0.05, 0.025, 0.0125, 0.001, 0.0001)


def volumes():
    import jax

    jax.config.update("jax_enable_x64", True)
    import variant_gate
    from examples import ensemble_mesh

    cfg, *_ = variant_gate.reference_config("c10_hot_m2")
    vs = {}
    for h in (0, *WIDTHS, *(-np.array(WIDTHS))):
        grid, *_ = ensemble_mesh.build(cfg, "bump_side", float(h), 1)
        assert grid.n == (60, 20)
        vs[str(h)] = np.asarray(grid.volume / grid.transverse)[400:800]
    return vs


def contractions(v, m):
    V = v["0"]
    a = (np.arange(640) + 0.5) / 64 - 5
    x, y = np.meshgrid(a, a, indexing="ij")
    r = np.hypot(x, y)
    sm = (32 * (1 - np.tanh((r - 3) * 64) ** 2) * (y / r) ** 4).reshape(20, 32, 20, 32).sum(
        (1, 3)
    ).ravel() / 4096
    t = np.pi * (np.arange(500000) + 0.5) / 250000
    c = (10 + 6 * np.cos(t)).astype(int) * 20 + (10 + 6 * np.sin(t)).astype(int)
    sharp = np.bincount(c, np.sin(t) ** 4, 400) * 3 * np.pi / 250000

    weights = m[:, 1:] / np.where(V > 0, V, np.inf)

    def report(label, x):
        print(f"{label:24} {x.mean():+.6f} +/- {x.std(ddof=1) / len(x) ** 0.5:.6f}")

    report("archived", m[:, 0])
    report("reconstructed", weights @ sm)
    report("sharp - smoothed", weights @ (sharp - sm))
    for h in WIDTHS:
        delta = (v[str(-h)] - v[str(h)]) / (2 * h)
        report(f"forward {h} - smoothed", weights @ (delta - sm))
        report(f"half split {h}", weights @ ((2 * V - v[str(-h)] - v[str(h)]) / (2 * h)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("gates", nargs="+")
    parser.add_argument("--root", type=Path, default=Path("/mnt/c/fitlab_incoming"))
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    gridfile = args.cache / "volgrid.npz"
    if not gridfile.exists():
        np.savez(gridfile, **volumes())
    for g in args.gates:
        records = []
        for f in sorted(args.root.glob(g + "_s*.npz")):
            path = args.cache / (f.stem + ".npy")
            if not path.exists():
                np.save(path, moments(f))
            records.append(np.load(path))
        print(g, len(records))
        with np.load(gridfile) as tables:
            contractions(tables, np.stack(records))
