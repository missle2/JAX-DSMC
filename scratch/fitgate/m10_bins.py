"""Attribute signed paired errors to the sampled early hits, using the same RNG as m10_tree."""

import sys
import numpy as np
from diffuse_order_replay import ROOT


def key(x, t):
    return t * 400 + np.floor(2 * x).astype(int) @ [20, 1]


def eligible(hx, ht, size):
    lo = np.floor(2 * hx) * 0.5 - 5
    full = np.linalg.norm(np.maximum(abs(lo), abs(lo + 0.5)), axis=1) <= 3.3
    return full & (ht < 700) & (size >= 2)


def bins(seed, count):
    with np.load(ROOT / f"c10_spec_h1000_s{seed}.npz") as z:
        hx, ht, n = [z["hit_" + k] for k in ("x", "step", "normal")]
        x, t = z["node_x"], z["node_step"]
    size = np.bincount(key(x, t), minlength=400000)[key(hx, ht)]
    ok = eligible(hx, ht, size)
    take = np.random.default_rng(seed + 311).choice(np.flatnonzero(ok), count, replace=False)
    return np.column_stack([-n[take, 0], size[take]])


def report(d, group):
    value = d[:, :, 0, 2] - d[:, :, 0, 1]
    response = ((d[:, :, 1, 2] - d[:, :, 2, 2]) - (d[:, :, 1, 1] - d[:, :, 2, 1])) / 0.025
    for mask in (
        group[:, :, 0] > 0.9,
        (group[:, :, 0] <= 0.9) & (group[:, :, 0] > 0.5),
        group[:, :, 0] <= 0.5,
        group[:, :, 1] < 20,
    ):
        parts = np.stack([(v * mask).mean(1) for v in (value, response)])
        print(
            "share, value and derivative contributions, SE",
            mask.mean(),
            parts.mean(1),
            parts.std(1, ddof=1) / len(d) ** 0.5,
        )


if __name__ == "__main__":
    groups = None
    for path in sys.argv[1:]:
        d = np.load(path)
        if groups is None or groups.shape[:2] != d.shape[:2]:
            groups = np.array([bins(i, d.shape[1]) for i in range(len(d))])
        print(path)
        report(d, groups)
