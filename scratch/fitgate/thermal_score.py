"""Independent pilot baselines for the circle normal score, no fitted continuation."""

import json
from pathlib import Path
import numpy as np

ROOT = Path("scratch/fitlab/cache_slim")


def hits(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    cfg = meta["config"]
    with np.load(path) as data:
        n, vi, vo, step, value = [data["hit_" + k] for k in ("normal", "v_pre", "v", "step", "lam")]
    theta = np.arctan2(n[:, 1], n[:, 0])
    t = np.stack([-n[:, 1], n[:, 0], np.zeros(len(n))], 1)
    dot = lambda x, y: (x * y).sum(1)
    eps = cfg["grazing"]
    s = dot(vo, t) / np.maximum(dot(vo, n), eps * np.linalg.norm(vo, axis=1))
    tau = -1 / np.maximum(-dot(vi, n), eps * np.linalg.norm(vi[:, :2], axis=1))
    g = np.array([np.ones_like(theta), np.cos(2 * theta)])
    gp = np.array([np.zeros_like(theta), -2 * np.sin(2 * theta)])
    score = s * (g * tau * dot(vi, t) - gp) / 3
    # Bins in time and distance around the circle from the nose.
    bins = 12 * (10 * step // cfg["steps"]).astype(int) + np.minimum(
        11, (12 * np.abs(theta) / np.pi).astype(int)
    )
    ref = np.array(
        [
            meta["production"][k]["terms"]["cell_along_pool_plane"]["score"]
            for k in ["radius", "mode2"]
        ]
    )
    return bins, value, score, ref


def probe(case):
    paths = sorted(ROOT.glob(case + "_s*.npz"))
    pilot = paths[: len(paths) // 2]
    counts = np.zeros(120)
    totals = np.zeros(120)
    for path in pilot:
        bins, value, _, _ = hits(path)
        counts += np.bincount(bins, minlength=120)
        totals += np.bincount(bins, value, minlength=120)
    baseline = totals / np.maximum(1, counts)
    sums, moments, refs = [], [], []
    for path in paths[len(pilot) :]:
        bins, value, score, ref = hits(path)
        terms = np.stack([value * score, (value - baseline[bins]) * score])
        sums.append(terms.sum(-1))
        moments.append((terms**2).sum(-1))
        refs.append(ref)
    old, new = np.array(sums).transpose(1, 0, 2)
    diff = new - old
    raw, cv = np.sum(moments, 0)
    print(
        case,
        len(diff),
        "rms replay error, rms ref, moment ratio, seed sd ratio, delta, se",
        np.array(
            [
                np.sqrt(np.mean((old - refs) ** 2, 0)),
                np.sqrt(np.mean(np.square(refs), 0)),
                cv / raw,
                new.std(0) / old.std(0),
                diff.mean(0),
                diff.std(0, ddof=1) / np.sqrt(len(diff)),
            ]
        ).T,
    )


if __name__ == "__main__":
    for case in ("c03_diff_m2", "c10_diff_m2", "c10_hot_m2", "c25_diff_m2", "c10_diff_kn10_m2"):
        probe(case)
