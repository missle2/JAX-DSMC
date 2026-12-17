"""Phase and cell crossing diagnostics on archived grid_scale=1 circle hits."""

import json
from pathlib import Path

import numpy as np

STEPS = (0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625, 0.003125)


def cell(x):
    return np.floor(x / 0.5)


def measures(path):
    cfg = json.loads(path.with_suffix(".json").read_text())["config"]
    assert cfg["grid_scale"] == 1
    dt = cfg["dt"]
    with np.load(path) as z:
        x, v, normal = z["hit_x"], z["hit_v"], z["hit_normal"][:, :2]
        c = z["hit_coll"].astype(float)
        timing = z["hit_lt"].astype(float)
    n = x - 5
    n /= np.linalg.norm(n, axis=1)[:, None]
    vel = v[:, :2]
    vn = (vel * normal).sum(1)
    assert vn.min() > 0
    mu = (vel * n).sum(1) / np.linalg.norm(v, axis=1)
    region = np.searchsorted([22.5, 45.0, 90.0], np.degrees(np.arccos(-n[:, 0])), side="right")
    group = 2 * region + (mu >= 0.7)
    # Intersect the reverse ray with the analytic disk. Clamp the tiny
    # level-set errors at grazing incidence. Flag phases outside [0,1].
    b = ((x - 5) * vel).sum(1)
    d = ((x - 5) ** 2).sum(1) - 9
    disc = b * b - d * (vel * vel).sum(1)
    phase = d / (b + np.sqrt(np.maximum(disc, 0))) / dt
    bad = (disc < 0) | (phase < 0) | (phase > 1)
    hit = x - np.clip(phase, 0, 1)[:, None] * dt * vel
    changed = np.any(cell(hit) != cell(x), axis=1)
    proj = -(normal * n).sum(1) / vn
    collision = proj * c / dt
    early = phase < 0.5

    def total(w):
        return np.bincount(group, w, minlength=8)

    counts = total(np.ones(len(x)))

    def fraction(w):
        return total(w) / np.maximum(counts, 1)

    def contrast(w):
        return total(w * (4 * early - 2))

    return np.stack(
        [
            fraction(bad),
            fraction(early),
            fraction(changed),
            total(collision * changed),
            total(collision),
            contrast(collision),
            contrast(proj * timing),
            *(fraction(np.any(cell(x + h * n) != cell(x), axis=1)) / h for h in STEPS),
        ],
        axis=1,
    )


if __name__ == "__main__":
    for gate in ("c10_spec", "c10_diff_m2"):
        paths = sorted(Path("scratch/fitlab/cache_slim").glob(gate + "_s*.npz"))
        a = np.stack([measures(path) for path in paths])
        print(gate, len(a), "seeds. Max unreliable phase fraction", a[:, :, 0].max())
        print(
            "bin, early, crossed, c on crossed, c, early minus late c, early minus late timing, P(cell change)/h",
            STEPS,
        )
        for i, rows in enumerate(a.transpose(1, 0, 2)[:6]):
            print(
                i,
                *(f"{x.mean():+.5f}±{x.std(ddof=1) / np.sqrt(len(x)):.5f}" for x in rows[:, 1:7].T),
                *(f"{x.mean():.2f}" for x in rows[:, 7:].T),
            )
