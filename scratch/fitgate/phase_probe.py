"""Kinematic checks for the disk radius perturbation and slip FD."""

import json
from pathlib import Path

import numpy as np


def quarter(x):
    return x[:, ::-1] * [-1, 1]


def dot(a, b):
    return (a * b).sum(1)


def relative(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


def phase_fraction(displacement, h):
    """Uniform arrival phase and a constant order jump per hit."""
    return np.minimum(1.0, displacement / h)


def check(gate, dt):
    rows = []
    for p in sorted(Path("scratch/fitlab/cache_slim").glob(gate + "_s*.npz")):
        actual_dt = json.loads(p.with_suffix(".json").read_text())["dt"]
        with np.load(p) as z:
            x = z["hit_x"] - 5
            n = z["hit_normal"][:, :2]
            b = z["hit_v"][:, :2]
            u = dot(n, b)
            floor = 0.01 * np.linalg.norm(b, axis=1)
            d = np.maximum(u, floor)
            omega = -2 * dot(quarter(n), b) / (3 * d)
            dx = z["hit_dx"][0]
            dv = z["hit_dv"][0, :, :2]
            alpha = dot(x, dx) / dot(x, b)
            rows.append(
                [
                    len(u),
                    np.mean(u < floor),
                    relative(omega[:, None] * quarter(b), dv),
                    relative(2 * b / d[:, None] + omega[:, None] * quarter(x), dx),
                    relative(alpha, 2 / d),
                    -np.sum(alpha * z["hit_lt"]),
                    -np.sum(alpha * z["hit_coll"] / actual_dt),
                    *[
                        np.average(phase_fraction(u * dt, h), weights=1 / u)
                        for h in (0.05, 0.025, 0.0125, 0.00625)
                    ],
                ]
            )
    a = np.array(rows)
    print(
        gate,
        "n, clipped, velocity/position/time rel errors, timing, collision, slip fractions (.05 to .00625)",
    )
    print(a.mean(0), a.std(0, ddof=1) / np.sqrt(len(a)))


if __name__ == "__main__":
    check("c10_spec_M3_kn02", 2.5e-4 / 3)
    # M0.32 velocities from the shorter-step archive, phase at the target dt.
    check("c03_spec_m2", 2.5e-4)
