"""Fit-free shape derivative of the drag of a convex cylinder without collisions: the impulse
term at fixed rays plus the silhouette priced by the tangent-point impulse of the hits within a
band (a missed ray is worth 0), against the closed-form collisionless derivative.

    PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/fm_fitfree.py
"""

import numpy as np
from regime_report import CONTROLS, R0, free_molecular_drag, shape_function

BANDS = (0.03, 0.12)
H = 1e-3


def impulse(v, a, diffuse):
    """Mean x impulse of a hit with velocity ``v`` where the normal has the polar angle ``a``."""
    n = np.stack([np.cos(a), np.sin(a)], 1)
    if diffuse:
        return v[:, 0] - np.sqrt(np.pi) / 2 * n[:, 0]
    return 2 * (v * n).sum(1) * n[:, 0]


def estimate(mach, diffuse, rays, rng):
    v = rng.normal(size=(rays, 2)) / 2**0.5 + np.array([mach * np.sqrt(5 / 6), 0.0])
    g = np.hypot(*v.T)
    b = rng.uniform(-R0, R0, rays)
    e, p = v / g[:, None], np.stack([-v[:, 1], v[:, 0]], 1) / g[:, None]
    cp = np.sqrt(1 - (b / R0) ** 2)
    x = -cp[:, None] * e + (b / R0)[:, None] * p
    a = np.arctan2(x[:, 1], x[:, 0])
    base = 2 * R0 * g * impulse(v, a, diffuse)
    slope = (impulse(v, a + H, diffuse) - impulse(v, a - H, diffuse)) / (2 * H)
    side = np.sign(b)[:, None] * p
    at = np.arctan2(side[:, 1], side[:, 0])
    edge = 2 * R0 * g * impulse(v, at, diffuse)
    out = {}
    for c in CONTROLS:
        d = shape_function(c, a)
        dd = (shape_function(c, a + H) - shape_function(c, a - H)) / (2 * H)
        # the hit slides along the wall at a fixed ray; t . p = -cos(phi)
        turn = d * (b / R0) / (R0 * cp) - dd / R0
        inner = 2 * R0 * g * slope * turn
        out[c] = [inner] + [edge * shape_function(c, at) * (R0 - abs(b) < w) / w for w in BANDS]
    return base.mean(), {k: [q for q in v] for k, v in out.items()}


def main():
    rng = np.random.default_rng(1)
    for mach in (0.32, 3.0, 10.0):
        for diffuse in (False, True):
            drag, parts = estimate(mach, diffuse, 4_000_000, rng)
            exact0 = free_molecular_drag("radius", 0.0, diffuse, mach)
            print(f"M {mach} {'diffuse' if diffuse else 'specular'}: sampled drag / closed form "
                  f"{drag / exact0:.4f}")  # fmt: skip
            for c in CONTROLS:
                ex = R0 / exact0 * (free_molecular_drag(c, H, diffuse, mach)
                                    - free_molecular_drag(c, -H, diffuse, mach)) / (2 * H)  # fmt: skip
                line = f"   {c:10s} exact {ex:+.4f} impulse {R0 / drag * parts[c][0].mean():+.4f}"
                for w, q in zip(BANDS, parts[c][1:], strict=True):
                    t = R0 / drag * (parts[c][0] + q)
                    line += f" | total band {w}: {t.mean():+.4f}+-{t.std() / len(t) ** 0.5:.4f}"
                print(line)


if __name__ == "__main__":
    main()
