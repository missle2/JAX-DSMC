"""Per-hit nonlinearity of the vel route (2026-11-29): the impulse change of reflecting about
the moved circle's normal, exact at eps against its eps -> 0 linearisation, on dumped hits.

velfd's one-sided radius FD falls like sqrt(eps) (0.574 / 0.543 / 0.500 at 0.05 / 0.1 / 0.2).
If grazing hits explain it, the dumped hits' exact impulse change / eps shows the same trend.

    python3 scratch/fitgate/vel_nonlin.py
"""

import sys

import numpy as np

sys.path.insert(0, "scratch/fitlab")
import lab  # noqa: E402

CENTRE = np.array([5.0, 5.0])
RADIUS = 3.0
EPS = (0.2, 0.1, 0.05, 0.025, 0.0125, 1e-3, 1e-4, 1e-6, 0.0)


def reflect(v, n):
    return v - 2.0 * np.sum(v * n, axis=1, keepdims=True) * n


def drag_change(p_h, v, eps):
    """Sum of the x-impulse change (per unit eps) over hits for radius R + eps (exact)."""
    n0 = p_h / np.linalg.norm(p_h, axis=1, keepdims=True)
    if eps == 0.0:  # linearisation: d n / d eps = (d alpha / d eps) t,  s' = -1 / (v . n0)
        vn = np.sum(v * n0, axis=1)
        dp = (1.0 / vn)[:, None] * v  # d p / d eps along the line: |p + s v| = R + eps
        dn = (dp - np.sum(dp * n0, axis=1, keepdims=True) * n0) / RADIUS
        dv = -2.0 * (np.sum(v * dn, axis=1)[:, None] * n0 + vn[:, None] * dn)
        return -dv[:, 0], np.isfinite(dv[:, 0])
    a = np.sum(v * v, axis=1)
    b = 2.0 * np.sum(p_h * v, axis=1)
    c = np.sum(p_h * p_h, axis=1) - (RADIUS + eps) ** 2
    s = (-b - np.sqrt(b * b - 4 * a * c)) / (2 * a)  # the earlier crossing (s < 0)
    p = p_h + s[:, None] * v
    n = p / np.linalg.norm(p, axis=1, keepdims=True)
    dv = reflect(v, n) - reflect(v, n0)
    return -dv[:, 0] / eps, np.isfinite(dv[:, 0])


def main():
    tot = {e: [] for e in EPS}
    for seed, path in lab.seed_files(lab.CASES["spec"])[:8]:
        h = lab.load(path, ("hit_x", "hit_v_pre"))
        x = np.asarray(h["hit_x"], float)[:, :2]
        v = np.asarray(h["hit_v_pre"], float)[:, :2]
        p_h = x - CENTRE
        r = np.linalg.norm(p_h, axis=1)
        if seed == 0:
            print(f"hit |p| range {r.min():.4f} .. {r.max():.4f}; |v| median "
                  f"{np.median(np.linalg.norm(v, axis=1)):.3g}; {len(r)} hits")  # fmt: skip
        p_h = p_h / r[:, None] * RADIUS
        cos_in = -np.sum(v * p_h, axis=1) / (RADIUS * np.linalg.norm(v, axis=1))
        keep = cos_in > 0
        for e in EPS:
            g, ok = drag_change(p_h[keep], v[keep], e)
            tot[e].append(g[ok].sum())
    lin = np.mean(tot[0.0])
    print("eps: sum of x-impulse change / eps over hits, relative to the linearisation")
    for e in EPS:
        print(f"  {e:7.4f}: {np.mean(tot[e]) / lin:.4f}")


if __name__ == "__main__":
    main()
