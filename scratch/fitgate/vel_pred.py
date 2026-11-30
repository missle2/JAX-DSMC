"""The adjoint's own prediction of the velfd FD at each eps (2026-11-29).

velfd's patch adds the exact circle's reflection change dv(eps) at each hit; the dumps' hit_dv
(the adjoint's) are ~8 % smaller than the circle's linearisation (the forward reflects off cut
facets; Kn10's tally closes on hit_dv), so velfd is a different perturbation from the adjoint's
dv.  Price it with the adjoint itself: sum over hits of (tally weight . -dv(eps) + hit_gv . dv(eps))
/ eps, the tally weight calibrated so that hit_dv reproduces pathwise_tally.

    python3 scratch/fitgate/vel_pred.py

2026-11-30: the hit points were hit_x's radial projection, but hit_x is the END-of-step
position (tally_geom.py); traced back along the outgoing flight, the circle's linear dv IS
hit_dv (tally 0.6293 vs 0.6289: the "8 % smaller" was the wrong point), and velfd against
its own pricing reads FD - adjoint -0.006 / +0.008 / +0.022 at eps 0.2 / 0.1 / 0.05 (1-1.6 se).
"""

import json
import sys

import numpy as np

sys.path.insert(0, "scratch/fitlab")
sys.path.insert(0, "scratch/fitgate")
import lab  # noqa: E402
import vel_nonlin as VN  # noqa: E402

FD = {0.2: (0.5004, 0.0035), 0.1: (0.5429, 0.0080), 0.05: (0.5736, 0.0140)}  # velfd radius


def hit_points(hit_x, hit_v, centre, radius):
    """The hit points relative to the centre: the dumps' hit_x is the END-of-step position, so
    trace back along the outgoing flight to the circle (tally_geom.py: the forward's normals
    there to 1e-13; the radial projection of hit_x is off by up to 0.03 rad)."""
    p0 = np.asarray(hit_x, dtype=np.float64) - np.asarray(centre)
    d = -np.asarray(hit_v, dtype=np.float64)[:, :2]
    a = np.sum(d * d, axis=1)
    b = 2.0 * np.sum(p0 * d, axis=1)
    c = np.sum(p0 * p0, axis=1) - radius**2
    t = (-b - np.sqrt(np.maximum(b * b - 4.0 * a * c, 0.0))) / (2.0 * a)
    return p0 + np.maximum(t, 0.0)[:, None] * d


def dv_circle(p_h, v, eps):
    """Per-hit 2-D reflection change / eps for radius R + eps (0: the linearisation)."""
    n0 = p_h / np.linalg.norm(p_h, axis=1, keepdims=True)
    if eps == 0.0:
        vn = np.sum(v * n0, axis=1)
        dp = (1.0 / vn)[:, None] * v
        dn = (dp - np.sum(dp * n0, axis=1, keepdims=True) * n0) / VN.RADIUS
        return -2.0 * (np.sum(v * dn, axis=1)[:, None] * n0 + vn[:, None] * dn)
    a = np.sum(v * v, axis=1)
    b = 2.0 * np.sum(p_h * v, axis=1)
    c = np.sum(p_h * p_h, axis=1) - (VN.RADIUS + eps) ** 2
    s = (-b - np.sqrt(b * b - 4 * a * c)) / (2 * a)
    p = p_h + s[:, None] * v
    n = p / np.linalg.norm(p, axis=1, keepdims=True)
    return (VN.reflect(v, n) - VN.reflect(v, n0)) / eps


def main():
    acc = []
    for _seed, path in lab.seed_files(lab.CASES["spec"]):
        meta = json.loads(path.with_suffix(".json").read_text())
        z = np.load(path)
        prod = meta["variants"].index(lab.BASE_VARIANT)
        i = meta["controls"].index("radius")
        terms = meta["production"]["radius"]["terms"][lab.BASE_VARIANT]
        dv_adj = z["hit_dv"][i]
        gv = z["hit_gv"][prod][:, :2]
        ctl = terms["pathwise_tally"] / np.sum(-dv_adj[:, 0])
        p_h = hit_points(z["hit_x"], z["hit_v"], VN.CENTRE, VN.RADIUS)
        v = z["hit_v_pre"][:, :2].astype(float)
        keep = -np.sum(v * p_h, axis=1) > 0
        row = [terms["pathwise_tally"], np.sum(gv * dv_adj[:, :2])]
        for eps in (0.0, 0.2, 0.1, 0.05):
            d = np.nan_to_num(dv_circle(p_h[keep], v[keep], eps))
            row += [ctl * np.sum(-d[:, 0]), np.sum(gv[keep] * d)]
        acc.append(row)
    a = np.mean(acc, axis=0)
    print(f"adjoint dv (hit_dv): tally {a[0]:+.4f} pv {a[1]:+.4f} sum {a[0] + a[1]:+.4f}")
    for j, eps in enumerate((0.0, 0.2, 0.1, 0.05)):
        t, pv = a[2 + 2 * j], a[3 + 2 * j]
        fd = f"; velfd {FD[eps][0]:+.4f} +- {FD[eps][1]:.4f}" if eps in FD else ""
        print(f"circle dv eps {eps:4.2f}: tally {t:+.4f} pv {pv:+.4f} sum {t + pv:+.4f}{fd}")


if __name__ == "__main__":
    main()
