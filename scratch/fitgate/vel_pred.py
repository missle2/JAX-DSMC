"""The adjoint's own prediction of the velfd FD at each eps (2026-11-29).

velfd's patch adds the exact circle's reflection change dv(eps) at each hit; the dumps' hit_dv
(the adjoint's) are ~8 % smaller than the circle's linearisation (the forward reflects off cut
facets; Kn10's tally closes on hit_dv), so velfd is a different perturbation from the adjoint's
dv.  Price it with the adjoint itself: sum over hits of (tally weight . -dv(eps) + hit_gv . dv(eps))
/ eps, the tally weight calibrated so that hit_dv reproduces pathwise_tally.

    python3 scratch/fitgate/vel_pred.py
"""

import json
import sys

import numpy as np

sys.path.insert(0, "scratch/fitlab")
sys.path.insert(0, "scratch/fitgate")
import lab  # noqa: E402
import vel_nonlin as VN  # noqa: E402

FD = {0.2: (0.5004, 0.0035), 0.1: (0.5429, 0.0080), 0.05: (0.5736, 0.0140)}  # velfd radius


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
        p_h = z["hit_x"] - VN.CENTRE
        p_h = p_h / np.linalg.norm(p_h, axis=1, keepdims=True) * VN.RADIUS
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
