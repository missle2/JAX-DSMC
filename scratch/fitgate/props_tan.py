"""Property checks 3-4 (2026-12-03) on the dumps' hit gradients (numpy only).

3. Wall-frame decomposition of grad_x lam at the hits.  On the outgoing side the forward fixes
   the along-flight slope exactly (v . g = -T, T = lt + c/dt); with the slope ALONG THE WALL
   g_t (the direction the near-wall fit resolves: the wall is long, the layer thin) the normal
   slope follows: g_n = (-T - v_t g_t) / v_n.  pathwise_x (radius / mode2) under
   prod (cell_along_pool_plane), raw (cell_pool_plane), knn (along_pool_plane) and
   tan_id (g_t from the raw fit, g_n from the identity; grazing |v_n| < vmin keeps prod).
4. Mirror symmetry y -> 10 - y: the expected per-hit contributions in the upper and lower
   halves are equal; the difference over its seed noise for every estimator and term.

    python3 scratch/fitgate/props_tan.py --gate c10_spec
"""
import argparse
import json
from pathlib import Path

import numpy as np

SLIM = Path("scratch/fitlab/cache_slim")
CENTRE = np.array([5.0, 5.0])
R = 3.0


def hit_points(hit_x, hit_v):
    p0 = hit_x - CENTRE
    d = -hit_v[:, :2]
    a = np.sum(d * d, 1)
    b = 2 * np.sum(p0 * d, 1)
    c = np.sum(p0 * p0, 1) - R * R
    t = (-b - np.sqrt(np.maximum(b * b - 4 * a * c, 0))) / (2 * a)
    return p0 + np.maximum(t, 0)[:, None] * d + CENTRE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", default="c10_spec")
    ap.add_argument("--vmin", type=float, nargs="+", default=[0.0, 300.0, 1000.0])
    a = ap.parse_args()
    per = []
    for p in sorted(SLIM.glob(f"{a.gate}_s*.npz")):
        m = json.loads(p.with_suffix(".json").read_text())
        z = np.load(p)
        dt = m["dt"]
        xw = hit_points(z["hit_x"], z["hit_v"])
        n = (xw - CENTRE) / R
        t = np.stack([-n[:, 1], n[:, 0]], 1)
        v = z["hit_v"][:, :2]
        vn, vt = (v * n).sum(1), (v * t).sum(1)
        T = z["hit_lt"] + z["hit_coll"].astype(float) / dt
        g = {"prod": z["hit_gx"][0], "raw": z["hit_gx"][1], "knn": z["hit_gx"][2]}
        gt_raw = (z["hit_gx"][1] * t).sum(1)
        for vmin in a.vmin:
            gn = (-T - vt * gt_raw) / np.where(np.abs(vn) > 1e-9, vn, 1e-9)
            tan = gn[:, None] * n + gt_raw[:, None] * t
            g[f"tan_id{vmin:.0f}"] = np.where((np.abs(vn) >= vmin)[:, None], tan, g["prod"])
        row = {"seed": m["seed"]}
        up = xw[:, 1] > CENTRE[1]
        for ci, cname in enumerate(m["controls"][:2]):
            dx = z["hit_dx"][ci]
            for k, gk in g.items():
                c = (gk * dx).sum(1)
                row[f"{cname}:{k}"] = c.sum()
                row[f"{cname}:{k}:updown"] = c[up].sum() - c[~up].sum()
                # normal-shift part (dx . n) vs flight part
                row[f"{cname}:{k}:n"] = ((gk * n).sum(1) * (dx * n).sum(1)).sum()
            tv = z["hit_gv"][0]
            row[f"{cname}:pv:updown"] = ((tv * z["hit_dv"][ci]).sum(1)[up].sum()
                                         - (tv * z["hit_dv"][ci]).sum(1)[~up].sum())
            row[f"{cname}:dx_n:updown"] = ((dx * n).sum(1)[up].sum() - (dx * n).sum(1)[~up].sum())
        row["check_prod_radius"] = m["production"]["radius"]["terms"]["cell_along_pool_plane"][
            "pathwise_x"]
        per.append(row)
    keys = [k for k in per[0] if k != "seed"]
    print(f"{a.gate}: {len(per)} seeds (mean +- se over seeds)")
    for k in keys:
        x = np.array([r[k] for r in per])
        se = x.std(ddof=1) / np.sqrt(len(x))
        flag = "  <-- asym" if k.endswith("updown") and abs(x.mean()) > 2.5 * se else ""
        print(f"  {k:28s} {x.mean():+.5f} +- {se:.5f}{flag}")


if __name__ == "__main__":
    main()
