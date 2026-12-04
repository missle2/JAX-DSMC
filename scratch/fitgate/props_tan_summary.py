"""Adjoint / FD per dump case with pathwise_x from the wall-frame identity (props_tan.py's
tan_id): g_t from the raw fit, g_n = (-T - v_t g_t) / v_n, against production; same seeds'
unswitched FDs (lab.finite_differences) and the switched FDs where measured.

    PYTHONPATH=. python3 scratch/fitgate/props_tan_summary.py [--vmin 0 300]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scratch/fitlab")
sys.path.insert(0, "scratch/fitgate")
import lab  # noqa: E402
import order_summary as OS  # noqa: E402
from props_tan import CENTRE, R, SLIM, hit_points  # noqa: E402

CASES = {"spec": "c10_spec", "spec_h1000": "c10_spec_h1000", "kn2": "c10_spec_kn2",
         "kn10": "c10_spec_kn10", "dt2": "c10_spec_dt2", "2dt": "c10_spec_2dt",
         "dt2_h600": "c10_spec_dt2_h600", "2dt_h150": "c10_spec_2dt_h150",
         "m03": "c03_spec_m2", "m25": "c25_spec_m2", "m25_h600": "c25_spec_m2_h600",
         "M3": "c10_spec_M3_kn02"}  # fmt: skip
LABN = {**OS.LAB, "m25_h600": "m25_spec_h600"}


def px_tan(z, dt, ci, vmin):
    xw = hit_points(z["hit_x"], z["hit_v"])
    n = (xw - CENTRE) / R
    t = np.stack([-n[:, 1], n[:, 0]], 1)
    v = z["hit_v"][:, :2]
    vn, vt = (v * n).sum(1), (v * t).sum(1)
    T = z["hit_lt"] + z["hit_coll"].astype(float) / dt
    gt = (z["hit_gx"][1] * t).sum(1)
    gn = (-T - vt * gt) / np.where(np.abs(vn) > 1e-9, vn, 1e-9)
    g = np.where((np.abs(vn) >= vmin)[:, None], gn[:, None] * n + gt[:, None] * t, z["hit_gx"][0])
    return (g * z["hit_dx"][ci]).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vmin", type=float, nargs="+", default=[0.0, 300.0])
    a = ap.parse_args()
    m3 = OS.switched_m3()
    sw = {**OS.SWITCHED, ("M3", "radius"): m3[0]}
    print(f"{'case':10s} {'ctrl':6s} {'n':>2s} {'FD':>8s} {'prod':>13s} "
          + " ".join(f"{'tan' + str(int(v)):>13s}" for v in a.vmin) + "   switched: prod "
          + " ".join(f"tan{int(v)}" for v in a.vmin))
    for case, gate in CASES.items():
        files = sorted(SLIM.glob(f"{gate}_s*.npz"))
        if not files:
            continue
        fd = lab.finite_differences(LABN[case]) if LABN.get(case) else {}
        for c in ("radius", "mode2"):
            seeds, adj, alt = [], [], {v: [] for v in a.vmin}
            for p in files:
                m = json.loads(p.with_suffix(".json").read_text())
                if c not in m["controls"]:
                    continue
                prod = m["production"]
                t = prod[c]["terms"]["cell_along_pool_plane"]
                tot = sum(t.values()) + prod[c]["volume"]
                z = np.load(p)
                ci = m["controls"].index(c)
                seeds.append(m["seed"])
                adj.append(tot)
                for v in a.vmin:
                    alt[v].append(tot - t["pathwise_x"] + px_tan(z, m["dt"], ci, v))
            adj = np.array(adj)
            line = f"{case:10s} {c:6s} {len(seeds):2d} "
            have = [i for i, s in enumerate(seeds) if s in fd.get(c, {})]
            if len(have) >= 2:
                f = np.array([fd[c][seeds[i]] for i in have])

                def ratio(x, f=f, have=have):
                    x = np.asarray(x)[have]
                    se = np.std(x - f, ddof=1) / len(f) ** 0.5 / abs(f.mean())
                    return f"{x.mean() / f.mean():6.3f}+-{se:.3f}"

                line += f"{f.mean():+8.4f} {ratio(adj)} " + " ".join(ratio(alt[v]) for v in a.vmin)
            else:
                line += f"{'-':>8s} {adj.mean():+13.4f} " + " ".join(
                    f"{np.mean(alt[v]):+13.4f}" for v in a.vmin)
            s = sw.get((case, c))
            if s is not None:
                line += f"   {s:+.4f}: {adj.mean() / s:.3f} " + " ".join(
                    f"{np.mean(alt[v]) / s:.3f}" for v in a.vmin)
            print(line)


if __name__ == "__main__":
    main()
