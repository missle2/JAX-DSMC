"""orderwall (2026-12-04): the order term through the wall map, scored on the cluster.

Per parent gate, seed-paired with the parent's own rows: the adjoint total with the fitted
order form (``order_alt``, = the parent's production), with the wall form (``order``), and
with the wall form plus the along "wall" mode (variant ``cell_along_pool_plane_wall``),
over the parent's unswitched FD (h 0.05) and the switched FD where one exists.  The paired
differences (wall - fit) against the dump closure's predictions (order_closure.py).

    PYTHONPATH=. python3 scratch/fitgate/orderwall_summary.py
"""

import glob
import json

import numpy as np

RES = "examples/mesh/results/fitgate"
BASE, WALL = "cell_along_pool_plane", "cell_along_pool_plane_wall"
PARENTS = ("c10_spec", "c10_spec_m2", "c10_spec_M3_kn02", "c10_spec_h1000", "c10_spec_kn2",
           "c10_spec_dt2", "c10_spec_2dt", "c03_spec_m2", "c25_spec_m2", "c10_diff",
           "c10_diff_m2")  # fmt: skip
# switched FD (h 0.05): review.py / order_summary.py
SWITCHED = {"c10_spec": 0.5339, "c10_spec_m2": -0.8909, "c10_spec_h1000": 0.5100,
            "c10_spec_M3_kn02": 0.0849}  # fmt: skip
FD_FROM = {"c10_spec_h1000": "c10_spec"}


def rows(gate):
    out = {}
    for p in glob.glob(f"{RES}/{gate}_base_s*.jsonl"):
        for line in open(p):
            r = json.loads(line)
            if r.get("gate") == gate and "terms" in r:
                out[r["seed"]] = r
    return out


def total(r, variant, order_key="order"):
    t = r["terms"][variant]
    keys = ("pathwise_x", "pathwise_v", "pathwise_tally", "score", "timing", "silhouette")
    return sum(t[k] for k in keys) + t[order_key] + r["volume"]


def mse(x):
    x = np.asarray(x)
    return x.mean(), x.std(ddof=1) / len(x) ** 0.5 if len(x) > 1 else np.nan


def main():
    print(f"{'gate':18s} {'n':>3s} {'FD':>8s} {'fit/FD':>13s} {'wall/FD':>13s} "
          f"{'wall+along/FD':>14s} {'d_order':>16s} {'d_px':>16s} {'sw: fit wall w+a':>20s}")  # fmt: skip
    for g in PARENTS:
        w = rows(f"{g}_wall")
        fdrows = rows(FD_FROM.get(g, g))
        if not w:
            print(f"{g:18s}   - (no orderwall rows)")
            continue
        seeds = sorted(s for s in w if s in fdrows and fdrows[s].get("fd"))
        if not seeds:  # no unswitched FD rows: the switched FD only
            seeds = sorted(w)
            fd = np.full(len(seeds), np.nan)
        else:
            fd = np.array([fdrows[s]["fd"][-1] for s in seeds])
        fit = np.array([total(w[s], BASE, "order_alt") for s in seeds])
        wall = np.array([total(w[s], BASE) for s in seeds])
        wa = np.array([total(w[s], WALL) for s in seeds]) if WALL in w[seeds[0]]["terms"] else None
        dord = [w[s]["terms"][BASE]["order"] - w[s]["terms"][BASE]["order_alt"] for s in seeds]
        dpx = ([w[s]["terms"][WALL]["pathwise_x"] - w[s]["terms"][BASE]["pathwise_x"]
                for s in seeds] if wa is not None else [np.nan, np.nan])  # fmt: skip

        def ratio(a, fd=fd):
            if np.isnan(fd).all():
                return "-"
            r = a.mean() / fd.mean()
            se = abs(r) * np.hypot(a.std(ddof=1) / len(a) ** 0.5 / a.mean(),
                                   fd.std(ddof=1) / len(fd) ** 0.5 / fd.mean())  # fmt: skip
            return f"{r:6.3f}+-{se:.3f}"

        sw = ""
        if g in SWITCHED:
            s0 = SWITCHED[g]
            sw = f"{fit.mean() / s0:.3f} {wall.mean() / s0:.3f} " + (
                f"{wa.mean() / s0:.3f}" if wa is not None else "")
        do, dose = mse(dord)
        dp, dpse = mse(dpx)
        print(f"{g:18s} {len(seeds):3d} {fd.mean():8.4f} {ratio(fit):>13s} {ratio(wall):>13s} "
              f"{ratio(wa) if wa is not None else '-':>14s} {do:+8.4f}+-{dose:.4f} "
              f"{dp:+8.4f}+-{dpse:.4f} {sw:>20s}")  # fmt: skip


if __name__ == "__main__":
    main()
