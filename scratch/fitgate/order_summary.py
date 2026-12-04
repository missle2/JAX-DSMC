"""Adjoint / FD per specular dump case before and after the wall-form order term (2026-12-01).

order_closure.py's per-seed deltas (order: wall - split; pathwise_x: the along-flight hit c
from the wall field) added to each dump's own production adjoint (its metadata), against the
case's FDs on the same seeds (unswitched: lab.finite_differences) and, where measured, the
switched FD (state at the capture's start fixed -- what the adjoint differentiates).

    PYTHONPATH=. python3 scratch/fitgate/order_summary.py
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scratch/fitlab")
import lab  # noqa: E402

OUT = Path("scratch/fitgate/out")
LAB = {"spec": "spec", "spec_h1000": "spec_h1000", "kn2": "spec_kn2", "kn10": "spec_kn10",
       "dt2": "spec_dt2", "2dt": "spec_2dt", "dt2_h600": "spec_dt2_h600",
       "2dt_h150": "spec_2dt_h150", "m03": "m03_spec", "m25": "m25_spec", "M3": None}  # fmt: skip
SWITCHED = {("spec", "radius"): 0.5339, ("spec", "mode2"): -0.8909,
            ("spec_h1000", "radius"): 0.5100, ("spec_h1000", "mode2"): -0.8040}  # fmt: skip


def switched_m3():
    rows = [json.loads(x) for p in Path("examples/mesh/results/fitgate").glob(
        "splitsw_c10_spec_M3_kn02_h0.05_s*.jsonl") for x in p.read_text().splitlines()]  # fmt: skip
    x = np.array([r["fd_L300"] for r in rows])
    return x.mean(), x.std(ddof=1) / len(x) ** 0.5, len(x)


def main():
    m3 = switched_m3()
    SWITCHED["M3", "radius"] = m3[0]
    print(f"M3 Kn0.2 switched FD (radius, L300): {m3[0]:.4f} +- {m3[1]:.4f} ({m3[2]} seeds)")
    print(f"{'case':10s} {'ctrl':6s} {'n':>2s} {'adjoint':>8s} {'d_order':>8s} {'d_px':>8s}"
          f"  {'FD (same seeds)':>16s}  {'before':>13s} {'order only':>10s} {'after':>13s}"
          f"   {'switched FD':>11s} {'before':>6s} {'after':>6s}")  # fmt: skip
    for case, labname in LAB.items():
        p = OUT / f"order_closure_{case}.json"
        if not p.exists():
            continue
        rows = json.loads(p.read_text())["rows"]
        fd = lab.finite_differences(labname) if labname else {}
        for c in ("radius", "mode2"):
            a = np.array([sum(r["prod"][c].values()) + r["prod_volume"][c] for r in rows])
            d_o = np.array([r["acc"]["wall"][c] - r["acc"]["split"][c] for r in rows])
            d_x = np.array([r["acc"]["dpx"][c] for r in rows])
            seeds = [r["seed"] for r in rows]
            have = [i for i, s in enumerate(seeds) if s in fd.get(c, {})]
            line = (f"{case:10s} {c:6s} {len(rows):2d} {a.mean():+8.4f} {d_o.mean():+8.4f} "
                    f"{d_x.mean():+8.4f}")  # fmt: skip
            if len(have) >= 2:
                f = np.array([fd[c][seeds[i]] for i in have])
                aa, oo, xx = a[have], d_o[have], d_x[have]

                def ratio(v, f=f):
                    se = np.std(v - f, ddof=1) / len(f) ** 0.5 / abs(f.mean())
                    return f"{v.mean() / f.mean():6.3f}+-{se:.3f}"

                line += (f"  {f.mean():+8.4f} (n {len(f):2d})  {ratio(aa)} "
                         f"{(aa + oo).mean() / f.mean():10.3f} {ratio(aa + oo + xx)}")  # fmt: skip
            else:
                line += f"  {'-':>16s}  {'-':>13s} {'-':>10s} {'-':>13s}"
            sw = SWITCHED.get((case, c))
            if sw is not None:
                line += (f"   {sw:+11.4f} {a.mean() / sw:6.3f} "
                         f"{(a + d_o + d_x).mean() / sw:6.3f}")  # fmt: skip
            print(line)


if __name__ == "__main__":
    main()
