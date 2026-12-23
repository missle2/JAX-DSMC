"""Diffuse cases: gap of the adjoint to the finite difference (all widths, GLS) for each form of the
collision-order term, before and after the measured silhouette correction.  Dimensionless.

``fit`` the plain two-sided fit (order_alt), ``direct1`` its bounded weights (the paper's), ``kinetic2``
the softer bound, ``wall`` the virtual-partner form (order).  ``sil`` = silhouette shift measured on the
saved histories (sil_fitfree.py; M 3 not available).

    PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/order_forms.py
"""

import json
from pathlib import Path

import numpy as np
from reference_report import totals

ROOT = Path("examples/mesh/results/fitgate")
FIT = "wf_weight_along"
CON = ("radius", "mode2", "bump_nose", "bump_side")
H = ("0.1", "0.05", "0.025", "0.0125")
SIL = {  # hybrid - production, sil_fitfree.py, (radius, mode2, nose, side)
    "c10_diff_M032_h1000": (-0.023, -0.005, 0.002, -0.009),
    "c10_diff_kn10": (0.039, -0.038, 0.000, 0.038),
    "c10_hot_m2": (0.013, -0.015, 0.000, 0.016),
    "c25_diff_m2": (0.013, -0.008, 0.002, 0.010),
}


def rows(folder, pattern):
    out = {}
    for p in sorted(folder.glob(pattern)):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            out[r["seed"]] = r
    return out


for gate in ("c10_diff_M032_h1000", "c10_diff_M3_kn02", "c10_diff_kn10", "c10_hot_m2", "c25_diff_m2"):
    adj = {}
    for sub in ("", "departure", "trace_source"):
        d = rows(ROOT / sub / "signed_adj/matched_plane",
                 f"reference_{gate}_slopes*_mapped_flight_s*.jsonl")  # fmt: skip
        adj.update({(sub, k): r for k, r in d.items() if r["gate"] == gate and "order_summary" in r})
    fds = [r for r in rows(ROOT / "matched", f"reffd_{gate}_shape_ladder_s*.jsonl").values()]
    s = 3 / np.mean([r["objective"] for r in fds])
    traced = [r for (sub, _), r in adj.items() if sub == "trace_source"]
    print(f"\n{gate}: {len(adj)} adjoints ({len(traced)} traced), {len(fds)} FDs")
    for i, c in enumerate(CON):
        f = s * np.array([[r["fd"][f"{c}_{h}"] for h in H] for r in fds])
        w = np.linalg.solve(np.cov(f.T) / len(f), np.ones(4))
        fd, fse = w @ f.mean(0) / w.sum(), w.sum() ** -0.5
        t = {k: s * np.array([r["controls"][c]["terms"][FIT][k] for r in adj.values()])
             for k in ("order", "order_alt")}  # fmt: skip
        base = s * np.array([totals(r, c)[FIT] for r in adj.values()])
        thin = 0.0 if not traced else s * np.mean([totals(r, c)["trace_arrival"] - totals(r, c)[FIT] for r in traced])
        sh = {k: s * np.array([r["order_summary"]["shifts"][k][c] for r in adj.values()])
              for k in ("direct1", "kinetic2")}  # fmt: skip
        sil = SIL.get(gate, (0,) * 4)[i]
        line = f"  {c:9s} FD {fd:+.3f}+-{fse:.3f} |"
        for name, v in (("fit", base), ("direct1", base + sh["direct1"]),
                        ("kinetic2", base + sh["kinetic2"]), ("wall", base - t["order_alt"] + t["order"])):  # fmt: skip
            g, e = v.mean() + thin - fd, np.hypot(v.std(ddof=1) / len(v) ** 0.5, fse)
            line += f" {name} {g:+.3f} ({g / e:+.1f}) sil {g + sil:+.3f} ({(g + sil) / e:+.1f}) |"
        print(line)
