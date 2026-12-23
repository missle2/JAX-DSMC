"""Diffuse regime cases: variants, per-seed spread and term budget against the FD at 0.05 m.

    PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/regime_terms.py
"""

from pathlib import Path

import numpy as np
from reference_report import totals
from regime_report import CASES, CONTROLS, R0, load

ROOT = Path("examples/mesh/results/fitgate")

for gate, (diffuse, _) in CASES.items():
    folder = ROOT / "trace_source" if diffuse else ROOT
    adj = load(folder / "signed_adj/matched_plane",
               f"reference_{gate}_slopes*_mapped_flight_s*.jsonl", gate)  # fmt: skip
    fds = load(ROOT / "matched", f"reffd_{gate}_shape_ladder_s*.jsonl", gate)
    scale = R0 / np.mean([r["objective"] for r in fds.values()])
    print(f"\n{gate}  J adj {np.mean([r['objective'] for r in adj.values()]):.5g} "
          f"fd {np.mean([r['objective'] for r in fds.values()]):.5g}")  # fmt: skip
    first = next(iter(adj.values()))
    for c in ("radius", "mode2", "bump_nose", "bump_side"):
        f = scale * np.mean([r["fd"][f"{c}_0.05"] for r in fds.values()])
        f1 = scale * np.mean([r["fd"][f"{c}_0.1"] for r in fds.values()])
        print(f" {c}: FD(.05) {f:+.4f} FD(.1) {f1:+.4f}")
        order = first.get("order_summary", {}).get("shifts", {})
        for name in totals(first, c):
            v = scale * np.array([totals(r, c)[name] for r in adj.values()])
            s = {k: scale * np.mean([r["order_summary"]["shifts"][k][c] for r in adj.values()])
                 for k in order}  # fmt: skip
            print(f"   {name:24s} mean {v.mean():+.4f} se {v.std(ddof=1) / len(v)**0.5:.4f} "
                  f"med {np.median(v):+.4f} min {v.min():+.3f} max {v.max():+.3f} "
                  + (" ".join(f"{k} {x:+.4f}" for k, x in s.items())))  # fmt: skip
        fit = "trace_arrival" if diffuse else "wf_weight_along"
        t = [r["controls"][c]["terms"][fit] for r in adj.values()]
        print("   terms", {k: f"{scale * np.mean([x[k] for x in t]):+.4f}" for k in t[0]},
              f"vol {scale * np.mean([r['controls'][c]['volume'] for r in adj.values()]):+.4f}")  # fmt: skip
