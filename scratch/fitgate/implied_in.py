"""Diffuse gates: the fitted order term by control, plain / bounded / wall forms, with the sums of the
remaining terms, to size how wrong the incoming estimate would have to be.  R / J units."""

import json
from pathlib import Path

import numpy as np

ROOT = Path("examples/mesh/results/fitgate")
for gate in ("c10_diff_M032_h1000", "c10_diff_M3_kn02", "c10_diff_kn10", "c10_hot_m2", "c25_diff_m2"):
    adj = {}
    for sub in ("", "departure", "trace_source"):
        d = ROOT / sub / "signed_adj/matched_plane"
        for p in d.glob(f"reference_{gate}_slopes*_mapped_flight_s*.jsonl"):
            for r in map(json.loads, p.read_text().splitlines()):
                if r["gate"] == gate and "order_summary" in r:
                    adj[(sub, r["seed"])] = r
    J = np.mean([r["objective"] for r in adj.values()])
    print(gate, len(adj))
    for c in ("radius", "mode2", "bump_nose", "bump_side"):
        t = [r["controls"][c]["terms"]["wf_weight_along"] for r in adj.values()]
        q = {k: 3 / J * np.array([x[k] for x in t]) for k in ("order_alt", "order", "timing", "silhouette", "score")}  # fmt: skip
        q["direct1"] = q["order_alt"] + 3 / J * np.array([r["order_summary"]["shifts"]["direct1"][c] for r in adj.values()])  # fmt: skip
        print(f"   {c:9s} " + "  ".join(f"{k} {v.mean():+.3f}+-{v.std(ddof=1) / len(v) ** 0.5:.3f}" for k, v in q.items()))  # fmt: skip
