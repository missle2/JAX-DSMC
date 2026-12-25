"""Terms and paired source changes of the stored diffuse adjoints, side control and the rest."""
import json
from pathlib import Path

import numpy as np

R = Path("examples/mesh/results/fitgate")
DIRS = ("signed_adj/matched_plane", "departure/signed_adj/matched_plane", "trace_source/signed_adj/matched_plane")
CON = ("radius", "mode2", "bump_nose", "bump_side")
for g in ("c10_diff_kn10", "c10_diff_M032_h1000", "c10_diff_M3_kn02", "c10_hot_m2", "c25_diff_m2"):
    rows = []
    for d in DIRS:
        for f in sorted((R / d).glob(f"reference_{g}_slopes*_mapped_flight_s*.jsonl")):
            rows += [r for r in map(json.loads, open(f)) if r["gate"] == g]
    s = 3 / np.mean([r["objective"] for r in rows])
    print(g, len(rows), "window", rows[0].get("steps"))
    for c in CON:
        t = [r["controls"][c]["terms"]["wf_weight_along"] for r in rows]
        text = " ".join(f"{k} {s * np.mean([q[k] for q in t]):+.3f}({s * np.std([q[k] for q in t], ddof=1) / len(t)**.5:.3f})" for k in t[0])
        print("  ", c, text, f"volume {s * np.mean([r['controls'][c]['volume'] for r in rows]):+.3f}")
        for a, b in (("trace_arrival", "wf_weight_along"), ("trace_local", "trace_arrival"), ("trace_stay", "trace_arrival"),
                     ("departure", "wf_weight_along"), ("departure_full", "wf_weight_along"),
                     ("wf_weight_along_wall", "wf_weight_along"), ("wf_weight_wall", "wf_weight")):
            q = [s * (r["controls"][c]["terms"][a]["pathwise_x"] - r["controls"][c]["terms"][b]["pathwise_x"])
                 for r in rows if a in r["controls"][c]["terms"] and b in r["controls"][c]["terms"]]
            if len(q) > 1:
                print(f"       {a} - {b}: {np.mean(q):+.4f}+-{np.std(q, ddof=1) / len(q)**.5:.4f} n{len(q)}")
