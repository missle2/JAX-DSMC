"""Specular gates: the slope fit with its own outgoing increment against the one sharing the order
term's (``*_guarded`` / ``*_guarded_wall``), paired, and both gaps to the FD at 0.05 m."""

import json
from pathlib import Path

import numpy as np
from reference_report import totals

ROOT = Path("examples/mesh/results/fitgate")
A, B = "wf_endpoint_guarded", "wf_endpoint_guarded_wall"
for gate in ("c10_spec_M032_h1000", "c10_spec_M3_kn02", "c10_spec", "c25_spec_m2", "c10_spec_kn10"):
    rows, fds = {}, {}
    for p in (ROOT / "signed_adj/matched_plane").glob(f"reference_{gate}_*mapped_flight_s*.jsonl"):
        for r in map(json.loads, p.read_text().splitlines()):
            if r["gate"] == gate and B in r["controls"]["radius"]["terms"]:
                rows[r["seed"]] = r
    for p in (ROOT / "matched").glob(f"reffd_{gate}_shape_ladder_s*.jsonl"):
        for r in map(json.loads, p.read_text().splitlines()):
            fds[r["seed"]] = r
    if not rows:
        print(gate, "no paired rows")
        continue
    s = 3 / np.mean([r["objective"] for r in fds.values()])
    print(gate, len(rows), len(fds))
    for c in ("radius", "mode2", "bump_nose", "bump_side"):
        a, b = (s * np.array([totals(r, c)[k] for r in rows.values()]) for k in (A, B))
        f = s * np.array([r["fd"][f"{c}_0.05"] for r in fds.values()])
        fse = f.std(ddof=1) / len(f) ** 0.5
        z = [(v.mean() - f.mean()) / np.hypot(v.std(ddof=1) / len(v) ** 0.5, fse) for v in (a, b)]
        d = b - a
        print(f"   {c:9s} shared - own {d.mean():+.4f}+-{d.std(ddof=1) / len(d) ** 0.5:.4f}  gap SE {z[0]:+.1f} -> {z[1]:+.1f}")
