"""Specular gates: gap to the finite difference (0.05 m) before and after replacing the fitted order
term by the slots' own collision increments (paired shifts of own_slot.py on the dumps)."""

import json
from pathlib import Path

import numpy as np
from reference_report import totals

ROOT = Path("examples/mesh/results/fitgate")
SHIFT = {  # own - fit and its standard error: radius, mode2, nose, side (own_slot.py)
    "c10_spec_M3_kn02": ((0.028, 0.023, 0.025, 0.001), (0.005, 0.003, 0.003, 0.001)),
    "c10_spec": ((0.011, 0.012, 0.012, -0.001), (0.003, 0.003, 0.003, 0.0005)),
    "c25_spec_m2": ((0.005, 0.004, 0.004, 0.0), (0.005, 0.004, 0.004, 0.0005)),
    "c10_spec_kn10": ((-0.001, -0.001, -0.001, 0.0), (0.0005,) * 4),
}
for gate, (sh, she) in SHIFT.items():
    adj, fds = {}, {}
    for p in (ROOT / "signed_adj/matched_plane").glob(f"reference_{gate}_*mapped_flight_s*.jsonl"):
        for r in map(json.loads, p.read_text().splitlines()):
            if r["gate"] == gate and "wf_weight_along" in r["controls"]["radius"]["terms"]:
                adj[r["seed"]] = r
    for p in (ROOT / "matched").glob(f"reffd_{gate}_shape_ladder_s*.jsonl"):
        for r in map(json.loads, p.read_text().splitlines()):
            fds[r["seed"]] = r
    s = 3 / np.mean([r["objective"] for r in fds.values()])
    print(gate, f"{len(adj)} adjoints {len(fds)} FDs")
    for i, c in enumerate(("radius", "mode2", "bump_nose", "bump_side")):
        a = s * np.array([totals(r, c)["wf_weight_along"] for r in adj.values()])
        f = s * np.array([r["fd"][f"{c}_0.05"] for r in fds.values()])
        g = a.mean() - f.mean()
        e = np.hypot(a.std(ddof=1) / len(a) ** 0.5, f.std(ddof=1) / len(f) ** 0.5)
        e2 = np.hypot(e, she[i])
        print(f"   {c:9s} FD {f.mean():+.3f}  gap {g:+.3f} ({g / e:+.1f} SE) -> {g + sh[i]:+.3f} ({(g + sh[i]) / e2:+.1f} SE)")  # fmt: skip
