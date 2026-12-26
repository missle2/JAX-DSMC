"""Does the measured derivative drift with the step h, and is the outward half different from the
inward half?  Matched seeds, R/J units.  The disk (R = 3, centre 5, 5) touches faces of the 0.5 m
collision grid at the nose and at both flanks."""
import glob
import json

import numpy as np

R = "examples/mesh/results/fitgate/matched/"
H = np.array([0.1, 0.05, 0.025, 0.0125])
ms = lambda v: f"{v.mean():+.3f}+-{v.std(ddof=1) / len(v) ** 0.5:.3f}"  # noqa: E731
for g in ("c10_hot_m2", "c10_diff_M3_kn02", "c25_diff_m2", "c10_diff_kn10", "c10_spec",
          "c10_spec_M3_kn02", "c25_spec_m2"):  # fmt: skip
    rows = {}
    for f in glob.glob(R + f"reffd_{g}_shape_ladder_s*.jsonl"):
        rows |= {r["seed"]: r for r in map(json.loads, open(f))}
    if not rows:
        print(g, "no ladder")
        continue
    J = np.array([r["objective"] for r in rows.values()])
    s = 3 / J.mean()
    print(f"{g}: {len(rows)} seeds; central by h = {H.tolist()}; drift .1 -> .05 and .05 -> .025 (paired)")
    for c in ("radius", "mode2", "bump_nose", "bump_side"):
        e = np.array([[r["endpoints"][f"{c}_{h}"] for h in H] for r in rows.values()])
        cen = s * (e[..., 0] - e[..., 1]) / (2 * H)
        out, inn = s * (e[..., 0] - J[:, None]) / H, s * (J[:, None] - e[..., 1]) / H
        print(f"  {c:9s}", *[ms(cen[:, i]) for i in range(4)], "| drift", ms(cen[:, 1] - cen[:, 0]),
              ms(cen[:, 2] - cen[:, 1]), "| outward/inward at .1, .05:", *[f"{ms(out[:, i])} / {ms(inn[:, i])}" for i in (0, 1)])  # fmt: skip
