"""Half the difference of the outward and inward one-sided slopes, K(h) = (f(h) + f(-h) - 2 f(0)) /
(2 h), matched seeds, R/J units.  Smooth curvature: K falls as h.  A kink at the nominal shape: K is
constant.  A flank-only kink has K(radius) = K(side) = K(mode2) up to the bump's width, 0 at the nose."""
import glob
import json

import numpy as np

R = "examples/mesh/results/fitgate/matched/"
H = np.array([0.1, 0.05, 0.025])
for g in ("c10_hot_m2", "c10_diff_M3_kn02", "c25_diff_m2", "c10_diff_kn10", "c10_spec",
          "c10_spec_M3_kn02", "c25_spec_m2"):  # fmt: skip
    rows = {}
    for f in glob.glob(R + f"reffd_{g}_shape_ladder_s*.jsonl"):
        rows |= {r["seed"]: r for r in map(json.loads, open(f))}
    J = np.array([r["objective"] for r in rows.values()])
    s, K = 3 / J.mean(), {}
    for c in ("radius", "mode2", "bump_nose", "bump_side"):
        e = np.array([[r["endpoints"][f"{c}_{h}"] for h in H] for r in rows.values()])
        K[c] = s * (e.sum(-1) - 2 * J[:, None]) / (2 * H)
    K["flank avg"] = (K["radius"] + K["mode2"] + K["bump_side"]) / 3
    print(f"{g} ({len(J)} seeds)")
    for c, k in K.items():
        m, cov = k.mean(0), np.cov(k.T) / len(k)
        W, fit = np.linalg.inv(cov), []
        for a in (np.ones(3), H / 0.1):  # kink, curvature
            amp = a @ W @ m / (a @ W @ a)
            fit.append((amp, (a @ W @ a) ** -0.5, (m - amp * a) @ W @ (m - amp * a)))
        X = np.stack([np.ones(3), H / 0.1], 1)
        C = np.linalg.inv(X.T @ W @ X)
        both = C @ X.T @ W @ m
        print(f"  {c:9s}", " ".join(f"{a:+.3f}+-{b:.3f}" for a, b in zip(m, np.sqrt(np.diag(cov)))),
              f"| kink only {fit[0][0]:+.3f} chi2 {fit[0][2]:.1f} | curvature only {fit[1][0]:+.3f} chi2 {fit[1][2]:.1f}"
              f" | both: kink {both[0]:+.3f}+-{C[0, 0] ** .5:.3f}")  # fmt: skip
