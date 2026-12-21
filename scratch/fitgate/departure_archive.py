"""Overlap check on actual archived flights. Diagnostic only, no recursive feedback."""

import json
import numpy as np
from diffuse_order_replay import ROOT


def sample(path):
    dt = json.loads(path.with_suffix(".json").read_text())["config"]["dt"]
    with np.load(path) as z:
        q = 5 + 3 * z["hit_normal"][:, :2]
        x = z["hit_x"]
        v = z["hit_v"][:, :2]
        dx = z["hit_dx"][0]
        c = z["hit_coll"]
    tip = (q[:, 0] < 2.5) & (abs(q[:, 1] - 5) < 0.5)
    # Fraction of possible residual times where this ray remains in x>=2.
    stay = np.clip((q[:, 0] - 2) / np.maximum(-v[:, 0] * dt, 1.0e-15), 0, 1)
    crossed = x[:, 0] < 2
    pos = -(dx * v).sum(1) / (v * v).sum(1) * c / dt
    stats = []
    for cut in [0.5, 0.25, 0.125, 0.0625]:
        mask = tip & (stay >= cut) & (stay < 1)
        # Weight the uncrossed rays to the exposed mass of the crossed group.
        # This is unbiased for a phase-independent two-state reward under uniform phase.
        wt = (~crossed[mask]) / stay[mask] - 1
        stats.append([crossed[mask].sum() / crossed[tip].sum(), wt.mean(), wt @ pos[mask]])
    return stats


if __name__ == "__main__":
    for name in ("c10_diff_m2", "c10_hot_m2", "c25_diff_m2"):
        a = np.asarray([sample(path) for path in sorted(ROOT.glob(name + "_h600_s*.npz"))])
        print(name, len(a), "fraction, balance, shift, SE")
        print(np.column_stack([a.mean(0), a[:, :, 2].std(0, ddof=1) / np.sqrt(len(a))]))
