"""Fit-free order term from the M3 Kn0.2 order dumps (2026-12-01).

The slip population of a wall moved out by delta: the end-of-move (pre-collision) particles
within delta of the wall.  Approaching ones collide as v (nominal) or as R v (moved wall), so
dJ/d delta = int n_wall(v) [c(R v) - c(v)] dv over approaching v, and the outgoing density at
the wall is the mirrored incoming one: = lim_{b->0} (sum_{leaving, d<b} coll - sum_{approaching,
d<b} coll) / b, with each node's own realised increment (node_coll), no fit.  Against the run's
own order term (metadata) and the hit-weighted out side sum hit_coll / (|v_n| dt).
"""
import ast
import json

import numpy as np

C, R = np.array([5.0, 5.0]), 3.0
BANDS = (0.005, 0.01, 0.02, 0.04, 0.08)
rows = []
for s in range(8):
    p = f"scratch/fitlab/cache_slim/c10_spec_M3_kn02_s{s}"
    z = np.load(p + ".npz")
    meta = json.load(open(p + ".json"))
    prod = meta["production"]
    prod = (ast.literal_eval(prod) if isinstance(prod, str) else prod)["radius"]["terms"]["cell_along_pool_plane"]
    rel = z["node_x"] - C
    d = np.linalg.norm(rel, axis=1) - R
    vn = np.sum(z["node_v"][:, :2] * rel / (d + R)[:, None], axis=1)
    c = z["node_coll"].astype(float)
    row = {"prod": prod["order"]}
    for b in BANDS:
        m = d < b
        row[f"in{b}"] = -np.sum(c[m & (vn < 0)]) / b
        row[f"out{b}"] = np.sum(c[m & (vn > 0)]) / b
        row[f"n_in{b}"] = np.sum(m & (vn < 0)) / b
        row[f"n_out{b}"] = np.sum(m & (vn > 0)) / b
    hv = np.abs(np.sum(z["hit_v_pre"][:, :2] * z["hit_normal"][:, :2], 1))
    row["hit_out"] = np.sum(z["hit_coll"] / (hv * meta["dt"]))
    row["hit_n"] = np.sum(1 / (hv * meta["dt"]))
    rows.append(row)


def ms(k):
    x = np.array([r[k] for r in rows])
    return f"{x.mean():+.4f} +- {x.std(ddof=1) / len(x) ** 0.5:.4f}"


print("run's own order term", ms("prod"))
print("hit-weighted out side  sum hit_coll/(|vn| dt)", ms("hit_out"), " density", ms("hit_n"))
for b in BANDS:
    tot = np.array([r[f"in{b}"] + r[f"out{b}"] for r in rows])
    print(f"band {b:5.3f}: out {ms(f'out{b}')}  -in {ms(f'in{b}')}  order {tot.mean():+.4f} +- "
          f"{tot.std(ddof=1) / 8 ** .5:.4f}   density in {ms(f'n_in{b}')} out {ms(f'n_out{b}')}")

# the slipt route's own selection: a node slips only if its hit is within the NEXT (eps > 0) /
# LAST (eps < 0) move, d < min(eps, |v_n| dt): the backward's c on that selection predicts the
# route's central FD at each eps
print("\nroute prediction from the backward's c, selection d < min(eps, |v_n| dt):")
EPS = (0.1, 0.05, 0.025, 0.01, 0.005)
pred = {e: [] for e in EPS}
for s in range(8):
    p = f"scratch/fitlab/cache_slim/c10_spec_M3_kn02_s{s}"
    z = np.load(p + ".npz")
    dt = json.load(open(p + ".json"))["dt"]
    rel = z["node_x"] - C
    d = np.linalg.norm(rel, axis=1) - R
    vn = np.sum(z["node_v"][:, :2] * rel / (d + R)[:, None], axis=1)
    c = z["node_coll"].astype(float)
    for e in EPS:
        m = d < np.minimum(e, np.abs(vn) * dt)
        pred[e].append((np.sum(c[m & (vn > 0)]) - np.sum(c[m & (vn < 0)])) / e)
for e in EPS:
    x = np.array(pred[e])
    print(f"  eps {e:5.3f}: {x.mean():+.4f} +- {x.std(ddof=1) / len(x) ** 0.5:.4f}")
print("  measured route (128 seeds, central): eps 0.1 +0.0044 +- 0.0008, eps 0.05 +0.0100 +- 0.0016")
