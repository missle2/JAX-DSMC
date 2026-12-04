"""tan_ref (props_gt.py) with the hits' c from the wall-consistent field (order_closure.py
--perhit: c_out -> c_backward + (wall_out - split_out)), plus the order term's wall form, per
covered seed: the fully wall-consistent adjoint against the switched FD.

    PYTHONPATH=. python3 scratch/fitgate/props_gt_wall.py --case M3
"""
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, "scratch/fitlab")
sys.path.insert(0, "scratch/fitgate")
import order_closure as OC  # noqa: E402
import order_summary as OS  # noqa: E402
import props_gt  # noqa: E402
from props_tan import SLIM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="M3")
    a = ap.parse_args()
    gate = OC.CASES[a.case]
    h = np.load(OC.OUT / f"order_hits_{a.case}.npz")
    data = props_gt.load(gate)
    covered = sorted(set(h["seed"].tolist()))
    parts = []
    for d in data:
        c = np.full(len(d["step"]), np.nan)
        k = h["seed"] == d["seed"]
        c[h["hit"][k]] = d["c"][h["hit"][k]] + (h["wall_out"][k] - h["split_out"][k])
        parts.append(c)
    c_hit = np.concatenate(parts)
    base = props_gt.estimate(gate, verbose=False)
    wall = props_gt.estimate(gate, verbose=False, c_hit=c_hit)
    oc = {r["seed"]: r for r in json.loads((OC.OUT / f"order_closure_{a.case}.json")
                                           .read_text())["rows"]}  # fmt: skip
    sw = {**OS.SWITCHED}
    if a.case == "M3":
        sw["M3", "radius"] = OS.switched_m3()[0]
    for ctrl in base["controls"]:
        rows = []
        for i, s in enumerate(base["seeds"]):
            if s not in covered:
                continue
            m = json.loads((SLIM / f"{gate}_s{s}.json").read_text())
            pr = m["production"][ctrl]
            t = pr["terms"]["cell_along_pool_plane"]
            tot = sum(t.values()) + pr["volume"]
            d_order = (oc[s]["acc"]["wall"][ctrl] - oc[s]["acc"]["split"][ctrl]) if s in oc else 0.0
            rows.append((tot, base[ctrl, "prod"][i], base[ctrl, "tan_ref"][i],
                         wall[ctrl, "tan_ref"][i], d_order))
        r = np.array(rows)
        tot, prod, ref, refw, dor = r.T
        line = (f"{a.case} {ctrl:6s} seeds {len(r)}: prod px {prod.mean():+.4f}  tan_ref "
                f"{ref.mean():+.4f}  tan_ref+c_wall {refw.mean():+.4f} (d {np.mean(refw - ref):+.4f}"
                f"+-{np.std(refw - ref, ddof=1) / len(r) ** .5 if len(r) > 1 else 0:.4f})  "
                f"d_order {dor.mean():+.4f}")
        adj = {"prod": tot, "tan_ref": tot - prod + ref, "tan_ref+c_wall": tot - prod + refw,
               "+order_wall": tot - prod + refw + dor}
        s_ = sw.get((a.case, ctrl))
        line += "\n   adjoint " + "  ".join(f"{k} {v.mean():+.4f}" + (
            f" ({v.mean() / s_:.3f})" if s_ is not None else "") for k, v in adj.items())
        print(line)


if __name__ == "__main__":
    main()
