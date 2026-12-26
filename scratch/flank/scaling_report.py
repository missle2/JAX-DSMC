"""The radius derivative (R/J units) from the carried value by flow similarity, against the
differences and the adjoint's own wall terms.  Rows from scaling_run.py.

A disk R(1+e) in the gas n is the disk R in the gas n(1+e), every length divided by 1+e.  The body
moves at the capture's start, so the stored state is dilated: its particles count 1-e and move by
-e(x - centre), while entering ones count 1+e:

  A  born - init - sum x.grad(lambda0)              (values only)
  B  J + half-C - 2 init - sum x.grad(lambda0)      (collision increments)
  A = B needs  born + init = J + half-C: density as particle count against F_num.
"""

import glob
import json
import re
from pathlib import Path

import numpy as np

OUT = Path("/tmp/own/scaling")
C = np.array([5.0, 5.0])


def ms(v):
    v = np.asarray(v, float)
    return f"{v.mean():+.3f}" + (f"+-{v.std(ddof=1) / len(v) ** 0.5:.3f}" if len(v) > 1 else "      ")


if __name__ == "__main__":
    groups = {}
    for f in sorted(glob.glob(str(OUT / "*_f*_*.npz"))):
        gate, fnum, seed = re.match(r"(.*)_f([\d.]+)_(\d+)\.npz", Path(f).name).groups()
        z = np.load(f)
        i, J = z["alive"], float(z["J"])
        x = z["x"][i] - C
        r = dict(born=z["born"].sum() / J, init=z["lam0"][i].sum() / J, halfC=z["coll"].sum() / J)
        for k in ("two", "one"):
            r["grad_" + k] = (x * z["gx_" + k][i]).sum() / J
        r["pair"] = r["born"] + r["init"] - 1 - r["halfC"]
        for k in ("two", "one"):
            r["A_" + k] = r["born"] - r["init"] - r["grad_" + k]
            r["B_" + k] = 1 + r["halfC"] - 2 * r["init"] - r["grad_" + k]
        own = Path(f"examples/mesh/results/fitgate/disk_level/f{fnum}/{gate}_{seed}.json")
        if own.exists():
            q = json.loads(own.read_text())
            t = q["controls"]["radius"]["total"]
            r["wall terms"] = 3 * t.get("wf_arrival", t["wf_weight_along"]) / q["objective"]
            r["J ratio"] = q["objective"] / J
        groups.setdefault((gate, fnum), []).append(r)
    for (gate, fnum), rows in groups.items():
        print(gate, "f" + fnum, "seeds", len(rows))
        fd = [json.loads(line) for f in glob.glob(
            f"examples/mesh/results/fitgate/matched/reffd_{gate}_shape_ladder*.jsonl")
            for line in open(f)]  # fmt: skip
        for h in ("0.1", "0.05", "0.025"):
            if fd:
                print("   FD h", h, ms([3 * q["fd"]["radius_" + h] / q["objective"] for q in fd]))
        for k in rows[0]:
            v = [q[k] for q in rows if k in q]
            print(f"   {k:11s}", ms(v))
