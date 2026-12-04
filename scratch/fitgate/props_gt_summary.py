"""Adjoint / FD per specular dump case with pathwise_x through the exact wall-frame split and
the pooled along-wall slope (props_gt.py: tan_ref), against production and tan_raw; same
seeds' unswitched FDs and the switched FDs where measured.

    PYTHONPATH=. python3 scratch/fitgate/props_gt_summary.py
"""
import json
import sys

import numpy as np

sys.path.insert(0, "scratch/fitlab")
sys.path.insert(0, "scratch/fitgate")
import lab  # noqa: E402
import order_summary as OS  # noqa: E402
import props_gt  # noqa: E402
from props_tan import SLIM  # noqa: E402
from props_tan_summary import CASES, LABN  # noqa: E402

EST = ("prod", "tan_raw", "tan_ref")


def main():
    m3 = OS.switched_m3()
    sw = {**OS.SWITCHED, ("M3", "radius"): m3[0]}
    print(f"{'case':10s} {'ctrl':6s} {'FD':>8s} " + " ".join(f"{e:>13s}" for e in EST)
          + "   switched: " + " ".join(EST))
    for case, gate in CASES.items():
        if not list(SLIM.glob(f"{gate}_s*.npz")):
            continue
        est = props_gt.estimate(gate, verbose=False)
        fd = lab.finite_differences(LABN[case]) if LABN.get(case) else {}
        for c in est["controls"]:
            tot = []
            for s in est["seeds"]:
                m = json.loads((SLIM / f"{gate}_s{s}.json").read_text())
                pr = m["production"][c]
                tot.append(sum(pr["terms"]["cell_along_pool_plane"].values()) + pr["volume"])
            tot = np.array(tot)
            alt = {e: tot - est[c, "prod"] + est[c, e] for e in EST}
            have = [i for i, s in enumerate(est["seeds"]) if s in fd.get(c, {})]
            line = f"{case:10s} {c:6s} "
            if len(have) >= 2:
                f = np.array([fd[c][est['seeds'][i]] for i in have])
                line += f"{f.mean():+8.4f} " + " ".join(
                    f"{alt[e][have].mean() / f.mean():6.3f}+-"
                    f"{np.std(alt[e][have] - f, ddof=1) / len(f) ** .5 / abs(f.mean()):.3f}"
                    for e in EST)
            else:
                line += f"{'-':>8s} " + " ".join(f"{alt[e].mean():+13.4f}" for e in EST)
            s_ = sw.get((case, c))
            if s_ is not None:
                line += f"   {s_:+.4f}: " + " ".join(f"{alt[e].mean() / s_:.3f}" for e in EST)
            print(line, flush=True)


if __name__ == "__main__":
    main()
