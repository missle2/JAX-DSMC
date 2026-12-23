"""2-D disk gates through the 3-D estimator (``disk_gate.py``) against the switched differences.

    PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/disk_report.py
"""

import json
from pathlib import Path

import numpy as np
from reference_report import gap
from regime_report import CONTROLS, R0, mean_se

ROOT = Path("examples/mesh/results/fitgate")


def main():
    for gate in ("c10_spec", "c10_diff_M3_kn02", "c10_hot_m2", "c25_diff_m2"):
        fds = {}
        for f in sorted((ROOT / "matched").glob(f"reffd_{gate}_shape_ladder*.jsonl")):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                if r["gate"] == gate and "radius_0.05" in r["fd"]:
                    fds.setdefault((r["seed_start"], r["seed"]), r)
        scale = R0 / np.mean([r["objective"] for r in fds.values()])
        for f in (2, 5):
            rows = [
                json.loads(p.read_text())
                for p in sorted((ROOT / f"disk_level/f{f}").glob(f"{gate}_2*.json"))
            ]
            fit = "wf_arrival" if "wf_arrival" in rows[0]["controls"]["radius"]["total"] else "wf_weight_along"  # fmt: skip
            print(f"\n{gate} f{f}: {len(rows)} adjoints ({fit}), {len(fds)} FDs, peak "
                  f"{max(r['peak_bytes'] or 0 for r in rows) / 2**30:.1f} GiB")  # fmt: skip
            for h in (0.05, 0.025):
                vec, ref, noise = [], [], 0.0
                for c in CONTROLS:
                    a = {(r["seed_start"], r["seed"]): scale * r["controls"][c]["total"][fit] for r in rows}  # fmt: skip
                    b = {s: scale * r["fd"][f"{c}_{h}"] for s, r in fds.items()}
                    (am, ase), (bm, bse) = mean_se(a.values()), mean_se(b.values())
                    d, se = gap(a, b)
                    print(f"  h {h:<5} {c:10s} adj {am:+.4f}+-{ase:.4f}  fd {bm:+.4f}+-{bse:.4f}  z {d / se:+.1f}")  # fmt: skip
                    vec.append(am)
                    ref.append(bm)
                    noise += ase**2 + bse**2
                vec, ref = np.array(vec), np.array(ref)
                size = np.linalg.norm(ref)
                print(f"    vector error {100 * np.linalg.norm(vec - ref) / size:.1f} % (expected "
                      f"{100 * noise**0.5 / size:.1f} %), cosine {vec @ ref / np.linalg.norm(vec) / size:.4f}")  # fmt: skip


if __name__ == "__main__":
    main()
