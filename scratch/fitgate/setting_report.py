"""Change of the adjoint when one numerical setting is halved or doubled, on the same trajectories
(cluster group ``wallsetting``), in units of J / R.

    PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/setting_report.py
"""

import json
from pathlib import Path

import numpy as np
from reference_gate import SETTINGS
from reference_report import totals

ROOT = Path("examples/mesh/results/fitgate")
CONTROLS = ("radius", "mode2", "bump_nose", "bump_side")
CASES = {
    "c10_spec": ("signed_adj", "wf_weight_along"),
    "c10_hot_m2": ("trace_source/signed_adj", "trace_arrival"),
}


def load(folder, gate):
    out = {}
    for path in sorted((ROOT / folder).glob(f"matched_plane/reference_{gate}_slopes*.jsonl")):
        out |= {r["seed"]: r for r in map(json.loads, path.read_text().splitlines())}
    return out


def value(row, control, fit):
    shift = row["order_summary"]["shifts"]["direct1"][control] if row["diffuse"] else 0.0
    return 3.0 / row["objective"] * (totals(row, control)[fit] + shift)


def main():
    for gate, (folder, fit) in CASES.items():
        # the baseline of the same GPU type if it was run: trajectories differ between types
        base = load(f"{folder}/settings/production", gate) or load(folder, gate)
        size = np.linalg.norm([np.mean([value(r, c, fit) for r in base.values()]) for c in CONTROLS])
        print(f"{gate}: {len(base)} production adjoints, vector size {size:.3f}")
        for name in list(SETTINGS)[1:]:
            rows = load(f"{folder}/settings/{name}", gate)
            seeds = sorted(rows.keys() & base.keys())
            if len(seeds) < 2:
                continue
            for s in seeds:
                np.testing.assert_allclose(rows[s]["objective"], base[s]["objective"], rtol=1e-9)
            d = np.array([[value(rows[s], c, fit) - value(base[s], c, fit) for c in CONTROLS]
                          for s in seeds])  # fmt: skip
            m, e = d.mean(0), d.std(0, ddof=1) / len(seeds) ** 0.5
            text = "  ".join(f"{c} {a:+.4f}+-{b:.4f}" for c, a, b in zip(CONTROLS, m, e, strict=True))
            print(f"  {name:16s} n {len(seeds)}  {text}  vector {100 * np.linalg.norm(m) / size:.1f} %")


if __name__ == "__main__":
    main()
