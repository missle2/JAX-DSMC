"""Change of the adjoint when one numerical setting is halved or doubled, on the same trajectories
(cluster groups ``papersettings`` and, for the unchanged runs, ``paperdisk``), in units of J / R.

    PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/setting_report.py
"""

import json
from pathlib import Path

import numpy as np
from reference_gate import SETTINGS

ROOT = Path("examples/mesh/results/fitgate/paper/disk")
CONTROLS = ("radius", "mode2", "bump_nose", "bump_side")


def load(folder, gate):
    return {r["seed"]: r for r in
            (json.loads(p.read_text()) for p in folder.glob(f"f2/{gate}_*.json"))}  # fmt: skip


def values(row):
    """``f64[4]``: the controls' total derivatives of the paper's adjoint, over J / R."""
    totals = [row["controls"][c]["total"] for c in CONTROLS]
    return 3.0 / row["objective"] * np.array([next(iter(t.values())) for t in totals])


def main():
    for gate in ("c10_spec", "c10_hot_m2"):
        base = load(ROOT, gate)
        size = np.linalg.norm(np.mean([values(r) for r in base.values()], axis=0))
        print(f"{gate}: {len(base)} production adjoints, vector size {size:.3f}")
        for name in list(SETTINGS)[1:]:
            rows = load(ROOT / name, gate)
            seeds = sorted(rows.keys() & base.keys())
            if len(seeds) < 2:
                continue
            for s in seeds:  # the same gas: the same card type and code
                np.testing.assert_allclose(rows[s]["objective"], base[s]["objective"], rtol=1e-9)
            d = np.array([values(rows[s]) - values(base[s]) for s in seeds])
            m, e = d.mean(0), d.std(0, ddof=1) / len(seeds) ** 0.5
            text = "  ".join(f"{c} {a:+.4f}+-{b:.4f}" for c, a, b in zip(CONTROLS, m, e, strict=True))
            print(f"  {name:16s} n {len(seeds)}  {text}  vector {100 * np.linalg.norm(m) / size:.1f} %")


if __name__ == "__main__":
    main()
