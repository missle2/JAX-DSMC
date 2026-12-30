"""Two-width agreement on actual disk adjoints. Run with --trained after a NERSC pull."""

import argparse
import json
import numpy as np
from band_report import FD_NAME, ROOT
from regime_report import CONTROLS, load, gap, adjoint


def compare(gate, trained=False):
    name = FD_NAME.get(gate, gate)
    fd = load(ROOT / "matched", f"reffd_{name}_shape_ladder_s*.jsonl", name)
    if "spec" in gate:
        rows = load(
            ROOT / "signed_adj/matched_plane",
            f"reference_{gate}_slopes*_mapped_flight_s*.jsonl",
            gate,
        )
        methods = ["mapped"]
    else:
        folder = ROOT / ("nose_window" if trained else "disk_band") / "f2"
        rows = {}
        for seed in range(2048, 2052):
            path = folder / f"{gate}_{seed}.json"
            if not path.exists():
                print(gate, "missing", path)
                return False
            row = json.loads(path.read_text())
            assert row["gate"] == gate and row["seed"] == seed and not row.get("stuck", 0)
            if trained:
                for control in row["controls"].values():
                    base, new = (control["terms"][m] for m in ["wf_band", "wf_return"])
                    for term in (
                        "pathwise_v",
                        "pathwise_tally",
                        "score",
                        "timing",
                        "silhouette",
                        "order",
                    ):
                        np.testing.assert_allclose(base[term], new[term], rtol=1e-9, atol=1e-13)
            rows[seed] = row
        methods = ["wf_band", "wf_return"] if trained else ["wf_band"]
    for method in methods:
        print(gate, method, len(rows), len(fd))
        for width in ("0.05", "0.025"):
            z = []
            for c in CONTROLS:
                a = {
                    i: adjoint(r, c, False)
                    if method == "mapped"
                    else r["controls"][c]["total"][method]
                    for i, r in rows.items()
                }
                f = {i: r["fd"][c + "_" + width] for i, r in fd.items()}
                diff, se = gap(a, f)
                z.append(diff / se)
            print(width, np.round(z, 2), "pass" if np.max(np.abs(z)) <= 2 else "outside")
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trained", action="store_true")
    args = p.parse_args()
    print(*CONTROLS)
    gates = ["c10_hot_m2", "c25_diff_m2", "c10_diff_kn10_m2"]
    if not args.trained:
        gates += [
            "c10_diff_M3_kn02",
            "c10_spec",
            "c25_spec_m2",
            "c10_spec_M3_kn02",
            "c10_spec_kn10",
        ]
    if not all([compare(g, args.trained) for g in gates]):
        raise SystemExit("Incomplete adjoint results")
