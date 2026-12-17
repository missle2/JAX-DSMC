"""Supplement reference_report.py with paired step, slope and order checks."""

from pathlib import Path

import numpy as np

from reference_report import FITS, gap, rows, totals


def main():
    root = Path("examples/mesh/results/fitgate")
    folder = root / "matched"
    cases = list(rows(folder, "reference_*_s*-*.jsonl", False))
    print(len(cases), "rows,", sum(r["stuck"] for r in cases), "stuck")
    rates = {r["seed"]: r["fd"] for r in rows(folder, "reffd_*validation_s*.jsonl", False)}
    assert set(rates) == set(range(128))
    for gate in ("c25_spec_m2", "c10_spec", "c10_diff"):
        sample = {r["seed"]: r for r in cases if r["gate"] == gate and r["mode"] == "mapped_flight"}
        assert set(sample) == set(range(8 if gate == "c10_spec" else 16))
        print(gate)
        for fit in (*FITS[:2], "wf_guarded"):
            sine = [totals(r, "mode2s")[fit] for r in sample.values()]
            print(fit, "sine RMS", np.sqrt(np.mean(np.square(sine))))
        for control in ("radius", "mode2"):
            print(control)
            for fit in (*FITS[:2], "wf_guarded"):
                parts = [r["controls"][control]["terms"][fit] for r in sample.values()]
                print(
                    fit,
                    "x, v",
                    *(np.mean([p[k] for p in parts]) for k in ("pathwise_x", "pathwise_v")),
                )
            if gate == "c25_spec_m2":
                adj = {i: totals(r, control)["wf_guarded"] for i, r in sample.items()}
                for power in (1, 2):
                    weight = 1 / (2**power - 1)
                    target = {
                        i: (1 + weight) * f[control + "_0.05"] - weight * f[control + "_0.1"]
                        for i, f in rates.items()
                    }
                    print(
                        "extrapolation power, FD, gap, SE",
                        power,
                        np.mean(list(target.values())),
                        *gap(adj, target),
                    )
                wall = {i: adj[i] - r["controls"][control]["volume"] for i, r in sample.items()}
                for h in ("0.05", "0.025"):
                    target = {
                        i: f[control + "_0.1"] - f[control + "_volume_" + h]
                        for i, f in rates.items()
                    }
                    print("shape minus rate, bulk h, gap, SE", h, *gap(wall, target))
            elif gate == "c10_diff":
                suffix = "_m2" if control == "mode2" else ""
                target = {
                    r["seed"]: r["fd_L300"]
                    for r in rows(root, f"splitsw_c10_diff{suffix}_h0.05_s*.jsonl", False)
                }
                assert set(target) == set(range(128))
                for fit in (FITS[0], "wf_guarded", "wf_endpoint_guarded_wall"):
                    # Exploratory substitution only. The registered diffuse total uses order_alt.
                    alt = {}
                    for i, r in sample.items():
                        p = r["controls"][control]["terms"][fit]
                        alt[i] = totals(r, control)[fit] + p["order"] - p["order_alt"]
                    print(
                        fit,
                        "wall order, mean, gap, SE",
                        np.mean(list(alt.values())),
                        *gap(alt, target),
                    )


if __name__ == "__main__":
    main()
