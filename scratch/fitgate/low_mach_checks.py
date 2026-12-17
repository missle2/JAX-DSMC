"""Compare wallref transfers with archived switched and component perturbations."""

from pathlib import Path

import numpy as np

from reference_report import FITS, rows, totals


ROOT = Path("examples/mesh/results/fitgate")


def report(label, x):
    x = np.asarray(list(x))
    print(f"{label:30s} {x.mean():+.8f} ± {x.std(ddof=1) / np.sqrt(len(x)):.8f}  n={len(x)}")


def indexed(data, count):
    result = {}
    for r in data:
        assert r["seed"] not in result
        result[r["seed"]] = r
    assert set(result) == set(range(count))
    return [result[i] for i in range(count)]


def check(gate):
    print(gate)
    fd = indexed(rows(ROOT, f"splitsw_{gate}_h0.05_s*.jsonl", False), 128)
    runs = list(rows(ROOT / "matched", f"reference_{gate}_slopes_*.jsonl", False))
    hm = indexed(rows(ROOT, f"{gate}_hm_base_s*.jsonl", False), 16)
    old = np.array([r["objective"] for r in hm[:8]])
    current = {}
    guarded = "wf_guarded"
    for mode in ("legacy", "edges", "mapped_flight"):
        data = indexed((r for r in runs if r["mode"] == mode), 8)
        obj = np.array([r["objective"] for r in data])
        if current:
            np.testing.assert_allclose(obj, nominal, rtol=1e-12)
        else:
            nominal = obj
            print("matching archived objectives", np.isclose(obj, old, rtol=1e-9, atol=1e-12).sum())
        control = [r["controls"]["radius"] for r in data]
        values = {
            f: np.array([totals(r, "radius")[f] for r in data]) for f in (FITS[1], FITS[2], guarded)
        }
        for f, x in values.items():
            report(mode + " " + f, x)
        shift = values[guarded] - values[FITS[1]]
        report(mode + " cubic change", shift)
        print("negative changes", (shift < 0).sum())
        pieces = {}
        for k in ("pathwise_x", "pathwise_v", "order", "timing", "pathwise_tally"):
            pieces[k] = np.array([r["terms"][guarded][k] for r in control])
            if k in ("pathwise_x", "pathwise_v"):
                report("cubic change " + k, pieces[k] - [r["terms"][FITS[1]][k] for r in control])
        pieces["volume"] = np.array([r["volume"] for r in control])
        np.testing.assert_allclose(sum(pieces.values()), values[guarded], atol=1e-12)
        current[mode] = pieces
        if mode != "legacy":
            for k in pieces:
                report(mode + " - legacy " + k, pieces[k] - current["legacy"][k])
    target = np.array([r["fd_L300"] for r in fd])
    report("FD 300", target)
    report("FD 1000 - 300", (r["fd_L1000"] - r["fd_L300"] for r in fd))
    adj = values[guarded]
    print(
        "guarded gap, independent SE",
        adj.mean() - target.mean(),
        np.sqrt(adj.var(ddof=1) / len(adj) + target.var(ddof=1) / len(target)),
    )
    if gate.endswith("M032"):
        loo = indexed(rows(ROOT, f"loo_{gate}_s*.jsonl", False), 128)
        np.testing.assert_allclose(
            [r["j_true"] for r in loo], [r["j_L300"][0] for r in fd], rtol=1e-10, atol=1e-12
        )
        report("true forward difference", (r["fd_true"] for r in loo))
        report("composite", (r["fd_comp"] for r in loo))
        report("true - composite", (r["fd_true"] - r["fd_comp"] for r in loo))
        for k in ("vel", "shift", "slip", "vol"):
            report("composite - without " + k, (r["fd_comp"] - r["fd_comp_no" + k] for r in loo))
    else:
        slip = indexed(rows(ROOT, f"slipt_{gate}_s*.jsonl", False), 128)
        for h in ("0.1", "0.05"):
            report(
                "slip central " + h,
                ((r["fd_slipt_radius_" + h] + r["fd_slipt_radius_-" + h]) / 2 for r in slip),
            )


if __name__ == "__main__":
    for case in ("c10_spec_M3_kn02", "c10_spec_M032"):
        check(case)
