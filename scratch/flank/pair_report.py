"""Fixed-band projection of paired position-slope changes on archived disks."""

import csv
from pathlib import Path
import sys
import numpy as np
from return_gate import ROOT, NAMES, stats, target
from regime_report import load, adjoint, gap


def bands(gate):
    if "spec" not in gate:
        yield from target(gate, ("0.05", "0.025", "0.1"))
        return
    if gate == "c03_spec_m2":
        return
    adj = load(
        ROOT / "signed_adj/matched_plane", f"reference_{gate}_slopes*_mapped_flight_s*.jsonl", gate
    )
    fd = load(ROOT / "matched", f"reffd_{gate}_shape_ladder_s*.jsonl", gate)
    unit = 3 / np.mean([r["objective"] for r in fd.values()])
    for width in ("0.05", "0.1", "0.025", "0.0125"):
        vals = []
        for control in NAMES:
            a = {i: adjoint(r, control, False) for i, r in adj.items()}
            f = {i: r["fd"][control + "_" + width] for i, r in fd.items()}
            vals.append(gap(a, f))
        yield width, *(np.array(vals).T * unit)


def report(writer, gate, tag=""):
    stride = 75 if "diff" in gate else 25
    count = 4 if "kn10" in gate else 8
    deltas, hits = [], []
    for seed in range(count):
        suffix = f"_{gate}_{stride}_{seed}.npz"
        with np.load("/tmp/pairplane" + tag + suffix) as z:
            a = z["slope"].sum(0)
            old = Path("/tmp/" + ("returnlaw" if "spec" in gate else "retfullv20.4_0.58") + suffix)
            if old.exists():
                with np.load(old) as b:
                    np.testing.assert_array_equal(z["steps"], b["steps"])
                    np.testing.assert_allclose(a[:, 0], b["slope"].sum(0)[:, 0], atol=1e-11)
            hits.append(z["values"].mean(0))
            deltas.append(a[:, 1:] - a[:, :1])
            for name, row in zip(NAMES, a):
                writer.writerow([gate, tag or "default", stride, seed, name, *row, *hits[-1]])
    m, e = stats(deltas)
    print(
        gate,
        tag,
        "hit",
        np.mean(hits, 0).round(2),
        "pair",
        m[:, 1].round(5),
        "se",
        e[:, 1].round(5),
        "slab",
        m[:, 2].round(5),
        "se",
        e[:, 2].round(5),
    )
    for width, g, err in bands(gate):
        print(width, (np.column_stack([g, g[:, None] + m]).T / err).round(2))


if __name__ == "__main__":
    with Path(sys.argv[1]).open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        models = ["baseline", "tag", "pair", "slab"]
        w.writerow(
            ["gate", "mesh", "stride", "seed", "control", *models, *("hit_" + s for s in models)]
        )
        if "--curved" in sys.argv:
            for gate in ("c10_hot_m2", "c10_spec", "c10_spec_M3_kn02"):
                for tag in ("disk", "uniform"):
                    report(w, gate, tag)
            sys.exit(0)
        for g in (
            "c10_hot_m2",
            "c10_diff_kn10_m2",
            "c10_spec",
            "c10_spec_M3_kn02",
            "c25_spec_m2",
            "c10_spec_kn10",
            "c03_spec_m2",
            "c25_diff_m2",
        ):
            report(w, g)
        report(w, "c10_hot_m2", "wide")
