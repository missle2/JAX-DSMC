"""Whole, velocity and collision-rate pulse checks, plus flank and order comparisons."""

from functools import partial
import numpy as np
from reference_report import totals, rows, gap
from wallnext_checks import adj, check, fit, root, stat

OUT = root / "focus"
NAMES = (
    "raw",
    "linear",
    "mean",
    "via_linear8",
    "via_linear4",
    "via_linear2",
    "via_linear1",
    "direct1",
    "v1",
    "vy1",
    "vy2",
    "kinetic1",
    "kinetic2",
)


def compare_samples(label, x, y, *, adj_ids, fd_ids):
    delta, se = gap(dict(zip(adj_ids, x, strict=True)), dict(zip(fd_ids, y, strict=True)))
    independent = np.hypot(np.std(x, ddof=1) / np.sqrt(len(x)), np.std(y, ddof=1) / np.sqrt(len(y)))
    print(
        label,
        len(x),
        len(y),
        stat(x),
        stat(y),
        f"gap {delta:+.7g} ± {independent:.4g}, shared-ID SE {se:.4g}",
    )


def early(g, ff, report):
    c = "mode2" if g == "c10_spec" else "radius"
    a, b = adj(g), adj(g + "_h1000")
    assert check(a, b) == len(a)

    def pieces(r):
        t = r["controls"][c]
        return np.array(
            [
                totals(r, c)[fit],
                t["terms"][fit]["pathwise_v"],
                t["volume"],
                t["terms"][fit]["pathwise_x"],
            ]
        )

    delta = np.array([pieces(j) - pieces(i) for i, j in zip(a, b)])
    vol = ff["bulk_0.05"] + ff["sliver_0.01"]
    report("volume", delta[:, 2], vol)
    for h, e in ((0.05, 0.0125), (0.025, 0.00625)):
        whole = ff[f"whole_{h}"]
        v = ff[f"velocity_{e}"]
        report(f"whole h={h}", delta[:, 0], whole)
        report(f"velocity h={e}", delta[:, 1], v)
        report(f"position h={e}", delta[:, 3], ff[f"position_{e}"])
        report(
            "remaining incl. position and order",
            delta[:, 0] - delta[:, 1] - delta[:, 2],
            whole - v - vol,
        )


def compare(g, offset=False):
    path = g + ("_offset" if offset else "")
    data = list(rows(OUT, f"focus_{path}_s*.jsonl", False))
    tag = f"{g}_slopes_transfer_order"
    folder = OUT / "matched_plane"
    probe = list(rows(folder, f"reference_{tag}_mapped_flight_s*.jsonl", False))
    if not offset and g in ("c10_diff_M3_kn02", "c10_hot_m2", "c25_diff_m2"):
        print(g, "order probes", len(probe), "of 8")
    if not data and (offset or not probe):
        return
    assert len({r["seed"] for r in data}) == len(data)
    print(path)
    ff = {k: np.array([r["fd"][k] for r in data]) for k in data[0]["fd"]} if data else {}
    previous = adj(g)
    by_seed = {r["seed"]: r for r in previous}
    if not offset:
        shared = [r for r in data if r["seed"] in by_seed]
        print(
            "matching nominal FD objectives",
            check([by_seed[r["seed"]] for r in shared], shared),
            "of",
            len(shared),
        )
    report = partial(
        compare_samples, adj_ids=[r["seed"] for r in previous], fd_ids=[r["seed"] for r in data]
    )
    if "spec" in g:
        suffix = "_m2" if g == "c10_spec" else ""
        lag = {
            r["seed"]: r["fd_L1000"] - r["fd_L300"]
            for r in rows(root, f"splitsw_{g}{suffix}_h0.05_s*.jsonl", False)
        }
        pair = [(r["fd"]["whole_0.05"], lag[r["seed"]]) for r in data if r["seed"] in lag]
        if len(pair) > 1:
            pulse, prior = np.array(pair).T
            print("matched prior lag, pulse minus lag", len(pair), stat(prior), stat(pulse - prior))
        print("pulse .05 minus .025", stat(ff["whole_0.05"] - ff["whole_0.025"]))
        early(g, ff, report)
        return

    def responses(r):
        return np.array([totals(r, c)[fit] for c in ("radius", "mode2")])

    base = np.array([responses(r) for r in previous])
    for k, v in ff.items():
        if offset:
            print("offset FD only", k, len(v), stat(v))
        else:
            report(k, base[:, 0] - base[:, 1], v)
    if offset:
        return
    if not probe:
        return
    assert len({r["seed"] for r in probe}) == len(probe)
    results = []
    for r in probe:
        baseline = by_seed[r["seed"]]
        if not check([baseline], [r]) or not np.allclose(
            responses(r), responses(baseline), rtol=1e-5, atol=1e-8
        ):
            print(
                "WARNING replay differs from prior run, use within-probe contrasts only",
                r["seed"],
                r["objective"] - baseline["objective"],
                responses(r) - responses(baseline),
            )
    for r in probe:
        with np.load(folder / tag / f"s{r['seed']}.npz") as z:
            n = z["n"]
            basis = np.stack([np.ones(len(n)), n[:, 0] ** 2 - n[:, 1] ** 2])
            part = z["part"]
            jump = part[:, 1] - part[:, 0]
            incoming = part[:, 1, :1] - part[:, 0, 1:]
            jump = np.column_stack([jump, incoming])
            estimates = basis @ jump
            print(
                "seed", r["seed"], "analytic vs level set order", estimates[:, 0] - z["truth"][:2]
            )
            results.append(responses(r)[:, None] + estimates - estimates[:, :1])
    variants = np.stack(results)
    ids = [r["seed"] for r in probe]
    for j, name in enumerate((*NAMES, *("incoming_" + k for k in NAMES[1:]))):
        print(
            name,
            "radius, cosine, flank",
            stat(variants[:, 0, j]),
            stat(variants[:, 1, j]),
            stat(variants[:, 0, j] - variants[:, 1, j]),
        )

        flank = variants[:, 0, j] - variants[:, 1, j]
        for k, v in ff.items():
            compare_samples(k, flank, v, adj_ids=ids, fd_ids=[r["seed"] for r in data])


if __name__ == "__main__":
    for gate in (
        "c10_spec",
        "c10_spec_M032",
        "c10_diff_M3_kn02",
        "c10_hot_m2",
        "c10_diff_kn2",
        "c25_diff_m2",
    ):
        compare(gate)
        compare(gate, True)
