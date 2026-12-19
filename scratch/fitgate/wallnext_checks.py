"""Audit the wallnext population, within-seed contrasts, and nominal objectives."""

from pathlib import Path
import numpy as np
from reference_report import rows, totals

root = Path("examples/mesh/results/fitgate")
fit = "wf_weight_along"
dirs = ("radius", "mode2")


def load(folder, pattern, n):
    data = list(rows(root / folder, pattern, False))
    assert len(data) == n and {r["seed"] for r in data} == set(range(n)), pattern
    return sorted(data, key=lambda r: r["seed"])


def stat(x):
    return f"{np.mean(x):+.7f} ± {np.std(x, ddof=1) / np.sqrt(len(x)):.7f}"


def check(a, b):
    return sum(
        np.isclose(r["objective"], s["objective"], rtol=1e-10, atol=1e-12) for r, s in zip(a, b)
    )


def adj(g, n=8, folder="matched_plane"):
    a = load(folder, f"reference_{g}_slopes*mapped_flight_s*.jsonl", n)
    assert all(r["gate"] == g and r["stuck"] == 0 for r in a)
    return a


def diffuse(g, n):
    a = adj(g)
    b = load("matched", f"reffd_{g}_s*.jsonl", n)
    print(g, "matches", check(a, b))
    order = np.array([[r["controls"][c]["terms"][fit]["order_alt"] for c in dirs] for r in a])
    print(
        "order correlation",
        np.corrcoef(order.T)[0, 1],
        "difference",
        stat(order[:, 0] - order[:, 1]),
    )
    for c in dirs:
        v = np.array([totals(r, c)[fit] for r in a])
        f = np.array([[r["fd"][f"{c}_{h}"] for h in (0.05, 0.1)] for r in b])
        o = np.array(
            [
                r["controls"][c]["terms"][fit]["order"]
                - r["controls"][c]["terms"][fit]["order_alt"]
                for r in a
            ]
        )
        print(
            c,
            stat(v),
            "wall",
            stat(v + o),
            "FD step change",
            stat(f[:, 1] - f[:, 0]),
            "h² intercept",
            stat((4 * f[:, 0] - f[:, 1]) / 3),
        )
    x = np.array([totals(r, dirs[0])[fit] - totals(r, dirs[1])[fit] for r in a])
    print("radius - mode2", stat(x))
    for h in (0.05, 0.1):
        y = np.array([r["fd"][f"radius_{h}"] - r["fd"][f"mode2_{h}"] for r in b])
        print(
            h,
            stat(y),
            "gap/se",
            (x.mean() - y.mean()) / np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y)),
        )


def long(g):
    a = adj(g)
    b = adj(g + "_h1000")
    assert check(a, b) == 8
    if g != "c10_spec":
        joint = adj(g, folder="joint")
        assert check(joint, a) == 8
        print(g, "joint matches", check(joint, load("", f"joint_{g}_s*.jsonl", 128)))
    for c in dirs if g == "c10_spec" else dirs[:1]:
        print(g, c)

        def parts(r, f):
            t = r["controls"][c]
            return dict(total=totals(r, c)[f], volume=t["volume"], **t["terms"][f])

        def diff(k, f=fit):
            return np.array([parts(r, f)[k] - parts(s, f)[k] for r, s in zip(b, a)])

        for k in parts(a[0], fit):
            print(k, stat(diff(k)))
        print("cubicv - along, lag", stat(diff("total", "wf_weight_v") - diff("total")))
        for k in ("pathwise_x", "pathwise_v"):
            print("cubicv - full, lag", k, stat(diff(k, "wf_weight_v") - diff(k, "wf_weight")))


if __name__ == "__main__":
    for g, n in [
        ("c10_diff_M032", 128),
        ("c10_diff_M3_kn02", 64),
        ("c10_hot_m2", 64),
        ("c10_diff_kn2", 64),
        ("c25_diff_m2", 32),
    ]:
        diffuse(g, n)
    for g in ["c10_spec_M032", "c10_spec_M3_kn02", "c10_spec"]:
        long(g)
