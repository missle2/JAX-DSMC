"""Paired timestep contrasts on equal-support wallscale ensembles."""

import numpy as np
from wallscale_report import FIT, ROOT, read_case, rows


def data(name):
    root = ROOT / "scale" / name / "matched_plane"
    rec = sorted(
        rows(root, "reference_c10_spec_mapped_flight_s*.jsonl", False), key=lambda r: r["seed"]
    )
    adj, fd = read_case(ROOT, name)
    assert list(sorted(adj)) == [r["seed"] + 1032 for r in rec]
    for i, c in enumerate(["radius", "mode2"]):
        p = [r["controls"][c]["terms"][FIT] for r in rec]
        a = np.array(
            [
                [
                    adj[k][i],
                    p[j]["pathwise_x"],
                    p[j]["order"],
                    p[j]["timing"],
                    r["controls"][c]["volume"],
                ]
                for j, (k, r) in enumerate(zip(sorted(adj), rec, strict=True))
            ]
        )
        f = np.array(
            [
                [(fd[c, h][k][0] - fd[c, h][k][1]) / (2 * h) for h in [0.1, 0.05]]
                for k in sorted(fd[c, 0.1])
            ]
        )
        yield a, f, list(sorted(adj)), list(sorted(fd[c, 0.1]))


def se(x):
    return x.std(0, ddof=1) / np.sqrt(len(x))


if __name__ == "__main__":
    for coarse, fine in [("s_twicedt", "s_halfdt"), ("l_sparse", "l_halfdt")]:
        for c, (a, f, ia, ifd), (b, g, ib, igd) in zip(
            ["radius", "mode2"], data(coarse), data(fine), strict=True
        ):
            assert ia == ib and ifd == igd
            print(coarse, fine, c)
            for label, v in [("adj", b - a), ("fd", g - f)]:
                print(label, v.mean(0), se(v))
            print(
                "gap shift",
                (b - a)[:, 0].mean() - (g - f).mean(0),
                np.hypot(se((b - a)[:, 0]), se(g - f)),
            )
