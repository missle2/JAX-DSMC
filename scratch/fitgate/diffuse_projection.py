"""Isolate the diffuse position term on archived fits and actual hit displacements."""

import json
from pathlib import Path

import numpy as np

ARCHIVE = Path("examples/mesh/results/fitgate")
LAB = Path("scratch/fitlab/cache_slim")
ALONG = "cell_along_pool_plane"
ORDER = (
    ALONG,
    ALONG + "_wall",
    "cell_split_wall_pool_plane",
    "cellwf_split_wall_pool_plane",
    "cellwf_split_pool_plane",
)


def stat(x):
    return f"{x.mean():+.5f} ± {x.std(ddof=1) / np.sqrt(len(x)):.5f}"


def compare(gate):
    rows = [
        json.loads(line)
        for path in ARCHIVE.glob(gate + "_base_s*.jsonl")
        for line in path.read_text().splitlines()
    ]
    assert len({r["seed"] for r in rows}) == len(rows)
    print(gate, len(rows))

    def terms(f):
        return np.array(
            [
                [
                    r["terms"][f][k]
                    for k in (
                        "pathwise_x",
                        "pathwise_v",
                        "pathwise_tally",
                        "score",
                        "timing",
                        "silhouette",
                        "order_alt",
                    )
                ]
                for r in rows
            ]
        )

    prod = terms(ALONG)
    last = prod[:, 0]
    for f in ORDER:
        a = terms(f)
        np.testing.assert_allclose(a[:, 1:], prod[:, 1:], atol=1e-10)
        full = a.sum(1) + [r["volume"] for r in rows]
        print(
            f,
            "total",
            stat(full),
            "x",
            stat(a[:, 0]),
            "delta",
            stat(a[:, 0] - last),
            "vs production",
            stat(a[:, 0] - prod[:, 0]),
        )
        last = a[:, 0]


def decompose(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path) as z:
        v = z["hit_v"][:, :2]
        n = z["hit_normal"][:, :2]
        dx = z["hit_dx"][:2]
        lt = z["hit_lt"]
        c = z["hit_coll"].astype(float) / meta["config"]["dt"]
        prod, raw = z["hit_gx"][:2]
        gv = z["hit_gv"][1, :, :2]
        x = z["hit_x"] - 5
    assert meta["variants"][:2] == [ALONG, "cell_pool_plane"]
    assert meta["controls"][:2] == ["radius", "mode2"]
    u = (v * n).sum(1)
    vv = (v * v).sum(1)
    assert np.all(u > 0)
    vg = (v * raw).sum(1)
    along = raw - ((vg + lt + c) / vv)[:, None] * v
    split = raw - ((vg + lt + c) / u)[:, None] * n
    np.testing.assert_allclose(along, prod, atol=1e-10, rtol=1e-5)
    factor = (dx * (v / vv[:, None] - n / u[:, None])).sum(2)
    pieces = factor[:, None, :] * np.stack((vg, lt, c))[None]
    delta = ((split - along) * dx).sum(2)
    np.testing.assert_allclose(delta, pieces.sum(1), atol=1e-10)
    mu = u / np.sqrt(vv)
    # Size check only. Use the archived lab velocity slope in the analytic
    # frame connection, without refitting the position or velocity terms.
    angular = (gv[:, 0] * v[:, 1] - gv[:, 1] * v[:, 0]) / (x * x).sum(1)
    conn = angular[:, None] * x[:, ::-1] * [-1, 1]
    projected = conn - n * ((conn * v).sum(1) / u)[:, None]
    proxy = (dx * projected).sum((1, 2))

    def subtotal(mask):
        return np.column_stack(
            [pieces[:, :, mask].sum(2), delta[:, mask].sum(1), (delta[:, mask] ** 2).sum(1)]
        )

    masks = [mu > 0, mu < 0.1, mu < 0.3, mu < 0.7]
    return np.stack([subtotal(m) for m in masks]), np.array([m.mean() for m in masks]), proxy


if __name__ == "__main__":
    for gate in ("c10_diff_wf", "c10_diff_m2_wf"):
        compare(gate)
    for gate in ("c10_diff_m2", "c10_spec"):
        rows, frac, proxy = zip(
            *(decompose(p) for p in sorted(LAB.glob(gate + "_s*.npz"))), strict=True
        )
        print(gate, "connection proxy, radius and mode2", *(stat(x) for x in np.stack(proxy).T))
        a = np.stack(rows)
        print(
            gate,
            len(rows),
            "seeds. mu cutoff, fraction of hits, raw, timing, collision, total change, fraction of squared hit changes",
        )
        for j, control in enumerate(("radius", "mode2")):
            for i, cut in enumerate((1, 0.1, 0.3, 0.7)):
                print(
                    control,
                    cut,
                    f"{np.mean(frac, axis=0)[i]:.1%}",
                    *(stat(x) for x in a[:, i, j, :4].T),
                    f"{a[:, i, j, 4].sum() / a[:, 0, j, 4].sum():.1%}",
                )
