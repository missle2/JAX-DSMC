"""Separate the two terms previously combined in hitsel's T, on archived no-map runs."""

from pathlib import Path
import json
import numpy as np


def bins(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    dt = meta["config"]["dt"]
    with np.load(path) as z:
        v, x, normal = z["hit_v"], z["hit_x"], z["hit_normal"]
        lt, coll = z["hit_lt"], z["hit_coll"].astype(float) / dt
        prod = z["hit_gx"][meta["variants"].index("cell_along_pool_plane")]
    n = x - 5.0
    n /= np.linalg.norm(n, axis=1)[:, None]
    vn = (v * normal).sum(1)
    assert vn.min() > 0
    # Same last-hit normal in the split and end-point projection as hitbins_adj.
    proj = (n * normal[:, :2]).sum(1) / vn
    mu = (n * v[:, :2]).sum(1) / np.linalg.norm(v, axis=1)
    region = np.searchsorted([22.5, 45.0, 90.0], np.degrees(np.arccos(-n[:, 0])), side="right")
    group = 2 * region + (mu >= 0.7)
    eps = 0.2
    terms = [
        np.ones_like(vn),
        -lt * proj,
        -coll * proj,
        -(lt + coll) * proj,
        (prod * n).sum(1),
        (eps > 10 * vn * dt).astype(float),
    ]
    return np.stack([np.bincount(group, w, minlength=8) for w in terms], axis=1)


if __name__ == "__main__":
    for gate in ("c10_spec", "c10_diff_m2"):
        paths = sorted(Path("scratch/fitlab/cache_slim").glob(gate + "_s*.npz"))
        a = np.stack([bins(p) for p in paths])
        print(
            gate,
            len(paths),
            "seeds. Bin, timing, collision, sum, production, fraction h>10 normal flights",
        )
        for i, rows in enumerate(a.transpose(1, 0, 2)):
            print(
                i,
                *(
                    f"{r.mean():+.5f} ± {r.std(ddof=1) / np.sqrt(len(r)):.5f}"
                    for r in rows[:, 1:5].T
                ),
                f"{rows[:, 5].sum() / rows[:, 0].sum():.1%}",
            )


def cluster(gate, suffix):
    def read(tag):
        files = Path("examples/mesh/results/fitgate").glob(f"{tag}_s*.jsonl")
        rows = {}
        for path in files:
            for line in path.read_text().splitlines():
                row = json.loads(line)
                assert row["seed"] not in rows
                rows[row["seed"]] = row
        return rows

    fd = read("sel_" + gate)
    adj = read("hitadj_" + gate + "_" + suffix)
    print(
        gate,
        len(fd),
        "FD seeds,",
        len(adj),
        "adjoint seeds, same nominal objective",
        sum(abs(fd[k]["objective"] - r["objective"]) < 1e-12 for k, r in adj.items()),
    )

    def column(name):
        return np.array([r["fd_sel_" + name] for r in fd.values()])

    coarse, fine = column("all_0.2"), column("all_0.1")
    total = sum(column(f"{i}_{kind}_0.2") for i in range(4) for kind in ("obl", "nrm"))
    for name, values in [
        ("h=.2", coarse),
        ("h=.1", fine),
        ("difference", fine - coarse),
        ("linear extrapolation", 2 * fine - coarse),
        ("sum minus all", total - coarse),
    ]:
        print(name, values.mean(), "+/-", values.std(ddof=1) / np.sqrt(len(values)))


if __name__ == "__main__":
    cluster("c10_spec", "hm")
    cluster("c10_diff", "wf")
