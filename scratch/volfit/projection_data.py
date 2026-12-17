"""Cache selected full snapshots from slim dumps in a temporary directory."""

import argparse
from pathlib import Path
import numpy as np

CASES = ("c10_spec", "c10_spec_M3_kn02", "c10_diff_m2", "c03_spec_m2", "c25_spec_m2")
ROOT = Path("scratch/fitlab/cache_slim")


def extract(case, seed, directory):
    target = directory / f"{case}_s{seed}.npz"
    if target.exists():
        return
    with np.load(ROOT / target.name) as z:
        k = z["node_step"]
        take = k % 20 == (seed * 7 + 3) % 20
        x = z["node_x"][take].astype(float) - 5.0
        v = z["node_v"][take].astype(float) / 238.49840532777446
        lam = z["node_lam"][take].astype(float)
        hit = np.isin(
            k[take].astype(np.int64) * 10**7 + z["node_slot"][take],
            z["hit_step"].astype(np.int64) * 10**7 + z["hit_slot"],
        )
    r = np.linalg.norm(x, axis=1)
    print(
        case, seed, len(x), r.max() - 3, "incoming", ((x * v[:, :2]).sum(1) < 0).mean(), flush=True
    )
    np.savez(target, k=k[take], x=x, v=v, y=lam, hit=hit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--cases", nargs="+", default=CASES)
    p.add_argument("--seeds", type=int, default=8)
    args = p.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    for seed in range(args.seeds):
        for case in args.cases:
            extract(case, seed, args.directory)
