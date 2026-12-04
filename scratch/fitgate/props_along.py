"""Property check 1 (2026-12-03): the raw fit's slope ALONG the flight vs the exact
along-flight identity v . grad_x lam = -(lt + c/dt) at the body hits (post-hit state).

hit_gx[1] = cell_pool_plane (raw, production polynomial without the along substitution),
hit_gx[0] = production (cell_along_pool_plane), hit_gx[2] = kNN96 + along.
Per |v_n| / theta bins: regression of the raw along-slope on the identity's, and the
radius pathwise_x split into along / perpendicular parts.

    PYTHONPATH=. python3 scratch/fitgate/props_along.py --gate c10_spec [--seeds 16]
"""
import argparse
import json
from pathlib import Path

import numpy as np

SLIM = Path("scratch/fitlab/cache_slim")


def load(gate, s):
    z = np.load(SLIM / f"{gate}_s{s}.npz")
    m = json.loads((SLIM / f"{gate}_s{s}.json").read_text())
    return z, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", default="c10_spec")
    ap.add_argument("--seeds", type=int, default=16)
    a = ap.parse_args()
    rows = []
    for s in range(a.seeds):
        p = SLIM / f"{a.gate}_s{s}.npz"
        if not p.exists():
            continue
        z, m = load(a.gate, s)
        dt = m["dt"]
        v = z["hit_v"][:, :2]
        n = z["hit_normal"][:, :2]
        v2 = (v * v).sum(1)
        ident = -(z["hit_lt"] + z["hit_coll"].astype(float) / dt)
        raw = (z["hit_gx"][1] * v).sum(1)
        prod_par = (z["hit_gx"][0] * v).sum(1)
        p_hat = np.stack([-v[:, 1], v[:, 0]], 1) / np.sqrt(v2)[:, None]
        perp_raw = (z["hit_gx"][1] * p_hat).sum(1)
        perp_prod = (z["hit_gx"][0] * p_hat).sum(1)
        dx = z["hit_dx"][0]  # radius
        vn = (v * n).sum(1)
        theta = np.degrees(np.arctan2(z["hit_x"][:, 1] - 5.0, z["hit_x"][:, 0] - 5.0))
        rows.append(dict(seed=s, ident=ident, raw=raw, prod_par=prod_par, vn=vn,
                         theta=theta, v2=v2, perp_raw=perp_raw, perp_prod=perp_prod,
                         dx_par=(dx * v).sum(1) / v2, dx_perp=(dx * p_hat).sum(1),
                         lt=z["hit_lt"], c=z["hit_coll"].astype(float) / dt))
    cat = {k: np.concatenate([r[k] for r in rows]) for k in rows[0] if k != "seed"}
    print(f"{a.gate}: {len(rows)} seeds, {len(cat['vn'])} hits; prod along == identity: "
          f"max |diff| {np.abs(cat['prod_par'] - cat['ident']).max():.2e}")
    print("radius px parts per seed (sum/seeds): along(identity) "
          f"{(cat['ident'] * cat['dx_par']).sum() / len(rows):+.4f}  along(raw fit) "
          f"{(cat['raw'] * cat['dx_par']).sum() / len(rows):+.4f}  perp(fit) "
          f"{(cat['perp_prod'] * cat['dx_perp']).sum() / len(rows):+.4f}")
    print("  identity split: timing lt part "
          f"{(-cat['lt'] * cat['dx_par']).sum() / len(rows):+.4f}, collision c part "
          f"{(-cat['c'] * cat['dx_par']).sum() / len(rows):+.4f}")
    edges = [0, 100, 200, 400, 800, 1600, 3200, 1e9]
    print(f"{'|v_n| bin':>12s} {'hits':>7s} {'sum id*dx':>10s} {'sum raw*dx':>10s} "
          f"{'slope raw~id':>12s} {'corr':>6s} {'perp*dx':>9s}")
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (np.abs(cat["vn"]) >= lo) & (np.abs(cat["vn"]) < hi)
        if k.sum() < 10:
            continue
        x, y = cat["ident"][k], cat["raw"][k]
        sl = (x * y).sum() / (x * x).sum()
        print(f"{lo:5.0f}-{hi:<6.0f} {k.sum():7d} "
              f"{(x * cat['dx_par'][k]).sum() / len(rows):+10.4f} "
              f"{(y * cat['dx_par'][k]).sum() / len(rows):+10.4f} {sl:12.3f} "
              f"{np.corrcoef(x, y)[0, 1]:6.3f} "
              f"{(cat['perp_prod'][k] * cat['dx_perp'][k]).sum() / len(rows):+9.4f}")
    print(f"{'theta bin':>12s}")
    for lo in range(-180, 180, 30):
        k = (cat["theta"] >= lo) & (cat["theta"] < lo + 30)
        if k.sum() < 10:
            continue
        x, y = cat["ident"][k], cat["raw"][k]
        print(f"{lo:5d}..{lo + 30:<5d} {k.sum():7d} "
              f"{(x * cat['dx_par'][k]).sum() / len(rows):+10.4f} "
              f"{(y * cat['dx_par'][k]).sum() / len(rows):+10.4f} "
              f"{(x * y).sum() / (x * x).sum():12.3f} {np.corrcoef(x, y)[0, 1]:6.3f} "
              f"{(cat['perp_prod'][k] * cat['dx_perp'][k]).sum() / len(rows):+9.4f}")


if __name__ == "__main__":
    main()
