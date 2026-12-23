"""The diffuse silhouette term rebuilt from the saved near-wall histories (fitlab cache_slim),
split by side of the band and into impulse and carried value.

    PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/sil_offline.py c10_diff_kn10_m2_s0 ...
"""

import json
import sys

import numpy as np
from regime_report import free_molecular_drag

R, C = 3.0, np.array([5.0, 5.0])
KB, MASS = 1.380649e-23, 6.63e-26

for stem in sys.argv[1:]:
    p = f"scratch/fitlab/cache_slim/{stem}"
    meta = json.load(open(p + ".json"))
    cfg = meta["config"]
    dt, m, window = meta["dt"], len(meta["steps"]), cfg["window"]
    J = meta["objective"]
    z = np.load(p + ".npz")
    hs, hn, vp = z["hit_step"], z["hit_normal"][:, :2], z["hit_v_pre"]
    hv, hl = z["hit_v"], z["hit_lam"]
    inwin = hs >= m - window
    # impulse weight from the objective itself (single hits: v_pre - v_post)
    unit = J / (vp[inwin, 0] - hv[inwin, 0]).sum()
    c = np.sqrt(2 * KB * cfg["t_wall"] / MASS)
    speed = np.hypot(vp[:, 0], vp[:, 1])
    cosphi = -(hn * vp[:, :2]).sum(1) / speed
    depth = R * (1 - np.sqrt(np.clip(1 - cosphi**2, 0, 1)))
    s = R / J
    prod = meta["production"]["radius"]["terms"]["cell_along_pool_plane"]
    print(f"\n{stem} M {cfg['mach']} Kn {cfg['knudsen']} steps {m} hits {len(hs)} "
          f"bad cos {np.mean(cosphi <= 0):.4f}")  # fmt: skip
    print("  production terms", {k: round(s * v, 4) for k, v in prod.items()},
          "volume", round(s * meta["production"]["radius"]["volume"], 4))  # fmt: skip
    print("  FM drag in N/m per rho c^2:", round(free_molecular_drag("radius", 0.0, True, cfg["mach"]), 4))
    x, v = z["node_x"] - C, z["node_v"]
    sp = np.hypot(v[:, 0], v[:, 1])
    along = (x * v[:, :2]).sum(1) / sp
    perp = np.abs(x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0]) / sp
    ns, nl = z["node_step"], z["node_lam"]
    passed = (along > 0) & (along < sp * dt)
    r_in = unit * vp[:, 0] * inwin
    r_out = -unit * hv[:, 0] * inwin
    for band in (0.12, 0.06, 0.03, 0.015):
        h = depth < band
        q = passed & (perp > R) & (perp < R + band)
        k = 2 * band
        nw = ns >= m - window
        print(f"  band {band:<6} hits {h.sum():6d} misses {q.sum():6d} ratio {h.sum() / q.sum():.3f} | "
              f"hit side x2: incident {2*s*r_in[h].sum()/k:+.4f} re-emission {2*s*r_out[h].sum()/k:+.4f} "
              f"value after hit {2*s*hl[h].sum()/k:+.4f} | miss side x2: incident "
              f"{2*s*unit*(v[q,0]*nw[q]).sum()/k:+.4f} value of the miss {2*s*nl[q].sum()/k:+.4f}")  # fmt: skip
