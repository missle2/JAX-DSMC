"""Replay the diffuse disk silhouette on slim dumps. All columns in R/J units.

python scratch/flank/band_balance.py c10_hot_m2 c25_diff_m2 c10_diff_kn10_m2
"""

import argparse
import json
from pathlib import Path

import numpy as np

R = 3.0
B = 0.03


def evaluate(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    cfg = meta["config"]
    edge = len(meta["steps"]) - cfg["window"]
    dt = meta["dt"]
    reach = cfg["levelset_h"] * cfg["levelset_samples"] / 2
    with np.load(path) as z:
        n = z["hit_normal"][:, :2]
        vi, vo = z["hit_v_pre"][:, :2], z["hit_v"][:, :2]
        active = z["hit_step"] >= edge
        scale = R / (vi[active, 0] - vo[active, 0]).sum()
        speed = np.linalg.norm(vi, axis=1)
        ray = vi / speed[:, None]
        chord = -R * (n * ray).sum(1)
        foot = R * n + chord[:, None] * ray
        remain = ((z["hit_x"] - 5 - R * n) * vo).sum(1) / (vo**2).sum(1)
        beyond = np.maximum(0, chord + speed * (dt - remain) - reach)
        x, v = z["node_x"] - 5, z["node_v"]
        s2 = v[:, 0] ** 2 + v[:, 1] ** 2
        along = x[:, 0] * v[:, 0] + x[:, 1] * v[:, 1]
        q = np.flatnonzero((along > 0) & (along < s2 * dt))
        m = x[q] - (along[q] / s2[q])[:, None] * v[q, :2]
        take = np.abs(np.linalg.norm(m, axis=1) - R) < B
        q, m = q[take], m[take]
        phase = (dt - along[q] / s2[q]) * np.sqrt(s2[q])
        mw = z["node_step"][q] >= edge
        ml, hl = z["node_lam"][q], z["hit_lam"]
    cw = np.sqrt(np.pi * 1.380649e-23 * cfg["t_wall"] / (2 * 6.63e-26))
    bulk = vi[active, 0].mean()

    def side(p, u, after, live, lam, sign, allowed):
        r = np.linalg.norm(p, axis=1)
        d = sign * (R - r)
        i = allowed & (d >= 0) & (d < B)
        nx, ny = (p[i] / r[i, None]).T
        w = np.array([np.ones_like(nx), nx**2 - ny**2, np.minimum(nx, 0) ** 4, ny**4])
        k = (4 - 6 * d[i] / B) * sign
        impulse = scale * live[i] * (u[i] - cw * nx)
        val = R / meta["objective"] * lam[i]
        # Collision-free Maxwell flux has density proportional to (v_out . n)+.
        # Transport its direction to the tangent normal at fixed impact point.
        # The change in support is second order in the rotation angle.
        turn = np.zeros_like(val)
        if sign == 1:
            tangent = p[i] / r[i, None]
            dn = tangent - n[i] * (n[i] * tangent).sum(1)[:, None]
            vn = (vo[i] * n[i]).sum(1)
            turn = (
                k * val * (vo[i] * dn).sum(1) / np.maximum(vn, 0.01 * np.linalg.norm(vo[i], axis=1))
            )
        root = (9 - 12 * np.sqrt(d[i] / B) - k) * val if sign == 1 else np.zeros_like(val)
        return (
            w
            @ np.array(
                [
                    impulse / 2 + k * val,
                    k * scale * bulk * live[i],
                    impulse / 2 + k * scale * live[i] * after[i],
                    impulse,
                    k * val,
                    turn,
                    root,
                ]
            ).T
            / B
        )

    def hit(p):
        return side(p, vi[:, 0], vo[:, 0], active, hl, 1, chord > 0)

    def miss(ok):
        return side(m, v[q, 0], v[q, 0], mw, ml, -1, ok)

    h, a = hit(foot), miss(phase > 0)
    b, c = hit(foot - ray * beyond[:, None]), miss(phase > 1e-3 * reach)
    prod = (
        np.array(
            [
                meta["production"][name]["terms"]["cell_along_pool_plane"]["silhouette"]
                for name in ("radius", "mode2", "bump_nose", "bump_side")
            ]
        )
        * R
        / meta["objective"]
    )
    return np.stack(
        [
            (b + c)[:, 0] - prod,
            (b - h)[:, 0],
            (c - a)[:, 0],
            (b + c)[:, 1],
            (b + c)[:, 2],
            (b - c)[:, 3],
            b[:, 4],
            c[:, 4],
            h[:, 5],
            h[:, 6],
        ],
        axis=1,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gates", nargs="+")
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    for gate in args.gates:
        root = args.root or Path(
            "/mnt/c/fitlab_incoming" if gate == "c25_diff_m2" else "scratch/fitlab/cache_slim"
        )
        samples = np.stack([evaluate(p) for p in sorted(root.glob(gate + "_s*.npz"))])
        print(
            gate,
            len(samples),
            "change reach cutoff constant momentum impulse_diff post -miss turn root",
        )
        for name, row in zip(("radius", "mode2", "nose", "side"), samples.transpose(1, 0, 2)):
            print(
                name,
                *(
                    f"{x:+.4f}({e:.4f})"
                    for x, e in zip(row.mean(0), row.std(0, ddof=1) / len(row) ** 0.5)
                ),
                flush=True,
            )
