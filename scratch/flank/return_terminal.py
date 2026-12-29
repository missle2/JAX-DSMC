"""One collision opportunity before terminal drag. Frozen cells and frozen partners.
The spatial derivative only sees the tagged particle. Test the perpendicular
derivative separately from the timing/transport source using common draws.
"""

import pickle
import numpy as np
from return_replay import step, dot
from pathlib import Path


def check(seed):
    with Path(f"/tmp/own/states/c10_hot_m2_4_{seed}.pkl").open("rb") as f:
        rec = pickle.load(f)
    z = np.load(f"/tmp/return_c10_hot_m2_{seed}_2.npz")
    x, v, vi, n, y, lt, c, dt, fnum, scale = (
        z[k] for k in ("x", "v", "vi", "n", "lam", "lt", "c", "dt", "fnum", "scale")
    )
    h = np.flatnonzero(z["hit"])
    n = n[h]
    vi = vi[h, :2]
    w = np.stack(
        [np.ones(len(h)), n[:, 0] ** 2 - n[:, 1] ** 2, np.minimum(n[:, 0], 0) ** 4, n[:, 1] ** 4]
    )
    move = (
        w[:, :, None]
        * (v[h, :2] - vi)
        / np.maximum(-dot(vi, n), 0.01 * np.linalg.norm(vi, axis=1))[:, None]
    )
    cw = np.sqrt(np.pi / 2 * 1.380649e-23 * 1000 / 6.63e-26)
    base, _ = step(
        x, v, y, h, n, vi, move, dt, fnum, scale, 3079.0, cw, 1, 1, np.zeros(len(h)), True
    )
    # All recorded partners in each cell. Equal-mass scattering density
    # in the local wall frame at the return-time boundary.
    cell = np.floor((x - [-10, 0]) / 0.5).astype(int) @ [20, 1]
    count = np.bincount(cell, minlength=1200)
    att = (
        rec.pairs.n_att[2]
        if hasattr(rec.pairs, "n_att")
        else (rec.pairs.pi[2] < rec.x.shape[1]).sum(0)
    )
    gradient = []
    for i in h:
        j = np.flatnonzero(cell == cell[i])
        j = j[j != i]
        if not len(j):
            gradient.append([0, 0])
            continue
        d = np.linalg.norm(x[i] - 5) - 3
        normal = np.r_[(x[i] - 5) / (3 + d), 0]
        rel = (v[i] - v[j]) / 2
        m = (v[i] + v[j]) / 2
        r = np.linalg.norm(rel, axis=1)
        e = rel / np.maximum(r, 1e-10)[:, None]
        a = e @ normal
        b = np.sqrt(np.maximum(0, 1 - a * a))
        t = (-d / dt - m @ normal) / np.maximum(r, 1e-10)
        s = np.sqrt(np.maximum(0, 1 - t * t))
        cosphi = np.cos((np.arange(32) + 0.5) * 2 * np.pi / 32)
        coschi = (a * t)[:, None] + (b * s)[:, None] * cosphi
        density = 0.7 * np.maximum(0, (1 + coschi) * 0.5) ** 0.4
        tx = (e[:, 0] - a * normal[0]) / np.maximum(b, 1e-10)
        reward = (m[:, 0] + (r * t - cw) * normal[0])[:, None] + (r * s * tx)[:, None] * cosphi
        q = float(z["pref"]) * (4 * r * r) ** 0.19
        cid = cell[i]
        factor = 2 * att[cid] / count[cid] / rec.sigma[2, cid]
        gn = -factor * np.mean(
            np.where(abs(t) < 1, (density * reward).mean(1) * q / (dt * np.maximum(r, 1e-10)), 0)
        )
        gradient.append(normal[:2] * gn * scale)
    u = v[h, :2]
    grad = np.asarray(gradient)
    grad -= u * (dot(grad, u) / dot(u, u))[:, None]
    target = np.einsum("knd,nd->k", move, grad)
    print(
        seed,
        "frozen target, raw, corrected",
        np.stack([target, base[:, 0], base[:, 3]]).round(6),
        flush=True,
    )


if __name__ == "__main__":
    for seed in range(2):
        check(seed)
