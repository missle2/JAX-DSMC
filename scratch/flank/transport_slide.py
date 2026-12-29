"""Compare outgoing transport projections to the diffuse slide identity on archived disks.
Pass a dump stem, optionally a stride to replay the weighted frame fit instead of the archived lab fit.
"""

import sys
from pathlib import Path
import json
import numpy as np


def dot(a, b):
    return (a * b).sum(1)


def frame(z, stride, gate, seed):
    import jax
    import jax.numpy as jnp
    from jax_dsmc import shape
    from examples import ensemble_mesh as em
    import variant_gate as variants
    from jax_dsmc.constants import K_BOLTZ

    cfg = variants.reference_config(gate.removesuffix("_m2") if "kn10" in gate else gate)[0]
    grid, mesh, sp = em.build(cfg, "radius", float(em.nominal(cfg, "radius")), 1)[:3]
    dx = (np.asarray(grid.hi) - np.asarray(grid.lo)) / grid.n
    scale = jnp.array([*dx, *([np.sqrt(K_BOLTZ * 273.15 / float(sp.mass[0]))] * 3)])
    pool, _, _, half, _, _, _, basis = shape.WEIGHTED_ALONG
    st, sk, x, v, y = (z["node_" + k] for k in ("step", "slot", "x", "v", "lam"))
    hs, hk, n = (z["hit_" + k] for k in ("step", "slot", "normal"))
    steps = np.unique(st)[(seed * 7 + stride // 2) % stride :: stride]
    selected = [np.flatnonzero(st == s) for s in steps]
    size = 2048 * ((max(map(len, selected)) + 2047) // 2048)
    npc = max(
        np.unique(np.floor((x[i] - np.asarray(grid.lo)) / dx), axis=0, return_counts=True)[1].max()
        for i in selected
    )
    npc = 128 * ((npc + 127) // 128)

    @jax.jit
    def fit(x, v, y, alive, q, d):
        gx, _, lost = shape.frame_gradients(
            x,
            v,
            alive,
            y,
            grid,
            mesh,
            npc,
            scale,
            0,
            basis,
            4096,
            d,
            pool,
            None,
            q,
            half,
            compact=True,
        )
        return gx[q], lost

    result = []
    for s, i in zip(steps, selected):
        h = np.flatnonzero(hs == s)
        i = i[np.argsort(sk[i])]
        p = np.searchsorted(sk[i], hk[h])
        assert np.array_equal(sk[i][p], hk[h])
        d = np.zeros((size, 3))
        d[p] = n[h]

        def pad(a):
            return np.pad(a[i], [(0, size - len(i))] + [(0, 0)] * (a.ndim - 1))

        g, lost = fit(
            pad(x),
            pad(v),
            pad(y),
            np.arange(size) < len(i),
            np.pad(p, (0, 1024 - len(p)), constant_values=-1),
            d,
        )
        assert not float(lost)
        result.append((h, np.asarray(g)[: len(h)]))
    return tuple(map(np.concatenate, zip(*result)))


def evaluate(path, stride, gate, seed):
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path) as z:
        n, v, u, y, c, lt = (z["hit_" + k] for k in ("normal", "v_pre", "v", "lam", "coll", "lt"))
        h, g = frame(z, stride, gate, seed) if stride else (np.arange(len(y)), z["hit_gx"][1])
        move = z["hit_dx"][[0, 1, 3, 4]][:, h]
    n, v, u = n[:, :2], v[:, :2], u[:, :2]
    t = np.stack([-n[:, 1], n[:, 0]], 1)
    angle = np.arctan2(n[:, 1], n[:, 0])
    a = np.arange(1, 13)
    k = angle[:, None] * a
    B = np.column_stack([np.ones(len(y)), np.sin(k), np.cos(k)])
    D = np.column_stack([np.zeros(len(y)), a * np.cos(k), -a * np.sin(k)])
    dy = D @ np.linalg.lstsq(B, y, rcond=None)[0]
    vn = np.maximum(-dot(v, n), 0.01 * np.linalg.norm(v, axis=1))
    slide = -dot(v, t) / vn
    score = dot(u, t) / np.maximum(dot(u, n), 0.01 * np.linalg.norm(u, axis=1))
    w = np.stack([np.ones(len(y)), np.cos(2 * angle), np.minimum(n[:, 0], 0) ** 4, n[:, 1] ** 4])
    scale = 3 / meta["objective"]
    target = scale * w @ (slide * (dy - y * score) / 3)
    n, t, u = n[h], t[h], u[h]
    rate = lt[h] + c[h] / meta["dt"]
    mismatch = -rate - dot(g, u)
    rows = []
    for eps in [1, 0.5, 0.25, 0.1, 0]:
        direction = n * dot(n, u)[:, None] + eps**2 * t * dot(t, u)[:, None]
        grad = g + direction * (mismatch / dot(direction, u))[:, None]
        np.testing.assert_allclose(dot(grad, u), -rate, atol=1e-7, rtol=1e-5)
        if eps == 1:
            base = grad
        delta = grad - base
        factor = scale * len(y) / len(h)
        leak = factor * w[:, h] @ (slide[h] * dot(grad, t)) - target
        change = factor * (move * delta).sum((1, 2))
        rows.append([leak, change])
    return np.array(rows)


if __name__ == "__main__":
    gate = sys.argv[1]
    stride = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rows = []
    for seed, path in enumerate(sorted(Path("/mnt/c/fitlab_incoming").glob(gate + "_s*.npz"))):
        cache = Path(f"/tmp/transport_{gate}_{stride}_{seed}.npy")
        if not cache.exists() or cache.stat().st_mtime < max(
            f.stat().st_mtime for f in (path, path.with_suffix(".json"), Path(__file__))
        ):
            np.save(cache, evaluate(path, stride, gate, seed))
        rows.append(np.load(cache))
        print(seed, rows[-1][:, :, 3].round(4), flush=True)
    print("radius mode2 nose side")
    for eps, mean, se in zip(
        [1, 0.5, 0.25, 0.1, 0], np.mean(rows, 0), np.std(rows, 0, ddof=1) / len(rows) ** 0.5
    ):
        print(
            eps,
            "slide gap",
            mean[0].round(4),
            se[0].round(4),
            "total change",
            mean[1].round(4),
            se[1].round(4),
        )
