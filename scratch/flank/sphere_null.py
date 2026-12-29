"""Swap the reference law on the same sphere particles and elastic draws.

Test a conserved x-momentum continuation. Use the untapered one-hit
sphere model in volume3d_known, without a first-move map. No DSMC steps.
PYTHONPATH=. JAX_PLATFORMS=cpu python scratch/flank/sphere_null.py
"""

import argparse
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from examples.mesh import forward
from jax_dsmc import cell_fit, ensemble_device as ed
from jax_dsmc.ensemble_backward import CELL_BASIS


def references(x, v, cw):
    u = v / np.linalg.norm(v, axis=1)[:, None]
    t = -(x * u).sum(1)
    foot = x + t[:, None] * u
    chord2 = 1 - (foot * foot).sum(1)
    hit = (chord2 > 0) & (t > 0)
    normal = foot - np.sqrt(chord2.clip(0))[:, None] * u
    spec = 2 * (v * normal).sum(1) * normal[:, 0]
    diff = v[:, 0] - cw * normal[:, 0]
    return np.stack([np.zeros_like(spec), hit * spec, hit * diff], axis=1)


def cloud(label, copies, seed):
    rng = np.random.default_rng(seed)
    with np.load(Path("scratch/fitgate/out") / f"state_{label}.npz") as z:
        x, v, n, lo, hi, vol = (z[k] for k in ("x", "v", "n", "lo", "hi", "volume"))
    images = [((1, b, c), p) for p in ([0, 1, 2], [0, 2, 1]) for b in (1, -1) for c in (1, -1)]
    use = [images[i] for i in rng.permutation(8)[:copies]]
    x, v = (np.concatenate([a[:, p] * f for f, p in use]) for a in (x, v))
    dx = (hi - lo) / n
    cell = np.ravel_multi_index(np.clip(((x - lo) / dx).astype(int), 0, n - 1).T, tuple(n))
    count = np.bincount(cell, minlength=int(np.prod(n)))
    cells = np.flatnonzero(
        (count >= 2) & (vol > 0.02 * np.prod(dx)) & (vol < np.prod(dx) * 0.99999)
    )
    ids = np.argsort(cell, kind="stable")
    starts = np.cumsum(count) - count
    r = np.repeat(np.arange(len(cells)), count[cells])
    rows = cells[r]
    k = np.arange(len(r)) - np.repeat(np.cumsum(count[cells]) - count[cells], count[cells])
    i = ids[starts[rows] + k]
    table = np.zeros((len(cells), count[cells].max()), int)
    table[r, k] = i
    valid = np.arange(table.shape[1])[None, :] < count[cells, None]
    atom = forward.sd.BY_SYMBOL["Ar"]
    sp = forward.species_params(
        *[
            jnp.array(a)
            for a in ([atom.mass], [[atom.diam]], [[atom.omega]], [[atom.tref]], [[atom.alpha]])
        ]
    )
    sigma = np.sqrt(1.380649e-23 * forward.TEMP / atom.mass)
    cw = sigma * np.sqrt(np.pi / 2)
    scale = jnp.asarray([*dx, sigma, sigma, sigma])
    rad = np.linalg.norm(x, axis=1)
    normals = np.where((rad < 1 + dx[0])[:, None], x / rad[:, None], 0.0)
    ctx = ed._split_context(
        jnp.asarray(normals), jnp.asarray(table), jnp.asarray(valid), CELL_BASIS
    )
    return (
        rng,
        x,
        v,
        n,
        lo,
        dx,
        vol,
        count,
        cells,
        r,
        rows,
        k,
        i,
        table,
        valid,
        sp,
        sigma,
        cw,
        scale,
        normals,
        ctx,
    )


def check(label, copies, seed):
    (
        rng,
        x,
        v,
        _,
        _,
        _,
        vol,
        count,
        cells,
        r,
        rows,
        k,
        i,
        table,
        valid,
        sp,
        sigma,
        cw,
        scale,
        normals,
        ctx,
    ) = cloud(label, copies, seed)
    residual = v[i, 0, None] - references(x[i], v[i], cw)
    target = np.zeros((*table.shape, 3))
    target[r, k] = residual
    field = cell_fit.fit_split(
        jnp.asarray(x[table]),
        jnp.asarray(v[table]),
        jnp.asarray(valid),
        jnp.asarray(target),
        *ctx,
        scale,
        CELL_BASIS,
    )

    def query(a, w):
        return references(x[a], w, cw) + np.asarray(
            cell_fit.evaluate(
                field,
                jnp.asarray(r),
                jnp.asarray(x[a]),
                jnp.asarray(w),
                scale,
                CELL_BASIS,
                q_normal=jnp.asarray(normals[a]),
            )
        )

    source = query(i, v[i])
    errors, rates = [], []
    for _ in range(4):
        jk = (k + 1 + (rng.random(len(i)) * (count[rows] - 1)).astype(int)) % count[rows]
        j = table[r, jk]
        q, vi, vj = map(
            np.asarray,
            jax.vmap(ed._pair_kernel, in_axes=(0, 0, 0, 0, None))(
                jnp.asarray(v[i]),
                jnp.asarray(v[j]),
                jnp.asarray(rng.random(len(i))),
                jnp.asarray(rng.random(len(i))),
                sp,
            ),
        )
        np.testing.assert_allclose(vi + vj, v[i] + v[j], atol=1e-9)
        rates.append(q * (count[rows] - 1) / vol[rows])
        errors.append(
            (query(i, vi) + query(j, vj) - source - query(j, v[j])) / (10 * np.sqrt(5 / 3) * sigma)
        )
    e = np.stack(errors)
    weights = np.stack(rates)
    print(
        label,
        len(cells),
        len(i),
        "RMS / stream speed: bare, specular, diffuse",
        np.sqrt((e**2).mean((0, 1))),
        "rate-weighted mean",
        np.average(e, axis=(0, 1), weights=weights),
        flush=True,
    )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    check("spherediff_f4", 8, args.seed)
    check("sphere_f2", 4, args.seed)
