"""Collision invariants on two beams and on archived near-wall clouds (CPU)."""

import argparse
import numpy as np
import jax
import jax.numpy as jnp
from jax_dsmc import cell_fit, ensemble_backward

jax.config.update("jax_enable_x64", True)
BASIS = ensemble_backward.CELL_BASIS


def beams(count):
    rng = np.random.default_rng(23)
    x = rng.uniform(0, 1, (64, count, 2))
    v = rng.normal(size=(64, count, 3))
    v[:, ::2, 0] += 12
    v[:, 1::2, 0] -= 12
    return x, v, np.ones(x.shape[:2], bool), np.broadcast_to([1.0, 0.0, 0.0], v.shape)


def archive():
    # Slim specular dump contains both directions up to r=3.3. Use only
    # Cartesian cells whose entire gas portion is inside the retained band.
    with np.load("scratch/fitlab/cache_slim/c10_spec_s0.npz") as z:
        x, v, step = z["node_x"] - 5.0, z["node_v"], z["node_step"]
        lam = z["node_lam"]
    cell = np.floor(x / 0.5).astype(int)
    far = np.maximum(abs(cell), abs(cell + 1)) * 0.5
    keep = (np.linalg.norm(far, axis=1) < 3.3) & (step < 32)
    x, v = x[keep], v[keep]
    _, label = np.unique(np.c_[cell[keep], step[keep]], axis=0, return_inverse=True)
    count = np.bincount(label)
    print(len(count), "cell-steps", "occupancy", np.percentile(count, [0, 50, 100]))
    valid_cell = count >= 2
    idx = np.zeros((len(count), count.max()), int)
    valid = np.arange(count.max())[None, :] < count[:, None]
    idx[valid] = np.argsort(label, kind="stable")
    n = np.c_[x / np.linalg.norm(x, axis=1)[:, None], np.zeros(len(x))]
    idx = idx[valid_cell]
    return x[idx] / 0.5, v[idx] / 238.49840532777446, valid[valid_cell], n[idx], lam[keep][idx]


def probe(data, basis=BASIS):
    x, v, mask, n, *record = data
    normal, complex_ = cell_fit.cell_normals(
        jnp.where(mask[..., None], n, 0.0), jnp.asarray(mask), 0.9
    )

    def phi(u):
        return np.concatenate([np.ones_like(u[..., :1]), u, (u * u).sum(-1, keepdims=True)], -1)

    values = phi(v)
    if record:
        # Subtract one global collision invariant. The exact bracket is unchanged.
        coeff = np.linalg.lstsq(values[mask], record[0][mask], rcond=None)[0]
        values = np.concatenate(
            [values, record[0][..., None], (record[0] - values @ coeff)[..., None]], axis=2
        )
    field = cell_fit.fit_split(
        *map(jnp.asarray, (x, v, mask, values, n)), normal, complex_, jnp.ones(5), basis
    )
    rng = np.random.default_rng(64)
    c, i = np.nonzero(mask)
    count = mask.sum(1)[c]
    j = (i + rng.integers(1, count)) % count
    a, b = v[c, i], v[c, j]
    # A random elastic scatter of equal masses. Null for *every* angle.
    d = rng.normal(size=a.shape)
    d *= np.linalg.norm(a - b, axis=1)[:, None] / np.linalg.norm(d, axis=1)[:, None]
    u, w = (a + b + d) / 2, (a + b - d) / 2
    np.testing.assert_allclose(phi(u) + phi(w), phi(a) + phi(b), atol=1e-11, rtol=0)

    def query(slot, vel):
        return np.asarray(
            cell_fit.evaluate(
                field,
                jnp.asarray(c),
                jnp.asarray(x[c, slot]),
                jnp.asarray(vel),
                jnp.ones(5),
                basis,
                q_normal=jnp.asarray(n[c, slot]),
            )
        )

    four = query(i, u) + query(j, w) - query(i, a) - query(j, b)
    if record:
        raw, residual = four[:, 5:].T
        print(
            "pairs",
            len(raw),
            "lambda mean four, original and invariant removed",
            raw.mean(),
            residual.mean(),
        )
        print("RMS change / RMS original", np.linalg.norm(raw - residual) / np.linalg.norm(raw))
        four = four[:, :5]
    # Compare the pair defect to per-particle RMS of each mode.
    return np.sqrt((four**2).mean(0) / (phi(a) ** 2).mean(0)), np.mean(four, 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    print("relative RMS and signed mean, columns 1 vx vy vz energy")
    for size in (12, 32, 128):
        print(size, *probe(beams(size)))
        if size == 128:
            print("128 guard off", *probe(beams(size), BASIS.replace(":guard32", "")))
    if args.archive:
        print("archive", *probe(archive()))
