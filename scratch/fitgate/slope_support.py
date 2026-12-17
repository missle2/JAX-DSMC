"""Offline slope guard support on sampled near-wall stencils, independent of targets.

Approximate the framed fits with analytic disk normals, using the query's own
frame as reference for the whole pool. Select the same halfspace and outgoing
velocities as the fit. Archive truncation and per-cell frame choices prevent
bitwise replay. No fitted response or FD data enter the degree selection.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jax_dsmc import cell_fit

BASIS = "cell:cubic:adapt1.5:guard32:pool1"


@jax.jit
def levels(pts, valid, q):
    x, v = pts[:, :, :2], pts[:, :, 2:]
    field = cell_fit.fit(
        x,
        v,
        valid,
        jnp.zeros_like(x[:, :, 0]),
        jnp.ones(5),
        BASIS,
        own_x=q[:, None, :2],
        own_valid=jnp.ones((len(q), 1), bool),
    )
    off = q - field.centre

    def features(o):
        return cell_fit.features(o, "cubic")

    f = features(off).astype(jnp.float32)
    jac = jax.vmap(jax.jacfwd(features))(off)
    sizes = cell_fit._prefix_sizes("cubic", 2)

    def degree(limit):
        return cell_fit._guard_level(
            field, jnp.arange(len(q)), f, 32.0, None, sizes, jac=jac, slope=limit
        )

    old = degree(0.0)
    gain = jnp.sum((field.whiten @ jac) ** 2, axis=-1)
    prefix = jnp.cumsum(gain, axis=1)
    return old, degree(32.0), prefix[jnp.arange(len(q)), jnp.array(sizes)[old] - 1]


def sample(path, count=512):
    with np.load(path) as z:
        step, x, v = (z["node_" + k] for k in ("step", "x", "v"))
        hs, hx, hv, hn = (z["hit_" + k] for k in ("step", "x", "v", "normal"))
    assert np.all(np.diff(step) >= 0)
    n = (x - 5) / np.linalg.norm(x - 5, axis=1)[:, None]
    t = n[:, ::-1] * [-1, 1]
    u = (n * v[:, :2]).sum(1)
    w = (t * v[:, :2]).sum(1)
    data = []
    for i in np.random.default_rng(42).choice(len(hs), size=count, replace=False):
        lo, hi = np.searchsorted(step, [hs[i], hs[i] + 1])
        rows = np.arange(lo, hi)
        p = hx[i]
        ref = (p - 5) / np.linalg.norm(p - 5)
        vel = u[rows, None] * ref + w[rows, None] * ref[::-1] * [-1, 1]
        dx = x[rows] - p
        keep = (np.abs(np.floor(2 * x[rows]) - np.floor(2 * p)) <= 1).all(1)
        keep &= (dx @ hn[i, :2] >= -0.125) & (vel @ hn[i, :2] > 0) & (n[rows] @ ref > 0)
        pts = np.column_stack(
            [dx * 2, (vel - hv[i, :2]) / 238.498, (v[rows, 2] - hv[i, 2]) / 238.498]
        )
        data.append(pts[keep])
    width = max(map(len, data))
    pts = np.zeros((count, width, 5))
    valid = np.zeros((count, width), bool)
    for i, p in enumerate(data):
        pts[i, : len(p)] = p
        valid[i, : len(p)] = True
    return pts, valid


if __name__ == "__main__":
    root = Path("scratch/fitlab/cache_slim")
    for gate in ("c10_spec", "c10_diff_m2", "c25_spec_m2"):
        pts, valid = sample(root / f"{gate}_s0.npz")
        old, new, gain = np.concatenate(
            [
                np.asarray(levels(pts[i : i + 16], valid[i : i + 16], np.zeros((16, 5))))
                for i in range(0, len(pts), 16)
            ],
            axis=1,
        )
        print(
            gate,
            "orders before/after",
            *(np.bincount(row.astype(int), minlength=4) for row in (old, new)),
            "changed",
            int((old != new).sum()),
            "gain p50/95/max",
            np.percentile(gain, [50, 95, 100]),
        )
