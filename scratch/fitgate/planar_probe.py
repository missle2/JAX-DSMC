"""Compare even wall fits on identical sampled disk hits."""

import jax
import jax.numpy as jnp
import numpy as np
from wall_invariants import sample, rotate, unit, dot, cell_fit

POLYS = ("cubicv", "cubic", "even_v", "even_shear", "even_full")


@jax.jit
def slopes(p, mask, y, q):
    scale = jnp.array([0.5, 0.5, 238.498, 238.498, 238.498])
    out = []
    for poly in POLYS:
        basis = f"cell:{poly}:adapt1.5:guard32:pool1:slope32:weight_ridge"
        field = cell_fit.fit(
            p[:, :, :2],
            p[:, :, 2:],
            mask,
            y,
            scale,
            basis,
            own_x=q[:, None, :2],
            own_valid=jnp.ones((len(q), 1), bool),
        )
        _, gx, gv = cell_fit.evaluate(
            field, jnp.arange(len(q)), q[:, :2], q[:, 2:], scale, basis, gradients=True
        )
        out.append(jnp.concatenate((gx, gv), 1))
    return jnp.stack(out)


def probe(x, vel, targets, q, groups, dx, dv, normal, total):
    width = 2 ** int(np.ceil(np.log2(max(len(g[0]) for g in groups))))
    grad = []
    for start in range(0, len(q), 16):
        ids = np.zeros((16, width), int)
        mask = np.zeros_like(ids, bool)
        for j, (ind, m, _) in enumerate(groups[start : start + 16]):
            ids[j, : len(ind)] = ind
            mask[j, : len(ind)] = m
        grad.append(
            slopes(np.concatenate((x[ids], vel[ids]), 2), mask, targets[ids], q[start : start + 16])
        )
    g = np.concatenate(grad, axis=1)
    a = unit(q[:, :2] - 5)
    t = rotate(a)
    r = np.linalg.norm(q[:, :2] - 5, axis=1)
    b = q[:, 2:3] * a + q[:, 3:4] * t
    gv = a[:, :, None] * g[:, :, 2:3] + t[:, :, None] * g[:, :, 3:4]
    gx = (
        g[:, :, :2]
        + t[:, :, None]
        * ((q[:, 3, None] * g[:, :, 2] - q[:, 2, None] * g[:, :, 3]) / r[:, None])[:, :, None, :]
    )
    true = np.stack((dv[0, :, 0], dot(rotate(dx[0]), b) + dot(rotate(q[:, :2] - 5), dv[0])), 1)
    result = []
    for n in (normal, a):
        # The common transport source drops out of paired basis contrasts.
        constrained = (
            gx
            - n[:, :, None] * (np.einsum("hi,bhiq->bhq", b, gx) / dot(b, n)[:, None])[:, :, None, :]
        )
        resp = np.einsum("hi,bhiq->bhq", dx[0], constrained) + np.einsum("hi,bhiq->bhq", dv[0], gv)
        delta = resp[:, :, 2] - resp[1:2, :, 2]
        err = abs(resp[:, :, :2] - true)
        scale = abs(dv[0, :, 0]).mean()
        result.append(
            np.stack(
                (
                    total * delta.mean(1),
                    total * delta.std(1) / np.sqrt(len(q)),
                    err[:, :, 0].mean(1) / scale,
                    err[:, :, 1].mean(1) / (3 * scale),
                ),
                1,
            )
        )
    return np.array(result)


if __name__ == "__main__":
    import sys

    for gate in sys.argv[1:]:
        data = np.array([sample(gate, i, 2048, probe=probe) for i in range(8)])
        print(gate, POLYS, "impact and endpoint: delta vs cubic, MC SE, momentum MAE, angular MAE")
        print(data.mean(0), "seed SE", data.std(0, ddof=1) / np.sqrt(len(data)), flush=True)
