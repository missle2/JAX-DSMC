"""Frozen wallnext counterexamples using the device fits. No forward or solver edits."""

import jax
import jax.numpy as jnp
import numpy as np
from jax_dsmc import ensemble_device as dev, cell_fit
from wall_invariants import sample, rotate, unit, dot

jax.config.update("jax_enable_x64", True)


@jax.jit
def weights_masked(x, v, qx, qv, num):
    n, m = v.shape[:2]
    valid = jnp.broadcast_to(jnp.arange(m) < num, (n, m))
    eye = jnp.broadcast_to(jnp.eye(m), (n, m, m))
    scale = jnp.array([0.5, 0.5, 238.498, 238.498, 238.498])
    w = dev.field_query(x, v, valid, eye, qx, qv, scale, 32)[0]
    basis = "cell:cubicv:adapt1.5:guard32:weight_ridge"
    field = cell_fit.fit(x, v, valid, eye, scale, basis)
    safe = cell_fit.evaluate(field, jnp.arange(n), qx, qv, scale, basis)
    return w, safe


def order():
    rng = np.random.default_rng(801)
    # Inside the tangent cut cell, 0 < x < 3-sqrt(9-y^2). Select y proportional
    # to y^2 for an approximately uniform area distribution.
    for num in [14, 20, 32]:
        n = 2048
        y = 0.5 * rng.random((n, 32)) ** (1 / 3)
        x = rng.random(y.shape) * (3 - np.sqrt(9 - y * y))
        v = rng.normal(size=(n, 32, 3)) * 238.498
        v[:, :, 0] = abs(v[:, :, 0] + 910.0)
        yq = rng.uniform(0, 0.5, n)
        xq = 3 - np.sqrt(9 - yq * yq)
        qv = rng.normal(size=(n, 3)) * 238.498
        qv[:, 0] = abs(qv[:, 0] + 910.0)
        for label, b in [("inside", 0.0), ("tail", 3.0)]:
            query = qv.copy()
            query[:, 0] += 238.498 * b
            vel = v.copy()
            # Fixed support cardinality. No valid nodes beyond the first num.
            pos = np.stack([x, y], 2)
            w, safe = weights_masked(pos, vel, np.stack([xq, yq], 1), query, num)
            for name, coef in [("order", w), ("guard", safe)]:
                coef = np.asarray(coef)
                np.testing.assert_allclose(coef.sum(1), 1.0, atol=1e-5)
                amp = np.linalg.norm(coef, axis=1)
                print(
                    "order",
                    num,
                    label,
                    name,
                    "noise gain p50 p95 p99 max",
                    np.round(np.percentile(amp, [50, 95, 99, 100]), 3),
                    flush=True,
                )


@jax.jit
def slopes(p, mask, y, q):
    out = []
    scale = jnp.array([0.5, 0.5, 238.498, 238.498, 238.498])
    for poly in ("cubicv", "cubic"):
        basis = f"cell:{poly}:adapt1.5:guard32:pool1:weight_ridge" + (
            ":slope32" if poly == "cubic" else ""
        )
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
        out.append(jnp.concatenate([gx, gv], 1))
    return jnp.stack(out)


def flight(x, vel, targets, q, groups, dx, dv, normal, total):
    # A late response to propagation along x into a smooth downstream layer.
    # Its transport derivative is known exactly, including in the fit correction.
    b = q[:, 2:3] * unit(q[:, :2] - 5) + q[:, 3:4] * rotate(unit(q[:, :2] - 5))
    times = np.array([0.0, 0.0005, 0.0025, 0.01])

    def value(x, v):
        return np.tanh((x[..., 0, None] - 5 + v[..., None] * times) / 1.5)

    exact = value(q[:, :2], b[:, 0])
    truth = (dx[:, :, 0, None] + dv[:, :, 0, None] * times) * (1 - exact**2) / 1.5
    h = 1e-6

    def fd(sign):
        return value(q[None, :, :2] + sign * h * dx, b[None, :, 0] + sign * h * dv[:, :, 0])

    np.testing.assert_allclose((fd(1) - fd(-1)) / (2 * h), truth, rtol=2e-5, atol=1e-7)
    width = 2 ** int(np.ceil(np.log2(max(len(g[0]) for g in groups))))
    grad = []
    for start in range(0, len(q), 16):
        ids = np.zeros((16, width), int)
        mask = np.zeros_like(ids, bool)
        for j, (ind, m, _) in enumerate(groups[start : start + 16]):
            ids[j, : len(ind)] = ind
            mask[j, : len(ind)] = m
        y = value(x[ids], targets[ids, 0])
        grad.append(slopes(np.concatenate((x[ids], vel[ids]), 2), mask, y, q[start : start + 16]))
    g = np.concatenate(grad, axis=1)
    a = unit(q[:, :2] - 5)
    t = rotate(a)
    r = np.linalg.norm(q[:, :2] - 5, axis=1)
    gv = a[:, :, None] * g[:, :, 2:3] + t[:, :, None] * g[:, :, 3:4]
    gx = (
        g[:, :, :2]
        + t[:, :, None]
        * ((q[:, 3, None] * g[:, :, 2] - q[:, 2, None] * g[:, :, 3]) / r[:, None])[:, :, None, :]
    )
    defect = np.einsum("hi,bhiq->bhq", b, gx) - b[:, 0, None] * (1 - exact**2) / 1.5
    gx -= b[:, :, None] * (defect / dot(b, b)[:, None])[:, :, None, :]
    resp = np.einsum("chi,bhiq->bchq", dx, gx) + np.einsum("chi,bhiq->bchq", dv, gv)
    return np.concatenate([truth[None], resp], 0).mean(2)


if __name__ == "__main__":
    order()
    data = np.array([sample("c10_spec", s, 2048, probe=flight) for s in range(4)])
    print(
        "Rows truth, cubicv, cubic. Each radius then mode2, columns flight time 0,.0005,.0025,.01"
    )
    print(data.mean(0))
    print("bias SE", (data[:, 1:] - data[:, :1]).std(0, ddof=1) / 2)
