"""Manufactured angular transport on the saved near-wall velocity distributions."""

import numpy as np
import jax
import jax.numpy as jnp
from jax_dsmc import cell_fit, ensemble_backward
from diffuse_order_replay import ROOT

jax.config.update("jax_enable_x64", True)
SCALE = np.array([0.5, 0.5, 238.498, 238.498, 238.498])
W = 96


@jax.jit
def propagation(x, v, live, turned):
    basis = ensemble_backward.CELL_BASIS
    field = cell_fit.fit(x, v, live, jnp.broadcast_to(jnp.eye(W), (*live.shape, W)), SCALE, basis)
    index = jnp.repeat(jnp.arange(len(x)), W)

    def evaluate(u):
        return cell_fit.evaluate(
            field, index, x.reshape(-1, 2), u.reshape(-1, 3), SCALE, basis
        ).reshape(*live.shape, W)

    return evaluate(turned) - evaluate(v)


def clouds(g):
    rng = np.random.default_rng(271)
    with np.load(ROOT / f"{g}_s0.npz") as z:
        s = z["node_step"]
        x = z["node_x"]
        v = z["node_v"]
    groups = []
    for step in np.linspace(0, s.max(), 24, dtype=int):
        lo, hi = np.searchsorted(s, [step, step + 1])
        loc = np.arange(lo, hi)
        cells = np.floor(x[loc] * 2)
        code = cells[:, 0] * 20 + cells[:, 1]
        for k in np.unique(code):
            ids = loc[code == k]
            n = x[ids].mean(0) - 5
            n = n / np.linalg.norm(n)
            ids = ids[v[ids, :2] @ n > 0]
            if len(ids) >= 32:
                groups.append((ids, n))
    selected = [groups[i] for i in rng.choice(len(groups), 64, replace=False)]
    ids = np.array(
        [
            np.pad(
                rng.choice(a, min(len(a), W), replace=False), (0, max(0, W - len(a))), mode="edge"
            )
            for a, _ in selected
        ]
    )
    live = np.arange(W) < np.array([len(a) for a, _ in selected])[:, None]
    return x[ids], v[ids], live, np.array([n for _, n in selected])


def run(g):
    x, v, live, n = clouds(g)
    t = np.stack([-n[:, 1], n[:, 0]], 1)
    z = (np.einsum("ijk,ik->ij", v[:, :, :2], t) + 1j * v[:, :, 2]) / SCALE[-1]
    angle = 2 * np.pi / 128
    p = 0.01
    dz = z * np.expm1(1j * angle) * SCALE[-1]
    turned = v.copy()
    turned[:, :, :2] += dz.real[:, :, None] * t[:, None]
    turned[:, :, 2] += dz.imag
    np.testing.assert_allclose(np.linalg.norm(turned, axis=2), np.linalg.norm(v, axis=2))
    K = np.asarray(propagation(x, v, live, turned))
    np.testing.assert_allclose(K.sum(-1), 0, atol=1e-5)
    for power in (1, 2, 4):
        # Fixed normal, random rotations of the tangent plane. Each complex
        # monomial is an eigenfunction of the exact one-step expectation.
        y = z**power
        y /= np.sqrt((np.abs(y) ** 2 * live).sum(1, keepdims=True) / live.sum(1, keepdims=True))
        state = y.copy()
        for step in range(1, 1001):
            state += p * np.einsum("ijk,ik->ij", K, state)
            if step in (300, 1000):
                change = y * ((1 + p * np.expm1(1j * power * angle)) ** step - 1)
                num = (np.abs(state - y - change) ** 2 * live).sum(1)
                den = (np.abs(change) ** 2 * live).sum(1)
                print(
                    g,
                    power,
                    step,
                    "cell relative error p50,p90",
                    np.percentile(np.sqrt(num / den), [50, 90]),
                    flush=True,
                )


if __name__ == "__main__":
    for g in ("c10_spec", "c10_spec_M3_kn02", "c03_spec_m2"):
        run(g)
