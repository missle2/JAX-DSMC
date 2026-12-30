"""Run paired compiled level-set frame fits on one archived physical step."""

from types import SimpleNamespace
import numpy as np
import jax
import jax.numpy as jnp
import disk_gate
from nose_gate import pilot, corrected, reference, check_callback
from jax_dsmc import shape


def check():
    gate = "c10_diff_kn10_m2"
    cfg = disk_gate.gates.reference_config(gate)[0]
    model = pilot(gate, cfg)
    check_callback(model)
    grid, mesh = disk_gate.em.build(cfg, "radius", 3.0, 1)[:2]
    t = 155
    with np.load(f"/mnt/c/fitlab_incoming/{gate}_s0.npz") as z:
        a, b = np.searchsorted(z["node_step"], [t, t + 1])
        slots = z["node_slot"][a:b]
        j = np.argsort(slots)
        x, v, y = (z["node_" + k][a:b][j] for k in ("x", "v", "lam"))
        h = z["hit_step"] == t
        q = np.searchsorted(slots[j], z["hit_slot"][h])
        d = np.zeros_like(v)
        d[q] = z["hit_normal"][h]
    alive = np.ones(len(x), bool)
    q = np.r_[q, -1, -1]
    val, grad = reference(model, t, x, v, alive, q)
    scale = jnp.array([0.5, 0.5, 238.49840533, 238.49840533, 238.49840533])
    npc = 32 * ((np.unique(np.floor(x / 0.5), axis=0, return_counts=True)[1].max() + 31) // 32)

    @jax.jit
    def fit(step, x, v, alive, y, d, q, val):
        settings = dict(
            npc_max=npc,
            scale=scale,
            k=0,
            basis=shape.WEIGHTED_ALONG[7],
            chunk=4096,
            direction=d,
            pool=1,
            klass=None,
            queries=q,
            halfspace=0.25,
            compact=True,
        )
        new = corrected(model)(SimpleNamespace(step=step), x, v, alive, y, grid, mesh, **settings)
        raw = shape.frame_gradients(x, v, alive, y, grid, mesh, **settings)
        residual = shape.frame_gradients(x, v, alive, y - val, grid, mesh, **settings)
        return new, raw, residual

    new, raw, residual = jax.device_get(fit(t, x, v, alive, y, d, q, val))
    assert not new[2]
    np.testing.assert_allclose(new[1], raw[1], atol=1e-16)
    assert np.linalg.norm(new[0] - raw[0]) > 0
    err = np.linalg.norm(new[0] - residual[0] - grad) / np.linalg.norm(new[0])
    assert err < 1e-7, err
    term = fit(299, x, v, alive, y, d, q, val)[0]
    np.testing.assert_allclose(term[0], raw[0], atol=1e-16)
    print("compiled correction, unmodified velocity, terminal passed", len(q) - 2, err)


if __name__ == "__main__":
    check()
