"""Steady-state cost of the per-hit query only. Run with PYTHONPATH=."""

import time
import jax
import numpy as np
from jax_dsmc import ensemble_device as dev

jax.config.update("jax_enable_x64", True)


def measure(dim, npc, q, chunk):
    rng = np.random.default_rng(127)
    width = 3**dim * npc
    x = rng.uniform(-1.5, 1.5, (32, width, dim))
    v = rng.normal(size=(32, width, 3))
    y = x[..., 0] + v[..., 1]
    rows = np.arange(q, dtype=np.int32) % len(x)
    normal = np.tile([1.0, 0.0, 0.0], (q, 1))
    args = jax.device_put(
        (
            (x, v, np.ones_like(y, dtype=bool), y),
            rows,
            np.zeros((q, dim)),
            normal,
            np.ones(dim + 3),
            normal,
        )
    )
    for name, k, basis in [
        ("legacy", 96, "quadratic_full"),
        ("cubicv", 0, "cell:cubicv:adapt1.5:guard32:pool1:slope32:weight_ridge"),
        ("full", 0, "cell:cubic:adapt1.5:guard32:pool1:slope32:weight_ridge"),
        ("active", 0, "cell:cubic:adapt1.5:guard32:pool1:slope32:weight_ridge"),
    ]:

        def step(t, r, a, b, s, d, mask):
            return dev.cell_query(
                t,
                r,
                a,
                b,
                s,
                k,
                basis,
                chunk,
                gradients=True,
                direction=d,
                halfspace=0.25,
                active=mask if name == "active" else None,
            )

        mask = np.arange(q) % 4 == 0
        inputs = (*args, jax.device_put(mask))
        fn = jax.jit(step).lower(*inputs).compile()
        res = jax.block_until_ready(fn(*inputs))
        assert all(np.isfinite(a).all() for a in res)
        if name == "full":
            truth = jax.device_get(res)
        if name == "active":
            for a, b in zip(res, truth, strict=True):
                np.testing.assert_allclose(np.asarray(a)[mask], b[mask], rtol=1e-8, atol=1e-9)
                assert not np.any(np.asarray(a)[~mask])
        times = []
        for _ in range(15):
            start = time.perf_counter()
            jax.block_until_ready(fn(*inputs))
            times.append(1e3 * (time.perf_counter() - start))
        print(
            dim,
            npc,
            q,
            chunk,
            name,
            round(np.median(times), 3),
            round(fn.memory_analysis().temp_size_in_bytes / 2**20, 1),
            flush=True,
        )


if __name__ == "__main__":
    print(jax.devices()[0], "D npc Q chunk fit ms temporary_MiB", flush=True)
    for dim, chunk in [(2, 256), (3, 256), (3, 64)]:
        measure(dim, 64, 512, chunk)
