"""Cost and accuracy of grouped versus exact return windows on actual outgoing states."""

import time
import numpy as np
from return_replay import patch, field, dot

with np.load("/tmp/return_c10_hot_m2_0_2.npz") as z:
    x, v, dt, fnum = (z[k] for k in ("x", "v", "dt", "fnum"))
gas = patch(x, v, fnum, dt, 3079.0)
mask = (dot(x - 5, v[:, :2]) > 0) & (np.linalg.norm(x - 5, axis=1) < 3.5)
indices = np.random.default_rng(1).choice(np.flatnonzero(mask), 512, replace=False)
x, v = x[indices], v[indices]
for first, last in [(1, 30), (1, 150), (60, 260)]:
    for mode in (1, 2, 0):
        start = time.perf_counter()
        a = field(x, v, gas, first, last, dt, 572.0, mode)
        elapsed = time.perf_counter() - start
        if mode == 1:
            direct = a
        if mode == 2:
            np.testing.assert_allclose(a, direct, rtol=1e-8, atol=1e-8)
        print(
            first,
            last,
            mode,
            "us/node",
            round(1.0e6 * elapsed / len(x), 2),
            "rel error",
            np.linalg.norm(a - direct) / np.linalg.norm(direct),
            flush=True,
        )
