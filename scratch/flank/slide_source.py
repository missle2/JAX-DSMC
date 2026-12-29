"""Part of the projected slide that depends only on the recorded forward hits and sources."""

import json
from pathlib import Path
import sys
import numpy as np
from transport_slide import dot


def measure(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path) as z:
        n, v, u, c, lt = (z["hit_" + key] for key in ("normal", "v_pre", "v", "coll", "lt"))
        move = z["hit_dx"][[0, 1, 3, 4]]
    n, v, u = n[:, :2], v[:, :2], u[:, :2]
    t = np.stack([-n[:, 1], n[:, 0]], 1)
    slide = -dot(v, t) / np.maximum(-dot(v, n), 0.01 * np.linalg.norm(v, axis=1))
    w = np.stack(
        [np.ones(len(v)), n[:, 0] ** 2 - n[:, 1] ** 2, np.minimum(n[:, 0], 0) ** 4, n[:, 1] ** 4]
    )
    result = []
    for e in (1, 0.5, 0.25, 0.1):
        d = n * dot(u, n)[:, None] + e**2 * t * dot(u, t)[:, None]
        q = -d / dot(u, d)[:, None]
        gains = w * (slide * dot(q, t))
        shift = (move * q).sum(2)
        if e == 1:
            orig = shift
        result.append(
            np.stack(
                [
                    gains @ (c / meta["dt"]),
                    gains @ lt,
                    (shift - orig) @ (c / meta["dt"]),
                    (shift - orig) @ lt,
                ]
            )
        )
    return np.array(result) * 3 / meta["objective"]


for gate in sys.argv[1:]:
    data = np.array(
        [measure(p) for p in sorted(Path("/mnt/c/fitlab_incoming").glob(gate + "_s*.npz"))]
    )
    print(gate, "slide C, slide T, change C, change T")
    for i, e in enumerate([1, 0.5, 0.25, 0.1]):
        for j in [2, 3]:
            a = data[:, i, :, j]
            print(
                e,
                ["nose", "side"][j - 2],
                a.mean(0).round(4),
                (a.std(0, ddof=1) / np.sqrt(len(a))).round(4),
            )
