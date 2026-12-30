"""Paired physical slope replay across the drag window. All results in R/J units."""

import sys
import time
import json
from pathlib import Path
import numpy as np
from return_replay import step


def evaluate(path, stride, seed, model=None, *, fine=0, sectors=32):
    m = json.loads(path.with_suffix(".json").read_text())
    cfg = m["config"]
    dt = m["dt"]
    first = len(m["steps"]) - cfg["window"]
    U = m["scale"][2] * np.sqrt(5 / 3) * cfg["mach"]
    cw = np.sqrt(np.pi / 2 * 1.380649e-23 * cfg["t_wall"] / 6.63e-26)
    with np.load(path) as z:
        st, sk, x, v, y = (z["node_" + k] for k in ("step", "slot", "x", "v", "lam"))
        hs, hk, n, vi, u, lt, c = (
            z["hit_" + k] for k in ("step", "slot", "normal", "v_pre", "v", "lt", "coll")
        )
        dx = z["hit_dx"][[0, 1, 3, 4]]
    scale = m["objective"] / (vi[hs >= first, 0] - u[hs >= first, 0]).sum()
    fnum = scale * dt * cfg["window"] / 6.63e-26
    assert abs(fnum / (888452430108572 * 0.5 / cfg["knudsen"]) - 1) < 0.01
    assert np.all(st[1:] >= st[:-1])
    steps = np.arange((seed * 7 + stride // 2) % stride, len(m["steps"]), stride)
    out = []
    for s in steps:
        start, end = np.searchsorted(st, [s, s + 1])
        i = np.argsort(sk[start:end]) + start
        j = np.flatnonzero(hs == s)
        h = np.searchsorted(sk[i], hk[j])
        np.testing.assert_array_equal(sk[i][h], hk[j])
        np.testing.assert_allclose(v[i][h], u[j], atol=1.0e-3)
        a, b = step(
            x[i].astype(float),
            v[i].astype(float),
            y[i],
            h,
            n[j, :2],
            vi[j, :2],
            dx[:, j],
            dt,
            fnum,
            scale,
            U,
            cw,
            max(1, first - s),
            len(m["steps"]) - 1 - s,
            lt[j] + c[j] / dt,
            model=model,
            fine=fine,
            diffuse=cfg["acc"],
            sectors=sectors,
        )
        out.append((a * 3 / m["objective"] * stride, b / scale))
    return steps, np.stack([o[0] for o in out]), np.stack([o[1] for o in out])


def report(data):
    a = np.array(data)
    change = a[:, :, 1:] - a[:, :, :1]
    for key, y in zip(["immediate", "current collision", "successive"], change.transpose(2, 0, 1)):
        print(key, y.mean(0).round(5), (y.std(0, ddof=1) / np.sqrt(len(y))).round(5), flush=True)


if __name__ == "__main__":
    stride = int(sys.argv[1])
    exact = "--exact" in sys.argv
    prefix = "retexact" if exact else "retwin"
    for gate in (g for g in sys.argv[2:] if g != "--exact"):
        data = []
        for seed, path in enumerate(sorted(Path("/mnt/c/fitlab_incoming").glob(gate + "_s*.npz"))):
            t = time.time()
            steps, slope, values = evaluate(path, stride, seed, fine=2 if exact else 0)
            np.savez(
                f"/tmp/{prefix}_{gate}_{stride}_{seed}.npz", steps=steps, slope=slope, values=values
            )
            data.append(slope.sum(0))
            print(
                gate,
                seed,
                round(time.time() - t, 2),
                "delta",
                (data[-1][:, 3] - data[-1][:, 0]).round(4),
                "means",
                values.mean(0).round(2),
                flush=True,
            )
        report(data)
