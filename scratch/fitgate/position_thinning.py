"""Thin archived wall pools at fixed geometry. Replay the transverse part of the fit."""

import json
import numpy as np
import jax
import jax.numpy as j
from jax_dsmc import cell_fit
from diffuse_order_replay import ROOT

BASIS = "cell:cubic:adapt1.5:guard32:pool1:slope32:weight_ridge"


@jax.jit
def slopes(x, v, valid, own, lam, q, u, scale, noise):
    # Spatial derivatives holding velocity components in the rotating frame fixed.
    d = j.stack([-u[:, 1], u[:, 0]], 1)
    d /= j.linalg.norm(d, axis=1, keepdims=True)
    dx = ((x - q[:, None]) * d[:, None]).sum(2)
    dv = (v - u[:, None]) / scale[2:]
    energy = (dv**2).sum(2)
    y = j.stack([dx, energy, lam, noise, dx * energy], 2)

    def evaluate(basis):
        field = cell_fit.fit(x, v, valid, y, scale, basis, own_x=x, own_valid=own)
        _, gx, _ = cell_fit.evaluate(field, j.arange(len(x)), q, u, scale, basis, gradients=True)
        return (gx * d[:, :, None]).sum(1)

    raw = evaluate(BASIS)
    alt = evaluate(BASIS.replace("cubic", "quad"))
    # Both guarded. Selection uses a manufactured moment, independent of the response.
    use = (j.abs(raw[:, 1]) > 1e-4) & (j.abs(alt[:, 1]) < 1e-4) & (j.abs(alt[:, 0] - 1) < 1e-4)
    return j.concatenate([raw, j.where(use[:, None], alt, raw), use[:, None]], 1)


def trial(
    seed, count=256, *, case="c10_spec_h1000", probe=None, nose=True, fractions=(1, 0.5, 0.25)
):
    stem = ROOT / f"{case}_s{seed}"
    scale = np.array(json.loads(stem.with_suffix(".json").read_text())["scale"])
    with np.load(stem.with_suffix(".npz")) as z:
        x, v, t, y, s = [z["node_" + k] for k in ("x", "v", "step", "lam", "slot")]
        q, u, h, r, n = [z["hit_" + k] for k in ("x", "v", "step", "slot", "normal")]
        if probe is not None:
            shifts = z["hit_dx"][:2]
            shift = shifts[0]
    assert np.all(np.diff(t) >= 0)
    rng = np.random.default_rng(seed + 118)
    if nose is None:
        take = rng.choice(len(h), count, replace=False)
    else:
        take = rng.choice(
            np.flatnonzero((h < 700) & ((n[:, 0] < -0.9) if nose else (abs(n[:, 0]) < 0.5))),
            count,
            replace=False,
        )
    pools = []
    for i in take:
        a, b = np.searchsorted(t, [h[i], h[i] + 1])
        ids = np.arange(a, b)
        dc = abs(np.floor(2 * x[ids]) - np.floor(2 * q[i]))
        keep = (dc <= 1).all(1) & ((x[ids] - q[i]) @ n[i, :2] >= -0.125)
        ids = ids[keep]
        ref = (q[i] - 5) / np.linalg.norm(q[i] - 5)
        m = x[ids] - 5
        m /= np.linalg.norm(m, axis=1)[:, None]
        nv = (v[ids, :2] * m).sum(1)
        tv = (v[ids, :2] * m[:, ::-1] * [-1, 1]).sum(1)
        vel = np.column_stack([nv[:, None] * ref + tv[:, None] * ref[::-1] * [-1, 1], v[ids, 2]])
        mask = nv > 0
        ids = ids[mask]
        pools.append(
            (
                ids,
                vel[mask],
                (dc[keep][mask] == 0).all(1),
                np.where(s[ids] == r[i], 0, rng.random(len(ids))),
            )
        )
    result = []
    for k in range(0, count, 16):
        p = pools[k : k + 16]
        width = 256 * ((max(len(a[0]) for a in p) + 255) // 256)

        def pad(i, fill=0):
            return np.stack(
                [
                    np.pad(
                        a[i],
                        [(0, width - len(a[i]))] + [(0, 0)] * (a[i].ndim - 1),
                        constant_values=fill,
                    )
                    for a in p
                ]
            )

        ids, vel, own, rand = pad(0), pad(1), pad(2), pad(3, 2)
        sel = take[k : k + 16]
        batch = []
        noise = rng.normal(size=ids.shape)
        for f in fractions:
            valid = rand < f
            args = x[ids], vel, valid, own & valid, y[ids], q[sel], u[sel], scale, noise
            g = slopes(*args) if probe is None else probe(*args, shift[sel])
            batch.append(np.column_stack([valid.sum(1), g]))
        result.append(np.stack(batch))
    out = np.concatenate(result, 1)
    if nose is None:
        d = u[take, :2][:, ::-1] * [-1, 1]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return out, len(h), (shifts[:, take] * d).sum(2)
    return out


if __name__ == "__main__":
    a = np.array([trial(i) for i in range(8)])
    print(
        "fraction changed, support, RMS linear error, kinetic leakage, archive slope, white noise slope, mixed leakage, archive correlation with full"
    )
    for i in range(3):
        k = a[:, i].transpose(2, 0, 1)
        for j0 in [1, 6]:
            t = k[j0 : j0 + 5].copy()
            t[0] -= 1
            print(
                i,
                j0,
                k[-1].mean(),
                np.median(k[0]),
                np.sqrt(np.mean(t**2, axis=(1, 2))),
                np.corrcoef(t[2].ravel(), a[:, 0, :, 3].ravel())[0, 1],
            )
