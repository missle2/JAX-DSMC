"""Physical drag, paired residual fits. Build return_chain.cpp as /tmp/return_chain.so first."""

import ctypes
import os
from functools import cache
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from jax_dsmc import shape, ensemble_device as ed

jax.config.update("jax_enable_x64", True)


@cache
def load_operator(mixed=False):
    lib = ctypes.CDLL(os.environ.get("RETURN_LIB", "/tmp/return_chain.so"))
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    op = lib.wall_chain if mixed else lib.chain
    op.argtypes = [ctypes.c_int] * 5 + [ctypes.c_double] * (3 + int(mixed)) + [ptr] * 4
    op.restype = None
    return op


def chain(x, v, gas, first, last, dt, cw, fine=False, diffuse=1.0):
    out = np.empty((len(x), 3))
    if gas.ndim != 3 or gas.shape != (len(x), gas.shape[1], 4) or gas.shape[1] > 32:
        raise ValueError("Each query requires at most 32 gas components of size 4")
    if x.shape != (len(v), 2) or v.shape != (len(x), 3) or dt <= 0 or first < 1 or last < 0:
        raise ValueError("Invalid positions, velocities or time interval")
    if not 0 <= diffuse <= 1:
        raise ValueError("Accommodation must lie in [0,1]")
    extra = [] if diffuse == 1 else [diffuse]
    load_operator(bool(extra))(
        len(x),
        gas.shape[1],
        first,
        last,
        fine,
        dt,
        cw,
        0.81,
        *extra,
        *[np.ascontiguousarray(q, float) for q in (x, v, gas)],
        out,
    )
    return out


def dot(a, b):
    return (a * b).sum(-1)


def turn(x):
    return np.stack([-x[:, 1], x[:, 0]], 1)


def patch(x, v, fnum, dt, U, sectors=32):
    # Estimate local partner mixture in overlapping arc patches. Keep
    # thermal spread by splitting slow and fast populations into quadrants.
    p = x - 5
    r = np.linalg.norm(p, axis=1)
    angle = (np.arctan2(p[:, 1], p[:, 0]) % (2 * np.pi)) * sectors / (2 * np.pi)
    j = angle.astype(int) % sectors
    mask = (r >= 3) & (r < 3.3)
    part = (v[:, 0] > 0.5 * U) * 4 + (v[:, 1] > 0) * 2 + (v[:, 2] > 0)
    code = (8 * j + part)[mask]

    def avg(w):
        a = np.bincount(code, w[mask], minlength=8 * sectors).reshape(sectors, 8)
        return (a + np.roll(a, 1, axis=0) + np.roll(a, -1, axis=0)) / 3

    count = avg(np.ones(len(v)))
    velocity = np.stack([avg(w) / np.maximum(count, 1e-12) for w in v.T], 2)
    rate = count * (fnum * dt * 2.67877573e-17) / (np.pi * (3.3**2 - 9) / sectors)
    return np.dstack((velocity, rate))


def field(x, v, gas, first, last, dt, cw, fine=False, diffuse=1.0):
    sectors = len(gas)
    angle = (np.arctan2(x[:, 1] - 5, x[:, 0] - 5) % (2 * np.pi)) * sectors / (2 * np.pi) - 0.5
    idx = np.floor(angle).astype(int)
    w = (angle - idx)[:, None, None]
    local = (1 - w) * gas[idx % sectors] + w * gas[(idx + 1) % sectors]
    return chain(x, v, local, first, last, dt, cw, fine, diffuse)


@jax.jit
def query(x, v, valid, y, qx, qv, d, plane):
    return ed._chunk_query(
        (jnp.arange(len(qx)), qx, qv, d, None, plane),
        x,
        v,
        valid,
        y,
        None,
        jnp.array([0.5, 0.5, 238.49840533, 238.49840533, 238.49840533]),
        0,
        shape.WEIGHTED_ALONG[7],
        True,
        0.125,
    )[1:]


def slopes(x, v, y, h, n):
    # Analytic disk frame. Use the cell's mean query normal as in frame_gradients.
    p = x - 5
    r = np.linalg.norm(p, axis=1)
    norm = p / r[:, None]
    vn = dot(norm, v[:, :2])
    vt = dot(turn(norm), v[:, :2])
    cell = np.floor(x / 0.5).astype(int)
    base, ids = np.unique(cell[h], axis=0, return_inverse=True)
    result = np.zeros((len(h), 2, y.shape[1]))
    blocks = []
    for a, c in enumerate(base):
        which = np.flatnonzero(ids == a)
        ref = norm[h[which]].mean(0)
        ref /= np.linalg.norm(ref)
        keep = np.flatnonzero((abs(cell - c) <= 1).all(1) & (dot(norm, ref) > 0))
        for q in which:
            # Preselect the same velocity half-space before padding.
            z = h[q]
            dx = dot(norm[z], n[q])
            dy = dot(turn(norm[z : z + 1])[0], n[q])
            valid = vn[keep] * dx + vt[keep] * dy > 0
            blocks.append((q, keep[valid], ref))
    blocks.sort(key=lambda a: len(a[1]))
    for start in range(0, len(h), 32):
        b = blocks[start : start + 32]
        size = 512 * ((max(len(t[1]) for t in b) + 511) // 512)
        i = np.zeros((32, size), int)
        mask = np.zeros_like(i, bool)
        ref = np.ones((32, 2))
        qq = np.zeros(32, int)
        for row, (q, j, g) in enumerate(b):
            i[row, : len(j)] = j
            mask[row, : len(j)] = True
            ref[row] = g
            qq[row] = q
        z = h[qq]
        tangent = turn(ref)

        def rotate(k):
            axis = ref if k.ndim == 1 else ref[:, None, :]
            t = tangent if k.ndim == 1 else tangent[:, None, :]
            return np.concatenate((vn[k, None] * axis + vt[k, None] * t, v[k, 2, None]), axis=-1)

        qv = rotate(z)
        d = ref * dot(norm[z], n[qq])[:, None] + tangent * dot(turn(norm[z]), n[qq])[:, None]
        pad = lambda a: np.column_stack((a, np.zeros(len(a))))
        gx, gv = map(np.asarray, query(x[i], rotate(i), mask, y[i], x[z], qv, pad(d), pad(n[qq])))
        twist = gv[:, 0] * qv[:, 1, None] - gv[:, 1] * qv[:, 0, None]
        out = gx + turn(norm[z])[:, :, None] * twist[:, None, :] / r[z, None, None]
        result[qq[: len(b)]] = out[: len(b)]
    return result


def step(
    x,
    v,
    y,
    h,
    n,
    vi,
    move,
    dt,
    fnum,
    scale,
    U,
    cw,
    first,
    last,
    rate,
    fine=False,
    model=None,
    diffuse=1.0,
    sectors=32,
):
    gas = patch(x, v, fnum, dt, U, sectors) if model is None else None

    def ref(p, u):
        if model is not None:
            return model(p, u, last)
        return field(p, u, gas, first, last, dt, cw, fine, diffuse) * scale

    sel = dot(x - 5, v[:, :2]) > 0
    z = np.zeros((len(x), 3))
    z[sel] = ref(x[sel], v[sel])
    # Fit actual continuation and the three reference columns together.
    g = slopes(x, v, np.column_stack((y, z)), h, n)
    delta = 1e-5
    grad = np.stack(
        [(ref(x[h] + a, v[h]) - ref(x[h] - a, v[h])) / (2 * delta) for a in delta * np.eye(2)], 1
    )
    g[:, :, 1:] = g[:, :, :1] - g[:, :, 1:] + grad
    u = v[h, :2]
    g -= (
        u[:, :, None]
        * ((g * u[:, :, None]).sum(1) + rate[:, None])[:, None, :]
        / dot(u, u)[:, None, None]
    )
    assert np.isfinite(g).all()
    return np.einsum("knd,ndr->kr", move, g), np.column_stack([y[h], z[h]]).mean(0)


def small(path):
    with np.load(path) as z:
        x, v, vi, n, y, lt, c, dt, fnum, scale = (
            z[k] for k in ("x", "v", "vi", "n", "lam", "lt", "c", "dt", "fnum", "scale")
        )
        h = np.flatnonzero(z["hit"])
    n = n[h]
    vi = vi[h, :2]
    w = np.stack(
        [np.ones(len(h)), n[:, 0] ** 2 - n[:, 1] ** 2, np.minimum(n[:, 0], 0) ** 4, n[:, 1] ** 4]
    )
    move = (
        w[:, :, None]
        * (v[h, :2] - vi)
        / np.maximum(-dot(vi, n), 0.01 * np.linalg.norm(vi, axis=1))[:, None]
    )
    a, b = step(
        x,
        v,
        y,
        h,
        n,
        vi,
        move,
        dt,
        fnum,
        scale,
        3079.0,
        np.sqrt(np.pi / 2 * 1.380649e-23 * 1000 / 6.63e-26),
        1,
        3 - int(path.stem[-1]),
        lt[h] + c[h] / dt,
        True,
    )
    print(path.name, len(h), b, "slope", a[:, 0], "change", a[:, 1:] - a[:, :1], flush=True)


if __name__ == "__main__":
    for path in sorted(Path("/tmp").glob("return_c10_hot_m2_?_?.npz")):
        small(path)
