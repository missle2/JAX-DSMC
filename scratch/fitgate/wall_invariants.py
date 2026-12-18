"""Price known continuations on slim disk clouds. No stochastic backward needed."""

import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from jax_dsmc import cell_fit

jax.config.update("jax_enable_x64", True)
ROOT = Path("scratch/fitlab/cache_slim")
CASES = ("c10_spec_M3_kn02", "c25_spec_m2", "c10_diff_m2", "c10_spec", "c03_spec_m2")


def rotate(n):
    return n[..., ::-1] * [-1, 1]


def dot(x, y):
    return np.sum(x * y, axis=-1)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def local(v, n):
    return np.column_stack([dot(v[:, :2], n), dot(v[:, :2], rotate(n)), v[:, 2]])


@jax.jit
def solve(p, mask, values, q):
    out = []
    for basis in (
        "cell:cubicv:adapt1.5:guard32:pool1",
        "cell:cubic:adapt1.5:guard32:pool1:slope32",
        "cell:cubic:adapt1.5:guard32:pool1:slope32:ridge1e-12",
        "cell:cubic:adapt1.5:guard32:pool1:slope32:weight_ridge",
    ):
        scale = jnp.array([0.5, 0.5, 238.498, 238.498, 238.498])
        rows = jnp.arange(len(q))
        field = cell_fit.fit(
            p[:, :, :2],
            p[:, :, 2:],
            mask,
            values,
            scale,
            basis,
            own_x=q[:, None, :2],
            own_valid=jnp.ones((len(q), 1), bool),
        )
        _, x, v = cell_fit.evaluate(field, rows, q[:, :2], q[:, 2:], scale, basis, gradients=True)
        out.append(jnp.concatenate([x, v], axis=1))
    off = q / scale - field.centre
    f = lambda z: cell_fit.features(z, "cubic")
    degree = cell_fit._guard_level(
        field,
        rows,
        f(off.astype(jnp.float32)),
        32.0,
        None,
        cell_fit._prefix_sizes("cubic", 2),
        jac=jax.vmap(jax.jacfwd(f))(off),
        slope=32.0,
    )
    return jnp.stack(out), degree, field.top


def sample(case, seed, count=1024, *, probe=None):
    if count <= 0 or count % 16:
        raise ValueError("count must be a positive multiple of 16")
    path = ROOT / f"{case}_s{seed}"
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz")) as z:
        s, x, v, y = [z["node_" + k] for k in ("step", "x", "v", "lam")]
        hs, hx, hv, hn, hc = [z["hit_" + k] for k in ("step", "x", "v", "normal", "cell")]
        idx = np.sort(np.random.default_rng(seed + 74).choice(len(hx), count, replace=False))
        dx, dv = z["hit_dx"][:2, idx], z["hit_dv"][:2, idx, :2]
    assert meta["controls"][:2] == ["radius", "mode2"]
    # Compare the last archived query per cell against a lab-coordinate plane.
    last = {(k, c): i for i, (k, c) in enumerate(zip(hs, hc))}
    ref = unit(hx[[last[hs[i], hc[i]] for i in idx]] - 5)
    a = unit(hx[idx] - 5)
    normal = hn[idx, :2]
    axis = np.column_stack((dot(normal, a), dot(normal, rotate(a))))
    old = axis[:, 0, None] * ref + axis[:, 1, None] * rotate(ref)
    n = unit(x - 5)
    vel = local(v, n)
    targets = np.column_stack([v[:, 0], dot(rotate(x - 5), v[:, :2]), y])
    qv = local(hv[idx], a)
    q = np.column_stack([hx[idx], qv])
    groups = []
    for j, i in enumerate(idx):
        lo, hi = np.searchsorted(s, [hs[i], hs[i] + 1])
        ids = np.arange(lo, hi)
        keep = (np.abs(np.floor(x[ids] * 2) - np.floor(hx[i] * 2)) <= 1).all(1)
        ids = ids[keep]
        ids = ids[(vel[ids, :2] @ axis[j] > 0) & (n[ids] @ a[j] > 0)]
        delta = x[ids] - hx[i]
        groups.append((ids, delta @ normal[j] >= -0.125, delta @ old[j] >= -0.125))
    width = max(len(g[0]) for g in groups)
    width = 2 ** int(np.ceil(np.log2(width)))
    print(
        case,
        seed,
        "width",
        width,
        "changed fraction",
        np.mean([np.any(m != o) for _, m, o in groups]),
        flush=True,
    )
    if probe is not None:
        return probe(x, vel, targets, q, groups, dx, dv, normal, len(hx))
    result = []
    degrees = []
    for start in range(0, count, 16):
        ids = np.zeros((16, width), int)
        masks = np.zeros((2, 16, width), bool)
        for j, (ind, m, o) in enumerate(groups[start : start + 16]):
            ids[j, : len(ind)] = ind
            masks[:, j, : len(ind)] = [m, o]
        p = np.concatenate((x[ids], vel[ids]), axis=-1)
        fixed, degree, top = solve(p, masks[0], targets[ids], q[start : start + 16])
        original = solve(p, masks[1], targets[ids], q[start : start + 16])[0]
        result.append(np.stack([fixed, original]))
        degrees.append(np.stack([degree, top]))
    degree, top = np.concatenate(degrees, axis=1)
    print(
        "orders, support ceiling", np.bincount(degree, minlength=4), np.bincount(top, minlength=4)
    )
    # [plane,basis,hit,variable,target]. Transform derivatives back to lab.
    grad = np.concatenate(result, axis=2)
    r = np.linalg.norm(hx[idx] - 5, axis=-1)
    gx = (
        grad[:, :, :, :2, :]
        + rotate(a)[:, :, None]
        * (
            (qv[:, 1, None] * grad[:, :, :, 2, :] - qv[:, 0, None] * grad[:, :, :, 3, :])
            / r[:, None]
        )[..., None, :]
    )
    gv = a[:, :, None] * grad[:, :, :, 2:3, :] + rotate(a)[:, :, None] * grad[:, :, :, 3:4, :]
    # For the two invariants v.gx=0 exactly. For archive plane differences
    # the same timing and collision source appears on both sides and cancels.
    b = hv[idx, :2]
    vn = dot(b, normal)
    assert np.all(vn > 0)
    gx -= normal[:, :, None] * (np.einsum("hi,abhiq->abhq", b, gx) / vn[:, None])[..., None, :]
    px = np.einsum("chi,abhiq->abchq", dx, gx)
    pv = np.einsum("chi,abhiq->abchq", dv, gv)
    true = np.stack([dv[:, :, 0], dot(rotate(dx), b) + dot(rotate(hx[idx] - 5), dv)], axis=-1)
    err = (px + pv)[0, :, :, :, :2] - true
    stats = []
    for k in range(2):
        norm = (
            np.mean(abs(dv[k, :, 0]))
            if meta["config"]["acc"] == 0
            else np.mean(np.linalg.norm(dx[k], axis=1)) * 238.498 / 3
        )
        print(
            ("radius", "mode2")[k],
            "momentum signed and abs error (scaled)",
            np.mean(err[:, k, :, 0], axis=-1) / norm,
            np.mean(abs(err[:, k, :, 0]), axis=-1) / norm,
            "angular abs / (3 scale)",
            np.mean(abs(err[:, k, :, 1]), axis=-1) / (3 * norm),
        )
        cost = abs(err[-1, k, :, 0])
        print("fraction of abs momentum error below cubic", cost[degree < 3].sum() / cost.sum())
        diff = (px + pv)[0, 2, k, :, 2] - (px + pv)[0, 1, k, :, 2]
        print(
            "ridge delta, sampling SE", len(hx) * diff.mean(), len(hx) * diff.std() / np.sqrt(count)
        )
        delta = (px + pv)[0, 3, k, :, 2] - (px + pv)[0, 1, k, :, 2]
        print(
            "weight delta, sampling SE",
            len(hx) * delta.mean(),
            len(hx) * delta.std() / np.sqrt(count),
            "max gradient change",
            abs(delta).max(),
        )
        stats.extend(
            [
                len(hx) * delta.mean(),
                len(hx) * diff.mean(),
                np.mean(abs(err[1, k, :, 0])) / norm,
                np.mean(cost) / norm,
            ]
        )
        change_x = px[0, 3, k, :, 2] - px[0, 1, k, :, 2]
        change_v = pv[0, 3, k, :, 2] - pv[0, 1, k, :, 2]
        near_nose = normal[:, 0] < -np.cos(np.pi / 4)
        stats.extend(
            [
                len(hx) * change_x.mean(),
                len(hx) * change_v.mean(),
                len(hx) * np.mean(delta * near_nose),
            ]
        )
        change = (px + pv)[0, :, k, :, 2] - (px + pv)[1, :, k, :, 2]
        print(
            "archive plane delta, sampling SE",
            len(hx) * change.mean(1),
            len(hx) * change.std(1) / np.sqrt(count),
            flush=True,
        )

    return np.array(stats)


def repeat(case, seeds, count):
    x = np.array([sample(case, i, count) for i in range(seeds)])
    print(
        case,
        "paired mean and seed SE for each control: weight delta, small ridge delta, absolute momentum errors before and after, x shift, v shift, shift within 45 degrees of nose",
    )
    print(x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x)))


if __name__ == "__main__":
    for gate in CASES:
        sample(gate, 0)
