"""Which estimate of the incoming collision effect C_in at the wall is biased?  On the exact test bed
of tagged.py, the order term sum_hits C_in / v_n (radius derivative, dimensionless) by

  exact     brute-force continuations at the hit point
  wall      production's virtual wall form: values from a per-cell polynomial (linear in x, cubic in v)
            fitted to the leaving-side population, an approaching state priced as an immediate hit
  fit c     production's plain form: the per-slot collision effect fitted per cell over approaching slots
  own slot  no fit: every slot that would hit during its next move, with its own collision effect
            (hits and would-be hits are equally many: the phase of the step is uniform)

    bash ../run_locked.sh gpu env PYTHONPATH=. python3 scratch/fitgate/tagged_order.py --p 0.05
"""

import argparse
import functools
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
from tagged import CW, DX, R, U, emit, fly, inject, prob, scatter, value  # noqa: E402

G = 26  # cells per side of the 13 m window


def cell(x):
    i = jnp.clip(jnp.floor(x / DX).astype(int) + G // 2, 0, G - 1)
    return i[:, 0] * G + i[:, 1]


def basis(x, v):
    """Linear in the position within the cell, full cubic in the velocity: 12 columns."""
    y = (x / DX - jnp.floor(x / DX) - 0.5) * 2
    a, b = v[:, 0] / U, v[:, 1] / U
    one = jnp.ones_like(a)
    return jnp.stack([one, y[:, 0], y[:, 1], a, b, a * a, a * b, b * b, a**3, a * a * b, a * b * b, b**3], 1)  # fmt: skip


def moments(x, v, y, w):
    b, c = basis(x, v), cell(x)
    m = jax.ops.segment_sum((w[:, None] * b)[:, :, None] * b[:, None, :], c, G * G)
    return m, jax.ops.segment_sum((w * y)[:, None] * b, c, G * G)


@functools.partial(jax.jit, static_argnames=("where", "steps"))
def sample(key, x, v, p0, where, steps=500):
    """One random (hit, near-wall slot before its collision, slot that would hit next) each + counts."""
    n = x.shape[0]
    z = jnp.zeros((n, 2))
    keep = tuple((jnp.zeros(n), z + R, z + 1e-3) for _ in range(3))

    def body(s):
        i, x, v, live, key, keep = s
        key, k1, k2, k3, *kr = jax.random.split(key, 7)
        xe, ve, hit, xw, *_ = fly(x, v, jnp.ones(n), k1, R)
        _, _, nxt, *_ = fly(xe, ve, jnp.ones(n), k1, R)
        near = jnp.linalg.norm(xe, axis=1) < R + 1.0
        new = []
        for (cnt, a, b), ok, (p, q), k in zip(
            keep, (hit & live, near & live, nxt & live), ((xw, v), (xe, ve), (xe, ve)), kr, strict=True
        ):
            cnt = cnt + ok
            t = (ok & (jax.random.uniform(k, (n,)) * cnt < 1))[:, None]
            new.append((cnt, jnp.where(t, p, a), jnp.where(t, q, b)))
        col = jax.random.uniform(k2, (n,)) < prob(xe, p0, where)
        ve = jnp.where(col[:, None], scatter(k3, ve.shape), ve)
        gone = (jnp.linalg.norm(xe, axis=1) > R + 2.8) & ((xe * ve).sum(1) > 0)
        return i + 1, xe, ve, live & ~gone, key, tuple(new)

    s = (0, x, v, jnp.ones(n, bool), key, keep)
    return jax.lax.while_loop(lambda s: (s[0] < steps) & s[3].any(), body, s)[5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=float, default=0.05)
    ap.add_argument("--where", default="flank")
    ap.add_argument("--n", type=int, default=1 << 19)
    ap.add_argument("--seconds", type=float, default=45.0)
    a = ap.parse_args()
    n, w, one = a.n, a.where, jnp.ones(a.n)
    val = functools.partial(value, p0=a.p, where=w)
    pr = functools.partial(prob, p0=a.p, where=w)

    def at_wall(x, v, key):
        """Exact value of a state at the wall with a whole step ahead."""
        nn = x / jnp.linalg.norm(x, axis=1, keepdims=True)
        k1, k2 = jax.random.split(key)
        r = emit(k1, nn)
        inw = (v * nn).sum(1) < 0
        return jnp.where(inw, v[:, 0] - r[:, 0], 0.0) + val(x, jnp.where(inw[:, None], r, v), one, k2, R)

    batches, mv, mc, t0, rep = [], 0, 0, time.time(), 0
    while time.time() - t0 < a.seconds or rep < 4:
        k = jax.random.split(jax.random.key(1000 + rep), 12)
        (nh, xw, vi), (ns, xs, vs), (nx, xq, vq) = sample(k[0], *inject(k[1], n), a.p, w)
        xw = xw * (1 + 1e-6)
        nw, nq, nn = (q / jnp.linalg.norm(q, axis=1, keepdims=True) for q in (xw, xq, xs))
        g = lambda v, m: jnp.minimum((v * m).sum(1), -0.01 * jnp.linalg.norm(v, axis=1))  # noqa: E731
        exact = nh * pr(xw) * (at_wall(xw, scatter(k[2], vi.shape), k[3]) - at_wall(xw, vi, k[4])) / g(vi, nw)
        own = nx * pr(xq) * (val(xq, scatter(k[5], vq.shape), one, k[6], R) - val(xq, vq, one, k[7], R)) / g(vq, nq)  # fmt: skip
        # fits: values of the population after its collision; collision effect of the slots before it
        c_s = pr(xs) * ((v_new := val(xs, vsc := scatter(k[8], vs.shape), one, k[9], R)) - (v_old := val(xs, vs, one, k[10], R)))  # fmt: skip
        col = jax.random.uniform(k[11], (n,)) < pr(xs)
        vpost, vval = jnp.where(col[:, None], vsc, vs), jnp.where(col, v_new, v_old)
        wall_ok = pr(xs) > 0
        out = ns * wall_ok * ((vpost * nn).sum(1) > 0)
        inn = ns * wall_ok * ((vs * nn).sum(1) < 0)
        mv = jax.tree.map(jnp.add, mv, moments(xs, vpost, vval, out)) if rep else moments(xs, vpost, vval, out)
        mc = jax.tree.map(jnp.add, mc, moments(xs, vs, c_s, inn)) if rep else moments(xs, vs, c_s, inn)
        batches.append((nh, xw, vi, float(exact.mean()), float(own.mean()), float(nh.mean()), float(nx.mean())))
        rep += 1
    scale = 1 / np.mean([b[5] for b in batches])
    fits = []
    for m, b in (mv, mc):
        m, b = np.asarray(m, float), np.asarray(b, float)
        m += 1e-7 * np.trace(m, axis1=1, axis2=2)[:, None, None] * np.eye(12) + 1e-12 * np.eye(12)
        fits.append(jnp.asarray(np.linalg.solve(m, b[..., None])[..., 0]))
    val_f = lambda c, x, v: (basis(x, v) * c[cell(x)]).sum(1)  # noqa: E731
    J = float(jnp.mean(value(*inject(jax.random.key(5), n), one, jax.random.key(6), R, a.p, w)))
    rows = []
    for i, (nh, xw, vi, ex, own, *_r) in enumerate(batches):
        nw = xw / jnp.linalg.norm(xw, axis=1, keepdims=True)
        k = jax.random.split(jax.random.key(7000 + i), 3)
        r1, r2, vs = emit(k[0], nw), emit(k[1], nw), scatter(k[2], vi.shape)
        inw = (vs * nw).sum(1) < 0
        new = jnp.where(inw, vs[:, 0] - r1[:, 0], 0.0) + val_f(fits[0], xw, jnp.where(inw[:, None], r1, vs))
        old = vi[:, 0] - r2[:, 0] + val_f(fits[0], xw, r2)
        vn = jnp.minimum((vi * nw).sum(1), -0.01 * jnp.linalg.norm(vi, axis=1))
        rows.append([ex, float((nh * pr(xw) * (new - old) / vn).mean()),
                     float((nh * (pr(xw) > 0) * val_f(fits[1], xw, vi) / vn).mean()), own])  # fmt: skip
    q = np.array(rows) * R / J
    print(f"p {a.p} {w}: wall-gas free path / cell {CW / a.p / DX:.2f}, {rep} batches; "
          f"would-be hits / hits {np.mean([b[6] for b in batches]) * scale:.3f}")  # fmt: skip
    for j, name in enumerate(("exact", "wall (value fit)", "fit c", "own slot")):
        d = q[:, j] - q[:, 0]
        print(f"   {name:18s} {q[:, j].mean():+.3f}+-{q[:, j].std(ddof=1) / rep**0.5:.3f}   minus exact {d.mean():+.3f}+-{d.std(ddof=1) / rep**0.5:.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
