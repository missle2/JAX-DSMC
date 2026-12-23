"""Collisionless beam on a 3-D gate body, split as the shape adjoint splits it:

  impulse   each hit's own impulse at a fixed incoming state (production's ``tally`` term)
  carried   the change of LATER hits because the reflected particle left displaced and turned
            (production: the fitted grad lambda at the hit; zero on a convex body)

and where the carried part sits: flight length between the two hits, incidence of the second.

    bash ../run_locked.sh gpu env PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/level_rehit.py drag
"""

import argparse
import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
from level_beam import body_of, rays
from level_gate import directions
from jax_dsmc.mesh import levelset as ls


@functools.partial(jax.jit, static_argnames=("carry_state",))
def trace(coef, body, x, d, speed, carry_state):
    b = dataclasses.replace(body, coef=coef)
    seg, n0 = 0.9 * b.reach, len(x)
    z = jnp.zeros(n0)

    def step(c, _):
        x, d, pay, count, run, gap, vn2, spot = c
        if not carry_state:
            x, d = jax.lax.stop_gradient((x, d))
        t = ls.hit_body(x, d, b, jnp.full(n0, seg))
        hit = jnp.isfinite(t) & (count < 6)
        t = jnp.where(hit, t, 0.0)
        xw = x + t[:, None] * d
        n = ls.normal(b, xw)
        vn = (d * n).sum(1)
        out = jnp.where(hit[:, None], d - 2 * vn[:, None] * n, d)
        pay = pay + jnp.where(hit, speed**2 * (d - out)[:, 0], 0.0)
        second = hit & (count == 1)
        gap = jnp.where(second, run + t, gap)
        vn2 = jnp.where(second, -vn, vn2)
        spot = jnp.where((hit & (count == 0))[:, None], xw, spot)
        run = jnp.where(hit, 0.0, run + seg)
        x = jnp.where(hit[:, None], xw, x + seg * d)
        return (x, out, pay, count + hit, run, gap, vn2, spot), None

    init = (x, d, z, jnp.zeros(n0, int), z, z, z + 1, jnp.zeros((n0, 3)))
    c, _ = jax.lax.scan(step, init, None, length=16)
    return c[2:4] + c[5:]


@functools.partial(jax.jit, static_argnames=("carry_state",))
def slope(coef, w, body, x, d, speed, carry_state):
    f = functools.partial(trace, body=body, x=x, d=d, speed=speed, carry_state=carry_state)
    (pay, *info), (dj, *_) = jax.jvp(f, (coef,), (w,))
    return pay, dj, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=("sphere", "drag", "ldfl"))
    ap.add_argument("--batches", type=int, default=60)
    a = ap.parse_args()
    body = body_of(a.case)
    names = ("expand", "stretch")
    weights = directions(body)
    J, own, keep, hits = [], [], [], 0
    for b in range(a.batches):
        x, d, sp = rays(jax.random.key(100 + b), 32768)
        row, many = [], []
        for k in names:
            pay, dj, _ = slope(body.coef, weights[k], body, x, d, sp, False)
            _, full, (count, gap, vn2, spot) = slope(body.coef, weights[k], body, x, d, sp, True)
            row.append(float(dj.sum()))
            i = np.flatnonzero(np.asarray(count) > 1)
            many.append(np.asarray(full - dj)[i])
        J.append(float(pay.sum()))
        hits += int((count > 0).sum())
        own.append(row)
        keep.append(np.column_stack([np.full(len(i), b), *many, *(np.asarray(q)[i] for q in (gap, vn2, spot, count))]))  # fmt: skip
    total = np.sum(J)
    own = np.array(own) / total * len(J)
    q = np.concatenate(keep)
    q[:, 1:3] /= total
    np.savez(f"scratch/fitgate/out/rehit_{a.case}.npz", q=q)
    se = lambda v: v.std(ddof=1) / len(v) ** 0.5  # noqa: E731
    print(f"{a.case}: {hits} rays hit, {len(q)} more than once ({len(q) / hits:.4f})")
    for j, k in enumerate(names):
        per = np.bincount(q[:, 0].astype(int), q[:, 1 + j], len(J)) * len(J)
        top = np.sort(np.abs(q[:, 1 + j]))[::-1]
        print(f"  {k}: impulse {own[:, j].mean():+.3f}+-{se(own[:, j]):.3f}  carried {per.mean():+.3f}+-{se(per):.3f}"
              f"  (ten largest rays carry {top[:10].sum() / top.sum():.0%} of the absolute sum)")  # fmt: skip
    print("  carried part by flight between the hits (m):")
    for lo, hi in ((0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.5), (0.5, 1), (1, 9)):
        m = (q[:, 3] >= lo) & (q[:, 3] < hi)
        print(f"    {lo:4}-{hi:<4} rays {m.sum():5d}  expand {q[m, 1].sum():+.3f} stretch {q[m, 2].sum():+.3f}  mean second |v.n|/v {q[m, 4].mean() if m.any() else 0:.3f}")  # fmt: skip
    print("  by x of the first hit:")
    for lo in np.arange(-2.4, 1.7, 0.5):
        m = (q[:, 5] >= lo) & (q[:, 5] < lo + 0.5)
        print(f"    {lo:+.1f}  rays {m.sum():5d}  expand {q[m, 1].sum():+.3f} stretch {q[m, 2].sum():+.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
