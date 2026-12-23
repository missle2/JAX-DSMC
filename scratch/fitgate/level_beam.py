"""Collisionless Mach 10 beam on the 3-D gate bodies: specular drag by ray tracing through the
solver's own level-set hit search.  No gas, no value fits: only the geometry.

  FD   J(coef +- h w) on common rays, down to small h
  AD   the pathwise derivative the adjoint uses (hit time, normal, further bounces), with the
       grazing cut-off eps: d t_hit carries 1 / max(|v.n|, eps)

Everything divided by J.  Also by incidence |v.n| and the FD by hit history (same / changed number
of bounces), to see which rays carry a difference.

    bash ../run_locked.sh gpu env PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/level_beam.py drag
"""

import argparse
import dataclasses
import functools
import time

import jax
import jax.numpy as jnp
import numpy as np
from level_gate import directions
from jax_dsmc.mesh import levelset as ls

CENTRE = jnp.array([-0.75, 0.0, 0.0])
S = 10.0 * np.sqrt(5.0 / 6.0)  # stream speed over sqrt(2 k T / m)
DISC, BACK = 1.3, 2.6


def rays(key, n):
    """Rays through a disc across each velocity: flux weight |v|."""
    k1, k2, k3 = jax.random.split(key, 3)
    v = jnp.array([S, 0.0, 0.0]) + jax.random.normal(k1, (n, 3)) / np.sqrt(2)
    speed = jnp.linalg.norm(v, axis=1, keepdims=True)
    d = v / speed
    a = jnp.cross(d, jnp.array([0.0, 0.0, 1.0]))
    a = a / jnp.linalg.norm(a, axis=1, keepdims=True)
    b = jnp.cross(d, a)
    r = DISC * jnp.sqrt(jax.random.uniform(k2, (n, 1)))
    f = 2 * np.pi * jax.random.uniform(k3, (n, 1))
    return CENTRE + r * (jnp.cos(f) * a + jnp.sin(f) * b) - BACK * d, d, speed[:, 0]


@functools.partial(jax.jit, static_argnames=("bounces",))
def trace(coef, body, x, d, speed, bounces=6):
    """``(drag per ray, bounces, |v.n| of the first hit, its x)`` (unit mass)."""
    b = dataclasses.replace(body, coef=coef)
    seg = 0.9 * b.reach
    pay, count = jnp.zeros(len(x)), jnp.zeros(len(x), int)
    first, where = jnp.ones(len(x)), jnp.zeros(len(x))

    def step(carry, _):
        x, d, pay, count, first, where = carry
        t = ls.hit_body(x, d, b, jnp.full(len(x), seg))
        hit = jnp.isfinite(t) & (count < bounces)
        t = jnp.where(hit, t, 0.0)
        xw = x + t[:, None] * d
        n = ls.normal(b, xw)
        vn = (d * n).sum(1)
        out = jnp.where(hit[:, None], d - 2 * vn[:, None] * n, d)
        pay = pay + jnp.where(hit, speed * (d - out)[:, 0], 0.0)
        new = hit & (count == 0)
        first = jnp.where(new, -vn, first)
        where = jnp.where(new, xw[:, 0], where)
        x = jnp.where(hit[:, None], xw, x + seg * d)
        return (x, out, pay, count + hit, first, where), None

    (x, d, pay, count, first, where), _ = jax.lax.scan(
        step, (x, d, pay, count, first, where), None, length=16
    )
    return speed * pay, count, first, where


@functools.partial(jax.jit, static_argnames=("eps",))
def slope(coef, w, body, x, d, speed, eps):
    f = functools.partial(trace, body=dataclasses.replace(body, grazing=eps), x=x, d=d, speed=speed)
    (_, count, first, where), (dj, *_) = jax.jvp(f, (coef,), (w,))
    return dj, count, first, where


def body_of(label):
    data = np.load("scratch/fitgate/level_bodies.npz")
    origin, _ = ls.grid_for_box([-5.0, -2.0, -2.0], [5.0, 2.0, 2.0], 0.1)
    return ls.LevelSet(jnp.asarray(data[label]), jnp.asarray(origin), 0.1, n_sample=16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=("sphere", "drag", "ldfl"))
    ap.add_argument("--n", type=int, default=1 << 18)
    ap.add_argument("--batches", type=int, default=6)
    ap.add_argument("--names", nargs="+", default=["expand", "stretch"])
    a = ap.parse_args()
    body = body_of(a.case)
    weights = directions(body)
    steps, cuts = (0.02, 0.01, 0.005, 0.001), (0.01, 0.001, 0.0)
    t0, rows, hist = time.time(), {k: [] for k in a.names}, []
    for b in range(a.batches):
        x, d, sp = rays(jax.random.key(b), a.n)
        j0, c0, first, _ = trace(body.coef, body, x, d, sp)
        J = float(j0.sum())
        hist.append([J / a.n, *(float((c0 == k).mean()) for k in range(5))])
        for k in a.names:
            w, row = weights[k], []
            for h in steps:
                jp, cp, *_ = trace(body.coef + h * w, body, x, d, sp)
                jm, cm, *_ = trace(body.coef - h * w, body, x, d, sp)
                q, same = (jp - jm) / (2 * h) / J, (cp == cm)
                row += [float(q.sum()), float((q * same).sum())]
            for eps in cuts:
                q, count, *_ = slope(body.coef, w, body, x, d, sp, eps)
                row += [float(q.sum()) / J, float((q * (count < 2)).sum()) / J]
            rows[k].append(row)
    hist = np.array(hist)
    print(f"{a.case}: {a.batches} x {a.n} rays ({time.time() - t0:.0f}s); rays by bounces 0..4: {np.round(hist[:, 1:].mean(0), 5)}")  # fmt: skip
    for k in a.names:
        q = np.array(rows[k])
        m, e = q.mean(0), q.std(0, ddof=1) / len(q) ** 0.5
        print(f"  {k}: d ln J")
        for i, h in enumerate(steps):
            print(f"    FD h {h:<6}: {m[2 * i]:+.3f}+-{e[2 * i]:.3f}   rays with the same bounces {m[2 * i + 1]:+.3f}")  # fmt: skip
        for i, eps in enumerate(cuts, len(steps)):
            print(f"    AD cut {eps:<6}: {m[2 * i]:+.3f}+-{e[2 * i]:.3f}   single-bounce rays {m[2 * i + 1]:+.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
