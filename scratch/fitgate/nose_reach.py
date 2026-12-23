"""How far must the next-hit reference reach?  Collisionless Mach 10 rays aimed at the nose of a
gate body: finite differences of their impulse against (impulse at fixed incoming states) +
(the reference's derivative at every hit), for several reaches.  Same rays throughout; d ln J.

    bash ../run_locked.sh gpu env PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/nose_reach.py
"""

import argparse
import dataclasses
import functools
import time

import jax
import jax.numpy as jnp
import numpy as np
import level_beam as B
from level_gate import directions
from jax_dsmc.mesh import flight
from jax_dsmc.mesh import levelset as ls

AIM, WIDTH, BACK = jnp.array([-2.4, 0.0, 0.0]), 0.5, 0.6
STEP = 0.08
"""Ray advance per search (m), the stream's flight per DSMC step: 16 samples 5 mm apart.  One
search over the whole reach samples every 45 mm and passes through the edge of the needle."""


@functools.partial(jax.jit, static_argnames=("differentiate", "most"))
def trace(coef, body, x, d, speed, surfaces, differentiate, most=6):
    """Impulse per ray and, when differentiating, the reference seen after every hit."""
    b = dataclasses.replace(body, coef=coef)
    seg, zero = STEP, jnp.zeros(len(x))

    def step(c, _):
        x, d, pay, ahead, count = c
        if differentiate:
            x, d = jax.lax.stop_gradient((x, d))
        t = ls.hit_body(x, d, b, jnp.full(len(x), seg))
        hit = jnp.isfinite(t) & (count < most)
        t = jnp.where(hit, t, 0.0)
        xw = x + t[:, None] * d
        n = ls.normal(b, xw)
        out = jnp.where(hit[:, None], d - 2 * (d * n).sum(1, keepdims=True) * n, d)
        pay = pay + jnp.where(hit, speed**2 * (d - out)[:, 0], 0.0)
        if differentiate:
            see = [flight.Flight(s, 0, True).value(xw, out, 0.0, hit) for s in surfaces]
            ahead = ahead + jnp.where(hit & (count < most - 1), speed**2 * jnp.stack(see), 0.0)
        return (jnp.where(hit[:, None], xw, x + seg * d), out, pay, ahead, count + hit), None

    start = (x, d, zero, jnp.zeros((len(surfaces), len(x))), zero)
    return jax.lax.scan(step, start, None, length=int(3.2 / STEP))[0][2:4]


@functools.partial(jax.jit, static_argnames=("most",))
def slope(coef, w, body, x, d, speed, surfaces, most):
    f = functools.partial(
        trace, body=body, x=x, d=d, speed=speed, surfaces=surfaces, differentiate=True, most=most
    )
    return jax.jvp(f, (coef,), (w,))[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="?", default="drag")
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--most", type=int, default=6, help="count only this many hits of a ray")
    ap.add_argument("--graze", type=float, default=0.01)
    ap.add_argument("--n", type=int, default=16384)
    a = ap.parse_args()
    body = dataclasses.replace(B.body_of(a.case), grazing=a.graze)
    x, d, sp = B.rays(jax.random.key(5), 32768)
    J = float(B.trace(body.coef, body, x, d, sp)[0].mean()) * B.DISC**2 / WIDTH**2
    cot = jnp.zeros((4, 3, 2)).at[:, 0, 0].set(1.0)
    box = jnp.full(3, 50.0)
    # (radius, ray samples): the trace ends at samples * h / 2, the taper starts at radius / 2
    radii, surfaces = ((1.6, 32), (3.2, 64)), []
    for r, samples in radii:
        long = dataclasses.replace(body, n_sample=samples)
        surfaces.append(flight.Surface(long, ls.free_path(long), -box, box, 1.0, cot, 1.0, 1.0, r))
    B.CENTRE, B.DISC, B.BACK = AIM, WIDTH, BACK
    steps = (0.01, 0.005, 0.002)
    out, t0 = [], time.time()
    for b in range(a.batches):
        x, d, sp = B.rays(jax.random.key(5000 + b), a.n)
        row = []
        for w in (directions(body)[k] for k in ("expand", "stretch")):
            for h in steps:
                p, m = (
                    trace(body.coef + e * w, body, x, d, sp, tuple(surfaces), False, a.most)[0].sum()
                    for e in (h, -h)
                )
                row.append(float(p - m) / (2 * h))
            own, ahead = slope(body.coef, w, body, x, d, sp, tuple(surfaces), a.most)
            row += [float(own.sum()), *np.asarray(ahead.sum(1))]
        out.append(np.array(row) / a.n / J)
    q = np.array(out).reshape(a.batches, 2, -1)
    print(f"{a.case} hits<={a.most} graze {a.graze}: {a.batches} x {a.n} nose rays, {time.time() - t0:.0f}s")
    for j, k in enumerate(("expand", "stretch")):
        r = q[:, j]
        fmt = lambda v: f"{v.mean():+.3f}+-{v.std(ddof=1) / len(v) ** 0.5:.3f}"  # noqa: E731
        print(f"  {k}: carried part = FD - impulse:", "  ".join(f"h{h} {fmt(r[:, i] - r[:, 3])}" for i, h in enumerate(steps)))  # fmt: skip
        print("     next-hit reference:", "  ".join(f"{s} {fmt(r[:, 4 + i])}" for i, s in enumerate(radii)))  # fmt: skip


if __name__ == "__main__":
    main()
