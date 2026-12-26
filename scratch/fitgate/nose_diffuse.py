"""Size of the next-hit slope term behind a FULLY DIFFUSE nose, collisionless, on the rays of
nose_reach.py: the impulse of the second hit differentiated with respect to the point of
emission, the emitted velocity held (the normal's rotation is the adjoint's score term, which
uses the value itself).  The specular number beside it moves point and velocity.  d ln J.

    bash ../run_locked.sh gpu env PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/nose_diffuse.py
"""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import level_beam as B
from level_gate import directions
from nose_reach import AIM, BACK, STEP, WIDTH
from jax_dsmc.mesh import flight
from jax_dsmc.mesh import levelset as ls


def first_hit(coef, body, x, d):
    b = dataclasses.replace(body, coef=coef)

    def step(c, _):
        x, done = c
        t = ls.hit_body(x, d, b, jnp.full(len(x), STEP))
        hit = jnp.isfinite(t) & ~done
        go = jnp.where(done, 0.0, jnp.where(hit, jnp.where(hit, t, 0.0), STEP))
        return (x + go[:, None] * d, done | hit), None

    (x, hit), _ = jax.lax.scan(step, (x, jnp.zeros(len(x), bool)), None, length=int(3.2 / STEP))
    return x, ls.normal(b, x), hit


@jax.jit
def terms(coef, w, body, x, d, speed, key, thermal, surface, mean):
    f = functools.partial(first_hit, body=body, x=x, d=d)
    (p, n, hit), (dp, dn, _) = jax.jvp(f, (coef,), (w,))
    out = []
    # specular: unit velocity as in nose_reach, impulse times speed^2
    ref = flight.Flight(surface, 0, True)
    vs = d - 2 * (d * n).sum(1, keepdims=True) * n
    dvs = -2 * ((d * dn).sum(1, keepdims=True) * n + (d * n).sum(1, keepdims=True) * dn)
    out.append(jax.jvp(lambda a, b: ref.value(a, b, 0.0, hit), (p, vs), (dp, dvs))[1] * speed**2)
    # diffuse: flux-weighted half-Maxwellian at the wall temperature
    z = jax.random.normal(key, (len(x), 3)) * thermal
    vn = thermal * jnp.sqrt(-2 * jnp.log(jax.random.uniform(jax.random.fold_in(key, 1), (len(x),))))
    u = z - (z * n).sum(1, keepdims=True) * n + vn[:, None] * n
    ref = flight.Flight(surface._replace(diffuse_mean=mean), 0, True)
    val, slope = jax.jvp(lambda a: ref.value(a, u, 0.0, hit), (p,), (dp,))
    out.append(slope * speed)
    return jnp.stack([jnp.where(hit, o, 0.0).sum() for o in out]), (val * speed).sum(), (
        jnp.abs(val) > 0).sum() / hit.sum()


def main(batches=40, n=16384):
    body = dataclasses.replace(B.body_of("drag"), grazing=0.01)
    x, d, sp = B.rays(jax.random.key(5), 32768)
    J = float(B.trace(body.coef, body, x, d, sp)[0].mean()) * B.DISC**2 / WIDTH**2
    B.CENTRE, B.DISC, B.BACK = AIM, WIDTH, BACK
    long = dataclasses.replace(body, n_sample=64)
    box = jnp.full(3, 50.0)
    cot = jnp.zeros((4, 3, 2)).at[:, 0, 0].set(1.0)
    surf = flight.Surface(long, ls.free_path(long), -box, box, 1.0, cot, 1.0, 1.0, 3.2)
    w = directions(body)
    for ratio in (1.0, 4.0):  # wall over stream temperature
        th = float(np.sqrt(ratio / 2))  # sqrt(kT/m) in units of sqrt(2kT/m)
        s = surf._replace(dt=1e3)  # one long move: emitted speeds are not 1
        for k in ("expand", "stretch"):
            r = []
            for b in range(batches):
                x, d, sp = B.rays(jax.random.key(7000 + b), n)
                t, v, f = terms(body.coef, w[k], body, x, d, sp, jax.random.key(b), th, s,
                                th * np.sqrt(np.pi / 2))  # fmt: skip
                r.append([*np.asarray(t) / n / J, float(v) / n / J, float(f)])
            r = np.array(r)
            m, e = r.mean(0), r.std(0, ddof=1) / batches**0.5
            print(f"Twall/T {ratio}: {k}: specular {m[0]:+.3f}+-{e[0]:.3f}  diffuse {m[1]:+.4f}+-{e[1]:.4f}  (second-hit drag {m[2]:+.4f} J, share of diffuse nose hits returning {m[3]:.3f})")  # fmt: skip


if __name__ == "__main__":
    main()
