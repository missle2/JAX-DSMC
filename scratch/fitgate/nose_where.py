"""Ray by ray: finite difference minus (impulse + next-hit derivative), two hits counted, on the
nose rays of nose_reach.py.  Which rays hold the difference: those whose hit count changes under the
perturbation, or those where the count stays and the slope does not?

    bash ../run_locked.sh gpu env PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/nose_where.py
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import level_beam as B
from level_gate import directions
from level_rehit import slope
from level_rehit import trace as full

H = (0.005, 0.0005)


def main(batches=40, n=16384):
    body = dataclasses.replace(B.body_of("drag"), grazing=0.0)
    x, d, sp = B.rays(jax.random.key(5), 32768)
    J = float(B.trace(body.coef, body, x, d, sp)[0].mean()) * B.DISC**2 / 0.25
    B.CENTRE, B.DISC, B.BACK = jnp.array([-2.4, 0.0, 0.0]), 0.5, 1.0
    w = directions(body)["expand"]
    out = []
    for b in range(batches):
        x, d, sp = B.rays(jax.random.key(5000 + b), n)
        _, own, _ = slope(body.coef, w, body, x, d, sp, False)
        pay, ad, (c, gap, vn2, spot) = slope(body.coef, w, body, x, d, sp, True)
        cols = [own, ad, c, gap, vn2, *spot.T]
        for h in H:
            p, cp, *_ = full(body.coef + h * w, body, x, d, sp, False)
            m, cm, *_ = full(body.coef - h * w, body, x, d, sp, False)
            cols += [(p - m) / (2 * h), cp, cm]
        q = np.stack([np.asarray(v, float) for v in cols], 1)
        out.append(np.column_stack([np.full(n, b), q])[(q[:, 2] > 0) | (q[:, 9] > 0) | (q[:, 10] > 0)])
    q = np.concatenate(out)
    q[:, [1, 2, 9, 12]] /= n * J
    np.save("scratch/fitgate/out/nose_where.npy", q)
    b = q[:, 0].astype(int)

    def show(v, m):
        s = np.bincount(b[m], v[m], batches)
        return f"{s.mean():+.3f}+-{s.std(ddof=1) / batches**0.5:.3f} ({m.sum()})"

    every = np.ones(len(q), bool)
    print("impulse", show(q[:, 1], every), " full derivative", show(q[:, 2], every))
    for i, h in enumerate(H):
        fd, cp, cm = q[:, 9 + 3 * i], q[:, 10 + 3 * i], q[:, 11 + 3 * i]
        same = cp == cm
        print(f"h {h}: FD {show(fd, every)}; FD - derivative: {show(fd - q[:, 2], every)}")
        print("   same count:", show((fd - q[:, 2]), same), "  count changes:", show(fd - q[:, 2], ~same))
        for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 9)):
            m = ~same & (np.minimum(cp, cm) == lo) & (np.maximum(cp, cm) == hi)
            if m.any():
                print(f"      {lo}<->{hi}: FD {show(fd, m)}  derivative {show(q[:, 2], m)}")
        for c in (1, 2, 3):
            m = same & (cp == c)
            print(f"      stays {c}: FD {show(fd, m)}  derivative {show(q[:, 2], m)}")


if __name__ == "__main__":
    main()
