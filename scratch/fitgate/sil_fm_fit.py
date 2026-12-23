"""Production value fit of the silhouette's virtual outcomes on an exact collisionless gas around
the diffuse disk, where the true values are known: a miss is worth 0, a re-emitted particle 0, an
approaching particle its own impulse.  ``--clean`` drops the nodes still about to hit.

    bash ../run_locked.sh cpu env PYTHONPATH=. python3 scratch/fitgate/sil_fm_fit.py MACH DT
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np

from jax_dsmc import ensemble_device as ed
from jax_dsmc import shape
from jax_dsmc.state import GridSpec

jax.config.update("jax_enable_x64", True)
mach, dt = float(sys.argv[1]), float(sys.argv[2])
R, C, BAND, N0, W = 3.0, np.array([5.0, 5.0]), 0.03, 500.0, 1.6
c = np.sqrt(2 * 1.380649e-23 * 273.15 / 6.63e-26)
U = mach * np.sqrt(5 / 6) * c
grid = GridSpec(lo=jnp.array([-10.0, 0.0]), hi=jnp.array([20.0, 10.0]), n=(60, 20))
e = shape.VARIANTS["cell_along_pool_plane"]
scale = jnp.array([0.5, 0.5, c / 2**0.5, c / 2**0.5, c / 2**0.5])
rng = np.random.default_rng(0)
CW = c * np.sqrt(np.pi) / 2


def ray(x, v):
    """(signed distance to the closest approach / speed, miss distance) of the straight line."""
    s = np.hypot(v[:, 0], v[:, 1])
    t = -(x * v[:, :2]).sum(1) / s**2
    return t, np.hypot(*(x + t[:, None] * v[:, :2]).T), s


def impulse(x, v):
    """Drag impulse (mean over the re-emission) of the hit ahead, 0 if none."""
    t, d, s = ray(x, v)
    ahead = (t > 0) & (d < R)
    th = t - np.sqrt(np.maximum(R**2 - d**2, 0)) / s
    n = (x + th[:, None] * v[:, :2]) / R
    return np.where(ahead, v[:, 0] - CW * n[:, 0], 0.0)


def emission(n):
    v = np.empty((n, 3))
    r, a = np.sqrt(-np.log(rng.random(n))) * c, rng.normal(size=(2, n)) * c / 2**0.5
    return r, a[0], a[1]


def gas():
    box = 2 * (R + W)
    n = rng.poisson(N0 * box * box)
    x = (rng.random((n, 2)) - 0.5) * box
    v = rng.normal(size=(n, 3)) * c / 2**0.5 + [U, 0, 0]
    t, d, _ = ray(x, v)
    ok = (np.hypot(*x.T) > R) & ~((t < 0) & (d < R))  # not shadowed by the disk
    x, v = x[ok], v[ok]
    # re-emitted: flux of the free stream on the wall, uniform age up to T
    T = 0.02
    m = 4_000_000
    ang = rng.random(m) * 2 * np.pi
    nn = np.stack([np.cos(ang), np.sin(ang)], 1)
    vn = rng.normal(size=m) * c / 2**0.5 + U * nn[:, 0]
    weight = np.maximum(-vn, 0) * N0 * 2 * np.pi * R * T / m
    k = rng.random(m) < weight
    assert weight.max() < 1
    nn = nn[k]
    r, a, b = emission(len(nn))
    ve = np.stack([r * nn[:, 0] - a * nn[:, 1], r * nn[:, 1] + a * nn[:, 0], b], 1)
    xe = R * nn + ve[:, :2] * (rng.random(len(nn)) * T)[:, None]
    near = np.hypot(*xe.T) < R + W
    x, v = np.concatenate([x, xe[near]]), np.concatenate([v, ve[near]])
    return x, v, impulse(x, v)


def queries(q):
    """Flux-weighted band hits: tangent-point normal, straight-flight end state."""
    v = rng.normal(size=(20 * q, 3)) * c / 2**0.5 + [U, 0, 0]
    s = np.hypot(v[:, 0], v[:, 1])
    v = v[rng.random(len(v)) < s / s.max()][:q]
    s = np.hypot(v[:, 0], v[:, 1])
    vh = v[:, :2] / s[:, None]
    side = np.where(rng.random(len(v)) < 0.5, 1.0, -1.0)[:, None]
    nt = side * np.stack([-vh[:, 1], vh[:, 0]], 1)
    depth = rng.random(len(v)) * BAND
    half = np.sqrt(R**2 - (R - depth) ** 2)
    xw = (R - depth)[:, None] * nt - half[:, None] * vh
    left = rng.random(len(v)) * dt
    qm = xw + v[:, :2] * left[:, None]
    # and the miss side's virtual hit: a re-emission at the tangent point
    r, a, b = emission(len(v))
    ve = np.stack([r * nt[:, 0] - a * nt[:, 1], r * nt[:, 1] + a * nt[:, 0], b], 1)
    return v, nt, qm, R * nt + ve[:, :2] * left[:, None], ve


@jax.jit
def fit(x, v, alive, lam, qx, qv, d):
    return ed.value_query(x, v, alive, lam, grid, qx, qv, 1920, scale, e[1], basis=e[4],
                          pool=e[0], direction=d, halfspace=e[3])  # fmt: skip


Q, SLOTS = 512, 1 << 17
out = []
for rep in range(int(sys.argv[3]) if len(sys.argv) > 3 else 6):
    x, v, lam = gas()
    print(f"gas {rep}: {len(x)} particles", flush=True) if rep == 0 else None
    qv, nt, qm, qh, ve = queries(Q)
    d = np.concatenate([nt, np.zeros((Q, 1))], 1)
    # the alternative: only nodes with no hit ahead
    for clean in (False, True):
        k = (lam == 0.0) if clean else np.ones(len(x), bool)
        X, V, L = np.full((SLOTS, 2), 15.0), np.zeros((SLOTS, 3)), np.zeros(SLOTS)
        X[: k.sum()], V[: k.sum()], L[: k.sum()] = x[k] + C, v[k], lam[k]
        if clean:
            continue  # exact by construction: every node is worth 0
        a = (X, V, np.arange(SLOTS) < k.sum(), L)
        m = np.asarray(fit(*a, qm + C, qv, d))
        h = np.asarray(fit(*a, qh + C, ve, d))
        out.append((m.mean(), h.mean(), qv[:, 0].mean(), np.median(m)))
out = np.array(out)
mean, se = out.mean(0), out.std(0, ddof=1) / len(out) ** 0.5
print(f"M {mach}: incident impulse {mean[2]:.1f} m/s; fitted value of a virtual miss {mean[0]:+.1f} +- {se[0]:.1f} "
      f"(exact 0) = {100 * mean[0] / mean[2]:+.1f} % of it; of a virtual re-emission {mean[1]:+.1f} +- {se[1]:.1f} (exact 0) "
      f"= {100 * mean[1] / mean[2]:+.1f} %")  # fmt: skip
print(f"=> silhouette changes by {100 * (-mean[0] + mean[1]) / 2 / mean[2]:+.2f} +- {100 * np.hypot(se[0], se[1]) / 2 / mean[2]:.2f} % of itself")
