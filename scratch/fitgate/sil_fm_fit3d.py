"""Production value fit of the silhouette's virtual outcomes on an exact collisionless gas around
the diffuse SPHERE of the 3-D gate (R 1 m, cells 0.2 m), where the truth is known: a miss and a
re-emitted particle are worth 0, an approaching one the impulse of its hit.  Prints the error of
the silhouette term along expand / shift / stretch, in units of the exact collisionless drag, for
the fit (production) and for realised values only.

    bash ../run_locked.sh cpu env PYTHONPATH=. python3 scratch/fitgate/sil_fm_fit3d.py PER_CELL [REPS]
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np

from jax_dsmc import shape
from jax_dsmc.state import GridSpec

jax.config.update("jax_enable_x64", True)
PER, REPS = float(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 4
ELL = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05  # layer thickness (m)
R, W, DT, DX = 1.0, 0.8, 2.5e-5, 0.2
c = np.sqrt(2 * 1.380649e-23 * 273.15 / 6.63e-26)
U, CW = 10 * np.sqrt(5 / 6) * c, c * np.sqrt(np.pi) / 2
N0 = PER / DX**3
K = 0.4 * U if len(sys.argv) > 3 else 0.0  # value per metre of layer
H = 2.0
grid = GridSpec(lo=jnp.full(3, -H), hi=jnp.full(3, H), n=(20, 20, 20))
scale = jnp.array([DX, DX, DX, *[c / 2**0.5] * 3])
rng = np.random.default_rng(0)


def closest(x, v):
    s = np.linalg.norm(v, axis=1)
    t = -(x * v).sum(1) / s**2
    return t, np.linalg.norm(x + t[:, None] * v, axis=1), s


def impulse(x, v):
    t, d, s = closest(x, v)
    n = (x + (t - np.sqrt(np.maximum(R**2 - d**2, 0)) / s)[:, None] * v) / R
    return np.where((t > 0) & (d < R), v[:, 0] - CW * n[:, 0], 0.0)


def layer(x, v, reach=2.5, m=160):
    """Path integral of a gas layer exp(-(r - R) / ELL) from ``x`` onward, up to the wall."""
    u = v / np.linalg.norm(v, axis=1, keepdims=True)
    t, d, s = closest(x, v)
    end = np.where((t > 0) & (d < R), t * s - np.sqrt(np.maximum(R**2 - d**2, 0)), reach)
    out = np.zeros(len(x))
    for k in range(m):  # midpoint rule, denser near the start
        a, b = (k / m) ** 2, ((k + 1) / m) ** 2
        r = np.linalg.norm(x + (0.5 * (a + b) * end)[:, None] * u, axis=1)
        out += np.exp(-np.maximum(r - R, 0) / ELL) * (b - a) * end
    return K * out


def emit(n):
    """Diffuse re-emission about the unit normals ``n``."""
    a = np.cross(n, np.eye(3)[np.abs(n).argmin(1)])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    g = rng.normal(size=(2, len(n), 1)) * c / 2**0.5
    return (np.sqrt(-np.log(rng.random((len(n), 1)))) * n * c) + g[0] * a + g[1] * np.cross(n, a)


def value(x, v):
    """Impulse of the hit ahead, the layer on the way there (or out)."""
    return impulse(x, v) + (layer(x, v) if K else 0.0)


def gas():
    n = rng.poisson(N0 * (2 * H) ** 3)
    x = (rng.random((n, 3)) - 0.5) * 2 * H
    v = rng.normal(size=(n, 3)) * c / 2**0.5 + [U, 0, 0]
    t, d, _ = closest(x, v)
    ok = (np.linalg.norm(x, axis=1) > R) & ~((t < 0) & (d < R))
    x, v = x[ok], v[ok]
    T, m = 0.006, 6_000_000
    nn = rng.normal(size=(m, 3))
    nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    weight = np.maximum(-(rng.normal(size=m) * c / 2**0.5 + U * nn[:, 0]), 0)
    weight *= N0 * 4 * np.pi * R**2 * T / m
    assert weight.max() < 1, weight.max()
    nn = nn[rng.random(m) < weight]
    ve = emit(nn)
    xe = R * nn + ve * (rng.random(len(nn)) * T)[:, None]
    near = np.abs(xe).max(1) < H
    x, v = np.concatenate([x, xe[near]]), np.concatenate([v, ve[near]])
    return x, v, value(x, v)


def queries(q, band):
    v = rng.normal(size=(20 * q, 3)) * c / 2**0.5 + [U, 0, 0]
    s = np.linalg.norm(v, axis=1)
    v = v[rng.random(len(v)) < s / s.max()][:q]
    vh = v / np.linalg.norm(v, axis=1, keepdims=True)
    p = rng.normal(size=(q, 3))
    p -= (p * vh).sum(1, keepdims=True) * vh
    nt = p / np.linalg.norm(p, axis=1, keepdims=True)
    depth = rng.random(q) * band
    xw = (R - depth)[:, None] * nt - np.sqrt(R**2 - (R - depth) ** 2)[:, None] * vh
    left = rng.random(q)[:, None] * DT
    ve = emit(nt)
    return v, nt, xw + v * left, R * nt + ve * left, ve, xw / R


e = shape.VARIANTS.get("wf_arrival", shape.WALL_VARIANTS["wf_arrival"])
fit_cfg = {"pool": e[0], "k": e[1], "halfspace": e[3], "basis": e[4], "scale": scale,
           "npc_max": 0}


@jax.jit
def fit(x, v, alive, lam, qx, qv, d):
    out, lost = shape._band_value(x, v, alive, lam, grid, qx, qv, d, jnp.ones(len(qx), bool),
                                  {**fit_cfg, "npc_max": NPC}, 27 * NPC)
    return jnp.where(lost, jnp.nan, out)


Q = 512
rows = []
# exact drag per (N0 m): flux moments of the free stream (sampled) on the sphere
nn = rng.normal(size=(4_000_000, 3))
nn /= np.linalg.norm(nn, axis=1, keepdims=True)
vv = rng.normal(size=nn.shape) * c / 2**0.5 + [U, 0, 0]
fl = np.maximum(-(vv * nn).sum(1), 0) * 4 * np.pi * R**2
drag = (fl * (vv[:, 0] - CW * nn[:, 0])).mean()
speed = np.linalg.norm(vv, axis=1).mean()
edge = 2 * np.pi * R * speed  # hits per unit outward displacement
NPC = int(12 * PER)
SLOTS = int(1.7 * N0 * (2 * H) ** 3)
for rep in range(REPS):
    x, v, lam = gas()
    for band in (0.03,):
        qv, nt, qm, qh, ve, nh = queries(Q, band)
        X, V, L = np.full((SLOTS, 3), 1.99), np.zeros((SLOTS, 3)), np.zeros(SLOTS)
        X[: len(x)], V[: len(x)], L[: len(x)] = x, v, lam
        a = (X, V, np.arange(SLOTS) < len(x), L)
        cnt = np.bincount(np.ravel_multi_index(((x + H) / DX).astype(int).clip(0, 19).T, (20,) * 3))
        if rep == 0:
            print("particles", len(x), "largest cell", cnt.max(), "cap", NPC, flush=True)
        miss = np.asarray(fit(*a, qm, qv, nt))
        hit = np.asarray(fit(*a, qh, ve, nt))
        # c = (V_hit - V_miss) / 2 band on either side: the fitted values enter with half weight
        # truth: both outcomes exactly at the tangent point; the fits' errors against it
        tm = layer(R * 1.0000001 * nt + (qm - R * nt) * 0, qv) if K else 0.0 * miss
        th = layer(R * 1.0000001 * nt, ve) if K else 0.0 * miss
        miss, hit = miss - tm, hit - th
        tilt = -CW * nh[:, 0]
        for name, w in (("expand", np.ones(Q)), ("shift", nt[:, 0]),
                        ("stretch", -(1 - 3 * nt[:, 0] ** 2) / 2)):
            f = edge / drag
            rows.append((rep, name, f * (w * qv[:, 0]).mean(), f * (w * -0.5 * miss).mean(),
                         f * (w * 0.5 * hit).mean(), f * (w * 0.5 * (tilt + CW * nt[:, 0])).mean()))
print("J-relative (exact d ln J / d ln R = 2)")
for name in ("expand", "shift", "stretch"):
    a = np.array([r[2:] for r in rows if r[1] == name])
    m, s = a.mean(0), a.std(0, ddof=1) / len(a) ** 0.5
    print(f"{name:8s} silhouette {m[0]:+.3f}  error: virtual miss {m[1]:+.4f}({s[1]:.4f})  "
          f"virtual re-emission {m[2]:+.4f}({s[2]:.4f})  hit-side tilt {m[3]:+.4f}  "
          f"total x J(2.44) {2.44*(m[1:].sum()):+.3f}")

if K:
    print("realised values only, error against the tangent-point truth (x J 2.44); per-event sd")
    q = 60_000
    for band in (0.06, 0.03, 0.015):
        v, nt, _, _, ve, nh = queries(q, band)
        u = rng.random(q)
        vh = v / np.linalg.norm(v, axis=1, keepdims=True)
        exact = layer(R * 1.0000001 * nt, ve) - layer(R * 1.0000001 * nt, v)
        xm = (R + u * band)[:, None] * nt  # a miss at distance u band, a hit at depth u band
        xh = (R - u * band)[:, None] * nt - np.sqrt(R**2 - (R - u * band) ** 2)[:, None] * vh
        got = layer(xh * 1.0000001, emit(xh / R)) - layer(xm, v)
        for tag, w in (("flat", 1.0), ("linear", 4 - 6 * u)):
            line = []
            for wt in (np.ones(q), nt[:, 0], -(1 - 3 * nt[:, 0] ** 2) / 2):
                e = 2.44 * edge / drag * wt * (w * got - exact)
                line.append(f"{e.mean():+.4f}({e.std() / q**0.5:.4f})")
            full = 2.44 * edge / drag * w * (got + v[:, 0])
            print(f"  band {band:<6} {tag:7s} expand/shift/stretch", *line, f" sd {full.std():.2f}")
