"""Experimental value references for the circle_long two-column drag backward.

The first free-flight wall impulse is known even when no fit node has the query
velocity. Subtract it before fitting and restore it at each query. The forward,
the replay rewards and actual particle-carried values are never replaced.
"""

from typing import NamedTuple
import jax
import jax.numpy as jnp
from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.species_data import ARGON


def features(v):
    return jnp.concatenate((v, jnp.sum(v * v, axis=-1, keepdims=True)), axis=-1)


def protected_beta(v, y, valid, normal):
    """Shared invariant coefficients, with per-cell-side intercepts and gain test."""
    z = jnp.concatenate((features(v), y), axis=-1)
    pos = jnp.sum(v * normal[:, None], -1) > 0

    def mean(mask):
        return jnp.sum(jnp.where(mask[..., None], z, 0.0), 1, keepdims=True) / jnp.maximum(
            mask.sum(1, keepdims=True)[..., None], 1
        )

    within = z - jnp.where(pos[..., None], mean(valid & pos), mean(valid & ~pos))
    a = jnp.where(valid[..., None], within, 0.0).reshape(-1, z.shape[-1])
    x = jnp.where(valid[..., None], z[..., :4], 0.0)
    mu = x.sum((0, 1)) / jnp.maximum(valid.sum(), 1)
    x = jnp.where(valid[..., None], x - mu, 0.0).reshape(-1, 4)
    g = a[:, :4].T @ a[:, :4]
    # gain <= 5 iff 25 G - X^T X is positive semidefinite.
    # Cholesky failure or near-rank loss returns the unmodified baseline.
    tol = 1e-12 * jnp.maximum(jnp.trace(g), 1.0)
    eye = jnp.eye(4, dtype=g.dtype)
    ok = jnp.all(jnp.isfinite(jnp.linalg.cholesky(25 * g - x.T @ x - tol * eye)))
    # Test rank separately since the gain test uses a different scale.
    ok = ok & jnp.all(jnp.isfinite(jnp.linalg.cholesky(g - tol * eye)))
    return jnp.linalg.solve(jnp.where(ok, g, eye), jnp.where(ok, a[:, :4].T @ a[:, 4:], 0.0))


class Flight(NamedTuple):
    step: object
    dt: object
    first: object
    last: object
    width: object
    factor: object
    speed: object
    mfp: object
    diffuse_mean: object

    def __call__(self, x, v):
        p = x - jnp.array([5.0, 5.0])
        u = v[..., :2]
        a = (u * u).sum(-1)
        b = (p * u).sum(-1)
        c = (p * p).sum(-1) - 9.0
        disc = b * b - a * c
        # Smaller positive root, stable right next to the wall.
        root = jnp.sqrt(jnp.maximum(disc, 0.0))
        valid = (b < 0) & (disc > 0) & (c >= -1e-6)
        tau = jnp.maximum(c, 0.0) / jnp.where(valid, root - b, 1.0)
        k = self.step + jnp.maximum(1.0, jnp.ceil(tau / self.dt))
        nx = (p[..., 0] + tau * u[..., 0]) / 3.0
        if self.diffuse_mean is None:
            impulse = -2.0 * root / 3.0 * nx
        else:
            impulse = u[..., 0] - self.diffuse_mean * nx
        # No attenuation before the first opportunity to collide. The smooth
        # spatial cutoff confines the approximation to two cells around the body.
        taper = jnp.clip((4.0 - jnp.linalg.norm(p, axis=-1)) * 2.0, 0.0, 1.0)
        if self.mfp is not None:
            speed = jnp.sqrt((v * v).sum(-1) + self.speed**2)
            taper *= jnp.exp(-jnp.maximum(tau - self.dt, 0.0) * speed / self.mfp)
        r = jnp.where(valid & (k <= self.last), self.factor * impulse * taper, 0.0)
        start = (k >= self.first - self.width) & (k < self.first)
        end = (k > self.last - self.width) & (k <= self.last)
        timing = (start.astype(r.dtype) - end.astype(r.dtype)) / (self.width * self.dt)
        return jnp.stack((jnp.where(k >= self.first, r, 0.0), r * timing), axis=-1)


def cut(x):
    # Same region at every position of a Cartesian cell, independent of v.
    centre = jnp.floor((x - 5.0) * 2.0) + 0.5
    return (jnp.linalg.norm(jnp.maximum(abs(centre) - 0.5, 0.0), axis=-1) < 6.0) & (
        jnp.linalg.norm(abs(centre) + 0.5, axis=-1) > 6.0
    )


class CircleReference(NamedTuple):
    flight: Flight | None
    project: object

    @property
    def zero_after_hit(self):
        """The outgoing ray cannot hit the same convex body again in free flight."""
        return self.flight is not None and self.project is None

    def fit(self, tables, scale, split):
        x, v, valid, y = tables
        if y.ndim == valid.ndim:
            # The shape VJP only carries the objective. The projection has
            # independent right-hand sides and a target-independent gain guard.
            values = jnp.stack((y, jnp.zeros_like(y)), axis=-1)
            both = self.fit((x, v, valid, values), scale, split)
            return lambda qx, qv: both(qx, qv)[..., 0]
        if self.project is None:
            return self.flight
        if self.flight is not None:
            y = y - self.flight(x, v)
        beta = protected_beta(v / scale[-1], y, valid & cut(x), split[1])

        def restore(qx, qv):
            value = jnp.where(cut(qx)[..., None], features(qv / scale[-1]) @ beta, 0.0)
            return value if self.flight is None else value + self.flight(qx, qv)

        return restore


def build(cfg, mode, dt, fnum):
    if mode == "base":
        return None
    if mode not in ("project", "flight", "damped", "combined"):
        raise ValueError(mode)
    if (
        cfg["case"] != "circle_long"
        or (
            cfg["grid_scale"] != 1
            and not (mode == "flight" and cfg["grid_scale"] == 2 and not cfg["acc"])
        )
        or cfg["objective"] != "drag"
        or cfg.get("heat_patch")
    ):
        raise ValueError("only nominal circle_long drag, refined grid only for specular flight")
    if cfg.get("hit_map") and (mode != "flight" or (cfg["acc"] and not cfg.get("circle_hit_map"))):
        raise ValueError("mapped flight requires the circle map for diffuse reflection")
    steps = cfg["steps"]
    window = cfg["window"]
    width = cfg["timing_band"]
    if not (1 <= width <= window and int(width) == width and width <= steps - window):
        raise ValueError("requires whole-step timing bands inside capture")
    acc = cfg["acc"]
    if acc not in (0.0, 1.0):
        raise ValueError("requires specular or fully diffuse")
    mass = ARGON.mass
    mean = None if not acc else (jnp.pi * K_BOLTZ * cfg["t_wall"] / (2 * mass)) ** 0.5
    speed = cfg["mach"] * (5 / 3 * K_BOLTZ * 273.15 / mass) ** 0.5
    mfp = None if mode == "flight" else 6.0 * cfg["knudsen"]
    flight = (
        None
        if mode == "project"
        else Flight(
            0.0, dt, steps - window, steps - 1, width, mass * fnum / (dt * window), speed, mfp, mean
        )
    )
    ref = CircleReference(flight, True if mode in ("project", "combined") else None)
    ref = jax.tree.map(lambda a: jnp.broadcast_to(jnp.asarray(a), (steps,)), ref)
    if flight is not None:
        ref = ref._replace(flight=ref.flight._replace(step=jnp.arange(steps)))
    return ref


def cut_rate_mask(grid):
    """Multiply NTC intensity only in partly open cells at the current grid spacing."""
    full = jnp.prod((grid.hi - grid.lo) / jnp.asarray(grid.n))
    return (grid.volume > 0) & (grid.volume < full - 1e-10)
