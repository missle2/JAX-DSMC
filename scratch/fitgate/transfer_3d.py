"""Test the local tangent hit map on saved M10 optimization bodies and synthetic rays."""

from pathlib import Path
import json
import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import map_coordinates
from jax_dsmc import ensemble_device as dev
from jax_dsmc.mesh import flight, levelset as ls

jax.config.update("jax_enable_x64", True)
ROOT = Path("examples/mesh/results/optimize")


@jax.jit
def probe(body, x, v, dt):
    phi, g = ls.value_and_grad(body, x)
    n = ls.unit(g)
    region, _, plane = dev.mapped_crossing(x, v, n, phi, dt)
    time = ls.hit_body(x, v, body, jnp.full((len(x),), dt))
    ok = time < dt
    actual = ls.normal(body, x + jnp.where(ok, time, 0.0)[:, None] * v)

    def impulse(h, n):
        return jnp.where(h[:, None], 2 * (v * n).sum(1, keepdims=True) * n[:, :2], 0.0)

    box = jnp.array([5.0, 2.0, 2.0])
    surface = flight.Surface(body, ls.free_path(body), -box, box, dt, None, 1.0, 0.0, 0.4)
    hit, _, normal = surface.crossing(x, v, n)
    scaled = dev.hit_region(v, n, phi / jnp.maximum(jnp.linalg.norm(g, axis=1), 1.0e-15), dt)

    def secant(fraction):
        # First sign change on one or two half-flights. Keep a bracket for Newton.
        end = ls.value(body, x + v * dt)
        middle = ls.value(body, x + v * (fraction * dt))
        first = middle < 0
        left = jnp.where(first, 0.0, fraction)
        right = jnp.where(first, fraction, 1.0)
        high = jnp.where(first, phi, middle)
        low = jnp.where(first, middle, end)
        cross = low < 0
        z = jnp.where(cross, left + (right - left) * high / jnp.maximum(high - low, 1.0e-15), 0.0)
        val, grad = ls.value_and_grad(body, x + v * (z * dt)[:, None])
        slope = (grad * v).sum(1) * dt
        corrected = jnp.clip(z - val / jnp.where(slope < 0, slope, jnp.inf), left, right)
        return (cross, impulse(cross, ls.unit(grad))), (
            cross,
            impulse(cross, ls.normal(body, x + v * (corrected * dt)[:, None])),
        )

    return (
        phi,
        ok,
        impulse(ok, actual),
        (
            (region, impulse(region, plane)),
            (scaled, impulse(scaled, n)),
            secant(1.0)[0],
            secant(0.5)[1],
            (hit, impulse(hit, normal)),
        ),
    )


def audit(path):
    h = json.loads((path / "history.json").read_text())
    cfg = h["config"]
    assert cfg["case"] == "sphere_long" and cfg["mach"] == 10 and cfg["dt"] == 2.5e-5
    lo, hi = np.array([-5, -2, -2]), np.array([5, 2, 2])
    dx = cfg["levelset_h"]
    origin, shape = ls.grid_for_box(lo, hi, dx)
    rows = h["rows"][1:]
    print(
        path.name,
        "iterations",
        len(rows) + 1,
        "median total, backward, shape, events/lane",
        np.median(
            [
                [
                    r["seconds"],
                    r["phase_seconds"]["backward"],
                    r["phase_seconds"]["shape"],
                    r["hits"] / cfg["steps"] / r["replay_sizes"][1],
                ]
                for r in rows
            ],
            axis=0,
        ),
    )
    rng = np.random.default_rng(3432)
    samples = rng.uniform(lo, hi, (2000000, 3))
    v = rng.normal(size=(8192, 3)) * 238.5
    v[:, 0] += 10 * np.sqrt(5 / 3) * 238.5
    for i in (0, len(h["rows"])):
        coef = np.load(path / f"coef_{i}.npy")
        assert coef.shape == shape
        body = ls.LevelSet(
            coef=jnp.asarray(coef), lo=jnp.asarray(origin), h=dx, n_sample=cfg["levelset_samples"]
        )
        p = map_coordinates(coef, ((samples - origin) / dx).T, order=3, prefilter=False)
        ids = np.flatnonzero((p > 0) & (p < 0.1))[: len(v)]
        assert len(ids) == len(v)
        phi, b, w, probes = jax.device_get(probe(body, samples[ids], v, cfg["dt"]))
        np.testing.assert_allclose(phi, p[ids], atol=1e-11)
        print(i, "hits, false positives, misses, relative impulse L2 [x,y] and signed x sum error")
        for name, (a, u) in zip(
            ["plane", "scaled", "secant", "half + Newton", "level"], probes, strict=True
        ):
            if name == "level":
                np.testing.assert_array_equal(a, b)
                np.testing.assert_allclose(u, w, atol=1e-8)
            print(
                name,
                b.sum(),
                np.sum(a & ~b),
                np.sum(~a & b),
                np.linalg.norm(u - w, axis=0) / np.linalg.norm(w, axis=0),
                (u - w)[:, 0].sum() / w[:, 0].sum(),
                flush=True,
            )


if __name__ == "__main__":
    for label in ("drag", "ldfl"):
        audit(ROOT / f"sphere_long_kn0.5_M10_S1_ox_adam_{label}_free_w300")
