"""Analytic collision references and guarded residual interpolation."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_dsmc import ensemble_backward as host
from jax_dsmc import ensemble_device as dev
from jax_dsmc.boundary import WallParams
from jax_dsmc.mesh import analytic
from jax_dsmc.mesh.types import AnalyticBody
from jax_dsmc.species_data import ARGON
from scratch.fitgate.circle_reference import Flight, build, features, protected_beta


def test_circle_reward_and_timing():
    # Ray from (1.5,5) hits (2,5) in 0.25 seconds. Each move takes 0.2.
    f = Flight(0, 0.2, 3, 8, 2, 1.0, 0.0, None, None)
    x = jnp.array([[1.5, 5.0], [8.5, 5.0], [1.5, 5.0], [1.5, 8.1]])
    v = jnp.array([[2.0, 0.0, 0.0], [-2.0, 0.0, 1.0], [-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    np.testing.assert_allclose(f(x, v), [[0, 10], [0, -10], [0, 0], [0, 0]])
    np.testing.assert_allclose(f._replace(step=3)(x, v), [[4, 0], [-4, 0], [0, 0], [0, 0]])
    np.testing.assert_allclose(f._replace(step=6)(x, v), [[4, -10], [-4, 10], [0, 0], [0, 0]])
    np.testing.assert_allclose(f._replace(step=7)(x, v), 0.0)
    np.testing.assert_allclose(
        f._replace(step=3, diffuse_mean=0.5)(x, v)[:, 0], [2.5, -2.5, 0.0, 0.0]
    )


def test_protected_pool_and_rank_fallback():
    v = jax.random.normal(jax.random.key(2), (16, 48, 3), dtype=jnp.float64)
    normal = jnp.tile(jnp.array([1.0, 0.0, 0.0]), (16, 1))
    valid = jnp.ones((16, 48), bool).at[:, -3:].set(False)
    expected = jnp.array([[1.0, -2.0], [0.2, 0.7], [-0.2, 0.3], [1.0, 0.7]])
    step = jnp.arange(16)[:, None] + (v[:, :, 0] > 0) * 3.0
    y = features(v) @ expected + step[:, :, None]
    y = jnp.where(valid[:, :, None], y, 1e10)
    np.testing.assert_allclose(protected_beta(v, y, valid, normal), expected, atol=1e-11)
    cold = 0.001 * v + jnp.sign(v[..., :1]) * normal[:, None, :] * 12
    for degenerate in (cold, jnp.zeros_like(v)):
        np.testing.assert_array_equal(protected_beta(degenerate, y, valid, normal), 0.0)


class Energy(NamedTuple):
    weight: jax.Array

    def fit(self, tables, scale, split):
        return lambda x, v: self.weight * jnp.sum(v * v, axis=-1)


def test_reference_restores_both_velocities_in_recursive_pullback():
    from examples.ensemble_relaxation import CONTROLS, relaxation_run, species  # noqa: PLC0415

    t = dict(CONTROLS)
    initial, out, _, rec, grid = relaxation_run(
        t, jax.random.key(4), 300, 3, 1024, 0.4, "certified", capture=True
    )
    terminal = jnp.sum(out.v**2, axis=-1)
    kw = {
        "nodes": "staged",
        "collision_out": True,
        "basis": host.CELL_BASIS,
        "substeps": 2,
        "partners": 4,
    }
    args = (
        rec,
        initial.alive,
        out,
        terminal,
        grid,
        jnp.ones(4),
        species(t),
        jax.random.key(1),
        512,
    )
    ref = Energy(jnp.ones(3))
    got = dev.backward_virtual(*args, reference=ref, **kw)
    np.testing.assert_allclose(got.lambda0, jnp.sum(initial.v**2, axis=-1), rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(got.collision, 0.0, atol=1e-8)
    np.testing.assert_allclose(got.lam, jnp.sum(rec.v**2, axis=-1), rtol=1e-10, atol=1e-9)


def test_scatter_probability_fd_against_forward_circle():
    """Check a virtual pair against an independent forward hit and a Bernoulli FD."""
    rng = np.random.default_rng(92)
    angle = rng.uniform(0, 2 * np.pi, (1024, 1))
    x = 5 + rng.uniform(3.001, 3.49, (1024, 1)) * np.column_stack((np.cos(angle), np.sin(angle)))
    v = rng.normal(size=(1024, 3)) * 240 + [7900.0, 0.0, 0.0]
    v[1::2, 0] *= -1
    x[1::2] = x[::2]
    mean = (v[::2] + v[1::2]) / 2
    direction = rng.normal(size=mean.shape)
    relative = (
        direction
        / np.linalg.norm(direction, axis=1, keepdims=True)
        * np.linalg.norm(v[::2] - mean, axis=1, keepdims=True)
    )
    scattered = np.stack([mean + relative, mean - relative], axis=1).reshape(v.shape)
    body = AnalyticBody(jnp.array([5.0, 5.0]), jnp.array(3.0))
    flight = Flight(0, 1e-5, 1, 6, 1, 1.0, 0.0, None, None)

    def forward(u):
        t = analytic.hit_body(x, u, body, jnp.zeros(len(x), bool))
        hit = t <= 6e-5
        n = analytic.normal(body, x + u[:, :2] * jnp.where(hit, t, 0.0)[:, None])
        outgoing = u[:, :2] - 2 * jnp.sum(u[:, :2] * n, axis=1, keepdims=True) * n
        return jnp.where(hit, u[:, 0] - outgoing[:, 0], 0.0).reshape(-1, 2).sum(1)

    before, after = forward(v), forward(scattered)

    def objective(p):
        return (1 - p) * before + p * after

    h = 0.01
    fd = (objective(0.3 + h) - objective(0.3 - h)) / (2 * h)
    bracket = (flight(x, scattered) - flight(x, v))[:, 0].reshape(-1, 2).sum(1)
    assert np.linalg.norm(fd) > 1e4
    np.testing.assert_allclose(bracket, fd, atol=1e-8, rtol=1e-11)


@pytest.mark.parametrize("temp", [273.15, 1000.0])
def test_flight_mean_at_normal_and_grazing_incidence(temp):
    """The grazing jump survives thermal re-emission and vanishes for reflection."""
    x = jnp.array([[2.0, 5.0], [5.0, 8.0], [5.0, 8.0], [5.0, 8.0]])
    n = (x - 5.0) / 3.0
    v = jnp.array(
        [[3100.0, 0.0, 0.0], [3100.0, -1.0, 0.0], [3100.0, -1.0e-6, 0.0], [3100.0, 1.0e-6, 0.0]]
    )
    dt = 2.5e-5
    count = 32768
    for acc in (0.0, 1.0):
        cfg = {
            "case": "circle_long",
            "grid_scale": 1,
            "objective": "drag",
            "steps": 4,
            "window": 2,
            "timing_band": 1,
            "acc": acc,
            "t_wall": temp,
            "mach": 10.0,
            "knudsen": 0.5,
        }
        ref = build(cfg, "flight", dt, dt * 2 / ARGON.mass)
        flight = jax.tree.map(lambda a: a[1], ref.flight)
        reward = flight(x, v)[:, 0]
        wall = WallParams.uniform(2, temp, acc=acc, n_models=1)
        vx = dev.virtual_hit(
            *(jnp.repeat(a[:3], count, axis=0) for a in (x, n, v)),
            jax.random.key(69),
            wall,
            ARGON.mass,
            2,
        )[:, 0].reshape(3, count)
        expected = v[:3, 0] - vx.mean(1)
        se = vx.std(1) / np.sqrt(count)
        assert jnp.all(abs(reward[:3] - expected) <= 5 * se + 1.0e-9)
        np.testing.assert_allclose(reward[1:], [3100.0 * acc, 3100.0 * acc, 0.0], atol=1.0e-9)
