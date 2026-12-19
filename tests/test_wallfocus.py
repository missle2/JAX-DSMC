"""Regression checks for the opt-in diffuse fit and early-time diagnostics."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_dsmc import ensemble_device as dev


@pytest.fixture
def focus(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scratch/fitgate"))
    import diffuse_order_replay as replay  # noqa: PLC0415
    import order_probe  # noqa: PLC0415
    import wallfocus_fd as fd  # noqa: PLC0415

    return replay, order_probe, fd


def test_order_dual_matches_current_fit(focus):
    replay, probe, _ = focus
    rng = np.random.default_rng(812)
    n = 64
    data = rng.normal(size=(n, 32, 5))
    data[:, :, 0] *= 0.015
    valid = np.arange(32) < (np.arange(n) % 33)[:, None]
    y = rng.normal(size=valid.shape)
    qx, qv = jnp.zeros((n, 2)), jnp.zeros((n, 3))
    args = [jnp.asarray(data[:, :, :2]), jnp.asarray(data[:, :, 2:]), jnp.asarray(valid)]
    direct = dev.field_query(*args, jnp.asarray(y), qx, qv, jnp.ones(5), 32)[0]
    values = jnp.stack([jnp.asarray(y), jnp.broadcast_to(jnp.arange(32), valid.shape)], 2)
    recorded = probe.instrument(*args, values, qx, qv, jnp.ones(5), 32, "quadratic_full")[0]
    np.testing.assert_allclose(recorded[:, 0], direct)
    a = replay.fit(data, valid)
    np.testing.assert_allclose((a[:, 0] * y).sum(1), direct, rtol=2e-5, atol=1e-6)
    np.testing.assert_allclose(
        a.sum(2), np.broadcast_to(valid.any(1)[:, None], a.shape[:2]), atol=1e-6
    )
    assert not np.any(a * ~valid[:, None])
    for cap, guarded in zip((1, 2), replay.kinetic_weights(data, valid, a), strict=True):
        np.testing.assert_allclose(guarded.sum(1), valid.any(1), atol=1e-6)
        assert np.linalg.norm(guarded, axis=1).max() <= cap + 1e-7
        ok = np.linalg.norm(a[:, 0], axis=1) <= cap
        np.testing.assert_array_equal(guarded[ok], a[ok, 0])
    for i, cap in enumerate(replay.CAPS):
        assert np.linalg.norm(a[:, 3 + i], axis=1).max() <= cap + 1e-7
        ok = np.linalg.norm(a[:, 0], axis=1) <= cap
        np.testing.assert_array_equal(a[ok, 3 + i], a[ok, 0])


@pytest.mark.parametrize("control", ["radius", "mode2"])
def test_pulse_components(focus, control):
    _, _, fd = focus

    # Differentiate the intersection and reflection independently.
    def ray(e):
        theta = jnp.array([2.7, 2.0, 3.5])
        v = jnp.array([[2.0, -0.3], [2.0, -0.7], [2.0, 0.4]])
        x0 = 3 * jnp.stack([jnp.cos(theta), jnp.sin(theta)], 1) - 0.3 * v

        def phi(x):
            g = jnp.cos(2 * jnp.arctan2(x[1], x[0])) if control == "mode2" else 1.0
            return jnp.linalg.norm(x) - 3 - e * g

        t = 0.3 * jnp.ones(len(v))
        for _ in range(3):
            x = x0 + t[:, None] * v
            grad = jax.vmap(jax.grad(phi))(x)
            t -= jax.vmap(phi)(x) / (grad * v).sum(1)
        n = grad / jnp.linalg.norm(grad, axis=1)[:, None]
        b = v - 2 * (v * n).sum(1, keepdims=True) * n
        end = 5 + x + b * (0.4 - t[:, None])
        return end, jnp.pad(v, ((0, 0), (0, 1))), jnp.pad(b, ((0, 0), (0, 1)))

    (x, v, b), (dx, _, db) = jax.jvp(ray, (0.0,), (1.0,))
    h = 1e-6
    mask = jnp.ones(len(x), bool)
    for fn, truth in [
        (lambda e: fd.shifted(x, v, b, mask, 0.4, e, control), dx),
        (lambda e: fd.turned(v, b, mask, e, control), db),
    ]:
        np.testing.assert_allclose((fn(h) - fn(-h)) / (2 * h), truth, atol=2e-8)
    plus, minus = [fd.shifted(x, v, b, mask, 0.4, e, control) for e in (0.2, -0.2)]
    assert np.min(np.linalg.norm(np.stack([plus, minus]) - 5.0, axis=-1)) >= 3.0
    np.testing.assert_allclose((plus - minus) / 0.4, dx, atol=2e-8)
    rel = x - 5
    np.testing.assert_allclose(
        fd.flank(x, [5.0, 5.0], "mode2"), -2 * rel[:, 1] ** 2 / (rel**2).sum(1)
    )


def test_trace_preserves_order_jump(focus, monkeypatch, tmp_path):
    from types import SimpleNamespace  # noqa: PLC0415

    from jax_dsmc.state import GridSpec  # noqa: PLC0415

    _, probe, _ = focus
    monkeypatch.setattr(probe.shape, "as_split", lambda x: x)
    monkeypatch.setattr(probe, "RECORDS", [])
    grid = GridSpec(lo=jnp.array([1.5, 5.0]), hi=jnp.array([2.0, 5.5]), n=(1, 1))
    rng = np.random.default_rng(88)
    x = jnp.asarray(rng.uniform([1.5, 5], [2, 5.5], (48, 2)))
    v = jnp.asarray(rng.normal(size=(48, 3)))
    live = jnp.ones(48, bool)
    n = jnp.tile(jnp.array([-1.0, 0.0, 0.0]), (1, 48, 1))
    head = SimpleNamespace(
        face=jnp.where(jnp.arange(48)[None] < 2, 4, -1), normal=n, v_in=-n, v_out=n, x_hit=x[None]
    )
    events = SimpleNamespace(slot=jnp.arange(4), head=head)
    rec = SimpleNamespace(x=x, v=v, alive=live)

    def call(fn, y):
        return fn(events, live, rec, y, grid, 48, jnp.ones(5), 4)

    y = jnp.asarray(rng.normal(size=48))
    expected = call(probe.shape.order_jump, y)
    actual = jax.jit(lambda z: call(probe.observe, z))(y)
    np.testing.assert_allclose(actual, expected, atol=1e-9)
    path = tmp_path / "s0.npz"
    probe.finish(path, {"dt": 0.1, "grazing": 0.01, "steps": 1}, [0.0, 0.0])
    with np.load(path) as data:
        assert data["gain"].shape == (2, 2)
        assert data["part"].shape == (2, 2, 13)
        np.testing.assert_allclose(
            (data["part"][:, 0, 0] - data["part"][:, 1, 0]) / 10, expected[:2], atol=1e-8
        )
