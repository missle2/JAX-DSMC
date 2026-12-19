"""Numerical controls for the M10 frozen-cloud collision experiment."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest


@pytest.fixture
def tree(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scratch/fitgate"))
    import m10_tree  # noqa: PLC0415

    return m10_tree


def test_specular_residual_geometry(tree):
    x = jnp.array([[1.99, 5.0], [1.9, 5.0], [1.99, 5.0]])
    v = jnp.array([[3000.0, 0.0, 0.0], [3000.0, 0.0, 0.0], [-3000.0, 0.0, 0.0]])
    mx, mv, mask = tree.mapped(x, v)
    np.testing.assert_array_equal(mask, [True, False, False])
    np.testing.assert_allclose(tree.flight(x, v), [2.0, 2.0, 0.0])
    end, out = tree.advance(mx, mv, 3)
    np.testing.assert_allclose(end[:, 0], [2.01 - 0.225, 2.1 - 0.225, 1.99 - 0.225])
    np.testing.assert_allclose(out[:, 0], -3000.0)


def test_tree_invariants_and_common_branches(tree):
    import m10_depth  # noqa: PLC0415

    rng = np.random.default_rng(318)
    x = jnp.array(rng.uniform([1.75, 5.0], [1.99, 5.3], (2, 32, 2)))
    v = jnp.array(rng.normal(size=(2, 32, 3)) * 1000)
    live = jnp.ones((2, 32), bool)
    scale = jnp.array([0.5, 0.5, 238.0, 238.0, 238.0])

    def partners(a):
        return x[:, a : a + 3], v[:, a : a + 3], jnp.array(rng.uniform(size=(2, 3, 2)))

    outer, inner, middle = partners(1), partners(4), partners(7)
    _, p, q = tree.bracket(x, v, *outer)
    np.testing.assert_allclose(tree.reduce(p, q), 0.0, atol=1e-10)
    np.testing.assert_allclose(tree.reduce((p * p).sum(-1, keepdims=True), q), 0.0, atol=1e-7)
    args = x, v, live, scale, v[:, 0], jnp.zeros_like(v[:, 0]), outer, inner
    short, _ = tree.compiled(*args, 0)
    long, _ = m10_depth.compiled(*args, middle)
    np.testing.assert_allclose(short[:, :, 1:3], long[:, :, :2], atol=1e-8)
    np.testing.assert_allclose(
        long[:, 1:], np.broadcast_to(long[:, :1], long[:, 1:].shape), atol=1e-10
    )
