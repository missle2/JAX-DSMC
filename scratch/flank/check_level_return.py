"""CPU geometry, scattering and conservation checks for general surface transport."""

import numpy as np
from jax_dsmc.mesh import levelset
from level_return import LevelReturn
from return_surface import Surface, dot
from pair_window import matrices


def check(dim):
    axes = np.arange(-2, 2.01, 0.1)
    x = np.stack(np.meshgrid(*[axes] * dim, indexing="ij"), axis=-1)
    center = np.array([0.12, -0.08, 0.09][:dim])
    body = levelset.from_values(
        np.linalg.norm((x - center) / np.array([1, 0.75, 0.89][:dim]), axis=-1) - 1,
        [-2.0] * dim,
        0.1,
    )
    s = Surface(body, 16 if dim == 2 else 24)
    rng = np.random.default_rng(141)
    y = rng.normal(size=(128, dim))
    y /= np.linalg.norm(y, axis=1)[:, None]
    y += center
    phi, g = levelset.value_and_grad(body, y)
    np.testing.assert_allclose(phi, s.phi(y), atol=1e-12)
    np.testing.assert_allclose(g, s.gradient(y), atol=1e-8)
    v = rng.normal(size=y.shape)
    expected = np.asarray(levelset.hit_body(y, v, body, np.full(len(y), 0.08)))
    actual = s.crossing(y, v, 0.08)
    np.testing.assert_allclose(actual, expected, atol=2e-10)
    assert np.isfinite(expected).any()
    # A particle leaving the left component must still see the right one.
    axis = np.eye(dim)[0]
    pair = (
        np.minimum(np.linalg.norm(x - 0.6 * axis, axis=-1), np.linalg.norm(x + 0.6 * axis, axis=-1))
        - 0.4
    )
    two = Surface.from_samples(pair, [-2.0] * dim, 0.1, 16)
    point, normal = two.project(np.array([-0.2 * axis]))
    time = two.crossing(point, normal, 1.0)
    assert 0.35 < time[0] < 0.45
    np.testing.assert_allclose(two.phi(point + time[:, None] * normal), 0, atol=1e-9)
    for acc in [0.0, 1.0]:
        m = LevelReturn(
            s, 0.2, 0.015, 3.0, 1.0, 0.5, acc, order=4, points=10, depth=3, quadrature=3
        )
        field = np.broadcast_to(m.vel[:, None, :, 0], m.shape)
        interior = np.s_[:, :6]
        out = (m.stream @ field.ravel()).reshape(m.shape)
        err = abs((out + m.impulse - field)[interior]).max()
        print(dim, acc, "momentum", err)
        assert err < 1e-9
        np.testing.assert_allclose(
            (m.stream @ np.ones(field.size)).reshape(m.shape)[interior], 1, atol=1e-11
        )
        c = m.sample(field, y, v)
        aa = s.phi(y) > 0
        np.testing.assert_allclose(c[aa, 0], v[aa, 0], atol=1e-10)
        if dim == 3 and acc == 0:
            from check_pair_window import flux_table

            table = flux_table(m, spatial=True)
            f = rng.uniform(0, 0.002, len(m.vn))
            state = np.column_stack((m.local, f))
            a, b = matrices(m.grid, m.scale, state[None], dim)
            np.testing.assert_allclose((a + b)[0], np.einsum("ijk,j->ik", table, f), atol=1.0e-11)
            payoff = rng.normal(size=len(f))

            def forward(x):
                return 0.5 * np.einsum("ijk,i,j,k", table, x, x, payoff)

            grad = (a + b)[0] @ payoff
            dirs = rng.normal(size=(6, len(f)))
            fd = np.array([(forward(f + 1e-6 * d) - forward(f - 1e-6 * d)) / 2e-6 for d in dirs])
            print("3D pair FD", np.linalg.norm(fd - dirs @ grad) / np.linalg.norm(fd))
            np.testing.assert_allclose(fd, dirs @ grad, rtol=1.0e-8, atol=1.0e-10)
        gas = np.zeros((len(s.x), 3, 4))
        collisionless = m.solve([gas], 8, 6, {0, 7})
        np.testing.assert_array_equal(collisionless[7], 0)
        np.testing.assert_allclose(collisionless[0][..., m.vn > 0], 0, atol=1e-10)
        gas[:, :, :3] = rng.normal(size=gas[:, :, :3].shape)
        gas[:, :, 3] = rng.uniform(0, 0.01, size=gas.shape[:2])
        tag, other = matrices(m.grid, m.scale, gas, dim)
        for f in [*m.local.T, dot(m.local, m.local), np.ones(len(m.local))]:
            np.testing.assert_allclose((tag + other) @ f, 0, atol=2e-12)
        assert np.max(abs(m.solve([gas], 8, 6, {0})[0][..., m.vn > 0])) > 1e-6


def stress():
    # Full-size spline and horizon, synthetic spatially homogeneous inflow.
    from types import SimpleNamespace
    from pathlib import Path

    with np.load(Path(__file__).parents[1] / "fitgate/level_bodies.npz") as data:
        s = Surface(
            SimpleNamespace(coef=data["sphere"], lo=np.array([-5.4, -2.4, -2.4]), h=0.1), 64
        )
    for acc in (1, 0):
        m = LevelReturn(s, 0.2, 2.5e-5, 3079.0, 238.5, 238.5, acc, order=7, points=32)
        r = np.random.default_rng(43)
        gas = np.zeros((64, 8, 4))
        gas[:, :, :3] = (
            r.normal(size=(64, 8, 3)) * 238 + np.array([3079.0, 0.0, 0.0])
        ) @ s.frame.transpose(0, 2, 1)
        gas[:, :, 3] = 0.05 / 8 / 3079**0.38
        hist = m.solve([gas] * 30, 300, 200, range(0, 300, 25))
        peak = max(abs(x).max() for x in hist.values())
        print("300 steps", acc, peak)
        assert peak < 5 * m.grid[-1]


if __name__ == "__main__":
    import sys

    if "--stress" in sys.argv:
        stress()
    check(2)
    check(3)
