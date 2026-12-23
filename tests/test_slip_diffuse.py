"""The forward order-term test (scratch/fitgate/slip_diffuse.py): what its flips do to one step."""

import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, "scratch/fitgate")
import slip_diffuse as S

DT, MASS = 1e-2, 2.0


def particles(n=20_000):
    """Uniform layer just outside the disk, thermal velocities."""
    k = jax.random.split(jax.random.key(3), 3)
    th = 2 * np.pi * jax.random.uniform(k[0], (n,), dtype=jnp.float64)
    r = S.RADIUS + 0.02 * jax.random.uniform(k[1], (n,), dtype=jnp.float64) + 1e-9
    x = jnp.asarray(S.CENTRE) + r[:, None] * jnp.stack([jnp.cos(th), jnp.sin(th)], 1)
    return x, jax.random.normal(k[2], (n, 3), dtype=jnp.float64)


@pytest.mark.parametrize("sign", [1, -1])
def test_flips_conserve_momentum_and_leave_the_rest_alone(sign, monkeypatch):
    x, v = particles()
    n = len(x)
    wall = SimpleNamespace(temp=jnp.full(5, 3e22), acc=jnp.ones(5), vwall=jnp.zeros((5, 3)))
    alive = jnp.ones(n, bool).at[::7].set(False)
    if sign > 0:
        state_x, state_v, moved = x, v, v
    else:
        hit, normal = S.first_hit(x, v, DT)
        fresh = S.ensemble_device.virtual_hit(x, normal, v, jax.random.key(8), wall, MASS, 2)
        state_x, state_v = x, jnp.where(hit[:, None], fresh, v)
        moved = state_v
    seen = {}

    def exchange(state, *args, **kw):
        # swap velocities within pairs of live slots, a third of them left alone
        seen["v"] = state.v
        w = state.v.reshape(-1, 2, 3)
        ok = state.alive.reshape(-1, 2).all(1) & (jnp.arange(n // 2) % 3 != 0)
        out = jnp.where(ok[:, None, None], w[:, ::-1], w).reshape(n, 3)
        return (S.dataclasses.replace(state, v=out), None)

    @S.dataclasses.dataclass
    class State:
        x: object
        v: object
        alive: object

    monkeypatch.setattr(S, "_COLLIDE", exchange)
    monkeypatch.setitem(S.MODE, "sign", sign)
    monkeypatch.setitem(S.MODE, "eps", 0.004)
    S._MOVE[:] = [(x, v, moved, alive, wall, MASS)]
    S._IMPULSE.clear()
    state = State(state_x, state_v, alive)
    out = S.collide(state, None, None, None, SimpleNamespace(mass=jnp.array([MASS])),
                    SimpleNamespace(dt=DT), None, None, 5, jax.random.key(0))[0]  # fmt: skip
    (impulse,) = S._IMPULSE
    before, after = (MASS * np.asarray(q)[np.asarray(alive)].sum(0) for q in (state_v, out.v))
    np.testing.assert_allclose(after + np.asarray(impulse), before, rtol=1e-10, atol=1e-8)
    flipped = np.any(np.asarray(seen["v"] != state_v), axis=1)
    hit, normal = S.first_hit(x, v, DT)
    assert flipped.sum() > 200
    assert not np.any(flipped & ~np.asarray(hit & alive))
    # as many flips as the weights ask for
    vn = np.maximum(-np.sum(np.asarray(v[:, :2] * normal), 1), 0.01 * np.hypot(*np.asarray(v[:, :2]).T))
    g = np.minimum(1, 0.004 * np.asarray(normal)[:, 1] ** 4 / vn / DT) * np.asarray(hit & alive)
    assert abs(flipped.sum() - g.sum()) < 4 * np.sqrt((g * (1 - g)).sum())
    inward = np.sum(np.asarray(seen["v"][:, :2] * normal), 1)[flipped]
    assert np.all(inward > 0) if sign > 0 else np.all(inward < 0)
    S._MOVE.clear()
    S._IMPULSE.clear()
