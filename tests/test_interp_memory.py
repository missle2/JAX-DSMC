"""The memory and reset options of the backward (examples/interp/memory_backward.py)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from examples.interp.memory_backward import Setting, backward_virtual
from jax_dsmc import ensemble_backward as host
from jax_dsmc import ensemble_device as dev


@pytest.fixture(scope="module")
def box():
    from examples.ensemble_relaxation import CONTROLS, relaxation_run, species  # noqa: PLC0415

    t = dict(CONTROLS)
    initial, out, _, rec, grid = relaxation_run(
        t, jax.random.key(4), 300, 3, 1024, 0.4, "certified", capture=True
    )
    args = (rec, initial.alive, out)
    return args, (grid, jnp.ones(4), species(t), jax.random.key(1), 512)


KW = {"nodes": "staged", "basis": host.CELL_BASIS, "substeps": 2, "partners": 4,
      "collision_out": True}  # fmt: skip


def test_switched_off_is_main_bit_for_bit(box):
    (rec, alive, out), rest = box
    terminal = jnp.sin(out.v[:, 0]) * out.v[:, 1]
    want = dev.backward_virtual(rec, alive, out, terminal, *rest, **KW)
    off = Setting(reset=False, gamma=0.0)
    got = backward_virtual(rec, alive, out, terminal, *rest, setting=off, **KW)
    np.testing.assert_array_equal(got.lam, want.lam)
    on = backward_virtual(rec, alive, out, terminal, *rest, setting=Setting(gamma=0.8), **KW)
    assert float(jnp.max(jnp.abs(on.lam - want.lam))) > 1e-3  # the setting does something
    again = dev.backward_virtual(rec, alive, out, terminal, *rest, **KW)
    np.testing.assert_array_equal(again.lam, want.lam)  # and leaves nothing behind


@pytest.mark.parametrize("setting", [Setting(), Setting(gamma=0.9), Setting(False, 0.9)])
def test_invariants_are_carried_exactly(box, setting):
    """Momentum and energy: the collision increments vanish, the moved particles stay exact."""
    (rec, alive, out), rest = box
    columns = jnp.stack((out.v[:, 0], jnp.sum(out.v**2, 1)), 1)
    columns = jnp.where(out.alive[:, None], columns, 0.0)
    got = backward_virtual(rec, alive, out, columns, *rest, setting=setting, **KW)
    want = jnp.stack((rec.v[0][:, 0], jnp.sum(rec.v[0] ** 2, 1)), 1)
    live = np.asarray(rec.alive[0])
    np.testing.assert_allclose(got.lam[0][live], want[live], rtol=1e-6, atol=1e-6)
