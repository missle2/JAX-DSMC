"""Fitted value fields and the own-history pull-back (:mod:`jax_dsmc.chem.fields`)."""

import dataclasses
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_dsmc.chem import fields, value
from jax_dsmc.chem.energy import Internal
from jax_dsmc.chem.tables import SpeciesData, build_species
from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.state import GridSpec

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "chem"))
import value_box as vb

jax.config.update("jax_enable_x64", True)
AMU, TEMP, WIDTH = 1.66e-27, 1000.0, 1e-3
MASS = jnp.array([28.0, 32.0, 2.0]) * AMU
GRID = GridSpec(jnp.zeros(1), jnp.array([4 * WIDTH]), (4,), jnp.float64(1.0))


def _table():
    one, none = jnp.ones(3), jnp.zeros((3, 1))
    data = SpeciesData(
        MASS, 4e-10 * one, one, 273.0 * one, one, 0.2 * one, none, none, *(0.0 * one,) * 4,
        jnp.zeros((4, 3, 3)), ("B", "A", "X"), (2, 0, 0), (0, 0, 0),
    )  # fmt: skip
    return build_species(data)


def _nodes(per_cell, seed=0):
    """``per_cell[s]`` particles of species ``s`` in each of the 4 cells."""
    rng = np.random.default_rng(seed)
    species = np.tile(np.repeat(np.arange(3), per_cell), 4)
    cell = np.repeat(np.arange(4), sum(per_cell))
    n = species.size
    v = rng.normal(size=(n, 3)) * np.sqrt(K_BOLTZ * TEMP / np.asarray(MASS)[species])[:, None]
    erot = rng.exponential(size=n) * K_BOLTZ * TEMP * (species == 0)
    x = (cell[:, None] + rng.random((n, 1))) * WIDTH
    return value.Points(
        jnp.asarray(cell, jnp.int32), jnp.asarray(species, jnp.int32), jnp.asarray(x),
        jnp.asarray(v) + jnp.array([300.0, 0.0, 0.0]), Internal(jnp.asarray(erot), jnp.zeros(n)),
    )  # fmt: skip


def _invariant():
    kt = K_BOLTZ * TEMP
    b = jnp.array([[1.0], [-0.5], [0.2]]) / jnp.sqrt(28 * AMU * kt)
    return value.Invariant(MASS, jnp.array([[1.0], [3.0], [-2.0]]), b, jnp.array([0.7 / kt]),
                           jnp.zeros(3))  # fmt: skip


def _fit(cfg, nodes, lam, **kw):
    t, on = _table(), jnp.ones(nodes.cell.shape, bool)
    lay = fields.plan(cfg, t, GRID, nodes, on)
    return lay, fields.fit(cfg, t, GRID, lay, nodes, on, lam, **kw)


def test_invariants_are_exact_for_a_scarce_species():
    """One particle of X per cell: the majority reference carries its whole velocity dependence."""
    cfg = fields.FieldConfig(pool=0, ridge=1e-12)
    nodes, truth = _nodes((60, 40, 1)), _invariant()
    _, field = _fit(cfg, nodes, truth.value(nodes))
    test = _nodes((9, 9, 9), seed=5)
    np.testing.assert_allclose(field.value(test), truth.value(test), atol=1e-6)
    _, plain = _fit(dataclasses.replace(cfg, reference="none"), nodes, truth.value(nodes))
    x = np.asarray(test.species) == 2
    assert np.abs(np.asarray(plain.value(test) - truth.value(test)))[x].max() > 0.5


def test_levels_follow_counts_and_the_guard():
    cfg = fields.FieldConfig(pool=0, adapt_rest=1.5, guard=4.0)
    nodes = _nodes((60, 12, 2))
    _, field = _fit(cfg, nodes, jnp.ones((nodes.cell.shape[0], 1)))
    # columns 1, 2, 5, 7 (atom: no e_r, e_v), then 13; for the rotor 8 and 16
    assert np.asarray(field.top).reshape(4, 3).tolist() == [[4, 3, 0]] * 4
    far = nodes._replace(v=nodes.v * 1e3)
    np.testing.assert_allclose(field.value(far), 1.0, atol=1e-6)


@pytest.mark.parametrize("missing", [1, 3])
def test_pooling_and_absent_species(missing):
    """Cells without X read it from cells in the block, or from the mean over all cells."""
    cfg = fields.FieldConfig(pool=1, reference="none")
    nodes = _nodes((30, 20, 3))
    use = ~((nodes.species == 2) & (nodes.cell < missing))
    t = _table()
    lay = fields.plan(cfg, t, GRID, nodes, use)
    lam = jnp.where(nodes.species == 2, 5.0, 1.0)[:, None]
    field = fields.fit(cfg, t, GRID, lay, nodes, use, jnp.where(use[:, None], lam, 99.0))
    np.testing.assert_allclose(field.value(nodes), lam, atol=1e-6)


def test_outer_reference_and_chunks(monkeypatch):
    nodes = _nodes((60, 40, 3))
    truth = value.smooth_field(jax.random.key(0), MASS, TEMP, 1, 4 * WIDTH, 2)
    _, field = _fit(fields.FieldConfig(), nodes, truth.value(nodes), reference=truth)
    np.testing.assert_allclose(field.value(nodes), truth.value(nodes), atol=1e-9)
    lam = truth.value(nodes)
    whole = _fit(fields.FieldConfig(), nodes, lam)[1].value(nodes)
    monkeypatch.setattr(fields, "CHUNK", 50)
    np.testing.assert_allclose(_fit(fields.FieldConfig(), nodes, lam)[1].value(nodes), whole,
                               atol=1e-8)  # fmt: skip


def _events(species, x):
    """Rows for :func:`own_history` from ``(before, after)`` species; states chosen at random."""
    rng = np.random.default_rng(3)
    n = len(species)
    s = tuple(jnp.asarray([row[i] for row in species], jnp.int32) for i in (0, 1))
    v = tuple(jnp.asarray(rng.normal(size=(n, 3, 3)) * 600.0) for _ in range(2))
    e = tuple(jnp.zeros((n, 3)) for _ in range(2))
    return s, v, e, jnp.broadcast_to(x, (n, 3, 1))


def test_own_history_by_hand():
    """X meets B, then dissociates A into two X and one B; then two X meet.  Slots 0, 1, 2, 3."""
    nodes = _nodes((60, 40, 1))
    cfg = fields.FieldConfig(own_below=5.0)
    lay, field = _fit(cfg, nodes, _invariant().value(nodes) + jnp.sin(nodes.v[:, :1] / 500.0))
    gone, chain = [[2, 0, -1]] * 2, [[2, 1, -1], [2, 2, 0]]
    s, v, e, x = _events([gone, chain, [[2, 2, -1]] * 2], jnp.full((1, 1, 1), 0.5 * WIDTH))
    slot = jnp.array([[0, 1, 9], [0, 2, 3], [0, 2, 9]])
    events = fields.OwnEvents(jnp.zeros(3, jnp.int32), jnp.arange(3), jnp.ones(3, bool),
                              jnp.array([False, True, False]), slot, x, s, v, e, e)  # fmt: skip
    lam = jnp.array([[1.0], [2.0], [4.0], [8.0]] + [[0.0]] * 5)
    out, lost = fields.own_history(lay, field, events, lam, attempts=4, capacity=3)
    f = [np.asarray(fields._role_values(field, events, i))[..., 0] for i in (0, 1)]
    i2, j2 = 1.0 + f[1][2, 1] - f[0][2, 1], 4.0 + f[1][2, 0] - f[0][2, 0]
    i1 = i2 + j2 + f[1][1, 2] - f[0][1, 1]
    i0 = i1 + f[1][0, 1] - f[0][0, 1]
    assert int(lost) == 0
    # slot 2 was an A before: not an own species, so it is left to the caller, as are 1 and 3
    np.testing.assert_allclose(out[:4, 0], [i0, 2.0, j2, 8.0], rtol=1e-12)
    _, lost = fields.own_history(lay, field, events, lam, attempts=4, capacity=2)
    assert int(lost) == 1


def test_box_rates_conserve():
    """The exact rates of the gate's box: energy and mass for ever, momentum exchange symmetric."""
    state = (
        jnp.array([0.7, 0.2, 0.05, 0.02, 0.02, 0.01]),
        jnp.array([1.0, 0.4, 0.2, 0.1, 0.05, 0.01]),
    )
    dn, dne = vb.rates(state, (0.3, 0.02, 0.5), 1.7)
    assert (
        abs(float(jnp.sum(dne))) < 1e-15
        and abs(float(dn @ jnp.asarray(vb.MASS / vb.MASS[0]))) < 1e-15
    )
    assert float(jnp.abs(dn).max()) > 1e-3
