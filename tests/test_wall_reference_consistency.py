"""The two collision fields and actual tallies must price the same future hits."""

from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from examples import ensemble_mesh as em
from jax_dsmc import ensemble_device as dev
from jax_dsmc import shape
from jax_dsmc.boundary import WallParams
from jax_dsmc.state import GridSpec
from scratch.fitgate.circle_reference import CircleReference, Flight, features
from scratch.fitgate.rate_patterns import directions, multiplier, weighted_fd


@pytest.mark.parametrize("setting", [2.0, 0.25])
def test_virtual_reward_tracks_replay_at_both_edges(setting):
    dt = 0.25
    first, last = 45, 48
    steps = jnp.arange(41, last + 1)
    wall = WallParams.uniform(2, 300.0, acc=0.0, n_models=1)
    cot = SimpleNamespace(momentum=jnp.zeros((5, 3)).at[4, 0].set(1.0))
    with patch.object(shape, "local_distances", return_value=None):
        hit = em._hit_map(
            {"timing_band": setting}, None, None, (), cot, steps, first, dt, wall, 1.0, 2
        )
    band, width = em.timing_band_setting(setting)
    reward, jump = em.drag_rewards(1.0, 2, first, last, 1.0, width)
    times = dt * jnp.array([0.5, 0.9])
    vi = jnp.tile(jnp.array([1.0, 0.0, 0.0]), (2, 1))
    events = SimpleNamespace(face=jnp.full(2, 4), time=times, v_in=vi, v_out=-vi)

    def replay(k):
        return jnp.stack(
            (
                reward(events, None, None, k),
                shape.timing_cotangent(events, jump(events, None, k), dt, band),
            ),
            axis=-1,
        )

    def query(c):
        return dev.mapped_query(
            None,
            None,
            jnp.zeros((2, 2)),
            vi,
            -vi,
            None,
            0,
            None,
            0,
            None,
            times,
            hit._replace(cot=c),
            jax.random.key(9),
        )

    with patch.object(dev, "_query", return_value=jnp.zeros((2, 2))):
        got = jax.vmap(query)(hit.cot)
    np.testing.assert_allclose(got[:-1], jax.vmap(replay)(steps[1:]))
    np.testing.assert_array_equal(got[-1], 0.0)
    np.testing.assert_array_equal(shape.next_move_weights(jnp.ones(1)), [0.0])
    assert got[2, 1, 1] > 0 and got[-2, 1, 1] < 0


def test_step_field_restores_the_partner_and_counts_explicit_hit_once(monkeypatch):
    # All training rays leave the disk. The uncorrected fit is identically zero.
    n = 32
    grid = GridSpec(lo=jnp.array([1.5, 5.0]), hi=jnp.array([2.0, 5.5]), n=(1, 1))
    normal = jnp.tile(jnp.array([-1.0, 0.0, 0.0]), (n, 1))
    x = jnp.tile(jnp.array([1.99, 5.0]), (n, 1))
    v = normal * 2.0
    rec = SimpleNamespace(x=x, v=v, alive=jnp.ones(n, bool), pairs=None, sigma=jnp.ones(1))
    setup = {
        "npc_max": n,
        "map": {"grid": grid, "mesh": None, "faces": SimpleNamespace(bcs=(None,) * 4)},
    }
    monkeypatch.setattr(shape.mesh_geometry, "nearest_normal", lambda *a: normal)
    monkeypatch.setattr(shape, "attempts_per_cell", lambda *a: jnp.ones(1))
    scale = jnp.ones(5)
    f = Flight(0, 0.1, 1, 1, 1, 1.0, 0.0, None, None)

    def evaluate(ref):
        field, basis, *_ = shape._step_field(
            rec, jnp.zeros(n), {**setup, "wall_reference": ref}, scale
        )

        def value(x, v, normal):
            return shape._field_value(
                field, basis, scale, 32, jnp.zeros(n, jnp.int32), x, v, normal
            )

        partner = value(x, -v, normal)
        wall = WallParams.uniform(2, 300.0, acc=0.0, n_models=1)
        own = shape.wall_value(
            x.at[:, 0].set(2.0), normal, -v, jax.random.key(5), value, wall, 1.0, -normal
        )
        return partner, own

    # the field fitted in the queried cells alone is the same field
    q_cells = jnp.zeros(4, jnp.int32)
    for ref in (None, CircleReference(f, None)):
        conf = {**setup, "wall_reference": ref}
        full, basis, *_ = shape._step_field(rec, x[:, 0] * v[:, 0], conf, scale)
        few = shape._step_field(rec, x[:, 0] * v[:, 0], conf, scale, q_cells)[0]
        cell = jnp.zeros(n, jnp.int32)
        np.testing.assert_allclose(
            shape._field_value(few.field, basis, scale, 32, few.row[cell], x, -v, normal),
            shape._field_value(full, basis, scale, 32, cell, x, -v, normal),
            atol=1e-12,
        )

    base, own = evaluate(None)
    np.testing.assert_allclose(base, 0.0)
    np.testing.assert_allclose(own, 4.0)
    projected, own = evaluate(CircleReference(f, None))
    np.testing.assert_allclose(projected, 4.0)
    np.testing.assert_allclose(own, 4.0)
    final, _ = evaluate(CircleReference(f._replace(step=1), None))
    np.testing.assert_allclose(final, 0.0)


@pytest.mark.parametrize("include_flight", [False, True])
def test_wall_scalar_matches_backward_column_in_protected_pool(include_flight):
    v = jax.random.normal(jax.random.key(5), (2, 64, 3), dtype=jnp.float64)
    x = jnp.broadcast_to(jnp.array([2.01, 5.45]), (2, 64, 2))
    n = jnp.tile(jnp.array([-1.0, 0.0, 0.0]), (2, 1))
    valid = jnp.ones((2, 64), bool)
    ref = CircleReference(
        Flight(0, 1.0, 1, 4, 1, 1.0, 0.0, None, None) if include_flight else None, True
    )
    y = features(v) @ jnp.arange(8.0).reshape(4, 2)
    if include_flight:
        y = y + ref.flight(x, v)

    def predict(target):
        return ref.fit((x, v, valid, target), jnp.ones(5), (None, n, None))(x, v)

    np.testing.assert_allclose(predict(y[..., 0]), y[..., 0], atol=1e-10)
    np.testing.assert_allclose(predict(y)[..., 0], predict(y[..., 0]), atol=1e-10)


def test_weighted_rate_fd_recovers_volume_cotangent_including_slivers():
    # C is the integrated half sum of a cell's collision increments.
    c = np.array([0.3, 0.5, -0.7, 0.09])
    v = np.array([0.25, 0.1, 0.04, 0.001])
    r = np.array([0.0, -4.0, 10.0, -60.0])
    weights = shape.volume_weights(jnp.array(c)[None], SimpleNamespace(volume=jnp.array(v)))
    expected = weights @ (r * v)
    estimates, parts = weighted_fd(lambda f: float(c @ f), {"radius": r})
    np.testing.assert_allclose(list(estimates.values()), expected, atol=1e-12)
    for row in parts.values():
        assert row["sliver"]["derivative"] > 0
    np.testing.assert_allclose(sum(directions(r).values()), -r)
    with pytest.raises(ValueError):
        multiplier(r, 0.05)


@pytest.mark.parametrize("diffuse", [False, True])
def test_mapped_flight_exactly_one_impulse_and_later_hit(diffuse):
    # A first-move hit, a second-move hit and an outgoing ray, respectively.
    x = jnp.array([[1.99, 5.0], [1.97, 5.0], [1.99, 5.0]])
    v = jnp.array([[2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]])
    n = jnp.tile(jnp.array([-1.0, 0.0, 0.0]), (3, 1))
    dt = 0.01
    temp = 300.0
    mass = 1.0
    wall = WallParams.uniform(2, temp, acc=float(diffuse), n_models=1)
    cot = SimpleNamespace(momentum=jnp.zeros((5, 3)).at[4, 0].set(1.0))
    cfg = {
        "timing_band": 1.0,
        "case": "circle_long",
        "acc": float(diffuse),
        "circle_hit_map": diffuse,
        "silhouette_band": 0.03 if diffuse else 0.0,
    }
    with patch.object(shape, "local_distances", return_value=None):
        h = em._hit_map(cfg, None, None, (), cot, jnp.arange(3), 1, dt, wall, mass, 2)
    hit = h._replace(cot=h.cot[0])
    f = Flight(0, dt, 1, 2, 1, 1.0, 0.0, None, 0.0 if diffuse else None)
    # Actual field fitted on a cloud with zero residual and only outgoing nodes.
    xx = jnp.tile(x[0], (1, 32, 1))
    vv = jnp.tile(v[2], (1, 32, 1))
    valid = jnp.ones((1, 32), bool)
    basis = "cell:cubicv:adapt1.5:guard32:align0.9:both"
    split = (jnp.tile(n[0], (1, 32, 1)), n[:1], jnp.zeros(1, bool))
    field = dev._field(
        (xx, vv, valid, f(xx, vv)),
        jnp.ones(5),
        basis,
        None,
        split,
        reference=CircleReference(f, None),
    )
    training = dev._unmapped_nodes(
        jnp.ones((1, 3), bool), jnp.arange(3)[None, :], x, v, n, 2.0 - x[:, 0], hit
    )
    np.testing.assert_array_equal(training, [[False, True, True]])
    key = jax.random.key(317)
    got = dev.mapped_query(
        field, jnp.zeros(3, int), x, v, n, jnp.ones(5), 0, basis, 32, None, 2.0 - x[:, 0], hit, key
    )
    outgoing = dev.virtual_hit(x, n[:, :2], v, key, wall, mass, 2)
    expected = f(x, v).at[0, 0].set(2.0 - outgoing[0, 0])
    np.testing.assert_allclose(got, expected, atol=1.0e-10)
    if diffuse:
        # Re-emitting nearly tangentially can put the equivalent start
        # outside the convex disk with a spurious earlier crossing.
        leaving = jnp.tile(jnp.array([-0.01, 100.0, 0.0]), (3, 1))
        ghost = jnp.array([[2.0, 5.0]]) - 0.005 * leaving[:1, :2]
        assert abs(float(f(ghost, leaving[:1])[0, 0])) > 0
        with patch.object(dev, "virtual_hit", return_value=leaving):
            actual = dev.mapped_query(
                field,
                jnp.zeros(3, int),
                x,
                v,
                n,
                jnp.ones(5),
                0,
                basis,
                32,
                None,
                2.0 - x[:, 0],
                hit,
                key,
            )
        np.testing.assert_allclose(actual[0], [2.01, 0.0], atol=1e-10)
        # The tangent plane predicts an immediate hit even though the disk is missed.
        pos = jnp.array([[5.0, 8.0001]])
        vel = jnp.array([[100.0, -0.02, 0.0]])
        normal = jnp.array([[0.0, 1.0, 0.0]])
        dist = jnp.array([0.0001])
        assert dev.hit_region(vel, normal, dist, dt)[0]
        assert not dev.mapped_crossing(pos, vel, normal, dist, dt, hit.circle)[0][0]


@pytest.mark.parametrize("temperature", [273.15, 1000.0])
def test_diffuse_score_cancels_direct_tally_for_momentum_continuation(temperature):
    """A downstream value equal to emitted tangential momentum cancels
    the negative outgoing part of the hit tally in expectation. At n=e_x,
    differentiating E[b_y] along e_y gives the mean outgoing normal speed.
    This is a score derivative even though the sampled b is frozen.
    """
    dim = 2
    count = 131072
    wall = WallParams.uniform(dim, temperature, acc=1.0, n_models=1)
    mesh = SimpleNamespace(kind="levelset", body=SimpleNamespace(grazing=0.01), n_elements=1)
    n = jnp.tile(jnp.array([1.0, 0.0, 0.0]), (count, 1))
    incident = jnp.tile(jnp.array([-3000.0, 400.0, 0.0]), (count, 1))
    mass = 6.63e-26
    b = dev.virtual_hit(
        jnp.zeros((count, 2)), n[:, :2], incident, jax.random.key(42), wall, mass, dim
    )
    events = SimpleNamespace(
        face=jnp.full((1, count), 4),
        diffuse=jnp.ones((1, count), bool),
        normal=n[None],
        v_out=b[None],
    )
    grad = shape.normal_score(events, b[None, :, 1], wall, mesh, mass, dim)
    # The score floor clips very grazing samples. Allow its O(.01) bias
    # as well as sampling error. A frozen continuation alone gives zero.
    np.testing.assert_allclose(grad[0, :, 1].mean(), b[:, 0].mean(), rtol=0.04)


def test_diffuse_sided_increment_can_jump_at_grazing():
    """Two traces with different constants should retain their jump even
    for arbitrarily small positive/negative normal query velocities."""
    from jax_dsmc import ensemble_backward  # noqa: PLC0415

    basis = ensemble_backward.CELL_BASIS
    x = jnp.zeros((1, 16, 2))
    v = jnp.tile(jnp.array([[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]]), (1, 8, 1))
    ids = jnp.arange(16)[None]
    valid = jnp.ones((1, 16), bool)
    normal = jnp.tile(jnp.array([1.0, 0.0, 0.0]), (16, 1))
    context = dev._split_context(normal, ids, valid, basis)
    field = dev._field(
        (x, v, valid, jnp.where(v[:, :, 0] > 0, 7.0, -3.0)), jnp.ones(5), basis, None, context
    )
    q = jnp.array([[1.0e-8, 1.0, 0.0], [-1.0e-8, 1.0, 0.0]])
    traces = dev._query(
        field, jnp.zeros(2, int), x[0, :2], q, normal[:2], jnp.ones(5), 0, basis, 16
    )
    np.testing.assert_allclose(traces, [7.0, -3.0], atol=1.0e-6)


def test_query_rows_of_the_last_cell_are_fitted():
    """The unused places must not take the row of the grid's last cell."""
    q_cells = jnp.asarray([7, 2, 7, 2, 2, 7])
    cells, row, n_used = shape._query_rows(q_cells, 8)
    assert int(n_used) == 2
    assert np.all(np.asarray(row[q_cells]) < 2)
    np.testing.assert_array_equal(cells[row[q_cells]], q_cells)
