"""Manufactured fields and exact phase averages for the wall audit."""

import jax.numpy as jnp
import numpy as np
import pytest

from jax_dsmc import cell_fit, ensemble_device, shape
from scratch.fitgate.velocity_route import endpoint_turn, joint_turn
from scratch.fitgate.wall_toys import ballistic, return_probe, thin_cell, turn_probe


def test_wide_velocity_distribution_must_not_suppress_spatial_slope():
    # A dimensionless linear target. Widening an independent velocity
    # coordinate should not alter the spatial response at the origin.
    rng = np.random.default_rng(81)
    x = rng.uniform(-0.5, 0.5, size=(1, 800, 2))
    v = rng.normal(size=(1, 800, 3))
    basis = "cell:cubic:adapt1.5:guard32:pool1:slope32"

    def evaluate(width, b):
        _, gx, _ = ensemble_device._polynomial_query(
            jnp.asarray(x),
            jnp.asarray(v * [width, 1, 1]),
            jnp.ones(x.shape[:2], bool),
            jnp.asarray(x[:, :, 0]),
            jnp.zeros((1, 2)),
            jnp.zeros((1, 3)),
            jnp.ones(5),
            b,
        )
        return float(gx[0, 0])

    assert abs(evaluate(1.0, basis) - 1) < 1e-4
    assert evaluate(25.0, basis) < 0.8
    assert abs(evaluate(25.0, basis + ":weight_ridge") - 1) < 1e-5


def test_endpoint_turn_matches_disk_fd_and_keeps_speed():
    b = jnp.array([[1.0, 1.0, 2.0], [1.0, -2.0, 3.0], [1.0, 0.0, 0.0]])
    a = b.at[:, 0].multiply(-1)
    hit = jnp.array([True, True, False])
    h = 1.0e-6

    def reflected(radius):
        # Intersect the incoming straight line through the reference hit.
        p = np.array([3.0, 0.0])
        d = np.asarray(a[:, :2])
        t = (-d @ p - np.sqrt((d @ p) ** 2 - (d * d).sum(1) * (9 - radius**2))) / (d * d).sum(1)
        n = (p + t[:, None] * d) / radius
        return d - 2 * n * (d * n).sum(1)[:, None]

    plus, minus = (endpoint_turn(a, b, hit, eps) for eps in (h, -h))
    np.testing.assert_allclose(
        (plus[:, :2] - minus[:, :2]) / (2 * h),
        (reflected(3 + h) - reflected(3 - h)) / (2 * h),
        atol=1e-8,
    )
    np.testing.assert_allclose(np.linalg.norm(plus, axis=1), np.linalg.norm(b, axis=1), atol=1e-12)
    np.testing.assert_array_equal(plus[-1], b[-1])


def test_two_beams_cancel_and_grazing_error_decays():
    np.testing.assert_array_equal(ballistic(3, 0.05, 0.0), 0.0)
    gaps = []
    for h in (0.1, 0.05, 0.025):
        exact, fixed = ballistic(3, h, 0.5)
        assert exact == pytest.approx(8 / 3)
        gaps.append(exact - fixed)
    np.testing.assert_allclose(np.array(gaps[:-1]) / gaps[1:], 2.0, rtol=0.03)


def test_thin_cell_paired_volume_and_transport():
    total, wall, rate, own = thin_cell()
    np.testing.assert_allclose([total, wall, rate], [-1.0, -2.0, 1.0], atol=1e-8)
    # Two equal shifts of the independent particles, plus the rate term.
    n = jnp.array([[1.0, 0.0, 0.0]] * 4)
    slope = shape.wall_split(jnp.zeros((4, 2)), n, n, jnp.array([1.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(2 * slope[:, 0].mean() + rate, own, atol=1.0e-8)
    assert own > 0 and total < 0


def test_return_timing_and_turn():
    for horizon in (1, 2, 3, 10, 30, 100):
        fd, own, wall, boundary = return_probe(horizon)
        np.testing.assert_allclose(fd, boundary, atol=1.0e-8)
        if horizon == 2:
            assert abs(own - fd) > 0.2 and abs(wall - fd) > 0.03
    for layer in (0.25, 1.25, 3.25):
        fd, own, wall, smooth = turn_probe(1.0, layer)
        np.testing.assert_allclose(smooth, fd, atol=1.0e-8)
        assert abs(own - fd) > 0.2 and abs(wall - fd) > 0.2


def test_mixed_cubic_aliases_a_resolved_velocity_derivative():
    """An omitted degree-four term can leak into the velocity slope at the wall.

    On a product grid a field w f(d) is fitted as w times the L2 projection
    of f on a constant (cubicv) or a quadratic (full cubic). At the wall this
    samples different moments, even with unlimited velocity support.
    """
    # Cartesian positions (normal distance, tangent), velocity (normal, tangent, z).
    d, s, u, w, z = np.meshgrid(
        (np.arange(16) + 0.5) / 16, *([np.linspace(-1, 1, 4)] * 4), indexing="ij"
    )
    x = jnp.array(np.stack([d, s], axis=-1).reshape(1, -1, 2))
    v = jnp.array(np.stack([u + 1.1, w, z], axis=-1).reshape(1, -1, 3))
    f = d * (d - 0.5) * (d - 1.0)
    y = jnp.array(np.stack([w * f, w * d], axis=-1).reshape(1, -1, 2))
    # Exact velocity-only derivative is zero for both targets at d=0.
    qx = jnp.zeros((1, 2))
    qv = jnp.array([[1.1, 0.0, 0.0]])
    # On this finite grid the odd part in t=d-1/2 projects on t alone.
    t = d - 0.5
    leakage = 0.5 * (0.25 - (t**4).sum() / (t**2).sum())
    for poly, expected in (("cubicv", [0.0, 0.5]), ("cubic", [leakage, 0.0])):
        _, _, gv = ensemble_device._polynomial_query(
            x,
            v,
            jnp.ones(x.shape[:2], bool),
            y,
            qx,
            qv,
            jnp.ones(5),
            f"cell:{poly}:adapt1.5:guard32:slope32:weight_ridge",
        )
        np.testing.assert_allclose(gv[0, 1], expected, atol=1e-5)


def test_equilibrium_translation_needs_both_incidence_and_normal_changes():
    # A monoenergetic isotropic gas at rest. Integrating over speeds simply
    # multiplies both contributions by the same second moment. Per angle the
    # beam flux is u, the incoming normal speed. Translating a disk has zero
    # drag derivative, even though each part of the normal derivative is large.
    theta = np.arange(96) * 2 * np.pi / 96
    alpha = ((np.arange(128) + 0.5) / 128 - 0.5) * np.pi
    u, w = np.cos(alpha), np.sin(alpha)
    n = np.column_stack([np.cos(theta), np.sin(theta)])
    t = np.column_stack([-np.sin(theta), np.cos(theta)])
    f, fp = n[:, 0], t[:, 0]
    a = -u[:, None, None] * n + w[:, None, None] * t
    b = u[:, None, None] * n + w[:, None, None] * t
    # Check detailed balance on every sampled direction before differentiating.
    np.testing.assert_allclose(a - 2 * (a * n).sum(-1, keepdims=True) * n, b, atol=1e-14)
    np.testing.assert_allclose((b * n).sum(-1), -(a * n).sum(-1), atol=1e-14)
    # R=1. d(a-b)=2(w n-u t) dtheta, at fixed upstream ray.
    jac = 2 * (w[:, None] * n[:, 0] - u[:, None] * t[:, 0])
    moved = (jac * (-w[:, None] * f)).mean()
    turned = (jac * (-u[:, None] * fp)).mean()
    np.testing.assert_allclose([moved, turned], [-0.5, 0.5], atol=1.0e-14)


def test_rounded_sliver_rate_conditioning():
    """One cell, fixed pair, one possible trial, a unit change on acceptance.

    The conditional count contrast integrates out stochastic rounding U.
    Acceptance A is held common. This targets the same derivative as rate
    FD, with no sampling of rare thresholds in U.
    """
    from jax_dsmc.collide.ntc import rounded_weak_derivative  # noqa: PLC0415

    mean, p = 0.4, 0.6
    a = jnp.arange(10) < 6
    weak = mean * rounded_weak_derivative(jnp.array(mean), lambda n: -a.astype(float) * n)
    u = (np.arange(10000) + 0.5) / 10000
    for h in (0.01, 0.005):

        def value(sign):
            return -np.asarray(a, dtype=float)[:, None] * (u < mean * (1.0 + sign * h))

        fd = (value(1) - value(-1)) / (2 * h)
        np.testing.assert_allclose(fd.mean(axis=1), weak, atol=1.0e-12)
        np.testing.assert_allclose(fd.mean(), -mean * p)
        assert fd.var() / np.var(weak) > 300.0


def test_joint_turn_is_radius_jvp_minus_transport():
    a = jnp.array([[-1.0, 2.0, 3.0], [-0.25, -1.0, 0.0], [1.0, 1.0, 0.0]])
    b = a.at[:2, 0].multiply(-1)
    hit = jnp.array([True, True, False])
    centre = jnp.array([5.0, 5.0])
    x = centre + jnp.array([3.0, 0.0]) + 0.07 * b[:, :2]

    def joint(h):
        return joint_turn(x, a, b, hit, h, centre)

    h = 1.0e-6
    xp, vp = joint(h)
    xm, vm = joint(-h)
    np.testing.assert_allclose(
        jnp.linalg.norm(xp - centre, axis=1), jnp.linalg.norm(x - centre, axis=1), atol=1e-12
    )
    np.testing.assert_array_equal(xp[2], x[2])
    np.testing.assert_array_equal(vp[2], b[2])
    dx = (xp - xm) / (2 * h)
    dv = (vp - vm) / (2 * h)
    np.testing.assert_allclose(
        dx[:2] + 2 * b[:2, :2] / b[:2, :1], jnp.array([2.0, 0.0]) + 0.07 * dv[:2, :2], atol=1.0e-8
    )


@pytest.mark.parametrize("poly", ["even_v", "even_shear", "even_full"])
def test_even_fits_invariant_to_independent_z_flips(poly):
    rng = np.random.default_rng(12)
    x = jnp.asarray(rng.normal(size=(1, 180, 2)) * 0.35)
    v = jnp.asarray(rng.normal(size=(1, 180, 3)) + np.array([1.0, 0.0, 1.0]))
    y = jnp.sin(v[:, :, 0] + x[:, :, 1]) + 0.1 * v[:, :, 2] ** 2
    signs = jnp.asarray(rng.choice([-1.0, 1.0], size=(1, 180)))

    def fit(vel, z):
        return ensemble_device._polynomial_query(
            x,
            vel,
            jnp.ones(y.shape, bool),
            y,
            jnp.zeros((1, 2)),
            jnp.array([[0.5, 0.3, z]]),
            jnp.ones(5),
            f"cell:{poly}:adapt1.5:guard32:pool1:slope32:weight_ridge",
        )

    val, gx, gv = fit(v, 0.7)
    val2, gx2, gv2 = fit(v.at[:, :, 2].multiply(signs), -0.7)
    np.testing.assert_allclose(val, val2, atol=1.0e-12)
    np.testing.assert_allclose(gx, gx2, atol=1.0e-12)
    np.testing.assert_allclose(gv, gv2 * jnp.array([1.0, 1.0, -1.0]), atol=1.0e-12)
    assert abs(float(gv[0, 2])) > 0.01
    with pytest.raises(ValueError, match="planar"):
        cell_fit.monomials(poly, 3)
