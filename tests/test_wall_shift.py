"""Wall-shift benchmarks with an independent derivative and no stochastic backward."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from jax_dsmc import cell_fit, shape
from jax_dsmc.mesh.types import AnalyticBody
from jax_dsmc.state import GridSpec


def test_curved_wall_mixed_slope():
    # At t=0 define G in local velocities and Cartesian position offsets.
    # Extend as G(x-tv,v), rotating the velocity at the foot of the characteristic.
    # Both offsets vanish at p, so dG/dv=0 there and the connection term vanishes.
    rng = np.random.default_rng(42)
    p = np.array([3.01, 0.0])
    q = np.array([[0.25, 1.0, 0.0], [0.25, -1.0, 0.0], [1.5, 0.0, 0.0]])
    x = np.vstack([np.tile(p, (3, 1)), p + rng.uniform([0.0, -0.48], [0.48, 0.48], (1536, 2))])
    n = x / np.linalg.norm(x, axis=1, keepdims=True)
    t = np.stack([-n[:, 1], n[:, 0]], axis=1)
    u, w, z = rng.normal(size=(3, len(x)))
    v = np.column_stack([abs(u[:, None]) * n + w[:, None] * t, z])
    v[:3] = q

    def value(x, v, time):
        foot = x - time * v[:, :2]
        d, s = (foot - p).T
        normal = foot / np.linalg.norm(foot, axis=1, keepdims=True)
        u = (v[:, :2] * normal).sum(1)
        w = (v[:, :2] * normal[:, ::-1] * [-1, 1]).sum(1)
        return d * (0.5 - w * w) + s * u * w

    h = 1e-5
    fd = (value(p + np.array([h, 0]), q, 0) - value(p - np.array([h, 0]), q, 0)) / (2 * h)
    timing = (value(p, q, h) - value(p, q, -h)) / (2 * h)
    np.testing.assert_allclose(fd, [-0.5, -0.5, 0.5], atol=1e-9)
    np.testing.assert_allclose(timing, -q[:, 0] / 2, atol=1e-9)
    grid = GridSpec(lo=jnp.array([-5.0, -5.0]), hi=jnp.array([5.0, 5.0]), n=(10, 10))
    mesh = SimpleNamespace(
        kind="analytic", body=AnalyticBody(centre=jnp.zeros(2), radius=jnp.float64(3.0))
    )
    direction = jnp.asarray(np.column_stack([n, np.zeros(len(x))]))
    pool, k, along, halfspace, basis, frame = shape.VARIANTS["cellwf_split_pool_plane"]
    assert frame and along == "split"
    for poly in ("cubicv", "cubic", "cubic:slope32"):
        gx, _, lost = shape.frame_gradients(
            jnp.asarray(x),
            jnp.asarray(v),
            jnp.ones(len(x), bool),
            jnp.asarray(value(x, v, 0)),
            grid,
            mesh,
            npc_max=1024,
            scale=jnp.ones(5),
            k=k,
            basis=basis.replace("cubicv", poly),
            chunk=3,
            direction=direction,
            pool=pool,
            klass=None,
            queries=jnp.arange(3),
            halfspace=halfspace,
        )
        assert float(lost) == 0.0
        g = shape.wall_split(gx[:3], jnp.asarray(q), direction[:3], jnp.asarray(timing))
        print(poly, np.asarray(g))
        np.testing.assert_allclose((g * q[:, :2]).sum(1), -timing, atol=1e-12)
        np.testing.assert_allclose(
            g[:, 0] - fd, -q[:, 1] / q[:, 0] * (gx[:3, 1] - q[:, 0] * q[:, 1]), atol=1e-8
        )
        if poly != "cubicv":
            np.testing.assert_allclose(g[:, 0], fd, atol=1e-4)


def test_discrete_cell_source_phase_average():
    # Reward dt before the next plane, zero beyond. V(x)=c(x)+V(x+u dt).
    # Uniform residual flight after a hit. For a plane inside one flight the
    # derivative of the *mean* includes a jump missed by a pointwise secant.
    u, dt = 2.0, 0.25
    L = u * dt
    phase = (np.arange(1024) + 0.5) / 1024
    x = phase * L
    n = jnp.tile(jnp.array([[1.0, 0.0, 0.0]]), (len(x), 1))
    for a in (0.25 * L, 1.25 * L):

        def value(x):
            return dt * np.maximum(0.0, np.ceil((a - x) / L))

        c = dt * (x < a)
        np.testing.assert_array_equal(value(x) - value(x + L), c)
        h = L / 64
        fd = (value(x + h) - value(x - h)).mean() / (2 * h)
        split = shape.wall_split(jnp.zeros((len(x), 2)), u * n, n, jnp.asarray(c / dt))
        np.testing.assert_allclose(fd, -1 / u)
        np.testing.assert_allclose(split[:, 0].mean(), -min(1.0, a / L) / u)
        # The wall evaluation of this same source gives the exact phase average.
        wall = shape.wall_split(jnp.zeros((len(x), 2)), u * n, n, jnp.ones(len(x)))
        np.testing.assert_allclose(wall[:, 0].mean(), fd)


def test_unsteady_flight_average():
    # V_k(x) = c_k(x) + V_{k+1}(x+v dt). The time difference belongs
    # at the far endpoint if the source is evaluated at the wall.
    dt = 0.25
    v = np.array([2.0, -0.75])

    def next_value(x):
        return (x[..., 0] + 1) ** 2 + x[..., 1]

    def source(x):
        return dt * (0.4 + x[..., 0])

    def value(x):
        return source(x) + next_value(x + dt * v)

    x = (np.arange(64)[:, None] + 0.5) / 64 * dt * v
    h = 1e-5
    fd = ((value(x + h * np.array([1, 0])) - value(x - h * np.array([1, 0]))) / (2 * h)).mean()
    timing = (next_value(dt * v) - value(dt * v)) / dt
    normal = jnp.array([[1.0, 0.0, 0.0]])
    g = shape.wall_split(
        jnp.array([[0.0, 1.0]]),
        jnp.array([[*v, 0.0]]),
        normal,
        jnp.array([timing + source(np.zeros(2)) / dt]),
    )
    np.testing.assert_allclose(g[0, 0], fd, atol=1e-9)
    assert abs(timing - (next_value(np.zeros(2)) - value(np.zeros(2))) / dt) > 0.1


def test_specular_angular_momentum_after_a_partial_flight():
    # H = x cross v is exactly preserved both in free flight and through
    # specular reflection on a centered disk of *any* radius.
    radius, u, w, r = 3.0, 0.25, 1.0, 0.1
    incoming = np.array([-u, w])
    origin = np.array([radius, 0.0]) - 0.2 * incoming

    def forward(R):
        b = origin @ incoming
        a = incoming @ incoming
        tau = (-b - np.sqrt(b * b - a * (origin @ origin - R * R))) / a
        hit = origin + tau * incoming
        n = hit / R
        v = incoming - 2 * (incoming @ n) * n
        return hit + (0.2 + r - tau) * v, v

    def J(x):
        return np.array([-x[1], x[0]])

    x, v = forward(radius)
    h = 1e-6
    xp, vp = forward(radius + h)
    xm, vm = forward(radius - h)
    fd = (J(xp) @ vp - J(xm) @ vm) / (2 * h)
    np.testing.assert_allclose(fd, 0.0, atol=1e-8)
    omega = -2 * w / (radius * u)
    dx = 2 * v / u + omega * J(x)
    dv = omega * J(v)
    np.testing.assert_allclose((xp - xm) / (2 * h), dx, atol=1e-7)
    np.testing.assert_allclose((vp - vm) / (2 * h), dv, atol=1e-7)
    end = x / np.linalg.norm(x)
    hit = np.array([1.0, 0.0])
    gv = J(x)

    def derivative(normal, radial_error):
        # Even the inaccurate gradient preserves simultaneous rotations.
        gx = -J(v) + radial_error * end
        np.testing.assert_allclose(J(x) @ gx + J(v) @ gv, 0.0, atol=1e-12)
        fixed = shape.wall_split(
            jnp.asarray(gx[None]), jnp.array([[*v, 0.0]]), jnp.array([[*normal, 0.0]]), jnp.zeros(1)
        )[0]
        np.testing.assert_allclose(fixed @ v, 0.0, atol=1e-12)
        return float(fixed @ dx + gv @ dv)

    for n in (hit, end):
        np.testing.assert_allclose(derivative(n, 0.0), fd, atol=1e-8)
    # A purely radial error should be removable from transport without
    # introducing any derivative of angular momentum.
    np.testing.assert_allclose(derivative(end, 1.0), fd, atol=1e-8)
    expected = omega * (J(x) @ hit) * (-v @ end / u)
    np.testing.assert_allclose(derivative(hit, 1.0), expected, atol=1e-10)
    print(
        "angular momentum: FD, hit-normal split, endpoint split",
        fd,
        derivative(hit, 1.0),
        derivative(end, 1.0),
    )


def test_endpoint_direction_preserves_no_hit_and_invalid_frames():
    old = jnp.array([[1.0, 0.0, 0.0]] * 4 + [[0.0, 0.0, 0.0]])
    end = jnp.array(
        [[0.8, 0.6, 0.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.8, -0.6, 0.0], [1.0, 0.0, 0.0]]
    )
    v = jnp.array([[1.0, 2.0, 0.0]] * 5)
    got = shape.endpoint_direction(old, end, v)
    np.testing.assert_array_equal(got[0], end[0])
    np.testing.assert_array_equal(got[1:], old[1:])


def test_slope_guard_detects_a_flat_direction_even_at_the_centroid():

    # A well-supported value, but a near-degenerate spatial slope. Use a
    # second RHS to check that all responses get the same order.
    pts = np.random.default_rng(88).normal(size=(1, 256, 5))
    pts[:, :, 0] *= 0.001
    pts -= pts.mean(1, keepdims=True)
    y = jnp.asarray(np.stack([pts[:, :, 0] * 1000, pts[:, :, 1]], axis=-1))
    x, v = jnp.asarray(pts[:, :, :2]), jnp.asarray(pts[:, :, 2:])
    scale = jnp.ones(5)
    basis = "cell:cubic:adapt1.5:guard32:pool1"
    q = jnp.zeros((1, 2))
    f = cell_fit.fit(
        x,
        v,
        jnp.ones(x.shape[:2], bool),
        y,
        scale,
        basis,
        own_x=q[:, None],
        own_valid=jnp.ones((1, 1), bool),
    )

    def query(b):
        return cell_fit.evaluate(f, jnp.array([0]), q, jnp.zeros((1, 3)), scale, b, gradients=True)

    assert float(query(basis)[1][0, 0, 0]) > 100
    val, gx, gv = query(basis + ":slope32")
    assert np.isfinite(val).all()
    np.testing.assert_array_equal(gx, 0.0)
    np.testing.assert_array_equal(gv, 0.0)


def test_slope_guard_rejects_only_the_unresolved_cubic():
    # Three x planes nearly alias x^3 and x at the central query. The
    # quadratic is well-conditioned. Compare with its independent LS slope.
    rng = np.random.default_rng(81)
    p = rng.normal(size=(600, 5))
    p[:, 0] = np.tile([-1.0, 0.0, 1.0], 200) + 0.001 * p[:, 0]
    y = p[:, 1] + 0.4 * p[:, 3] ** 2 + 100 * (p[:, 0] ** 3 - p[:, 0])
    basis = "cell:cubic:adapt1.5:guard32:ridge0"
    x, v = jnp.asarray(p[None, :, :2]), jnp.asarray(p[None, :, 2:])
    field = cell_fit.fit(
        x, v, jnp.ones((1, len(p)), bool), jnp.asarray(y[None]), jnp.ones(5), basis
    )

    def slope(b):
        _, gx, gv = cell_fit.evaluate(
            field,
            jnp.array([0]),
            jnp.zeros((1, 2)),
            jnp.zeros((1, 3)),
            jnp.ones(5),
            b,
            gradients=True,
        )
        return np.concatenate([gx[0], gv[0]])

    design = np.column_stack(
        [np.ones(len(p)), p, *(p[:, i] * p[:, j] for i in range(5) for j in range(i, 5))]
    )
    expected = np.linalg.lstsq(design, y, rcond=None)[0][1:6]
    np.testing.assert_allclose(slope(basis)[0], -100, atol=1e-5)
    np.testing.assert_allclose(slope(basis + ":slope32"), expected, atol=1e-9)


def test_diffuse_global_velocity_has_zero_position_slope():
    # V=v_x is constant along a straight flight. At x=(r,0) the two
    # derivatives of the frame contribute -w/r and +w/r. A frame-only
    # velocity polynomial cannot express the first as a function of w.
    rng = np.random.default_rng(12)
    q = np.array([[0.25, 1.0, 0.0], [0.25, -1.0, 0.0], [1.0, 0.0, 0.0]])
    p = np.array([3.01, 0.0])
    x = np.vstack([np.tile(p, (3, 1)), p + rng.uniform([0.0, -0.48], [0.48, 0.48], (1536, 2))])
    n = x / np.linalg.norm(x, axis=1, keepdims=True)
    u = rng.rayleigh(size=len(x))
    w, z = rng.normal(size=(2, len(x)))
    v = np.column_stack([u[:, None] * n + w[:, None] * n[:, ::-1] * [-1, 1], z])
    v[:3] = q
    grid = GridSpec(lo=jnp.array([-5.0, -5.0]), hi=jnp.array([5.0, 5.0]), n=(10, 10))
    mesh = SimpleNamespace(
        kind="analytic", body=AnalyticBody(centre=jnp.zeros(2), radius=jnp.float64(3.0))
    )
    normal = jnp.asarray(np.column_stack([n, np.zeros(len(x))]))
    pool, k, _, halfspace, basis, _ = shape.VARIANTS["cellwf_split_pool_plane"]
    for poly in ("cubicv", "cubic:slope32"):
        gx, _, lost = shape.frame_gradients(
            jnp.asarray(x),
            jnp.asarray(v),
            jnp.ones(len(x), bool),
            jnp.asarray(v[:, 0]),
            grid,
            mesh,
            npc_max=1024,
            scale=jnp.ones(5),
            k=k,
            basis=basis.replace("cubicv", poly),
            chunk=3,
            direction=normal,
            pool=pool,
            klass=None,
            queries=jnp.arange(3),
            halfspace=halfspace,
        )
        assert float(lost) == 0.0
        g = shape.wall_split(gx[:3], jnp.asarray(q), normal[:3], jnp.zeros(3))
        print("V=v_x", poly, np.asarray(g))
        np.testing.assert_allclose((g * q[:, :2]).sum(1), 0.0, atol=1e-12)
        if poly != "cubicv":
            np.testing.assert_allclose(g, 0.0, atol=0.05)
