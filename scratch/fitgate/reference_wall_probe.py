"""One remaining move after a virtual collision on the specular disk."""

from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np

from circle_reference import Flight
from reference_dumps import SP, gas, vss
from jax_dsmc import shape
from jax_dsmc.mesh import analytic
from jax_dsmc.mesh.types import AnalyticBody


def main():
    # Two outgoing beams in one cut cell. Every training value is zero.
    # A collision can redirect either particle into the disk.
    count = 4096
    normal = jnp.array([-0.99, jnp.sqrt(1 - 0.99**2), 0.0])
    tangent = jnp.array([normal[1], -normal[0], 0.0])
    n = jnp.tile(normal, (count, 1))
    x = 5 + 3 * n[:, :2]
    xj = x + 0.01 * n[:, :2]
    vi = 1000 * n + 6000 * tangent
    vj = 1000 * n - 6000 * tangent
    a, b = jax.random.uniform(jax.random.key(123), (2, count))
    ui, uj = vss.scatter(vi, vj, 0, 0, SP, a, b)
    q = vss.collision_rate(vi, vj, 0, 0, SP)
    wall = SimpleNamespace(acc=jnp.zeros(5), temp=jnp.full(5, 273.15), vwall=jnp.zeros((5, 3)))
    dt = 1e-5
    body = AnalyticBody(jnp.array([5.0, 5.0]), jnp.array(3.0))

    def forward(u):
        t = analytic.hit_body(xj, u, body, jnp.zeros(count, bool))
        nh = analytic.normal(body, xj + u[:, :2] * jnp.where(t <= dt, t, 0.0)[:, None])
        return jnp.where(t <= dt, 2 * (nh * u[:, :2]).sum(1) * nh[:, 0], 0.0)

    direct = 2 * jnp.minimum(0.0, (ui * n).sum(1)) * n[:, 0]
    exact = direct + forward(uj)
    f = Flight(0, dt, 1, 1, 1, 1.0, 0.0, None, None)

    def probe(restore, active):
        def value(x, v, normal):
            return f(x, v)[:, 0] if restore else jnp.zeros(len(x))

        partner = (xj, vj, n, value(xj, vj, n), a, b, SP)
        cot = jnp.zeros_like(n).at[:, 0].set(active / gas.mass)
        return shape._wall_increment(
            vi, jax.random.key(5), x, n, cot, partner, (value, value), wall, gas.mass, 1 / q
        )

    old = probe(False, 1.0)
    new = probe(True, 1.0)
    np.testing.assert_allclose(old, direct, atol=1e-8)
    np.testing.assert_allclose(new, exact, atol=1e-8)
    np.testing.assert_allclose(probe(False, 0.0), 0.0)
    print(
        "Mean momentum change per unit mass, m/s",
        float(old.mean()),
        float(new.mean()),
        float(exact.mean()),
    )
    print("Missing partner fraction of mean", float(1 - old.mean() / exact.mean()))
    print("Max restored error", float(abs(new - exact).max()))


if __name__ == "__main__":
    main()
