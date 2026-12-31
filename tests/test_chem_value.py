"""The known value fields and the slopes of :mod:`jax_dsmc.chem.value`."""

import jax
import jax.numpy as jnp
import numpy as np

from jax_dsmc.chem import value
from jax_dsmc.chem.energy import Internal
from jax_dsmc.constants import K_BOLTZ

jax.config.update("jax_enable_x64", True)
MASS = jnp.array([4.65e-26, 2.33e-26])
TEMP, LENGTH = 1000.0, 0.01


def _points(n=64):
    rng = np.random.default_rng(0)
    return value.Points(
        cell=jnp.zeros(n, jnp.int32),
        species=jnp.asarray(rng.integers(-1, 2, n), jnp.int32),
        x=jnp.asarray(rng.random((n, 2)) * LENGTH),
        v=jnp.asarray(rng.normal(size=(n, 3)) * 600.0),
        internal=Internal(*jnp.asarray(rng.exponential(size=(2, n)) * K_BOLTZ * TEMP)),
        normal=jnp.zeros((n, 3)),
    )


def test_no_particle_has_no_value():
    points = _points()
    field = value.smooth_field(jax.random.key(1), MASS, TEMP, 2, LENGTH, columns=3)
    out = np.asarray(field.value(points))
    gone = np.asarray(points.species) < 0
    assert out.shape == (64, 3) and gone.any()
    assert (out[gone] == 0).all() and (out[~gone] != 0).all()


def test_slopes_match_finite_differences():
    points = _points()
    field = value.smooth_field(jax.random.key(1), MASS, TEMP, 2, LENGTH, columns=2)
    got = value.slopes(field, points)
    kt = K_BOLTZ * TEMP
    for name, axis, unit in (
        ("x", 1, LENGTH),
        ("v", 2, 600.0),
        ("erot", None, kt),
        ("evib", None, kt),
    ):
        h = 1e-5 * unit
        ends = []
        for s in (h, -h):
            if axis is None:
                moved = getattr(points.internal, name) + s
                p = points._replace(internal=points.internal._replace(**{name: moved}))
            else:
                p = points._replace(**{name: getattr(points, name).at[:, axis].add(s)})
            ends.append(field.value(p))
        slope = getattr(got, name) if axis is None else getattr(got, name)[..., axis]
        np.testing.assert_allclose(slope * unit, (ends[0] - ends[1]) / (2 * h) * unit, atol=1e-8)
