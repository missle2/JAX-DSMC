"""Post-flight velocity perturbation for a single specular disk reflection."""

import jax.numpy as jnp


def turn_angle(v_in, v_out, hit, eps, radius=3.0, grazing=0.01):
    """Return the angle for the velocity or joint perturbation.

    b-a = 2u n and b' = -2w/(Ru) Jb. Reconstruct the impact frame from
    the impulse so even near-tangent rays use the actual wall normal.
    """
    a, b = v_in[:, :2], v_out[:, :2]
    diff = b - a
    norm = jnp.linalg.norm(diff, axis=1)
    n = diff / jnp.where(norm > 0, norm, 1.0)[:, None]
    w = n[:, 0] * b[:, 1] - n[:, 1] * b[:, 0]
    u = jnp.maximum(norm / 2, grazing * jnp.linalg.norm(a, axis=1))
    omega = -2 * w / (radius * jnp.where(u > 0, u, 1.0))
    return jnp.where(hit & (norm > 0), eps * omega, 0.0)


def rotate(b, angle):
    jb = jnp.stack([-b[:, 1], b[:, 0]], axis=1)
    return jnp.cos(angle)[:, None] * b + jnp.sin(angle)[:, None] * jb


def endpoint_turn(v_in, v_out, hit, eps, radius=3.0, grazing=0.01):
    angle = turn_angle(v_in, v_out, hit, eps, radius, grazing)
    return v_out.at[:, :2].set(rotate(v_out[:, :2], angle))


def joint_turn(x, v_in, v_out, hit, eps, centre):
    """Rotate the disk endpoint and velocity together at fixed radial distance."""
    angle = turn_angle(v_in, v_out, hit, eps)
    moved = centre + rotate(x - centre, angle)
    return jnp.where((angle != 0)[:, None], moved, x), v_out.at[:, :2].set(
        rotate(v_out[:, :2], angle)
    )


def audit(gate="c10_spec_M3_kn02"):
    """Validate the endpoint perturbation on actual hit Jacobians, without an FD solve."""
    import json
    from pathlib import Path

    import jax
    import numpy as np

    jax.config.update("jax_enable_x64", True)
    errors = []
    for path in sorted(Path("scratch/fitlab/cache_slim").glob(gate + "_s*.npz")):
        meta = json.loads(path.with_suffix(".json").read_text())
        assert meta["config"]["acc"] == 0
        with np.load(path) as z:
            a, b = z["hit_v_pre"], z["hit_v"]
            dv = z["hit_dv"][meta["controls"].index("radius")]

            def trial(e):
                return np.asarray(
                    endpoint_turn(jnp.asarray(a), jnp.asarray(b), jnp.ones(len(a), bool), e)
                )

            row = [len(a)]
            for h in (1.0e-6, 0.00625, 0.0125, 0.025, 0.05):
                sample = (trial(h) - trial(-h)) / (2 * h)
                row.append(np.linalg.norm(sample - dv) / np.linalg.norm(dv))
            errors.append(row)
    print(
        gate,
        "hits, mean relative RMS velocity discrepancies at 1e-6, .00625, .0125, .025, .05",
        sum(r[0] for r in errors),
        np.mean(errors, axis=0)[1:],
    )


if __name__ == "__main__":
    audit()
