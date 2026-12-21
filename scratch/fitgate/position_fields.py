"""Known derivatives on archived outgoing pools, including the disk frame pullback."""

import jax
import jax.numpy as j
import numpy as np
from jax_dsmc import cell_fit
from position_thinning import BASIS, trial


@jax.jit
def probe(x, v, valid, own, lam, q, u, scale, noise, shift):
    # In a query-local frame, d is frozen. z velocity is unchanged by rotation.
    d = j.stack([-u[:, 1], u[:, 0]], 1)
    d /= j.linalg.norm(d, axis=1, keepdims=True)
    dx = ((x - q[:, None]) * d[:, None]).sum(2)
    z2 = (v[:, :, 2] / scale[2]) ** 2
    target = (u[:, 2] / scale[2]) ** 2
    # Angular momentum expressed exactly in the rotated coordinates.
    radius = j.linalg.norm(q - 5, axis=1)
    tangent = (q[:, ::-1] - 5) * j.array([-1, 1]) / radius[:, None]
    speed = j.linalg.norm(u[:, :2], axis=1)
    ell = j.linalg.norm(x - 5, axis=2) * (v[:, :, :2] * tangent[:, None]).sum(2) / speed[:, None]
    y = j.stack([dx, z2, dx * z2, ell, noise, lam], 2)
    weight = (shift * d).sum(1)
    truth = j.stack(
        [j.ones_like(target), target * 0, target, -j.ones_like(target), target * 0, target * 0], 1
    )

    def evaluate(basis, diagnostics=False):
        field = cell_fit.fit(
            x, v, valid, y, scale, basis, own_x=q[:, None], own_valid=j.ones((len(q), 1), bool)
        )
        _, gx, gv = cell_fit.evaluate(field, j.arange(len(x)), q, u, scale, basis, gradients=True)
        turn = u[:, 1, None] * gv[:, 0] - u[:, 0, None] * gv[:, 1]
        lab = gx + (tangent / radius[:, None])[:, :, None] * turn[:, None]
        err = (lab * d[:, :, None]).sum(1) - truth
        if not diagnostics:
            return err
        # Diagnostic for the retained transverse derivative, with the same value
        # guard, support floor and variance budget for this single contraction.
        offset = j.column_stack([q, u]) / scale - field.centre
        turn_d = (d * tangent).sum(1) / radius
        direction = j.column_stack([d, u[:, 1] * turn_d, -u[:, 0] * turn_d, 0 * turn_d])
        fn = lambda a: cell_fit.features(a, "cubic")
        f, jac = jax.jvp(fn, (offset,), (direction * scale[0] / scale,))
        rows = j.arange(len(x))
        level = cell_fit._guard_level(
            field,
            rows,
            f.astype(j.float32),
            32.0,
            j.ones(len(x), bool),
            cell_fit._prefix_sizes("cubic", 2),
            jac=jac[:, :, None],
            slope=32.0,
        )
        projected = j.einsum("bp,bpj->bj", jac, field.levels[rows, level]) / scale[0]
        _, free, free_v = cell_fit.evaluate(
            field, rows, q, u, scale, basis.replace(":slope32", ""), gradients=True
        )
        free_lab = j.concatenate([free, free_v], axis=1)
        return err, projected - truth, (direction[:, :, None] * free_lab).sum(1) - truth

    base, directional, free = evaluate(BASIS, True)
    return j.column_stack(
        [weight, target, base, evaluate(BASIS.replace("cubic", "even_shear")), directional, free]
    )


def report(a):
    # Every row of a is a seed. Aggregate hit-level moments with equal sample sizes.
    for k in range(3):
        b = a[:, k].reshape(-1, a.shape[-1])
        support, w, z = b[:, :3].T
        for i in [3, 9, 15, 21]:
            e = b[:, i : i + 5]
            gain = 1 + np.cov(e[:, 2], z)[0, 1] / np.var(z, ddof=1)
            print(
                k,
                i,
                int(np.median(support)),
                np.round(np.sqrt((e**2).mean(0)), 4),
                "gain",
                round(gain, 3),
                "radius rms",
                np.round(np.sqrt(((w[:, None] * e) ** 2).mean(0)), 4),
                flush=True,
            )


def manufactured():
    """Translate a flat wall. Test a query with unusually high out-of-plane energy."""
    rng = np.random.default_rng(428)
    batch, width = 128, 320
    q = np.tile([8.0, 5.0], (batch, 1))
    u = np.tile([1.0, 1.0, 2.0], (batch, 1))
    shift = (u[:, :2] - [-2.0, 0.0]) / 2
    x = q[:, None] + rng.uniform([0.0, -0.5], [0.5, 0.5], (batch, width, 2))
    v = rng.normal(size=(batch, width, 3))
    v[..., 0] = abs(v[..., 0])
    x[:, 0], v[:, 0] = q, u
    d = np.array([-1.0, 1.0]) / np.sqrt(2)

    def objective(s):
        return (shift[0] * s @ d) * u[0, 2] ** 2

    h = 1e-5
    fd = (objective(h) - objective(-h)) / (2 * h)
    noise = rng.normal(size=(batch, width))
    estimates = {}
    for count in [40, 80, 100, 320]:
        valid = np.broadcast_to(np.arange(width) < count, (batch, width))
        b = np.asarray(probe(x, v, valid, valid, noise, q, u, np.ones(5), noise, shift))
        # At the query the field vanishes for every velocity, hence zero frame term.
        estimates[count] = fd + b[:, :1] * b[:, [4, 10, 16, 22]]
    return fd, estimates


if __name__ == "__main__":
    fd, estimates = manufactured()
    for count, a in estimates.items():
        print(count, fd, a.mean(0), a.std(0) / np.sqrt(len(a)))
    for case in ("c10_hot_m2_h600", "c10_spec_h1000", "c25_diff_m2_h600"):
        for nose in [True, False]:
            print(case, "nose" if nose else "side", flush=True)
            report(np.array([trial(i, 128, case=case, probe=probe, nose=nose) for i in range(4)]))


def archive_shifts(count=8192):
    """Monte Carlo sums over hits from the original M10 specular archive."""
    from wallnext_checks import stat

    shifts = []
    for seed in range(8):
        out, total, weights = trial(seed, count, probe=probe, nose=None, fractions=(1.0,))
        b = out[0]
        lam = b[:, [8, 14, 20, 26]]
        np.testing.assert_allclose(weights[0], b[:, 1], atol=1e-10)
        shifts.append(weights @ (lam[:, 1:] - lam[:, :1]) * (total / count))
    for row in np.array(shifts).transpose(1, 2, 0):
        print(*map(stat, row))
