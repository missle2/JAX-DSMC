"""Check the angular pullback against independently integrated pair fluxes."""

import numpy as np
from pair_window import Plane, matrices, velocity, solve, profile


def flux_table(plane, *, spatial=False):
    # Direct quadrature in polar cosine and azimuth. Evolve the population
    # by depositing both post-collision states, never using the C++ operator.
    v = plane.local if spatial else np.column_stack([plane.vn, plane.vt, np.zeros_like(plane.vn)])
    grid = plane.grid
    flux = np.zeros((len(v),) * 3)
    nodes, weights = np.polynomial.legendre.leggauss(4)
    phi = np.arange(12) * 2 * np.pi / 12
    eye = np.eye(len(v))
    for i, a in enumerate(v):
        for j, b in enumerate(v):
            r = np.linalg.norm(a - b) / 2
            if r == 0:
                continue
            m = (a + b) / 2
            normal = np.r_[grid, -grid]
            cut = np.unique(np.r_[-1, 1, (normal - m[0]) / r, (m[0] - normal) / r].clip(-1, 1))
            dt = np.diff(cut)[:, None] / 2
            t = (cut[:-1, None] + dt * (1 + nodes)).reshape(-1, 1)
            s = np.sqrt(1 - t * t)
            direction = np.stack(
                [np.broadcast_to(t, s.shape[:1] + phi.shape), s * np.cos(phi), s * np.sin(phi)], -1
            )
            mu = direction @ ((a - b) / (2 * r))
            p = 1 / 6
            q = p * (-0.6) / 3.4
            w = (
                (1 + 3 * p * mu + 2.5 * q * (3 * mu**2 - 1))
                * (dt * weights).reshape(-1, 1)
                / (2 * len(phi))
            )
            row = -eye[i] - eye[j]
            for sign in [1, -1]:
                post = m + sign * r * direction
                if spatial:
                    # Invert the four independent moment equations directly
                    # on each tangent triangle, without using kernel weights.
                    u = post[..., 0]
                    k = (np.searchsorted(grid, abs(u)) - 1).clip(0, len(grid) - 2)
                    frac = (abs(u) - grid[k]) / (grid[k + 1] - grid[k])
                    for h, weight in ((k, 1 - frac), (k + 1, frac)):
                        coeff = np.stack(
                            [
                                np.ones_like(u),
                                post[..., 1],
                                post[..., 2],
                                (post * post).sum(-1) - grid[h] ** 2,
                            ],
                            -1,
                        )
                        target = v[:4, 1:]
                        transform = np.column_stack([np.ones(4), target, (target * target).sum(-1)])
                        weights3 = coeff @ np.linalg.inv(transform)
                        for l in range(4):
                            np.add.at(
                                row,
                                4 * (h + len(grid) * (u < 0)) + l,
                                weights3[..., l] * weight * w,
                            )
                    continue
                for k, c in velocity(
                    grid, plane.scale, post[..., 0], post[..., 1], (post * post).sum(-1)
                ):
                    np.add.at(row, k, c * w)
            flux[i, j] = (2 * r) ** 0.38 * row
    return flux


def check():
    # Even the numerical velocity grid must ignore wall temperature at a=0.
    meta = dict(
        config=dict(knudsen=0.5, mach=3, window=1, acc=0),
        dt=1e-5,
        scale=[0.5, 0.5, 238.5],
        steps=[0],
    )
    meshes = []
    for temp in [0, 5000]:
        meta["config"]["t_wall"] = temp
        plane, _, _ = profile(meta, np.array([0]), np.array([[8.1, 5.0]]), np.ones((1, 3)))
        meshes.append((plane.grid, plane.reward, plane.vt))
    for cold, hot in zip(*meshes):
        np.testing.assert_array_equal(cold, hot)
    rng = np.random.default_rng(87)
    grid = np.array([0.0, 1.0, 3.0])
    dist = np.array([0.0, 0.05, 0.2, 0.4, 0.8, 1.6])
    for acc in (0.0, 1.0):
        plane = Plane(grid, 2.0, dist, 0.06, 0.8, acc, np.array([2.5]))
        if not acc:
            table = flux_table(plane)
        v = plane.vn
        t = plane.vt
        gas = np.column_stack([v, t, np.zeros_like(t), rng.random(len(t)) * 0.001])
        # Signed zero distinguishes the two one-sided traces.
        tag, other = matrices(grid, 2.0, gas[None])
        full = tag[0] + other[0]
        for invariant in [np.ones_like(v), v, t, t * t + v * v]:
            np.testing.assert_allclose(full @ invariant, 0, atol=1e-12)
        np.testing.assert_allclose(full, np.einsum("ijk,j->ik", table, gas[:, -1]), atol=2e-13)
        assert np.linalg.norm(tag[0] @ v) > 1e-4
        # Build a discrete streaming map from basis columns, including
        # terminal escape. Check a nonlinear forward with several substeps.
        width = len(dist) * len(v)
        move = (
            plane.move(np.eye(width).reshape(width, 1, len(dist), len(v)), False)
            .reshape(width, width)
            .T
        )
        reward = plane.move(np.zeros((1, 1, len(dist), len(v))), True).ravel()
        np.testing.assert_allclose(
            reward.reshape(len(dist), -1)[0, v < 0],
            (2 - acc) * v[v < 0] * np.cos(2.5)
            + acc * (-t[v < 0] * np.sin(2.5) - np.sqrt(np.pi / 2) * 0.8 * np.cos(2.5)),
        )
        f = rng.uniform(0.0001, 0.001, (len(dist), len(v)))

        # For the FD below the two zero traces use their own loss columns.
        def advance(f):
            actions = []
            total = 0.0
            for step in range(6):
                for _ in range(4):
                    actions.append(f.copy())
                    f = f + 0.125 * np.einsum("di,dj,ijk->dk", f, f, table)
                flat = f.ravel()
                if step >= 2:
                    total += flat @ reward
                f = (flat @ move).reshape(f.shape)
            return total, actions

        _, actions = advance(f)
        val = np.zeros_like(f)
        for step in reversed(range(6)):
            val = (move @ val.ravel() + reward * (step >= 2)).reshape(f.shape)
            for _ in range(4):
                state = np.broadcast_to(gas, (len(dist), *gas.shape)).copy()
                state[:, :, 3] = actions.pop()
                tag, other = matrices(grid, plane.scale, state)
                val += 0.25 * np.einsum("dij,dj->di", tag + other, val)
        directions = rng.normal(size=(5, *f.shape))
        eps = 1e-7
        fd = np.array(
            [(advance(f + eps * d)[0] - advance(f - eps * d)[0]) / (2 * eps) for d in directions]
        )
        err = np.linalg.norm(fd - np.einsum("kij,ij->k", directions, val)) / np.linalg.norm(fd)
        assert err < 1e-7, err
        print("accommodation", acc, "relative directional error", err)
        # Check time indexing and the compressed slab update against direct
        # substeps with a changing background and short reward window.
        blocks = [gas[None] * k for k in (1.0, 2.0, 0.5)]
        history = solve(plane, blocks, 6, 2, set(range(6)), group=2)
        np.testing.assert_array_equal(history[0], 0)
        field = np.zeros_like(history[0][2])
        cells = np.floor(dist / plane.cell_width)
        for s in reversed(range(5)):
            field = plane.move(field, s + 1 >= 4)
            a, b = matrices(grid, plane.scale, blocks[s // 2])
            for _ in range(4):
                partner = np.stack([field[:, cells == k].mean(1) for k in cells], axis=1)
                field += 0.25 * (field @ a[0].T + partner @ b[0].T)
            np.testing.assert_allclose(field, history[5 - s][2], atol=1.0e-12)
        empty = np.zeros_like(gas[None])
        hist = solve(plane, [empty], 6, 4, set(range(6)))
        for values in hist.values():
            np.testing.assert_allclose(values[..., : 3 * len(grid)], 0, atol=1e-14)


if __name__ == "__main__":
    check()
