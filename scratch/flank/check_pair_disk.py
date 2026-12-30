"""Test free motion and the telescoping drag identity on a circular boundary."""

import numpy as np
from pair_disk import Disk
from pair_window import solve, projection


def check():
    d = np.array([0.0, 0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
    P = projection(d, 0.5, True)
    np.testing.assert_allclose(P @ P, P, atol=1e-15)
    np.testing.assert_allclose(P @ np.ones_like(d), 1)
    np.testing.assert_allclose(P[0], [0.02, 0.10, 0.28, 0.6, 0, 0, 0, 0])
    grid = np.linspace(0, 4, 9)
    angles = (np.arange(16) + 0.5) * np.pi / 8
    for acc in (0.0, 0.5, 1.0):
        for harmonic in (False, True):
            disk = Disk(grid, 3, np.linspace(0, 3, 31), 0.1, 0.4, acc, angles, harmonic=harmonic)
            vx = np.cos(angles)[:, None] * disk.vn - np.sin(angles)[:, None] * disk.vt
            field = np.broadcast_to(vx[:, None, :], (16, 31, len(disk.vn)))
            interior = np.s_[:, :20]
            np.testing.assert_allclose(
                disk.move(np.ones_like(field), False)[interior], 1, atol=2e-14, rtol=0
            )
            error = np.max(abs((disk.move(field, True) - field)[interior]))
            print(acc, harmonic, error)
            if harmonic:
                assert error < 1e-12
                theta = np.linspace(-np.pi, np.pi, 129)
                x = 5 + 3.1 * np.stack([np.cos(theta), np.sin(theta)], -1)
                vel = np.broadcast_to([1.0, 1.5, 0.6], (len(x), 3))
                np.testing.assert_allclose(disk.sample(field[None], x, vel), 1, atol=1e-13, rtol=0)
                # Elastic reflection conserves total energy. Diffuse reflection
                # has expected squared speed 4 sigma^2, independent of incidence.
                energy = np.broadcast_to(disk.vn**2 + disk.vt**2, field.shape)
                expected = np.where(
                    disk.crossing.reshape(field.shape[1:]),
                    (1 - acc) * energy + acc * 4 * 0.4**2,
                    energy,
                )
                np.testing.assert_allclose(
                    disk.move(energy, False)[interior], expected[interior], atol=1e-12, rtol=0
                )
            # Check hit flags directly by minimizing distance to the disk
            # over the closed segment, independent of the intersection root.
            radius = disk.d[:, None] + 3
            u, t = disk.vn, disk.vt
            tau = np.clip(-radius * u / np.maximum(u * u + t * t, 1e-30), 0, disk.dt)
            distance = np.hypot(radius + tau * u, tau * t)
            certain = np.abs(distance - 3) > 1e-12
            np.testing.assert_array_equal(
                disk.crossing.reshape(distance.shape)[certain], distance[certain] < 3
            )
            if harmonic:
                gas = np.zeros((len(angles), 1, 4))
                values = solve(disk, [gas], 8, 6, {0})[7]
                np.testing.assert_allclose(values[..., disk.vn >= 0], 0, atol=1e-12)


if __name__ == "__main__":
    check()
