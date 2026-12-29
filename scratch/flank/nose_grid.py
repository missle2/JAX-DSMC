"""Fixed jump, no within-cell slope. Isolate radial mixing at a disk nose."""

import numpy as np
from return_markov import radial_basis, design
from return_transport import Transport


def false_change(h, shift):
    # Average a unit step across the upstream arc |angle| <= 0.3.
    # x=5-(3+d) cos(angle), face at x=2+shift*h.
    xi = (np.arange(2048) + 0.5) / 2048
    threshold = (3 - shift * h) / (3 + h * xi)
    mean = 1 - np.minimum(1, np.arccos(np.clip(threshold, -1, 1)) / 0.3)
    basis = radial_basis(h * xi, h)
    # Restore the fitted change over .01 cell on non-crossing trajectories.
    diff = np.diff(radial_basis(h * np.array([0, 0.01]), h), axis=0)[0]
    return [diff[:k] @ np.linalg.lstsq(basis[:, :k], mean, rcond=None)[0] for k in (4, 3)]


if __name__ == "__main__":
    x = np.array([[8.01, 5.0]])
    v = np.array([[2.0, 3.0, 4.0]])
    b = np.random.default_rng(5).normal(size=(1, 308, 2))
    for h in [0.5, 0.25, 0.125]:
        model = Transport(b, 0.001, 3, steps=2, cell_width=h)
        np.testing.assert_allclose(
            model(x, v, 1)[0, 2], (design(x, v, 3, h) @ b[0])[0, 1], atol=1e-12
        )
        for shift in [0, -0.5]:
            print(h, shift, np.round(false_change(h, shift), 6))
