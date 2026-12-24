"""The forward cell-rate test's patterns (scratch/fitgate/cell_rate.py)."""

import sys

import numpy as np
import pytest

sys.path.insert(0, "scratch/fitgate")
import cell_rate as K
import split_fd


@pytest.fixture(scope="module")
def disk():
    cfg, *_ = K.V.reference_config("c10_hot_m2")
    return K.EM.build(cfg, "radius", 3.0, 1)[:2]


def test_radius_pattern_is_the_adjoints_volume_derivative(disk):
    r, lost = K.patterns(*disk)
    cfg, *_ = K.V.reference_config("c10_hot_m2")
    _, full = split_fd.volume_pattern(cfg, "radius", 3.0, geometry=disk)
    np.testing.assert_allclose(r["radius"], np.clip(full, -K.RMAX, K.RMAX), atol=1e-10)
    assert 0 < lost["radius"] < 0.6


def test_rates_scale_linearly_and_empty_cells_stay_empty(disk):
    grid = disk[0]
    r, _ = K.patterns(*disk)
    v = np.asarray(grid.volume)
    for name in K.PATTERNS:
        h = K.AMP[name] / np.abs(r[name]).max()
        new = np.asarray(K.scaled(grid, r[name], h).volume)
        assert np.all(new[v == 0] == 0) and np.all(r[name][v == 0] == 0)
        np.testing.assert_allclose((v / new)[v > 0], (1 - h * r[name])[v > 0])
    assert np.all(r["near_side"] <= 0)  # +h collides more
