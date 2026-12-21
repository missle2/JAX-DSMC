"""Check position probes without requiring cluster output or archived particles."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scratch/fitgate"))


@pytest.mark.parametrize("skew", [0.0, 0.8, -0.65])
def test_endpoint_sum_and_order_jump(skew):
    from flight_phase import flight  # noqa: PLC0415

    for velocity in ((1.0, 0.5), (0.5, -1.2)):
        a = flight(0.4, velocity=velocity, incoming_rate=0.3, amplitude=-1.1, skew=skew)
        assert a["exact"] == pytest.approx(a["fd"], abs=1e-8)
        assert a["corrected"] == pytest.approx(a["fd"], abs=1e-8)
        if not skew:
            assert a["wall"] == pytest.approx(a["fd"], abs=1e-8)
        else:
            assert abs(a["wall"] - a["fd"]) > 0.001


def test_endpoint_projection_orders():
    from flight_phase import flight  # noqa: PLC0415

    a, b = flight(0.1), flight(0.05)
    for key, factor in (("slot", 2), ("first", 4)):
        assert (a[key] - a["fd"]) / (b[key] - b["fd"]) == pytest.approx(factor, rel=0.05)


def test_mixed_position_derivative():
    from position_fields import manufactured  # noqa: PLC0415

    fd, m = manufactured()
    assert fd == pytest.approx(-np.sqrt(8))
    # At 80 points the 56-column basis misses the 1.5 support floor.
    assert abs(m[80][:, 3].mean() - fd) > 1
    # At 320 points isolate the slope guard from the value and support guards.
    assert abs(m[320][:, 0].mean() - fd) > 1
    np.testing.assert_allclose(m[320][:, 1:], fd, atol=1e-4)


def test_markov_hazard_is_not_a_spatial_decay_rate():
    from discrete_source import absorption  # noqa: PLC0415

    errors = []
    for rates, amounts in [([1], [1]), ([4], [1]), ([1, 4], [1, -0.25])]:
        a = absorption(0.1, 2.0, rates, amounts)
        assert a["continuous_identity"] == pytest.approx(a["continuous"])
        assert a["exact"] == pytest.approx(a["fd"], abs=1e-8)
        errors.append(a["hazard"] - a["fd"])
    assert errors[0] < 0 < errors[1]
    assert abs(errors[2]) > abs(a["slot"] - a["fd"])


@pytest.mark.parametrize("p", [0.005, 0.025, 0.05, 0.15])
def test_post_stage_sum(p):
    from discrete_source import staged  # noqa: PLC0415

    a = staged(4, p)
    assert a["fixed"] == pytest.approx(a["exact"])
    assert a["slot"] == pytest.approx(-8 * p * (1 - 2 * p) ** 4)
    assert abs(a["slot"]) < abs(a["exact"])


def test_wall_switch():
    from discrete_source import wall_switch  # noqa: PLC0415

    a, b = wall_switch(0.05), wall_switch(0.025)
    for r in (a, b):
        assert r["fd"] == pytest.approx(r["discrete"], abs=1e-8)
        assert r["slot"] > r["fd"] > r["generator_after"]
    for key, ratio in [("slot", 2.0), ("trapezoid", 4.0)]:
        assert ((a[key] - a["fd"]) / (b[key] - b["fd"])) == pytest.approx(ratio, rel=0.05)


@pytest.mark.parametrize("gate", ["c10_diff_M3_kn02", "c10_hot_m2"])
def test_local_time_scaling(gate):
    from local_transport import config  # noqa: PLC0415

    a, b = [config(gate, factor, 8.0, 80)[0] for factor in [1.0, 0.5]]
    for k in ["warmup", "steps", "window", "timing_band"]:
        assert a[k] * a["dt"] == pytest.approx(b[k] * b["dt"])
    assert a["fnum_scale"] == b["fnum_scale"]
    assert a["hit_map"] and a["map_wall_partners"] and a["circle_hit_map"]


def test_direct_reconstruction():
    from local_transport import direct  # noqa: PLC0415

    a = np.zeros((3, 2 + 7 * 32))
    a[:, 1] = [0, 4, 32]
    d = a[:, 2:].reshape(3, 32, 7)
    d[:, :, :5] = np.random.default_rng(13).normal(size=(3, 32, 5))
    d[:, :, 5] = 3.0
    np.testing.assert_allclose(direct(a), [0, 3, 3], atol=1e-10)
