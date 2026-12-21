"""Subsonic finite-time comparisons."""

from pathlib import Path

import numpy as np
import pytest

from scratch.fitgate import switch_layer as layer


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scratch/fitgate"))
    import switch_report  # noqa: PLC0415

    return switch_report


def test_displaced_layer(study):
    # Numerical first moment, no closed form for the integrand used by the quadrature.
    x = np.linspace(-0.5, 0.5, 10001)

    def response(a, b):
        def bell(s):
            return np.exp(-0.5 * ((x - s) / 0.025) ** 2)

        return np.sum(x * bell(a) * bell(b)) / np.sum(bell(0) ** 2)

    h = 0.05
    for a, b in [(h, 0), (0, h), (h, h), (h, -h)]:
        np.testing.assert_allclose(response(a, b), study.overlap(a, b, 0.025), atol=1e-12)
    result = study.derive(
        response(h, 0) / h, response(0, h) / h, response(h, h) / h, response(h, -h) / h, 0, 0
    )
    assert result["interaction"] > 0.6
    assert result["late"] < 0.2
    for k in ["early", "late"]:
        np.testing.assert_allclose(result["corner_" + k], 0.5)


def test_mirror_extension_and_additivity(study):
    for h in [0.05, 0.025, 0.001]:

        def q(s):
            return study.strip(s, 0.025)

        mirror = study.strip(h, 0.025, True)
        late = (q(h) - q(-h)) / (2 * h)
        early = (q(-h) - q(h)) / (2 * h)
        np.testing.assert_allclose(2 * late - (mirror - q(-h)) / (2 * h), 1.0)
        assert early + late == 0.0


def test_collision_switch(study):
    d = 0.06
    for h in [0.05, 0.025]:

        def y(a, b):
            return study.pair_loss(a, b, d)

        e = (y(h, 0) - y(-h, 0)) / (2 * h)
        l = (y(0, h) - y(0, -h)) / (2 * h)
        b = (y(h, h) - y(-h, -h)) / (2 * h)
        np.testing.assert_allclose(
            [e, l, b, b - e - l], [2, -d * d / (d * d - h * h), 1, h * h / (d * d - h * h)]
        )


def test_time_contrasts(study):
    r = {"blocks": {}, "objective": 0.0, "nominal": [0.0, 0.0, 0.0]}
    h = 0.05
    for d in [h, -h]:
        for label, value in [
            ("early", 2.0),
            ("late", 5.0),
            ("both", 7.0),
            ("opposite", -3.0),
            ("mirror_early", 2.0),
            ("mirror_late", 5.0),
        ]:
            r["blocks"][f"{label}_{d}"] = [0.0, 0.0, value * d]
    res = study.estimates(r, h)
    np.testing.assert_allclose(
        [
            res[k]
            for k in (
                "corner_early",
                "corner_late",
                "contrast_check",
                "interaction",
                "mirror_shift_early",
            )
        ],
        [2, 5, 0, 0, 0],
        atol=1.0e-12,
    )
    assert study.estimates(r, h, 0)["late"] == 0
    assert study.estimates(r, h, 2)["late"] == 10


@pytest.mark.parametrize("mirror", [False, True])
def test_specular_switch_free_flight(mirror):

    for a, b in [(0.05, 0), (0, 0.05), (-0.05, 0.05), (0.05, -0.05)]:
        length, mean = layer.cells(a, b, mirror=mirror)
        np.testing.assert_allclose([length.sum(), mean.sum()], [2.514 - b, 2.514 - a])
        assert np.all(mean >= 0)
        assert np.all(mean[length == 0] == 0)
    np.testing.assert_allclose(
        layer.evaluate(1.0e-4, mirror=mirror), [2, -1, 1, 0, -1], atol=5.0e-5
    )
    assert layer.evaluate(0.05, first=0.014, mirror=mirror)[3] < 0
    assert layer.evaluate(0.05, first=0.25, mirror=mirror)[3] > 0


def test_two_width_report(study):
    records = []
    for v in [1.0, 2.0, 3.0, 4.0]:
        r = {"blocks": {}, "objective": 0.0, "nominal": [0.0, 0.0, 0.0]}
        for d in [0.05, -0.05, 0.025, -0.025]:
            for k, c in zip(
                ("early", "late", "both", "opposite", "mirror_early", "mirror_late"),
                (1, 2, 3, -1, 1, 2),
                strict=True,
            ):
                r["blocks"][f"{k}_{d}"] = [0, 0, v * c * d]
        records.append(r)
    x = np.array([1.0, 2.0])
    rows = study.analyse(records, study.reference(x, 2 * x), [0.05, 0.025], paired=True)
    for r in rows:
        if r["metric"] == "late":
            assert r["fd"] == pytest.approx(5.0)
            assert r["overlap_se"] == pytest.approx(np.sqrt(0.5))
        if r["metric"] in ("contrast_check", "mirror_shift_interaction"):
            assert abs(r["fd"]) < 1e-12
