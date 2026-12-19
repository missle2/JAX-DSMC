"""Physical-time, particle-weight and equivalence checks for wallscale."""

import sys
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from examples.mesh.cluster.scale_cases import CASES, N_ADJ, N_FD, STEPS
from examples.mesh.cluster.study import jobs
from scratch.fitgate.circle_reference import build, cut_rate_mask


def test_scale_matrix():
    for name, case in CASES.items():
        c = case.overrides()
        np.testing.assert_allclose(
            c["dt"]
            * np.array([c["warmup"] + c["steps"], c["steps"], c["window"], c["timing_band"]]),
            2.5e-5 * np.array([3100, case.horizon, 200, 10]),
        )
        assert case.particles * c["steps"] <= 1000
        for group, count in [("wallscale", 0 if case.archived else N_ADJ), ("wallscalefd", N_FD)]:
            ids = []
            for cmd in jobs(group).values():
                if f"--scale-case {name} " in cmd:
                    ids.extend(range(*map(int, cmd.split("--seeds ")[1].split())))
            assert ids == list(range(count))
        if case.archived:
            assert set(case.fd_steps) == {"bump_nose", "bump_side"}
        else:
            assert case.fd_steps == STEPS
    for tag, same_n, same_ppc in [
        ("s_grid", "s_dense", "s_sparse"),
        ("l_grid", "l_base", "l_thin"),
    ]:
        assert CASES[tag].particles == CASES[same_n].particles
        assert CASES[tag].ppc == CASES[same_ppc].ppc


def test_refined_grid_reference():
    cfg = {
        **CASES["s_grid"].overrides(),
        "acc": 0.0,
        "mach": 10.0,
        "case": "circle_long",
        "objective": "drag",
        "hit_map": True,
    }
    ref = build(cfg, "flight", cfg["dt"], 0.001)
    orig = build({**cfg, "grid_scale": 1}, "flight", cfg["dt"], 0.004)
    np.testing.assert_allclose(4 * ref.flight.factor, orig.flight.factor, atol=0)
    with pytest.raises(ValueError):
        build(cfg, "project", cfg["dt"], 0.001)
    grid = SimpleNamespace(
        lo=jnp.zeros(2), hi=jnp.ones(2), n=(4, 4), volume=jnp.array([0.0, 0.03, 0.0625])
    )
    np.testing.assert_array_equal(cut_rate_mask(grid), [False, True, False])


def test_forward_noise_and_joint_resampling(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scratch/fitgate"))
    import wallscale_report as rep  # noqa: PLC0415

    a = {k: [1.0, 2.0] for k in range(8)}
    j = {k: [k + 0.05 * 0.8, k - 0.05 * 0.8] for k in range(32)}
    aa, x, y = rep.bootstrap([a, j, j], 100)
    np.testing.assert_array_equal(x, y)
    fd, sd, gap, ratio, rms = rep.metrics(aa[:, :, 0], x, 0.05, 0.05)
    np.testing.assert_allclose(fd, 0.8)
    np.testing.assert_allclose(gap, 0.2)
    assert sd[0] == pytest.approx(np.std(range(32), ddof=1))
    np.testing.assert_allclose(ratio, 0.01 / sd)
    np.testing.assert_allclose(ratio, rms)
    np.testing.assert_allclose(rep.direction(np.array([3.0, 6.0]), np.array([1.0, 2.0])), [1, 3, 2])


def test_scale_jobs_to_report(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scratch/fitgate"))
    import reference_fd as fd  # noqa: PLC0415
    import reference_gate as gate  # noqa: PLC0415
    import wallscale_report as rep  # noqa: PLC0415

    monkeypatch.setattr(gate.shape, "VARIANTS", gate.shape.VARIANTS.copy())
    monkeypatch.setattr(gate.ensemble_backward, "configure", lambda *a: None)
    monkeypatch.setattr(gate.em, "knudsen_density", lambda cfg: 1.0)
    monkeypatch.setattr(gate.em, "forward", lambda: None)
    monkeypatch.setattr(
        gate.gates, "terms_row", lambda cfg, c, t, s: ({k: {"pathwise_v": 1.0} for k in t}, 0.0)
    )

    def capture(cfg, key, unused, parameter, n, band, fits, reference):
        assert fits == gate.AUDIT_BATCH and cfg["map_wall_partners"] and cfg["hit_map"]
        assert cfg["order_form"] == "wall" and band == 10.0
        parts = dict.fromkeys(fits, 1.0)
        return (
            parts,
            {"objective": 1.0, "stuck": 0},
            {
                "params": SimpleNamespace(dt=cfg["dt"], fnum=[0.001]),
                "static": SimpleNamespace(N=390000),
                "grid": SimpleNamespace(n=(120, 40)),
            },
        )

    monkeypatch.setattr(gate.em, "shape_terms", capture)

    def launch(group, driver):
        cmd = jobs(group)["s_grid_s0"].split()[1:]
        monkeypatch.setattr(sys, "argv", [*cmd, "--out", str(tmp_path)])
        driver.main()

    launch("wallscale", gate)
    state = object()

    def forward(cfg, control, value, key, capture, restart=None):
        if restart is None:
            fd.em._warm_up()
        else:
            assert restart is state
        assert not capture and cfg["grid_scale"] == 2
        offset = value - fd.em.nominal(cfg, control)
        return (
            None,
            None,
            None,
            None,
            float(fd.jax.random.key_data(key)[1]) + offset,
            {"params": SimpleNamespace(dt=1.0, fnum=[1.0]), "static": SimpleNamespace(D=2)},
        )

    monkeypatch.setattr(fd.em, "forward", forward)
    monkeypatch.setattr(fd.em, "_warm_up", lambda: (state,))
    monkeypatch.setattr(fd.em, "_check", lambda diag: None)
    monkeypatch.setattr(fd.em, "objective_value", lambda cfg, tally, dim, scale: tally)
    launch("wallscalefd", fd)
    a, f = rep.read_case(tmp_path, "s_grid")
    assert len(a) == 2 and len(f) == 6
    gaps = rep.report("s_grid", a, f, reps=50)
    for v in gaps.values():
        np.testing.assert_allclose(v, 0.0, atol=1e-9)
