"""Regression checks for the opt-in diffuse fit and early-time diagnostics."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_dsmc import ensemble_device as dev


@pytest.fixture
def focus(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scratch/fitgate"))
    import diffuse_order_replay as replay  # noqa: PLC0415
    import order_probe  # noqa: PLC0415
    import wallfocus_fd as fd  # noqa: PLC0415

    return replay, order_probe, fd


def test_order_dual_matches_current_fit(focus):
    replay, probe, _ = focus
    rng = np.random.default_rng(812)
    n = 64
    data = rng.normal(size=(n, 32, 5))
    data[:, :, 0] *= 0.015
    valid = np.arange(32) < (np.arange(n) % 33)[:, None]
    y = rng.normal(size=valid.shape)
    qx, qv = jnp.zeros((n, 2)), jnp.zeros((n, 3))
    args = [jnp.asarray(data[:, :, :2]), jnp.asarray(data[:, :, 2:]), jnp.asarray(valid)]
    direct = dev.field_query(*args, jnp.asarray(y), qx, qv, jnp.ones(5), 32)[0]
    values = jnp.stack([jnp.asarray(y), jnp.broadcast_to(jnp.arange(32), valid.shape)], 2)
    recorded = probe.instrument(*args, values, qx, qv, jnp.ones(5), 32, "quadratic_full")[0]
    np.testing.assert_allclose(recorded[:, 0], direct)
    a = replay.fit(data, valid)
    np.testing.assert_allclose((a[:, 0] * y).sum(1), direct, rtol=2e-5, atol=1e-6)
    np.testing.assert_allclose(
        a.sum(2), np.broadcast_to(valid.any(1)[:, None], a.shape[:2]), atol=1e-6
    )
    assert not np.any(a * ~valid[:, None])
    for cap, guarded in zip((1, 2), replay.kinetic_weights(data, valid, a), strict=True):
        np.testing.assert_allclose(guarded.sum(1), valid.any(1), atol=1e-6)
        assert np.linalg.norm(guarded, axis=1).max() <= cap + 1e-7
        ok = np.linalg.norm(a[:, 0], axis=1) <= cap
        np.testing.assert_array_equal(guarded[ok], a[ok, 0])
    for i, cap in enumerate(replay.CAPS):
        assert np.linalg.norm(a[:, 3 + i], axis=1).max() <= cap + 1e-7
        ok = np.linalg.norm(a[:, 0], axis=1) <= cap
        np.testing.assert_array_equal(a[ok, 3 + i], a[ok, 0])


@pytest.mark.parametrize("control", ["radius", "mode2"])
def test_pulse_components(focus, control):
    _, _, fd = focus

    # Differentiate the intersection and reflection independently.
    def ray(e):
        theta = jnp.array([2.7, 2.0, 3.5])
        v = jnp.array([[2.0, -0.3], [2.0, -0.7], [2.0, 0.4]])
        x0 = 3 * jnp.stack([jnp.cos(theta), jnp.sin(theta)], 1) - 0.3 * v

        def phi(x):
            g = jnp.cos(2 * jnp.arctan2(x[1], x[0])) if control == "mode2" else 1.0
            return jnp.linalg.norm(x) - 3 - e * g

        t = 0.3 * jnp.ones(len(v))
        for _ in range(3):
            x = x0 + t[:, None] * v
            grad = jax.vmap(jax.grad(phi))(x)
            t -= jax.vmap(phi)(x) / (grad * v).sum(1)
        n = grad / jnp.linalg.norm(grad, axis=1)[:, None]
        b = v - 2 * (v * n).sum(1, keepdims=True) * n
        end = 5 + x + b * (0.4 - t[:, None])
        return end, jnp.pad(v, ((0, 0), (0, 1))), jnp.pad(b, ((0, 0), (0, 1)))

    (x, v, b), (dx, _, db) = jax.jvp(ray, (0.0,), (1.0,))
    h = 1e-6
    mask = jnp.ones(len(x), bool)
    for fn, truth in [
        (lambda e: fd.shifted(x, v, b, mask, 0.4, e, control), dx),
        (lambda e: fd.turned(v, b, mask, e, control), db),
    ]:
        np.testing.assert_allclose((fn(h) - fn(-h)) / (2 * h), truth, atol=2e-8)
    plus, minus = [fd.shifted(x, v, b, mask, 0.4, e, control) for e in (0.2, -0.2)]
    assert np.min(np.linalg.norm(np.stack([plus, minus]) - 5.0, axis=-1)) >= 3.0
    np.testing.assert_allclose((plus - minus) / 0.4, dx, atol=2e-8)
    rel = x - 5
    np.testing.assert_allclose(
        fd.flank(x, [5.0, 5.0], "mode2"), -2 * rel[:, 1] ** 2 / (rel**2).sum(1)
    )


def test_trace_preserves_order_jump(focus, monkeypatch, tmp_path):
    from types import SimpleNamespace  # noqa: PLC0415

    from jax_dsmc.state import GridSpec  # noqa: PLC0415

    _, probe, _ = focus
    monkeypatch.setattr(probe.shape, "as_split", lambda x: x)
    monkeypatch.setattr(probe, "RECORDS", [])
    grid = GridSpec(lo=jnp.array([1.5, 5.0]), hi=jnp.array([2.0, 5.5]), n=(1, 1))
    rng = np.random.default_rng(88)
    x = jnp.asarray(rng.uniform([1.5, 5], [2, 5.5], (48, 2)))
    v = jnp.asarray(rng.normal(size=(48, 3)))
    live = jnp.ones(48, bool)
    n = jnp.tile(jnp.array([-1.0, 0.0, 0.0]), (1, 48, 1))
    head = SimpleNamespace(
        face=jnp.where(jnp.arange(48)[None] < 2, 4, -1), normal=n, v_in=-n, v_out=n, x_hit=x[None]
    )
    events = SimpleNamespace(slot=jnp.arange(4), head=head)
    rec = SimpleNamespace(x=x, v=v, alive=live)

    def call(fn, y):
        return fn(events, live, rec, y, grid, 48, jnp.ones(5), 4)

    y = jnp.asarray(rng.normal(size=48))
    expected = call(probe.shape.order_jump, y)
    actual = jax.jit(lambda z: call(probe.observe, z))(y)
    np.testing.assert_allclose(actual, expected, atol=1e-9)
    path = tmp_path / "s0.npz"
    records = probe.RECORDS.copy()
    probe.finish(path, {"dt": 0.1, "grazing": 0.01, "steps": 1}, [0.0, 0.0])
    with np.load(path) as data:
        assert data["gain"].shape == (2, 2)
        assert data["part"].shape == (2, 2, 13)
        probe.RECORDS.extend(records)
        summary = probe.finish(None, {"dt": 0.1, "grazing": 0.01, "steps": 1}, [0.0] * 5)
        from signed_order import summarize  # noqa: PLC0415

        check = summarize(data["n"], data["part"][:, :, [0, 7, 12]], [0.0] * 5)
        for name in ("direct1", "kinetic2"):
            np.testing.assert_allclose(
                list(summary["shifts"][name].values()),
                list(check["shifts"][name].values()),
                atol=1e-10,
            )
        np.testing.assert_allclose(
            (data["part"][:, 0, 0] - data["part"][:, 1, 0]) / 10, expected[:2], atol=1e-8
        )


def test_signed_conventions_and_interaction(focus):
    from signed_report import interaction, signed  # noqa: PLC0415

    # J(x)=7+3x+2x², J(+/-0.5)=9 and 6.
    np.testing.assert_allclose(signed(7, (9, 6), 0.5), [3, 4, 2])
    f = {"early_0.05": 2, "late_0.05": -3, "both_0.05": -1}
    assert interaction({"fd": f}, 0.05) == 0
    f["both_0.05"] += 0.125
    assert interaction({"fd": f}, 0.05) == 0.125


def test_signed_spread_preserves_shared_ids(focus):
    from diffuse_signed import spread  # noqa: PLC0415

    # Different directions can have arbitrarily different means. Each
    # solver has identical seed noise within each direction here.
    a = np.arange(16).reshape(8, 2)
    f = np.broadcast_to(a[:, :, None, None], (8, 2, 2, 3)).copy()
    f[:, 0, 1, 2] += 3
    np.testing.assert_allclose(spread(a, f, range(8), reps=100), [3, 3])


def test_segment_boundary_can_change_cpu_collision_partner(focus, monkeypatch):
    """The same integer pair draw addresses different slots after dropping sort carry."""
    from jax_dsmc import sort  # noqa: PLC0415
    from jax_dsmc.state import SortCarry  # noqa: PLC0415

    # Slot zero just moved into a cell whose other members stayed.
    initial = jnp.array([1] + [0] * 15, dtype=jnp.int32)
    now = jnp.zeros_like(initial)
    order, key = sort.stable_cell_order(initial, 3)
    monkeypatch.setattr(sort, "num_cells", lambda grid: 2)
    monkeypatch.setattr(sort, "table_cells", lambda state, grid: now)
    _, continuous = sort.update_table(None, None, SortCarry(order=order, key=key))
    restart = sort.initial_carry(None, None)
    np.testing.assert_array_equal(continuous.key, restart.key)
    np.testing.assert_array_equal(continuous.order[:2], [1, 2])
    np.testing.assert_array_equal(restart.order[:2], [0, 1])


def test_five_point_and_one_sided_ladder(focus):
    from fd_study import richardson, signed  # noqa: PLC0415

    def objective(x):
        return 2 + 4 * x - 3 * x**2 + 7 * x**3 - x**4

    widths = np.array([0.1, 0.05, 0.025, 0.0125])
    c, f, b = signed(objective(0), (objective(widths), objective(-widths)), widths)
    np.testing.assert_allclose(c, (f + b) / 2)
    np.testing.assert_allclose(richardson(c), 4, atol=1e-12)
    np.testing.assert_allclose(f - b, -6 * widths - 2 * widths**3)


def test_signed_driver_plot_inputs(focus, monkeypatch, tmp_path):
    import fd_study as study  # noqa: PLC0415

    gate = "c10_spec_h1000"
    data = []
    for i in range(512, 516):
        row = {"gate": gate, "seed": i, "objective": 0.0, "endpoints": {}, "fd": {}}
        for c in study.FULL:
            for h in (0.1, 0.05, 0.025, 0.0125):
                row["endpoints"][f"{c}_{h}"] = [h * i, -h * i]
                row["fd"][f"{c}_{h}"] = i
        data.append(row)
    monkeypatch.setattr(
        study, "rows", lambda folder, pattern, smoke: data if gate in pattern else []
    )
    monkeypatch.setattr(
        study, "study_replay", lambda g, data: (list(range(8)), {"raw": np.ones((8, 5))})
    )
    plots = []
    monkeypatch.setattr(study, "plot", lambda panels, title, path: plots.append(panels))
    study.ladder(tmp_path)
    assert len(plots) == 1
    controls = plots[0][0][1]
    assert len(controls) == 5
    assert controls[0][2].shape == (4, 4, 3)


def test_signed_study_fresh_keys(focus, monkeypatch, tmp_path):
    import json  # noqa: PLC0415

    import wallnext_checks as checks  # noqa: PLC0415
    from signed_order import CONTROLS, study_replay  # noqa: PLC0415

    monkeypatch.setattr(checks, "root", tmp_path)
    folder = tmp_path / "signed_adj" / "matched_plane"
    folder.mkdir(parents=True)
    path = folder / "reference_c10_diff_M3_kn02_slopes_transfer_order_mapped_flight_s512-514.jsonl"
    data = []
    for i in (513, 512):
        data.append(
            {
                "seed": i,
                "gate": "c10_diff_M3_kn02",
                "objective": 0.0,
                "stuck": 0,
                "mode": "mapped_flight",
                "diffuse": True,
                "steps": 300,
                "seed_start": 32,
                "controls": {
                    key: {"volume": 1.0, "terms": {checks.fit: {"order_alt": i, "order": -1}}}
                    for key in CONTROLS
                },
                "order_summary": {
                    "projection_error": dict.fromkeys(CONTROLS, 0.0),
                    "shifts": {
                        "direct1": dict.fromkeys(CONTROLS, 1.0),
                        "kinetic2": dict.fromkeys(CONTROLS, -1.0),
                    },
                },
            }
        )
    path.write_text("".join(json.dumps(r) + "\n" for r in data))
    ids, v = study_replay("c10_diff_M3_kn02", data)
    assert ids == [512, 513]
    np.testing.assert_array_equal(v["direct1"][:, 0], [514, 515])
    np.testing.assert_array_equal(v["kinetic2"][:, 0], [512, 513])
