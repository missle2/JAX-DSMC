"""Cell selection and signed feedback for the experimental diffuse source."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from examples import ensemble_mesh as em
from jax_dsmc import shape
from jax_dsmc.boundary import WallParams
from jax_dsmc.sampling import thermal_speed
from jax_dsmc.state import GridSpec
from scratch.fitgate.nose_strip import strip


def test_origin_partners():
    ids = jnp.arange(10).reshape(2, 5)
    count = jnp.array([5, 3])
    c = jnp.array([0, 1, 1])
    rank = jnp.array([2, 0, 0])
    other = jnp.array([False, False, True])
    key = jax.random.key(17)
    actual = shape._partner_ids(ids, c, count, rank, other, key, 1000).reshape(3, -1)
    assert set(np.asarray(actual[2])) == {5, 6, 7}
    assert set(np.asarray(actual[1])) == {6, 7}
    assert set(np.asarray(actual[0])) == {0, 1, 3, 4}
    # Reproduce the original partner draw, including the old RNG stream.
    cnt = count[c, None]
    u = jax.random.randint(key, (3, 1000), 0, cnt - 1)
    expected = ids[c[:, None], (rank[:, None] + 1 + u) % cnt]
    np.testing.assert_array_equal(actual[:2], expected[:2])


def test_strip_increment():
    for sign in (-1.0, 1.0):
        for width in (0.25, 0.75, 1.0, 1.5):
            fd, _, slot = strip(2.0, 1.0, 1.0, width, sign)
            paired = slot - 1.5 * max(0, 1 - width) * sign
            np.testing.assert_allclose(paired, fd, atol=1.0e-8)


def test_guard_on_disk():

    cfg = {
        **em.default_config(),
        "case": "circle_long",
        "body": "levelset",
        "levelset_h": 0.0625,
        "levelset_samples": 16,
        "boundary": "free",
        "acc": 1.0,
        "t_wall": 273.15,
    }
    grid, _, sp, *_ = em.build(cfg, "radius", 3.0, 300)
    for mach, temp in [(3, 273.15), (10, 1000.0), (10, 273.15), (25, 273.15)]:
        s = thermal_speed(temp, sp.mass[0]) * 2.5e-4 / mach
        w = np.asarray(shape.departure_weight(grid.volume, 0.5, grid.transverse, s))
        assert np.all((0 <= w) & (w <= 1))
        if mach == 3 or temp > 300:
            assert (w > 0).sum() == 8
            assert np.all(w[[489, 490]] > 0)
        else:
            assert not np.any(w)


def test_virtual_source_uses_the_departure_cell(monkeypatch):
    # Slot zero left the sliver and joined slot one. Slot two stayed in it.
    grid = GridSpec(
        lo=jnp.zeros(2), hi=jnp.array([2.0, 1.0]), n=(2, 1), volume=jnp.array([1.0, 0.01])
    )
    x = jnp.array([[0.99, 0.5], [0.95, 0.5], [1.005, 0.5], [1.008, 0.5]])
    n = jnp.tile(jnp.array([-1.0, 0.0, 0.0]), (4, 1))
    rec = SimpleNamespace(x=x, v=n, alive=jnp.ones(4, bool))
    h = SimpleNamespace(
        face=jnp.array([[4, -1, 4, -1]]),
        normal=n[None],
        x_hit=x.at[0, 0].set(1.005)[None],
        v_out=n[None],
    )
    events = shape.SplitEvents(h, SimpleNamespace(face=jnp.full((1, 4), -1)), jnp.arange(4))
    setup = {
        "map": {
            "grid": grid,
            "mass": 6.63e-26,
            "dt": 1.0e-4,
            "wall": WallParams.uniform(2, 273.15, acc=1.0, n_models=1),
        },
        "wall_hit_dist": jnp.zeros(4),
    }
    ids, _, cells, ranks, counts = shape.ensemble_device.cell_nodes(x, rec.alive, grid, 4)
    table = ids, cells, ranks, counts
    monkeypatch.setattr(
        shape, "_step_field", lambda *args: (None, None, n, table, jnp.array([2.0, 3.0]))
    )
    monkeypatch.setattr(
        shape.ensemble_device, "mapped_query", lambda field, cell, *a: jnp.zeros(len(cell))
    )

    # A manufactured kernel returns the rate times the partner's x coordinate.
    def increment(v, key, *, partner, weight, **kw):
        return weight * partner[0][:, 0].reshape(4, -1).mean(1)

    monkeypatch.setattr(shape, "_wall_increment", increment)

    def probe(name):
        return shape.order_jump_wall(
            events,
            rec.alive,
            rec,
            None,
            setup,
            None,
            32,
            None,
            jnp.zeros((5, 3)),
            jax.random.key(123),
            probe=name,
        )

    source, gate, mask = probe("impact")
    assert 3.01 < source[0] < 3.03
    np.testing.assert_array_equal(mask, [1, 0, 0, 0])
    np.testing.assert_array_equal(gate, mask)
    np.testing.assert_allclose(probe("endpoint")[0], [1.9, 0.0, 0.0, 0.0])
    local, thin, stay = probe("impact_all")
    np.testing.assert_array_equal(thin, [1, 0, 1, 0])
    np.testing.assert_array_equal(stay, [0, 0, 1, 0])
    np.testing.assert_array_equal(shape.arrival_gate(events, rec.alive, rec, setup), thin)
    np.testing.assert_allclose(local[0], source[0])
    np.testing.assert_allclose(local[2], 3 * x[3, 0])
    setup["map"]["wall"] = WallParams.uniform(2, 273.15, acc=0.0, n_models=1)
    np.testing.assert_array_equal(probe("impact")[2], 0)


def test_fresh_and_pooled_reports(tmp_path, monkeypatch):
    # Small artificial histories isolate the seed pairing, direct1 and FD sign.
    import json  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scratch/fitgate"))
    import departure_report as report  # noqa: PLC0415

    gate = "c10_hot_m2"
    monkeypatch.setitem(report.CASES, gate, (2, 4, 2))

    def write(folder, stem, values):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / stem).write_text("".join(json.dumps(r) + "\n" for r in values))

    fresh = tmp_path / "departure"

    def adj(i):
        terms = {
            k: {"pathwise_x": i + (k != report.fit), "order_alt": 2.0, "order": -90.0}
            for k in report.NAMES
        }
        return {
            "gate": gate,
            "stuck": 0,
            "seed": i,
            "seed_start": 32,
            "diffuse": True,
            "controls": {c: {"terms": terms, "volume": 1.0} for c in report.CONTROLS},
            "order_summary": {"shifts": {"direct1": dict.fromkeys(report.CONTROLS, -1.0)}},
        }

    write(
        fresh / "signed_adj" / "matched_plane",
        f"reference_{gate}_mapped_flight_s1024-1026.jsonl",
        [adj(1024), adj(1025)],
    )
    for folder, start, count in [(tmp_path, 512, 2), (fresh, 1024, 4)]:

        def fd(i):
            y = 1000 + i / 2
            values = {f"{c}_{h}": h for c in report.CONTROLS for h in [0.05, 0.025]}
            return {
                "gate": gate,
                "seed": i,
                "seed_start": 32,
                "fd": dict.fromkeys(values, y),
                "endpoints": {k: [y * h, -y * h] for k, h in values.items()},
            }

        write(
            folder / "matched",
            f"reffd_{gate}_shape_ladder_s{start}-{start + count}.jsonl",
            [fd(i) for i in range(start, start + count)],
        )
    rows = list(report.read(tmp_path, gate, False))
    assert len(rows) == 64
    assert {r["source"]: r["fd_n"] for r in rows} == {"new": 4, "pooled": 6, "old": 2}
    for r in rows:
        change = float(r["variant"] != report.fit)
        assert r["shift"] == change and r["shift_se"] == 0.0
        assert r["adj"] == 1026.5 + change
