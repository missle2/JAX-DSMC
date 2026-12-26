"""Fast versions of ``examples/chem/gas_gates.py``: count-only reactions, the boxes, the inflow."""

import functools
import sys
from pathlib import Path

import numpy as np
import pytest
import test_chem_collide as box
import test_chem_rounds as both_steps

from jax_dsmc.chem import rounds
from jax_dsmc.chem.energy import ChemStatic

sys.path.insert(0, str(Path(__file__).parents[1] / "examples" / "chem"))

import gas_boxes as gb
import gas_gates


def test_count_only_reactions_change_nothing_but_the_tally(tmp_path):
    """``tally_only``: every class is counted, no species changes, and both steps agree."""
    t, rx = box.tables(tmp_path, scale=30.0)
    cfg = ChemStatic(vibrate="discrete", recomb_boost=1.0, spare_rows=40, tally_only=True)
    scan, wide, _ = both_steps.both(cfg, t, rx, [0.2] * 5, 100, *both_steps.DENSE, both_steps.SMALL)
    both_steps.compare(scan, wide)
    state = box.make(t, cfg, both_steps.CELLS, 100, 2000, both_steps.A_MAX, [0.2] * 5,
                     dt=both_steps.DENSE[0], fnum=both_steps.DENSE[1])[0]  # fmt: skip
    np.testing.assert_array_equal(np.asarray(scan[0].species), np.asarray(state.species))
    np.testing.assert_array_equal(np.asarray(scan[0].alive), np.asarray(state.alive))
    done = np.asarray(scan[2].chem["reactions"])
    kind = np.array(rx.kind)
    assert all(done[kind == k].sum() > 0 for k in "DER")


@pytest.mark.parametrize("temp, identical", [(8000.0, True), (60000.0, False)])
def test_channel_choices_agree_while_no_total_exceeds_one(tmp_path, temp, identical):
    t, rx = box.tables(tmp_path)
    out = []
    for choice in ("sparta", "normalised"):
        cfg = ChemStatic(vibrate="discrete", channel_choice=choice)
        case = box.make(t, cfg, 8, 100, 800, 200, [0.2] * 5, temp=temp)
        out.append(box.step(case, t, rx, cfg, temp=temp, capture=False)[2])
    above = int(out[0].chem["above_one"]) + int(out[1].chem["above_one"])
    same = float(out[0].decision_checksum) == float(out[1].decision_checksum)
    assert (above == 0) == identical
    assert same or not identical


def test_relaxation_box_moves_energy_into_rotation_and_conserves_it():
    chem = gb.species_of(("N2",), "n2.species", "n2.vss")
    b = gb.make_box(
        chem, ChemStatic(), npart=2000, fnum=3.5e7, nrho=7.07043e22, ncell=4, dt=1e-9,
        fraction=[1.0], temps=(10000.0, 100.0, 100.0), steps=40, every=10,
    )  # fmt: skip
    fn = gb.compiled(
        functools.partial(gb.box_run, box=b, lanes=rounds.DEFAULT_LANES, histogram=False)
    )
    run = gb.run_box(b, [0, 1], fn)[0]
    assert run["Np"].shape == (5,)
    assert run["c_Trot"][0] < 120.0
    assert run["c_Trot"][-1] > 500.0
    total = 1.5 * run["c_temp"] + run["t_rot_s"][:, 0]
    np.testing.assert_allclose(total, total[0], rtol=1e-10)


def test_inflow_of_each_species_matches_kinetic_theory():
    """Counts and internal energies of the entrants, within 4 standard errors of theory."""
    tube = gb.make_tube(0.1, 0.1)
    rows = gas_gates.flux_runs(tube, [0, 1, 2, 3], 300)
    theory = gas_gates.flux_theory(tube)
    assert set(theory) == set(rows[0])
    for name, value in theory.items():
        samples = np.array([row[name] for row in rows])
        error = samples.std(ddof=1) / np.sqrt(len(samples))
        assert abs(samples.mean() - value) < 4.0 * error + 1e-3 * value, name


def _stub(seeds, seen):
    seen.extend(seeds)
    return [{"a": s, "b": [s, s]} for s in seeds]


def test_store_keeps_finished_seeds(tmp_path):
    seen = []

    runner = functools.partial(_stub, seen=seen)
    path = tmp_path / "x.json"
    gas_gates.store(path, {"n": 1}, [0, 1, 2], 2, runner)
    out = gas_gates.store(path, {"n": 1}, [0, 1, 2, 3], 2, runner)
    assert seen.count(0) == 1 and list(out["a"]) == [0, 1, 2, 3]
    assert out["b"].shape == (4, 2)
