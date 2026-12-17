"""Exercise the actual submission script without contacting Slurm."""

import csv
import json
import subprocess
import sys
from pathlib import Path

from examples.mesh.cluster.study import jobs
from scratch.fitgate import reference_report as report


def test_collision_validation_submission(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for name, body in {
        "sbatch": 'echo "$*" >> "$LOG"; echo 123',
        "squeue": 'echo "${QUEUED:-}"',
        "sinfo": "exit 1",
    }.items():
        exe = tmp_path / name
        exe.write_text("#!/bin/bash\n" + body + "\n")
        exe.chmod(0o755)
    log = tmp_path / "requests"
    env = {
        "PATH": f"{tmp_path}:/usr/bin:/bin",
        "PYTHON": sys.executable,
        "USER": "test",
        "LOG": str(log),
        "GPU_KIND": "rtx_48",
        "GRES_TYPE": "wrong",
        "PART": "wrong",
    }
    cmd = ["bash", "examples/mesh/cluster/submit_curc.sh", "wallref", "wallrate"]
    subprocess.run(cmd, env=env, cwd=root, check=True)
    requests = log.read_text().splitlines()
    assert len(requests) == 32
    for group, gb, count, script in [
        ("wallref", "2g.48gb", 16, "reference_gate.py"),
        ("wallrate", "1g.24gb", 128, "reference_fd.py"),
    ]:
        counts = {"c25_spec_m2": count}
        if group == "wallref":
            counts.update(
                c10_diff=16,
                c10_spec=8,
                c10_spec_M3_kn02=8,
                c10_spec_M032=8,
                c10_spec_h1000=4,
                c10_spec_dt2=4,
            )
        seeds = {gate: [] for gate in counts}
        for name, command in jobs(group).items():
            assert script in command
            assert ("--wall-slopes" in command) == (group == "wallref")
            a, b = map(int, command.split("--seeds ")[1].split()[:2])
            gate = command.split("--gate ")[1].split()[0]
            seeds[gate].extend(range(a, b))
            if gate == "c10_diff":
                assert name == f"adj_diff_s{a}"
                assert "--modes base flight edges mapped_flight --compare-plain" in command
            elif group == "wallref":
                assert "legacy edges flight mapped_flight" in command
            (row,) = [r for r in requests if f"--job-name={group}_{name} " in r]
            assert f"--export=ALL,CMD={command},GPU_KIND=rtx_{gb[3:5]}" in row
            assert f"--partition=artxpro6000 --gres=gpu:rtx_pro_6000_{gb}:1 " in row
        assert all(ids == list(range(counts[gate])) for gate, ids in seeds.items())
    subprocess.run(
        cmd,
        env={**env, "ONLY": "^(adj|fd)_fast_s0$", "QUEUED": "wallref_adj_fast_s0"},
        cwd=root,
        check=True,
    )
    rows = log.read_text().splitlines()
    assert len(rows) == 33 and "wallrate_fd_fast_s0 " in rows[-1]


def test_archived_comparison_uses_matched_ids_and_horizon(tmp_path, monkeypatch, capsys):

    # The archive carried membership as a diagnostic and fitted order separately.
    def control(delta):
        terms = {
            k: {"order": 2.0, "order_alt": 3.0, "membership": 100.0, "pathwise_x": delta}
            for k in report.FITS
        }
        for batch in report.SLOPE_BATCHES:
            for fit in batch:
                terms[fit] = dict(terms[report.FITS[1]], pathwise_v=delta)
        return {"volume": 0.5, "terms": terms}

    def save(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    out = tmp_path / "matched"
    out.mkdir()
    save(
        tmp_path / "c10_spec_h1000_hm_base_s0-2.jsonl",
        [{"seed": i, "objective": float(i), **control(0.0)} for i in range(2)],
    )
    save(
        tmp_path / "splitsw_c10_spec_h0.05_s0-2.jsonl",
        [
            {"seed": i, "parameter": "radius", "h": 0.05, "fd_L300": 40.0, "fd_L1000": 4.0}
            for i in range(2)
        ],
    )
    save(
        out / "reference_c10_spec_h1000_legacy-mapped_flight_s0-2.jsonl",
        [
            {
                "gate": "c10_spec_h1000",
                "seed": i,
                "mode": mode,
                "objective": float(i),
                "diffuse": False,
                "controls": {"radius": control(change)},
                "lambda_p9999": 1.0,
                "lambda_absmax": 2.0,
                "stuck": 0,
            }
            for i in range(2)
            for mode, change in [("legacy", 0.0), ("mapped_flight", 1.0 + 2 * i)]
        ],
    )
    monkeypatch.setattr(sys, "argv", ["reference_report.py", "--out", str(out)])
    report.main()
    data = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    current = {r["fit"]: r for r in data if r["mode"] == "mapped_flight"}
    slope = current["wf_guarded.minus_own"]
    assert float(slope["gap"]) == 2 and float(slope["gap_se"]) == 1
    assert int(slope["nfd"]) == 0
    # The change of the cubic-minus-cubicv difference, paired by seed.
    assert float(slope["legacy_delta"]) == 2 and float(slope["legacy_se"]) == 1
    guard = current["guard_effect"]
    assert float(guard["gap"]) == 0
    (r,) = [r for r in data if r["mode"] == "mapped_flight" and r["fit"] == report.FITS[2]]
    assert float(r["adj"]) == 4.5 and float(r["gap"]) == 0.5
    for label in ("legacy", "archive"):
        assert int(r[label + "_n"]) == 2
        assert float(r[label + "_delta"]) == 2.0
        assert float(r[label + "_se"]) == 1.0


def test_slope_replays_share_mode_weights_and_direction_controls(tmp_path, monkeypatch):
    # Run the gate and argument parser, replacing numerical solves with a
    # trace of their requests so the complete matrix is cheap to verify.
    import importlib  # noqa: PLC0415
    from types import SimpleNamespace  # noqa: PLC0415

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scratch/fitgate"))
    driver = importlib.import_module("reference_gate")
    monkeypatch.setattr(driver.shape, "VARIANTS", dict(driver.shape.VARIANTS))
    monkeypatch.setattr(driver.ensemble_backward, "configure", lambda *a: None)
    monkeypatch.setattr(driver.em, "forward", lambda: None)
    monkeypatch.setattr(driver, "build", lambda *a: None)
    monkeypatch.setattr(driver.em, "knudsen_density", lambda cfg: 1.0)
    monkeypatch.setattr(driver.shape, "next_move_weights", lambda w: w + 1)
    monkeypatch.setattr(
        driver.gates,
        "terms_row",
        lambda cfg, c, t, s: ({k: {"pathwise_x": v} for k, v in t.items()}, 0.0),
    )
    calls = []

    def replay(*, names, wall_tally_weight, **kw):
        calls[-1].append((names, wall_tally_weight))
        return dict.fromkeys(names, 1.0)

    def capture(cfg, key, unused, parameter, n, band, fits, reference):
        calls.append([])
        parts = driver.shape.gradient_variants(names=fits, tally_weight=7)
        params = SimpleNamespace(dt=cfg["dt"], fnum=[0.001 * cfg["fnum_scale"]])
        return parts, {"objective": 1.0}, {"params": params}

    monkeypatch.setattr(driver.shape, "gradient_variants", replay)
    monkeypatch.setattr(driver.em, "shape_terms", capture)
    for gate, baseline in (("c10_spec", "legacy"), ("c10_diff", "base")):
        calls.clear()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "gate",
                "--gate",
                gate,
                "--out",
                str(tmp_path),
                "--seeds",
                "0",
                "1",
                "--modes",
                baseline,
                "edges",
                "flight",
                "mapped_flight",
                "--wall-slopes",
            ],
        )
        driver.main()
        for mode, group, extra in zip(
            (baseline, "edges", "flight", "mapped_flight"), calls, (1, 1, 0, 2), strict=True
        ):
            assert group == [
                (names, 7 if mode == "legacy" else 8)
                for names in (report.FITS, *report.SLOPE_BATCHES[:extra])
            ]
