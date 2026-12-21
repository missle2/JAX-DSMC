"""Exercise the actual submission script without contacting Slurm."""

import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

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

    subprocess.run([*cmd[:2], "wallplane", "wallprobe"], env=env, cwd=root, check=True)
    _check_wall_requests(log.read_text().splitlines()[33:])
    subprocess.run([*cmd[:2], "wallnext", "wallnextfd"], env=env, cwd=root, check=True)
    _check_next_requests(log.read_text().splitlines()[81:])
    _check_focus_and_scale(log, cmd, env, root)


def _check_focus_and_scale(log, cmd, env, root):
    start = len(log.read_text().splitlines())
    subprocess.run([*cmd[:2], "wallfocus", "wallfocusfd"], env=env, cwd=root, check=True)
    focused = log.read_text().splitlines()[start:]
    assert len(focused) == 84
    for group, gb, total in (("wallfocus", "2g.48gb", 24), ("wallfocusfd", "1g.24gb", 672)):
        count = 0
        for name, command in jobs(group).items():
            (request,) = [r for r in focused if f"--job-name={group}_{name} " in r]
            assert f"--gres=gpu:rtx_pro_6000_{gb}:1 " in request
            assert ("--order-probe" in command) == (group == "wallfocus")
            a, b = map(int, command.split("--seeds ")[1].split())
            count += b - a
        assert count == total

    start = len(log.read_text().splitlines())
    subprocess.run([*cmd[:2], "wallscale", "wallscalefd"], env=env, cwd=root, check=True)
    scale = log.read_text().splitlines()[start:]
    assert len(scale) == 80
    for group, gb, count in [("wallscale", "2g.48gb", 36), ("wallscalefd", "1g.24gb", 44)]:
        assert len(jobs(group)) == count
        for name, command in jobs(group).items():
            (request,) = [r for r in scale if f"--job-name={group}_{name} " in r]
            assert f"--gres=gpu:rtx_pro_6000_{gb}:1 " in request
            assert f"CMD={command}," in request

    start = len(log.read_text().splitlines())
    subprocess.run([*cmd[:2], "wallsignedfd", "wallpulsefd"], env=env, cwd=root, check=True)
    batch = log.read_text().splitlines()[start:]
    assert len(batch) == 88
    for group, total in [("wallsignedfd", 448), ("wallpulsefd", 128)]:
        pairs = set()
        for name, command in jobs(group).items():
            (request,) = [r for r in batch if f"--job-name={group}_{name} " in r]
            assert "--gres=gpu:rtx_pro_6000_1g.24gb:1 " in request
            assert f"CMD={command}," in request
            gate = command.split("--gate ")[1].split()[0]
            lo, hi = map(int, command.split("--seeds ")[1].split())
            assert ("--signed-ladder" in command) == (group == "wallsignedfd")
            pairs.update((gate, i) for i in range(lo, hi))
        assert len(pairs) == total

    _check_signed_adjoint(log, cmd, env, root)
    _check_departure(log, cmd, env, root)
    _check_switch(log, cmd, env, root)
    _check_transfer_jobs(log, cmd, env, root)


def _check_transfer_jobs(log, cmd, env, root):
    start = len(log.read_text().splitlines())
    groups = (
        "walltrace",
        "walllevel",
        "walllevelfd",
        "wallconfirm",
        "walllevelcheck",
        "wallretryfd",
        "wallshiftfd",
    )
    subprocess.run([*cmd[:2], *groups], env=env, cwd=root, check=True)
    batch = log.read_text().splitlines()[start:]
    assert len(batch) == 119
    for group in groups:
        for name, command in jobs(group).items():
            (req,) = [r for r in batch if f"--job-name={group}_{name} " in r]
            assert f"CMD={command}," in req
            gb = "1g.24gb" if group in ("walllevelfd", "wallretryfd", "wallshiftfd") else "2g.48gb"
            assert f"--gres=gpu:rtx_pro_6000_{gb}:1 " in req
            if group == "wallretryfd":
                assert "--bounces 256" in command
            if group in ("walltrace", "wallconfirm"):
                assert "--trace-source" in command and "--order-probe" in command
                a, b = map(int, command.split("--seeds ")[1].split())
                n = 64 if "M3_kn02" in command else 32
                start_label = 1024 + n * (2 if group == "wallconfirm" else 1)
                assert start_label <= a < b <= start_label + n


def _check_switch(log, cmd, env, root):
    start = len(log.read_text().splitlines())
    subprocess.run([*cmd[:2], "wallswitch", "wallswitchfd"], env=env, cwd=root, check=True)
    batch = log.read_text().splitlines()[start:]
    assert len(batch) == 64
    for group, gb, arm, n in [
        ("wallswitch", "2g.48gb", "adj", 32),
        ("wallswitchfd", "1g.24gb", "fd", 384),
    ]:
        ids = []
        for name, command in jobs(group).items():
            (request,) = [r for r in batch if f"--job-name={group}_{name} " in r]
            assert f"--gres=gpu:rtx_pro_6000_{gb}:1 " in request
            assert f"CMD={command}," in request
            assert f"slow_switch.py {arm} --seeds" in command
            ids.extend(range(*map(int, command.split("--seeds ")[1].split())))
        assert sorted(ids) == list(range(2048, 2048 + n))


def _check_departure(log, cmd, env, root):
    start = len(log.read_text().splitlines())
    subprocess.run([*cmd[:2], "walldepart", "walldepartfd"], env=env, cwd=root, check=True)
    batch = log.read_text().splitlines()[start:]
    assert len(batch) == 64
    for group, gb, count in [("walldepart", "2g.48gb", 96), ("walldepartfd", "1g.24gb", 320)]:
        pairs = set()
        for name, command in jobs(group).items():
            (request,) = [r for r in batch if f"--job-name={group}_{name} " in r]
            assert f"--gres=gpu:rtx_pro_6000_{gb}:1 " in request
            assert f"CMD={command}," in request
            assert "--departure" in command
            gate = command.split("--gate ")[1].split()[0]
            lo, hi = map(int, command.split("--seeds ")[1].split())
            assert lo >= 1024 and gate in ("c10_diff_M3_kn02", "c10_hot_m2")
            pairs.update((gate, i) for i in range(lo, hi))
        assert len(pairs) == count


def _check_signed_adjoint(log, cmd, env, root):
    start = len(log.read_text().splitlines())
    subprocess.run([*cmd[:2], "wallsigned"], env=env, cwd=root, check=True)
    launched = log.read_text().splitlines()[start:]
    assert len(launched) == 52
    pairs = set()
    signed_fd = jobs("wallsignedfd")
    for name, command in jobs("wallsigned").items():
        (request,) = [r for r in launched if f"--job-name=wallsigned_{name} " in r]
        assert "--gres=gpu:rtx_pro_6000_2g.48gb:1 " in request
        assert f"CMD={command}," in request
        assert "--signed-study" in command
        gate = command.split("--gate ")[1].split()[0]
        lo, hi = map(int, command.split("--seeds ")[1].split())
        assert ("--order-probe" in command) == ("diff" in gate or "hot" in gate)
        assert any(
            f"--gate {gate} " in v
            and set(range(lo, hi)) <= set(range(*map(int, v.split("--seeds ")[1].split())))
            for v in signed_fd.values()
        )
        pairs.update((gate, i) for i in range(lo, hi))
    assert len(pairs) == 176


def _check_next_requests(requests):
    expected = {
        "c10_hot_m2": 64,
        "c10_diff_kn2": 64,
        "c10_diff_M3_kn02": 64,
        "c10_diff_M032": 128,
        "c25_diff_m2": 32,
    }
    low = ("c10_spec_M3_kn02", "c10_spec_M032")
    assert len(requests) == 22 + 64
    for group, gb in (("wallnext", "2g.48gb"), ("wallnextfd", "1g.24gb")):
        adj = group == "wallnext"
        seen = {}
        for name, cmd in jobs(group).items():
            (row,) = [r for r in requests if f"--job-name={group}_{name} " in r]
            assert f"--gres=gpu:rtx_pro_6000_{gb}:1 " in row
            assert f"CMD={cmd},GPU_KIND=rtx_{gb[3:5]}" in row
            gate = cmd.split("--gate ")[1].split()[0]
            a, b = map(int, cmd.split("--seeds ")[1].split())
            assert ("reference_gate.py" in cmd) == adj and "--planar" not in cmd
            if gate in expected:
                assert ("--transfer" if adj else "--shape-only") in cmd
                kind = "diff"
            elif "--audit-slopes" in cmd:
                assert adj and ("--long" in cmd) == (gate in low)
                kind = "long"
            else:
                assert ("--joint" if adj else "--route joint") in cmd
                kind = "joint"
            seen.setdefault((gate, kind), []).extend(range(a, b))
        want = {(g, "diff"): list(range(8 if adj else n)) for g, n in expected.items()}
        want.update({(g, "joint"): list(range(8 if adj else 128)) for g in low})
        if adj:
            want.update({(g, "long"): list(range(1, 8)) for g in low})
            want["c10_spec_h1000", "long"] = list(range(8))
        assert seen == want


def _check_wall_requests(requests):
    assert len(requests) == 48
    for group, gb in (("wallplane", "2g.48gb"), ("wallprobe", "1g.24gb")):
        ranges = {}
        for name, command in jobs(group).items():
            (row,) = [r for r in requests if f"--job-name={group}_{name} " in r]
            assert f"--gres=gpu:rtx_pro_6000_{gb}:1 " in row
            assert f"CMD={command},GPU_KIND=rtx_{gb[3:5]}" in row
            gate = command.split("--gate ")[1].split()[0]
            a, b = map(int, command.split("--seeds ")[1].split())
            ranges.setdefault(gate + ("_long" if "--long" in command else ""), []).extend(
                range(a, b)
            )
            if group == "wallplane":
                assert (
                    "reference_gate.py" in command
                    and "--modes mapped_flight --audit-slopes" in command
                )
            else:
                assert {
                    "c25_spec_m2": "--frozen",
                    "c10_spec_M3_kn02": "--route vonly",
                    "c10_spec_M032": "--route loo25",
                }[gate] in command
        counts = {"c25_spec_m2": 128, "c10_spec_M3_kn02": 128, "c10_spec_M032": 128}
        if group == "wallplane":
            counts = {
                "c25_spec_m2": 16,
                "c10_diff": 16,
                "c10_spec": 8,
                "c10_spec_M3_kn02": 8,
                "c10_spec_M032": 8,
                "c10_spec_M032_long": 1,
                "c10_spec_M3_kn02_long": 1,
            }
        assert ranges == {k: list(range(n)) for k, n in counts.items()}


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
        lambda cfg, c, t, s: ({k: {"pathwise_x": v, "order_alt": 0.0} for k, v in t.items()}, 0.0),
    )
    calls = []

    def replay(*, names, wall_tally_weight, **kw):
        calls[-1].append((names, wall_tally_weight))
        return dict.fromkeys(names, 1.0)

    def capture(cfg, key, unused, parameter, n, band, fits, reference):
        if cfg["acc"] and cfg["map_wall_partners"]:
            assert cfg["hit_map"] and cfg["circle_hit_map"]
            assert cfg["backward_normals"] and cfg["silhouette_band"] > 0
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

    calls.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate",
            "--gate",
            "c10_spec_M032",
            "--long",
            "--modes",
            "mapped_flight",
            "--seeds",
            "0",
            "1",
            "--out",
            str(tmp_path),
            "--audit-slopes",
        ],
    )
    driver.main()
    assert calls == [
        [(names, 8) for names in (report.FITS, *report.SLOPE_BATCHES, report.AUDIT_BATCH)]
    ]
    (path,) = (tmp_path / "matched_plane").glob("reference_c10_spec_M032_h1000*")
    assert json.loads(path.read_text())["gate"] == "c10_spec_M032_h1000"
    variants = driver.slope_variants()
    assert variants["wf_weight_along"] == driver.shape.WEIGHTED_ALONG
    assert variants["wf_weight"][:7] == variants["wf_guarded"][:7]
    assert variants["wf_weight"][7] == variants["wf_guarded"][7] + ":weight_ridge"
    for name, source in (("wf_weight", "split_wall"), ("wf_weight_along", "wall")):
        own = variants[name]
        assert variants[name + "_wall"] == (*own[:2], source, *own[3:])

    _check_transfer_batches(driver, monkeypatch, tmp_path, calls)


def _check_trace_source(driver, monkeypatch, tmp_path, calls):
    import importlib  # noqa: PLC0415

    calls.clear()
    monkeypatch.setattr(importlib.import_module("order_probe"), "finish", lambda *a: {})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate",
            "--gate",
            "c10_diff_M3_kn02",
            "--transfer",
            "--modes",
            "mapped_flight",
            "--seeds",
            "1088",
            "1089",
            "--signed-study",
            "--order-probe",
            "--trace-source",
            "--out",
            str(tmp_path),
        ],
    )
    driver.main()
    assert calls == [[(("wf_weight_along", *driver.shape.TRACE_SOURCES), 8)]]
    assert len(list((tmp_path / "trace_source/signed_adj/matched_plane").glob("*.jsonl"))) == 1


def _check_transfer_batches(driver, monkeypatch, tmp_path, calls):
    _check_trace_source(driver, monkeypatch, tmp_path, calls)
    calls.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "gate",
            "--gate",
            "c10_spec_M032",
            "--planar",
            "--modes",
            "mapped_flight",
            "--seeds",
            "0",
            "1",
            "--out",
            str(tmp_path),
        ],
    )
    driver.main()
    assert calls == [
        [
            (names, 8)
            for names in (
                report.FITS,
                ("wf_endpoint", *report.PLANAR_CONTROLS),
                report.PLANAR_BATCH,
            )
        ]
    ]
    (path,) = (tmp_path / "planar").glob("reference_c10_spec_M032*")
    assert "wf_transport" in json.loads(path.read_text())["controls"]["radius"]["terms"]
    for gate, opt, batch in [
        ("c10_spec_M3_kn02", "--joint", ("wf_endpoint", *report.PLANAR_CONTROLS)),
        *((gate, "--transfer", report.DIFFUSE_BATCH) for gate in driver.gates.DIFFUSE_TRANSFERS),
    ]:
        calls.clear()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "gate",
                "--gate",
                gate,
                opt,
                "--modes",
                "mapped_flight",
                "--seeds",
                "0",
                "1",
                "--out",
                str(tmp_path),
            ],
        )
        driver.main()
        assert calls == [[(names, 8) for names in (report.FITS, batch, report.AUDIT_BATCH)]]


def test_report_pairs_frozen_shape_and_rate_by_seed(tmp_path, monkeypatch, capsys):
    d = tmp_path / "matched_plane"
    fd = tmp_path / "matched"
    d.mkdir()
    fd.mkdir()
    with (
        (d / "reference_c25_spec_m2_audit_s0-2.jsonl").open("w") as a,
        (fd / "reffd_c25_spec_m2_frozen_s0-2.jsonl").open("w") as b,
    ):
        for i in range(2):
            row = {"gate": "c25_spec_m2", "seed": i, "objective": 3.0}
            f = 2.0 + 10 * i
            print(
                json.dumps(
                    dict(
                        row,
                        mode="mapped_flight",
                        diffuse=False,
                        stuck=0,
                        lambda_absmax=2.0,
                        lambda_p9999=1.0,
                        controls={
                            "radius": {
                                "volume": 0.25,
                                "terms": {name: {"pathwise_x": f} for name in report.FITS},
                            }
                        },
                    )
                ),
                file=a,
            )
            print(
                json.dumps(dict(row, fd={"radius_0.025": f + 0.25, "radius_frozen_0.025": f})),
                file=b,
            )
    monkeypatch.setattr(sys, "argv", ["report", "--out", str(d)])
    report.main()
    data = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    for row in data:
        if row["control"] in ("radius_frozen", "radius_paired_rate"):
            assert float(row["gap"]) == 0 and float(row["gap_se"]) == 0
    assert {"radius_frozen", "radius_paired_rate"} <= {r["control"] for r in data}


@pytest.mark.parametrize("folder,fit", [("planar", "wf_even_v"), ("joint", "wf_weight_along")])
def test_joint_report_subtracts_transport(tmp_path, monkeypatch, capsys, folder, fit):
    d = tmp_path / folder
    d.mkdir()
    gate = "c10_spec_M032"
    with (
        (d / f"reference_{gate}_s0-2.jsonl").open("w") as a,
        (tmp_path / f"joint_{gate}_s0-2.jsonl").open("w") as b,
    ):
        for i in range(2):
            terms = {k: {"pathwise_x": 5.0, "order": 10.0} for k in report.FITS}
            terms["wf_transport"] = {"pathwise_x": 1.0, "order": 10.0}
            terms[fit] = {"pathwise_x": 4.0, "pathwise_v": float(i), "order": 10.0}
            row = {"gate": gate, "seed": i, "objective": 1.0}
            print(
                json.dumps(
                    dict(
                        row,
                        mode="mapped_flight",
                        diffuse=False,
                        stuck=0,
                        lambda_absmax=2.0,
                        lambda_p9999=1.0,
                        controls={"radius": {"volume": 3.0, "terms": terms}},
                    )
                ),
                file=a,
            )
            for h in (0.0125, -0.0125, 0.00625, -0.00625):
                row[f"j_joint_{h}"] = h * (3 + i)
            print(json.dumps(row), file=b)
    monkeypatch.setattr(sys, "argv", ["report", "--out", str(d)])
    report.main()
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    joint = [r for r in rows if r["control"] == "joint"]
    assert len(joint) == 2
    assert all(float(r["adj"]) == 3.5 and abs(float(r["gap"])) < 1.0e-12 for r in joint)
    assert all(r["fit"] != "wf_transport" for r in rows)
    if folder == "joint":
        path = tmp_path / f"joint_{gate}_s0-2.jsonl"
        path.write_text(path.read_text().replace('"objective": 1.0', '"objective": 1.1'))
        with pytest.raises(ValueError, match="Nominal mismatch"):
            report.main()
        monkeypatch.setattr(sys, "argv", ["report", "--out", str(d), "--ensemble"])
        report.main()
        captured = capsys.readouterr()
        assert captured.err.count("Nominal mismatch") == 2
        data = csv.DictReader(captured.out.splitlines())
        independent = [float(r["gap_se"]) for r in data if r["control"] == "joint"]
        assert independent == pytest.approx([0.5**0.5] * 2)


def test_diffuse_fd_shared_restart_and_controls(tmp_path, monkeypatch):
    import importlib  # noqa: PLC0415
    from types import SimpleNamespace  # noqa: PLC0415

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scratch/fitgate"))
    driver = importlib.import_module("reference_fd")
    calls = []
    state = object()
    setup = {"params": SimpleNamespace(fnum=[1.0], dt=1.0), "static": SimpleNamespace(D=2)}

    def forward(cfg, control, value, key, capture, restart=None):
        assert cfg["acc"] == 1 and not capture
        calls.append(restart)
        if restart is None:
            driver.em._warm_up()
        return None, None, None, None, value * (1 if control == "radius" else 2), setup

    monkeypatch.setattr(driver.em, "forward", forward)
    monkeypatch.setattr(driver.em, "_warm_up", lambda: (state,))
    monkeypatch.setattr(driver.em, "_check", lambda diag: None)
    monkeypatch.setattr(driver.em, "objective_value", lambda cfg, tally, dim, scale: tally)
    for gate in driver.gates.DIFFUSE_TRANSFERS:
        calls.clear()
        monkeypatch.setattr(
            sys,
            "argv",
            ["fd", "--gate", gate, "--seeds", "0", "1", "--out", str(tmp_path), "--shape-only"],
        )
        driver.main()
        assert calls == [None] + [state] * 9
        path = tmp_path / "matched" / f"reffd_{gate}_shape_s0-1.jsonl"

        assert json.loads(path.read_text())["fd"] == pytest.approx(
            {
                "radius_0.05": 1,
                "radius_0.1": 1,
                "mode2_0.05": 2,
                "mode2_0.1": 2,
            }
        )


def test_horizon_change_pairs_only_common_ids():
    a, f = defaultdict(dict), defaultdict(dict)
    fit = "wf_weight_along"
    mode = "mapped_flight"
    g, h = "disk", "disk_h1000"
    a[g, "radius", fit, mode] = {i: (v, 1.0, 2.0, 0, 3.0) for i, v in [(1, 4.0), (2, 20.0)]}
    a[h, "radius", fit, mode] = {i: (v, 2.0, 1.0, 0, 4.0) for i, v in [(2, 23.0), (3, 11.0)]}
    f[g, "radius", 0.05] = {1: 1.0, 2: 2.0}
    f[h, "radius", 0.05] = {2: 4.0, 3: 6.0}
    report.horizon_changes(a, f, {(g, 2): 1.0, (h, 2): 1.0})
    assert a[h, "radius_lag", fit, mode] == {2: (3.0, 2.0, 2.0, 0, 1.0)}
    assert f[h, "radius_lag", 0.05] == {2: 2.0}
    with pytest.raises(AssertionError):
        report.horizon_changes(a, f, {(g, 2): 1.0, (h, 2): 1.1})


def test_diffuse_totals_select_sided_order_even_with_wall_source():
    terms = {
        name: {"order": 40.0, "order_alt": 2.0, "pathwise_x": 3.0, "score": 5.0, "silhouette": 7.0}
        for name in (*report.FITS, *report.DIFFUSE_BATCH, *report.AUDIT_BATCH)
    }
    row = {"controls": {"radius": {"terms": terms, "volume": 1.0}}, "diffuse": True}
    assert set(report.totals(row, "radius").values()) == {18.0}
    row["diffuse"] = False
    assert report.totals(row, "radius")["wf_weight_along"] == 56.0


def test_weighted_profile_selection(monkeypatch):
    from jax_dsmc import shape  # noqa: PLC0415

    def trace(**kw):
        assert kw["estimators"] == (shape.WEIGHTED_ALONG,)
        assert kw["compact_frame"] and kw["lam_timing"] == 7
        return (11,)

    monkeypatch.setattr(shape, "_gradient", trace)
    monkeypatch.delitem(shape.VARIANTS, "wf_weight_along", raising=False)
    result = shape.gradient_variants(7, names=("wf_weight_along",), compact_frame=True)
    assert result == {"wf_weight_along": 11}
    assert "wf_weight_along" not in shape.VARIANTS
