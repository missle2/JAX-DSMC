"""Compare real paired histories to switched FDs or screen archived slope changes."""

from pathlib import Path
import argparse
import csv
import json
import numpy as np
from scipy.stats import t
from level_pair_cases import OUTPUT, NEW_FD, SPHERES, cases, paper_seeds
from regime_report import CONTROLS, load, gap
from pair_report import bands
from return_gate import NAMES, stats


def check(gate, n, *, paper=False, shapes_only=False):
    root = Path(OUTPUT)
    seeds = range(2048, 2048 + n)

    def rows(folder, stem):
        result = {}
        for i in seeds:
            row = json.loads((folder / f"{stem}_{i}.json").read_text())
            if row["seed"] != i or np.any(row.get("stuck", 0)):
                raise ValueError(f"Invalid history {stem} {i}")
            result[i] = row
        return result

    data = rows(root / "study", gate)
    if any(row["gate"] != gate or row["seed_start"] != 32 for row in data.values()):
        raise ValueError(gate)
    old = next(k for k in data[2048]["values"] if k != "wf_surface_pair")
    if gate in SPHERES:
        diffuse = gate == "sphere_diffuse"
        folder = root / ("density_f0.4" if diffuse else "density_f2")
        if diffuse:
            fd = rows(folder, "sphere_fd_diffuse")
        else:
            fd = {}
            for path in (root.parent / "level/study").glob("sphere_fd_[0-9]*.json"):
                r = json.loads(path.read_text())
                if r["fnum_scale"] == 2 and not any(r.get("stuck", [])):
                    fd[r["seed"]] = r
            legacy = sum("stuck" not in r for r in fd.values())
            if legacy:
                print(f"Warning: {legacy} archived specular FDs lack stuck-particle metadata")
        shift = (
            {} if shapes_only else rows(folder, "sphere_shift" + ("_diffuse" if diffuse else ""))
        )
        for r in (*fd.values(), *shift.values()):
            if r["steps"] != data[2048]["steps"] or r["fnum_scale"] != data[2048]["fnum"]:
                raise ValueError("Mismatched sphere history or density")
        controls = ("expand", "stretch", "bend", "shift_x", "shift_y", "axial")
        if shapes_only:
            controls = ("expand", "stretch", "bend", "axial")
        widths = ("0.02", "0.01")

        def differences(control, width):
            d = shift if control.startswith("shift") else fd

            def pick(v):
                if control == "axial":
                    return v["expand_" + width] + 2 * v["stretch_" + width]
                return v[control + "_" + width]

            return {i: pick(r["values"]) for i, r in d.items()}
    else:
        folder = (root if gate in NEW_FD else root.parent) / "matched"
        name = "c10_diff_kn10" if gate == "c10_diff_kn10_m2" else gate
        fd = load(folder, f"reffd_{name}_shape_ladder_s*.jsonl", name)
        if gate in NEW_FD and not set(seeds) <= fd.keys():
            raise ValueError("Incomplete paired FD data")
        if gate in NEW_FD:
            fd = {i: fd[i] for i in seeds}
        if paper and gate in ("c10_hot_m2", "c10_diff_M3_kn02"):
            extra = load(
                root.parent / "departure/matched", f"reffd_{name}_shape_ladder_s*.jsonl", name
            )
            expected = (64, 128) if gate == "c10_hot_m2" else (128, 192)
            if (len(fd), len(extra)) != expected or fd.keys() & extra.keys():
                raise ValueError(f"Check archived FD cohorts for {gate}, expected {expected}")
            fd.update(extra)
        if any(r["steps"] != data[2048]["steps"] for r in fd.values()):
            raise ValueError("Wrong FD horizon")
        controls = CONTROLS
        widths = ("0.05", "0.025")

        def differences(control, width):
            key = control + "_" + width
            available = {i: r["fd"][key] for i, r in fd.items() if key in r["fd"]}
            expected = len(fd)
            if paper and control in ("mode2s", "bump_side"):
                expected = {"c10_hot_m2": 64, "c10_diff_M3_kn02": 128}.get(gate, expected)
            if len(available) != expected:
                raise ValueError(f"Incomplete FD control {gate} {key}")
            return available

    print(gate, n, *controls)
    if gate not in SPHERES:
        scale = 3 / abs(np.mean([r["objective"] for r in fd.values()]))
        samples = [[row["values"]["wf_surface_pair"][c] for c in controls] for row in data.values()]
        half = t.ppf(0.975, n - 1) * stats(samples)[1] * scale
        print(
            "adjoint 95% half-width R/J",
            half.round(4),
            "within 0.05" if np.max(half) <= 0.05 else "check precision",
        )
        print("FD counts", [len(differences(c, widths[0])) for c in controls])
    paired = np.array(
        [
            [r["values"]["wf_surface_pair"][c] - r["values"][old][c] for c in controls]
            for r in data.values()
        ]
    )
    mean, se = stats(paired)
    print("paired change", mean, "SE", se)
    for variant in data[2048]["values"]:
        for w in widths:
            z, errors, reference = [], [], []
            for c in controls:
                a = {i: r["values"][variant][c] for i, r in data.items()}
                f = differences(c, w)
                diff, se = gap(a, f)
                if len(f) < 2 or not np.isfinite(se) or se <= 0:
                    raise ValueError((gate, c, w, "FD uncertainty"))
                z.append(diff / se)
                # Axial is a linear combination of expand and stretch. Shifts are separate tests.
                if gate not in SPHERES or c in ("expand", "stretch", "bend"):
                    errors.append(diff)
                    reference.append(np.mean(list(f.values())))
            print(
                "relative vector error",
                f"{100 * np.linalg.norm(errors) / np.linalg.norm(reference):.2f}%",
            )
            print(variant, w, np.round(z, 2), "pass" if max(map(abs, z)) <= 2 else "outside")


def replay(dest):
    with Path(dest).open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["gate", "seed", "control", "base", "circle", "spline", "measured", "predicted"]
        )
        for gate in ("c10_hot_m2", "c10_spec", "c10_spec_M3_kn02"):
            shifts = []
            for i in range(8):
                with (
                    np.load(f"/tmp/level_pair_{gate}_{i}.npz") as a,
                    np.load(f"/tmp/pairplaneuniform_{gate}_25_{i}.npz") as b,
                ):
                    np.testing.assert_array_equal(a["steps"], b["steps"])
                    base, new = a["slope"].sum(0).T
                    np.testing.assert_allclose(base, b["slope"].sum(0)[:, 0], atol=1.0e-11)
                    old = b["slope"].sum(0)[:, 3]
                    shifts.append(new - base)
                    for control, x, y, z in zip(NAMES, base, old, new):
                        writer.writerow([gate, i, control, x, y, z, *a["values"].mean(0)])
            m, e = stats(shifts)
            print(gate, m.round(5), e.round(5))
            for h, g, err in bands(gate):
                if h in ("0.05", "0.025"):
                    print(h, ((g + m) / err).round(2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", nargs="?", default="all")
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--replay")
    p.add_argument("--shapes-only", action="store_true", help="Omit pending sphere shift checks")
    args = p.parse_args()
    if args.replay:
        replay(args.replay)
    else:
        missing = []
        for gate in cases(args.group):
            try:
                paper = args.group == "paper_disk"
                check(
                    gate,
                    paper_seeds(gate) if paper else args.seeds,
                    paper=paper,
                    shapes_only=args.shapes_only,
                )
            except FileNotFoundError as exc:
                missing.append(exc.filename)
        if missing:
            raise SystemExit("Missing histories (first per case)\n" + "\n".join(missing))
