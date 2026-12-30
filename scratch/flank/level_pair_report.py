"""Compare real paired histories to switched FDs or screen archived slope changes."""

from pathlib import Path
import argparse
import csv
import json
import numpy as np
from level_pair_cases import OUTPUT, NEW_FD, SPHERES, cases
from regime_report import CONTROLS, load, gap
from pair_report import bands
from return_gate import NAMES, stats


def check(gate, n):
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
                if r["fnum_scale"] == 2 and not any(r["stuck"]):
                    fd[r["seed"]] = r
        shift = rows(folder, "sphere_shift" + ("_diffuse" if diffuse else ""))
        for r in (*fd.values(), *shift.values()):
            if r["steps"] != data[2048]["steps"] or r["fnum_scale"] != data[2048]["fnum"]:
                raise ValueError("Mismatched sphere history or density")
        controls = ("expand", "stretch", "bend", "shift_x", "shift_y", "axial")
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
        if any(r["steps"] != data[2048]["steps"] for r in fd.values()):
            raise ValueError("Wrong FD horizon")
        controls = CONTROLS
        widths = ("0.05", "0.025")

        def differences(control, width):
            return {i: r["fd"][control + "_" + width] for i, r in fd.items()}

    print(gate, *controls)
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
            z = []
            for c in controls:
                a = {i: r["values"][variant][c] for i, r in data.items()}
                f = differences(c, w)
                diff, se = gap(a, f)
                if len(f) < 2 or not np.isfinite(se) or se <= 0:
                    raise ValueError((gate, c, w, "FD uncertainty"))
                z.append(diff / se)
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
    args = p.parse_args()
    if args.replay:
        replay(args.replay)
    else:
        missing = []
        for gate in cases(args.group):
            try:
                check(gate, args.seeds)
            except FileNotFoundError as exc:
                missing.append(exc.filename)
        if missing:
            raise SystemExit("Missing histories (first per case)\n" + "\n".join(missing))
