"""The realised silhouette (``wf_band``) beside the fitted one against the switched differences:
the diffuse sphere and 2-D disks, using common trajectories for the two adjoints.
Also show each older disk mean plus the new paired change when available.

    PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/band_report.py
"""

import json
from pathlib import Path

import numpy as np
from regime_report import CONTROLS, R0

ROOT = Path("examples/mesh/results/fitgate")
FD_NAME = {"c10_diff_kn10_m2": "c10_diff_kn10"}


def ms(v):
    v = np.asarray(v, float)
    return v.mean(), v.std(ddof=1) / len(v) ** 0.5 if len(v) > 1 else np.nan


def read(folder, pattern):
    return [json.loads(p.read_text()) for p in sorted((ROOT / folder).glob(pattern))]


def sphere():
    rows = read("level/density_f0.4", "sphere_flight_diffuse_2*.json")
    fds = read("level/density_f0.33", "sphere_fd_diffuse_2*.json")
    moved = read("level/density_f0.33", "sphere_shift_diffuse_2*.json")
    new = [r for r in rows if r["variant"] == "wf_band"]
    print(f"diffuse sphere, 40 per cell, own fits: {len(rows)} seeds, {len(new)} with the new form")
    # Multiplying every coefficient by a positive scalar preserves the zero set.
    paths = sorted((ROOT / "level/density_f0.4").glob("sphere_flight_diffuse_2*.npy"))
    if paths:
        with np.load(Path(__file__).with_name("level_bodies.npz")) as bodies:
            phi = bodies["sphere"]
        for p in paths:
            print(f"  {p.stem}  dJ/d(log phi scale) {np.sum(phi * np.load(p)):+.6f}")
    # Outward normal speed ~3 n_x^2 on the sphere. Combine within each
    # history to retain covariance and suppress the beam's tangent impulse.
    for r in rows:
        v, d = r["values"], r["changes"]
        v["axial"] = v["expand"] + 2 * v["stretch"]
        d["axial"] = {
            key: d["expand"].get(key, 0) + 2 * d["stretch"].get(key, 0)
            for key in ("band", "guard")
        }
    for r in fds:
        v = r["values"]
        for h in ("0.02", "0.01"):
            v[f"axial_{h}"] = v[f"expand_{h}"] + 2 * v[f"stretch_{h}"]
    print(f"  fitted and realised on {len(new or rows)} common seeds, {len(fds)} shape and {len(moved)} shift FD histories")
    for name in ("expand", "stretch", "axial", "bend", "shift_x"):
        old = [r["values"][name] - r["changes"][name].get("band", 0.0) for r in (new or rows)]
        line = f"  {name:8s} fitted {ms(old)[0]:+.3f}+-{ms(old)[1]:.3f}"
        if new:
            a, b = ms([r["values"][name] for r in new]), ms([r["changes"][name]["band"] for r in new])
            line += f"  realised {a[0]:+.3f}+-{a[1]:.3f} (paired change {b[0]:+.3f}+-{b[1]:.3f})"
        source = moved if name.startswith("shift") else fds
        if source:
            for h in ("0.02", "0.01"):
                f = ms([r["values"][f"{name}_{h}"] for r in source])
                line += f"  FD({h}) {f[0]:+.3f}+-{f[1]:.3f}"
                if new:
                    line += f" gap {a[0]-f[0]:+.3f}+-{np.hypot(a[1], f[1]):.3f}"
        print(line)


def disk(gate):
    new = read("disk_band/f2", f"{gate}_2*.json")
    if not new:
        return
    old = read("disk_level/f2", f"{gate}_2*.json")
    fds = {}
    for f in (ROOT / "matched").glob(f"reffd_{FD_NAME.get(gate, gate)}_shape_ladder*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if "radius_0.05" in r["fd"]:
                fds[r["seed_start"], r["seed"]] = r
    scale = R0 / np.mean([r["objective"] for r in fds.values()])
    print(f"{gate}: {len(old)} old seeds, {len(new)} paired, {len(fds)} FDs")
    for c in CONTROLS:
        t = [r["controls"][c]["total"] for r in new]
        d = ms([scale * (x["wf_band"] - x["wf_arrival"]) for x in t])
        f = ms([scale * r["fd"][f"{c}_0.05"] for r in fds.values()])
        a = ms([scale * x["wf_arrival"] for x in t])
        b = ms([scale * x["wf_band"] for x in t])
        line = (
            f"  {c:10s} FD {f[0]:+.4f}+-{f[1]:.4f}  fitted gap {a[0]-f[0]:+.4f}"
            f"  realised gap {b[0]-f[0]:+.4f}+-{np.hypot(b[1],f[1]):.4f}"
            f"  paired change {d[0]:+.4f}+-{d[1]:.4f}"
        )
        if old:
            base = np.mean([scale * r["controls"][c]["total"]["wf_arrival"] for r in old])
            line += f"  old gap + change {base-f[0]+d[0]:+.4f}"
        print(line)


if __name__ == "__main__":
    sphere()
    for g in ("c10_hot_m2", "c25_diff_m2", "c10_diff_M3_kn02", "c10_diff_kn10_m2"):
        disk(g)
