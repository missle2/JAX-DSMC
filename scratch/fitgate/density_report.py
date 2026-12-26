"""3-D level gates at every density: adjoint seeds against switched differences per direction.

    python3 scratch/fitgate/density_report.py
"""

import json
from pathlib import Path

import numpy as np

ROOT = Path("examples/mesh/results/fitgate/level")
NAMES = ("expand", "stretch", "bend", "shift_x", "shift_y")


def rows(folder, prefix):
    out = {}
    for f in sorted((ROOT / folder).glob(f"{prefix}_2*.json")):
        r = json.loads(f.read_text())
        out[r["seed"]] = r["values"]
    return out


def show(tag, data, key):
    v = np.array([r[key] for r in data.values() if key in r])
    if not len(v):
        return ""
    se = f"{v.std(ddof=1) / len(v) ** 0.5:.3f}" if len(v) > 1 else "  -  "
    return f"    {tag:26s} n {len(v):2d}  {v.mean():+.3f} +- {se}"


if __name__ == "__main__":
    adjoints = ("study", "density_f1", "density_f1_next", "density_f0.33", "density_f2_pool1", "density_f1_pool1",
                "density_f1_pool1_next")
    for case in ("sphere", "drag", "ldfl"):
        for name in NAMES:
            print(case, name)
            for folder in adjoints:
                print(show("adj " + folder, rows(folder, f"{case}_flight"), name))
            for folder in ("study", "density_f0.33"):
                for h in (0.02, 0.01):
                    print(show(f"FD {folder} h{h}", rows(folder, f"{case}_fd"), f"{name}_{h}"))
    print("diffuse sphere")
    for name in NAMES[:3]:
        for folder in ("density_f1_pool1", "density_f0.4", "density_f0.4_pool1"):
            print(name, show("adj " + folder, rows(folder, "sphere_flight_diffuse"), name))
        for h in (0.02, 0.01):
            print(name, show(f"FD h{h}", rows("density_f0.33", "sphere_fd_diffuse"), f"{name}_{h}"))
