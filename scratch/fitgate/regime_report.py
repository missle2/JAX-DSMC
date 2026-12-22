"""Adjoint against switched differences in the paper's regime limits (cluster groups
``wallregime`` / ``wallregimefd``): M 0.32 with 1000 captured steps and M 10 at Kn 10, plus the
closed-form collisionless derivative for the Kn 10 cases.

    PYTHONPATH=.:scratch/fitgate python3 scratch/fitgate/regime_report.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
from reference_report import gap, totals
from scipy.special import erf

CONTROLS = ("radius", "mode2", "mode2s", "bump_nose", "bump_side")
FIT = "wf_weight_along"
CASES = {  # gate -> (diffuse, Mach number of the closed form or None)
    "c10_spec_M032_h1000": (False, None),
    "c10_diff_M032_h1000": (True, None),
    "c10_spec_kn10": (False, 10.0),
    "c10_diff_kn10": (True, 10.0),
}
WIDTHS = (0.1, 0.05, 0.025, 0.0125)
R0 = 3.0


def shape_function(control, t):
    """Outward displacement per unit amplitude at the polar angle ``t`` from downstream."""
    return {
        "radius": np.ones_like(t),
        "mode2": np.cos(2 * t),
        "mode2s": np.sin(2 * t),
        "bump_nose": np.maximum(-np.cos(t), 0.0) ** 4,
        "bump_side": np.sin(t) ** 4,
    }[control]


def free_molecular_drag(control, h, diffuse, mach, wall_ratio=1.0, n=20_000):
    """Drag of the perturbed convex cylinder in units of ``rho c^2``, ``c = sqrt(2 k T / m)``."""
    t = 2 * np.pi * np.arange(n + 1) / n
    r = R0 + h * shape_function(control, t)
    x, y = r * np.cos(t), r * np.sin(t)
    ex, ey = np.diff(x), np.diff(y)
    length = np.hypot(ex, ey)
    nx = ey / length
    speed = mach * np.sqrt(5.0 / 6.0)
    sn = -speed * nx
    st = speed * ex / length  # along the tangent (ex, ey) / length
    chi = np.exp(-(sn**2)) + np.sqrt(np.pi) * sn * (1 + erf(sn))
    normal = sn * np.exp(-(sn**2)) / (2 * np.sqrt(np.pi)) + 0.5 * (0.5 + sn**2) * (1 + erf(sn))
    if not diffuse:
        return np.sum(-2 * normal * nx * length)
    flux = chi / (2 * np.sqrt(np.pi))
    leave = flux * np.sqrt(np.pi * wall_ratio) / 2
    return np.sum((-(normal + leave) * nx + flux * st * ex / length) * length)


def load(folder, pattern, gate):
    out = {}
    for path in sorted(folder.glob(pattern)):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            assert r["gate"] == gate and r["seed_start"] == 32 and r["seed"] not in out
            assert r.get("stuck", 0) == 0
            out[r["seed"]] = r
    return out


def adjoint(row, control, diffuse):
    if not diffuse:
        return totals(row, control)[FIT]
    return totals(row, control)["trace_arrival"] + row["order_summary"]["shifts"]["direct1"][control]


def mean_se(values):
    v = np.array(list(values))
    return v.mean(), v.std(ddof=1) / len(v) ** 0.5


def report(root, gate):
    diffuse, mach = CASES[gate]
    folder = root / "trace_source" if diffuse else root
    adj = load(folder / "signed_adj/matched_plane",
               f"reference_{gate}_slopes*_mapped_flight_s*.jsonl", gate)  # fmt: skip
    fds = load(root / "matched", f"reffd_{gate}_shape_ladder_s*.jsonl", gate)
    print(f"\n{gate}: {len(adj)} adjoint seeds, {len(fds)} FD seeds")
    if len(adj) < 2 or len(fds) < 2:
        return
    scale = R0 / np.mean([r["objective"] for r in fds.values()])
    a = {c: {s: scale * adjoint(r, c, diffuse) for s, r in adj.items()} for c in CONTROLS}
    for h in WIDTHS:
        vec, ref, noise = [], [], 0.0
        for c in CONTROLS:
            f = {s: scale * r["fd"][f"{c}_{h}"] for s, r in fds.items()}
            (am, ase), (fm, fse) = mean_se(a[c].values()), mean_se(f.values())
            d, se = gap(a[c], f)
            closed = ""
            if mach:
                lo, hi = (free_molecular_drag(c, s * h, diffuse, mach) for s in (-1, 1))
                value = R0 * (hi - lo) / (2 * h) / free_molecular_drag(c, 0.0, diffuse, mach)
                closed = f"  collisionless {value:+.4f}"
            print(f"  h {h:<6} {c:10s} adj {am:+.4f}+-{ase:.4f}  fd {fm:+.4f}+-{fse:.4f}  "
                  f"z {d / se:+.1f}{closed}")  # fmt: skip
            vec.append(am)
            ref.append(fm)
            noise += ase**2 + fse**2
        vec, ref = np.array(vec), np.array(ref)
        size = np.linalg.norm(ref)
        print(f"    vector error {100 * np.linalg.norm(vec - ref) / size:.1f} % "
              f"(expected {100 * noise**0.5 / size:.1f} %), cosine "
              f"{vec @ ref / np.linalg.norm(vec) / size:.4f}")  # fmt: skip


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("examples/mesh/results/fitgate"))
    root = p.parse_args().root
    for name in CASES:
        report(root, name)
