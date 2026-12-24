"""Per-step GPU time of the polygon forward (scratch/perf/profile/forward_polygon, from
profile_forward.py) by what the work is, each kernel attributed through the optimised HLO
dump's source metadata (XLA_FLAGS=--xla_dump_to=/tmp/hlo_poly, scratch/perf/dump_run.py),
against SPARTA's whole step on one core -> examples/mesh/figures/forward_step_breakdown.png
and scratch/perf/profile/forward_breakdown.json.

    python3 scratch/perf/forward_breakdown.py /tmp/hlo_poly
"""

import glob
import json
import os
import re
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
# (substring of "file:line" or of the op path, category): first match wins
# (file, first line, last line | None for any, category) on the kernel's root source
# location, then (op-path substring, category); first match wins
LINES = [
    ("wall_adjoint.py", 25, 43, "epsilon conditional time (unused at epsilon = 0)"),
    ("wall_adjoint.py", 715, 716, "epsilon conditional time (unused at epsilon = 0)"),
    ("wall_adjoint.py", 364, 447, "wall events: draws + diffuse re-emission for every slot"),
    ("sampling.py", 0, None, "wall events: draws + diffuse re-emission for every slot"),
    ("inflow.py", 200, 258, "inflow velocity: 64-step inverse-CDF bisection"),
    ("geometry.py", 0, None, "surface search: box faces + polygon candidates"),
    ("ntc.py", 0, None, "NTC slot scan (no collisions accepted)"),
    ("vss.py", 0, None, "NTC slot scan (no collisions accepted)"),
    ("safe.py", 0, None, "NTC slot scan (no collisions accepted)"),
    ("sort.py", 0, None, "cell sort"),
    ("inflow.py", 0, None, "inflow: positions, slot assignment, entrant tracking"),
    ("surface.py", 0, None, "surface tallies"),
    ("wall_adjoint.py", 0, None, "tracker bookkeeping (passes, lane, epilogue)"),
]
PATHS = [
    ("inflow_velocities", "inflow velocity: 64-step inverse-CDF bisection"),
    ("collide", "NTC slot scan (no collisions accepted)"),
    ("inflow", "inflow: positions, slot assignment, entrant tracking"),
    ("surface_search", "surface search: box faces + polygon candidates"),
    ("move", "tracker bookkeeping (passes, lane, epilogue)"),
]


def classify(location, path):
    if location:
        name, line = location.rsplit(":", 1)
        line = int(line)
        for f, lo, hi, cat in LINES:
            if name == f and line >= lo and (hi is None or line <= hi):
                return cat
    return next((c for key, c in PATHS if key in path), "other")


def fusion_sources(dump):
    """{fusion name: 'file:line' of its root's metadata} from the optimised HLO text."""
    path = glob.glob(os.path.join(dump, "*jit__run*after_optimizations.txt"))[0]
    out = {}
    for line in open(path):
        m = re.match(
            r"\s*(?:ROOT )?%?([\w.\-]+) = .*?source_file=\"([^\"]+)\" source_line=(\d+)", line
        )
        if m:
            out.setdefault(m.group(1), f"{os.path.basename(m.group(2))}:{m.group(3)}")
    return out


def main(dump):
    src = fusion_sources(dump)
    base = os.path.join(HERE, "profile", "forward_polygon")
    ev = np.load(os.path.join(base, "events.npz"))["events"]
    tables = json.load(open(os.path.join(base, "events.json")))
    ops, kern = tables["op"], tables["kernel"]
    steps = 200
    cats = {}
    for o, k, d in zip(ev[:, 3].astype(int), ev[:, 4].astype(int), ev[:, 1], strict=True):
        name = re.sub(r"_(\d+)$", r".\1", kern[k])
        cat = classify(src.get(name, src.get(kern[k], "")), ops[o])
        cats[cat] = cats.get(cat, 0.0) + d / 1e6 / steps
    scopes = json.load(open(os.path.join(HERE, "profile", "forward_scopes.json")))["polygon"]
    wall_ms = scopes["wall_seconds_200_steps"] / steps * 1e3
    busy_ms = sum(cats.values())
    cats["GPU idle: launches, syncs"] = wall_ms - busy_ms
    sparta = []
    for line in open(os.path.join(HERE, "bench_sparta.txt")).readlines()[1:]:
        b, r, _rep, secs, *_ = line.split()
        if b == "serial":
            sparta.append(float(secs))
    sparta_ms = min(sparta)  # per 1000 steps -> ms per step
    json.dump({"ms_per_step": cats, "wall_ms": wall_ms, "sparta_serial_ms": sparta_ms},
              open(os.path.join(HERE, "profile", "forward_breakdown.json"), "w"), indent=1)  # fmt: skip
    order = sorted(cats.items(), key=lambda t: -t[1])
    fig, ax = plt.subplots(figsize=(10, 4.4))
    y = np.arange(len(order))[::-1]
    colours = ["#c9c9c4" if "idle" in c else "#2a78d6" for c, _v in order]
    ax.barh(y, [v for _c, v in order], color=colours)
    for yi, (_c, v) in zip(y, order, strict=True):
        ax.text(v, yi, f" {v:.2f} ms", va="center", fontsize=7.5)
    ax.axvline(sparta_ms, color="#eb6834", lw=1.5)
    ax.text(sparta_ms, y[0] + 0.6, f" SPARTA's whole step, 1 core: {sparta_ms:.2f} ms", color="#eb6834",
            fontsize=7.5)  # fmt: skip
    ax.set_yticks(y)
    ax.set_yticklabels([c for c, _v in order], fontsize=7.5)
    ax.set_xlabel("ms per step")
    ax.set_title(
        f"polygon circle forward, steady state (~46k particles, 60k slots), RTX 3050 Ti float64: "
        f"{wall_ms:.1f} ms/step wall",
        fontsize=8.5,
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(
        os.path.join(ROOT, "examples", "mesh", "figures", "forward_step_breakdown.png"), dpi=150
    )
    for c, v in order:
        print(f"{v:6.3f} ms  {c}")
    print("wall", wall_ms, "sparta", sparta_ms)


if __name__ == "__main__":
    main(sys.argv[1])
