"""The gate of the value field (chem_adjoint.tex, "Formulations for scarce species").

``box``: a 0-D reacting gas with a known exact answer (``value_box.py``).  For every formulation the
gradients, their standard errors over blocks of cells and seeds, and the error of the carried values
at every step.  A formulation passes when every gradient is within 2 s.e. of the truth *and* its s.e.
is at most 5 % of it, and the error of the carried values does not grow with the horizon.

``thin``: carried values of an inert flow (the disk dumps).  A random part of the particles plays the
scarce species; the fields fitted to it are scored on the values and collision increments of *other
seeds*, noise and bias apart (``value_thin.py``).

    python3 examples/chem/value_gate.py box --x 0.01 --nu 0.5 --steps 40 --seconds 60 --out F.json
    python3 examples/chem/value_gate.py thin --dump DIR/c10_diff_m2 --out F.json
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import time
from pathlib import Path

import jax
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]

import value_box as vb  # noqa: E402
import value_thin  # noqa: E402

from jax_dsmc.chem import fields  # noqa: E402

jax.config.update("jax_enable_x64", True)


# --- the box ------------------------------------------------------------------


def field_config(args, reference="majority") -> fields.FieldConfig:
    return fields.FieldConfig(
        reference=reference, levels=args.levels, adapt=args.adapt, adapt_rest=args.adapt_rest, guard=args.guard, pool=args.pool,
        pool_count=args.pool_count,
    )  # fmt: skip


def box(args):
    """Runs seeds until ``--seconds`` are used; returns the table as a dictionary."""
    prob = (0.0, 0.0, 0.0) if args.inert else tuple(args.prob)
    case = vb.Case(args.x, args.nu, args.steps, prob, args.n_cell, args.cells, args.noise,
                   args.substeps, args.partners, args.probes)  # fmt: skip
    plan = vb.Plan(case, field_config(args))
    truth, values = vb.exact(case)
    modes = vb.modes_of(args.modes, args.nu)
    grads, rms, checks, reward, begun = [], [], [], [], None
    for seed in range(args.first, args.first + args.seeds):
        out = jax.device_get(vb.run(jax.random.key(seed), modes, plan, values))
        begun = begun or time.time()  # the first run compiles
        grads.append(out[0])
        rms.append(out[1])
        checks.append(out[2])
        reward.append(out[3])
        if time.time() - begun > args.seconds:
            break
    spent = (time.time() - begun) / max(1, len(grads) - 1)
    g = np.concatenate(grads, axis=-1)
    g[~np.isfinite(g)] = np.nan  # a block of cells without X at the start
    mean, error = np.nanmean(g, -1), np.nanstd(g, -1, ddof=1) / np.sqrt(np.isfinite(g).sum(-1))
    return {
        "case": case._asdict(), "field": vars(args), "modes": args.modes, "seeds": len(grads),
        "seconds_per_seed": spent, "checks": np.sum(checks, axis=0).tolist(),
        "reward": np.mean(reward, axis=0).tolist(),
        "truth": truth.tolist(), "mean": mean.tolist(), "error": error.tolist(),
        "rms": np.sqrt(np.mean(np.square(rms), axis=0)).tolist(),
    }  # fmt: skip


def verdict(truth, mean, error):
    """``ok`` | ``bias`` | ``noisy`` (inconclusive) per gradient."""
    size = np.maximum(np.abs(truth), 1e-12)
    off = np.abs(mean - truth) > 2.0 * error
    return np.where(off, "bias", np.where(error <= 0.05 * size, "ok", "noisy"))


def show_box(out):
    truth, mean, error = (np.array(out[k]) for k in ("truth", "mean", "error"))
    print("clipped, majorant, slots, lists, own events lost:", out["checks"], "seeds", out["seeds"],
          f"s/seed {out['seconds_per_seed']:.2f}")  # fmt: skip
    for r, name in enumerate(vb.REWARDS):
        print(
            f"\nreward: {name}\n{'':12s}{'exact':>10s}" + "".join(f"{m:>22s}" for m in out["modes"])
        )
        for p, parameter in enumerate(vb.PARAMETERS):
            if abs(truth[p, r]) < 1e-9 and np.all(np.abs(mean[:, p, r]) < 1e-9):
                continue
            cells = [
                f"{mean[m, p, r]:9.4f}+-{error[m, p, r]:6.4f}({(mean[m, p, r] - truth[p, r]) / max(error[m, p, r], 1e-12):+4.1f})"
                for m in range(len(out["modes"]))
            ]
            print(f"{parameter:12s}{truth[p, r]:10.4f} " + "".join(cells))
    rms = np.array(out["rms"])
    steps = rms.shape[2]
    at = np.unique(np.linspace(0, steps - 1, 5).astype(int))[::-1]
    for i, s in enumerate(("X", "B")):
        print(f"\nrms error of carried values of {s}, steps before the end: {steps - at}")
        for m, name in enumerate(out["modes"]):
            row = ["/".join(f"{a:.2f}" for a in rms[m, i, k]) for k in at]
            print(f"  {name:3s} " + "  ".join(row))


def thin(args):
    return value_thin.run(
        functools.partial(field_config, args), args.dump, list(range(args.seeds)), args.at,
        args.fractions, args.keep, args.shift, args.gap,
    )  # fmt: skip


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    b = sub.add_parser("box")
    for name, default in (("x", 0.01), ("nu", 0.5), ("noise", 1.0), ("seconds", 60.0)):
        b.add_argument(f"--{name}", type=float, default=default)
    for name, default in (("steps", 20), ("n-cell", 200), ("cells", 64), ("substeps", 2),
                          ("partners", 4), ("probes", 0), ("seeds", 1000), ("first", 0)):  # fmt: skip
        b.add_argument(f"--{name}", type=int, default=default)
    b.add_argument("--prob", type=float, nargs=3, default=vb.Case().prob,
                   help="reaction probabilities: branching, termination, X + X")  # fmt: skip
    b.add_argument("--inert", action="store_true")
    b.add_argument("--modes", nargs="+", default=["F", "R", "HF", "HR"])
    d = sub.add_parser("thin")
    d.add_argument("--dump", required=True, help="path and name up to _s<seed>.npz")
    d.add_argument("--seeds", type=int, default=8)
    d.add_argument("--at", type=int, nargs="+", default=[60, 120, 180])
    d.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.01, 0.001])
    d.add_argument("--keep", type=float, default=1.0, help="part of all particles kept")
    d.add_argument("--shift", type=float, default=0.0)
    d.add_argument("--gap", type=float, default=2.0)
    c = fields.FieldConfig()
    for q in (b, d):
        for name, kind in (("levels", int), ("adapt", float), ("adapt-rest", float), ("guard", float), ("pool", int),
                           ("pool-count", float)):  # fmt: skip
            q.add_argument(f"--{name}", type=kind, default=getattr(c, name.replace("-", "_")))
        q.add_argument("--out")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    out = {"box": box, "thin": thin}[args.what](args)
    (show_box if args.what == "box" else value_thin.show)(out)
    if args.out:
        Path(args.out).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
