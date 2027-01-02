"""The final shape of an optimisation: the mean of its last iterates, and its force on new seeds.

Once the drag has levelled off the iterates wander about the optimum by the step length.  Their
mean level set (the map from the design field is linear, so it is as smooth as any of them, and
only its area needs a uniform shift) has the shape without that wander.  The objective is then
measured with independent random numbers on the mean and on the last iterate, so that neither
the choice of an iterate nor the run's own seeds bias it.  A mean over iterates that are still
descending lags behind them: ``drift`` is the fitted relative change of the objective over the
averaged iterates and ``settled`` whether it is below ``SETTLED`` or within two standard errors.

Writes ``average.npy`` (coefficients) and ``average.json`` to the run's folder; seeds already
there are kept.

    PYTHONPATH=.:examples/mesh python3 -m examples.mesh.average --tag TAG [--last 20] [--seeds 8]
"""

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optimize

from examples import ensemble_mesh as EM
from jax_dsmc.mesh import topology

FIRST_SEED = 100_000  # no optimisation or gate uses these
SETTLED = 0.03


def mean_coefficients(folder, iterates):
    return np.mean([np.load(folder / f"coef_{k}.npy").astype(np.float64) for k in iterates], axis=0)


def drift(objectives):
    """``(change, standard error)`` of a straight line over ``objectives``, over their mean."""
    y = np.asarray(objectives, float)
    x = np.linspace(-0.5, 0.5, len(y))
    slope = x @ y / (x @ x)
    rest = y - y.mean() - slope * x
    se = np.sqrt(rest @ rest / (len(y) - 2) / (x @ x))
    return float(slope / y.mean()), float(se / y.mean())


def averaged(folder, history, cfg, last):
    """``(level set, facts)`` of the mean of the bodies entering the last ``last`` iterates,
    its area (volume) brought back to theirs."""
    n = len(history["rows"])
    iterates = range(n - last, n)
    if last < 3 or iterates.start < 1:
        raise ValueError(f"--last {last} with {n} iterates")
    grid, ls = optimize.initial_levelset(cfg)
    lo, hi = np.asarray(grid.lo), np.asarray(grid.hi)
    ls = dataclasses.replace(ls, coef=jnp.asarray(mean_coefficients(folder, iterates)))
    target = float(np.mean([history["rows"][k]["area"] for k in iterates]))
    before = float(optimize.L.body_volume(ls, lo, hi, 4))
    ls, shift = optimize.project_area(ls, target, lo, hi)
    change, se = drift([history["rows"][k]["objective"] for k in iterates])
    return ls, {
        "iterates": [iterates.start, iterates.stop - 1],
        "area": target,
        "area_before_shift": before,
        "area_shift": float(shift),
        "pieces": topology.pieces(optimize.knot_values(ls)),
        "drift": change,
        "drift_se": se,
        "settled": bool(abs(change) < max(SETTLED, 2 * se)),
    }


def measure(cfg, ls, seed):
    """The objective and force on ``ls`` from an empty box with random numbers ``seed``."""
    *_, tallies, setup = EM.forward(cfg, "radius", None, jax.random.key(seed), False, body=ls)
    params, dim = setup["params"], setup["static"].D
    scale = float(params.fnum[0]) / (cfg["window"] * float(params.dt))
    forces = [float(f) for f in EM.objective_forces(cfg, tallies, dim, scale)]
    if not np.all(np.isfinite(forces)) or forces[0] <= 0.0:
        raise FloatingPointError(f"seed {seed}: force {forces}")
    return {
        "seed": seed,
        "objective": EM.objective_value(cfg, tallies, dim, scale),
        "forces": forces,
    }


def summary(rows, drag0):
    d = np.array([r["forces"][0] for r in rows]) / drag0
    return {"drag": float(d.mean()), "drag_se": float(d.std(ddof=1) / len(d) ** 0.5)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    p.add_argument("--last", type=int, default=20)
    p.add_argument("--seeds", type=int, default=8)
    args = p.parse_args(argv)
    if args.seeds < 2:
        p.error("--seeds needs at least 2")
    folder = Path(optimize.RESULTS) / args.tag
    history = json.loads((folder / "history.json").read_text())
    cfg = {**optimize.default_config(), **history["config"]}
    if len(history["rows"]) < cfg["iterations"] and not history.get("converged"):
        raise SystemExit(f"{args.tag}: {len(history['rows'])} of {cfg['iterations']} iterates")
    ls, facts = averaged(folder, history, cfg, args.last)
    path = folder / "average.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    same = saved.get("iterates") == facts["iterates"]
    runs = saved["runs"] if same else {"average": [], "last": []}
    np.save(folder / "average.npy", np.asarray(ls.coef))
    last = jnp.asarray(np.load(folder / f"coef_{len(history['rows'])}.npy"))
    bodies = {"average": ls, "last": dataclasses.replace(ls, coef=last)}
    print(args.tag, facts, flush=True)
    first = history["rows"][0]
    drag0 = first.get("drag", first["objective"])
    out = {**facts, "drag_0": drag0, "runs": runs}
    for seed in range(FIRST_SEED, FIRST_SEED + args.seeds):
        for name, body in bodies.items():
            if seed in {r["seed"] for r in runs[name]}:
                continue
            t0 = time.time()
            row = measure(cfg, body, seed)
            runs[name].append(row)
            if len(runs[name]) > 1:
                out[name] = summary(runs[name], drag0)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(out))
            tmp.replace(path)
            print(f"  seed {seed} {name:8s} D/D0 {row['forces'][0] / drag0:.4f}"
                  f"  {time.time() - t0:.0f} s", flush=True)  # fmt: skip
    print({k: out.get(k) for k in ("average", "last", "drift", "drift_se", "settled")}, flush=True)


if __name__ == "__main__":
    main()
