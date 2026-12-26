"""Aspect-ratio optimisation with an analytic reference: a circle (2-D ``ellipse`` case) or
sphere (3-D ``spheroid`` case) squashed in ``y`` to semi-axes ``(R, s R[, R])``, cost

    J(s) = D(s) - lam V(s)

(``D`` the windowed drag, ``V`` the body's volume -- its area in 2-D -- ``pi R^2 s`` or
``4/3 pi R^3 s``).  Every area measure grows with ``s`` like the drag, so the volume enters
with a minus sign (area is rewarded, drag is paid for); the optimum is where
``dD/ds = lam dV/ds``.  The free-molecular reference ``D_ref(s)``
(:mod:`ellipsoid_reference`, half-range stream as the inlet produces it) fixes ``lam`` so
that the reference optimum is ``--s-target`` (default 0.35, where ``D`` is strongly
curved; the drag is nearly linear in ``s`` above ~0.6, so an optimum there would be
ill-conditioned).

    python3 -m examples.mesh.optimize_squash --iterations 15 --seeds-per-iterate 4

Each iterate evaluates ``dD/ds`` by the ensemble adjoint (``examples.ensemble_mesh``
``shape_terms`` on the level-set body, one ``grad_x lambda`` variant, chained to ``s``
through :func:`ensemble_mesh.control_gradient`), adds the exact ``-lam dV/ds``, and steps
``s <- s - eta J'``, ``eta = --step-scale / D_ref''(s_target)`` (a fixed step sized by the
reference curvature at the optimum; ``0 < eta D'' < 2`` on the whole path from ``s = 1`` is
what keeps plain gradient descent stable).  Common random numbers across iterates.
Artifacts: ``results/optimize_squash/<tag>/history.json`` (per iterate ``s``, the drag and
gradient means and SEs, the reference ``D_ref``, ``dD_ref/ds`` and ``J'_ref`` at the same
``s``); ``--plot`` draws ``figures/optimize_squash_<tag>.png`` from it.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_command_buffer=")

import jax
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ellipsoid_reference as E
import forward as F

from examples import ensemble_mesh as EM
from jax_dsmc import ensemble_backward

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results", "optimize_squash")
FIGURES = os.path.join(HERE, "figures")


def default_config():
    cfg = EM.default_config()
    cfg.update(
        {
            "case": "ellipse",
            "body": "levelset",
            "fnum_scale": 1.0,
            "levelset_h": 0.0625,
            "levelset_samples": 16,
            "grazing": 0.05,
            # the stratified fit biases the mode2 gradient (2026-09-25 diagnostic); the
            # unstratified pool matched FD there
            "value_class": "none",
            "s0": 1.0,
            "s_target": 0.35,
            "step_scale": 0.8,
            "iterations": 15,
            "seeds_per_iterate": 4,
            "seed_start": 32,
            "variant": "along_pool",
            "neighbors": 32,
            "timing_band": 0.2,
            "tag": "",
        }
    )
    return cfg


def reference(cfg, s):
    """``(D_ref, dD_ref/ds, d2D_ref/ds2, dV/ds)`` of the case at ``s``."""
    c = F.CASES[cfg["case"]]
    args = (c["radius"], F.NRHO, E.MASS_AR, F.TEMP, F.VSTREAM)
    fn = E.drag_2d if c["dim"] == 2 else E.drag
    d, dd = fn(s, *args)
    h = 1e-4
    d2 = (fn(s + h, *args)[1] - fn(s - h, *args)[1]) / (2 * h)
    dv = E.area_2d(s, c["radius"])[1] if c["dim"] == 2 else E.volume(s, c["radius"])[1]
    return d, dd, d2, dv


def _se(a):
    a = np.asarray(a, dtype=float)
    return float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else float("nan")


def seed_gradient(cfg, s, seed):
    """One seed's windowed drag and ``dD/ds`` at ``s`` (the chosen variant: pathwise +
    score + silhouette, the runner's reported gradient)."""
    run = dict(cfg, squash=float(s))
    all_terms, info, st = EM.shape_terms(
        run,
        jax.random.key(cfg["seed_start"] + seed),
        None,
        "squash_y",
        cfg["neighbors"],
        cfg["timing_band"],
        (cfg["variant"],),
    )
    terms = all_terms[cfg["variant"]]
    pick = functools.partial(EM.control_gradient, run, "squash_y", st["grid"])
    parts = {k: pick(getattr(terms, k)) for k in ("pathwise_tally", "pathwise_x", "pathwise_v")}
    grad = pick(terms.pathwise) + pick(terms.score) + pick(terms.silhouette)
    return info["objective"], grad, parts, info


def run(cfg, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "history.json"
    saved = json.loads(path.read_text()) if path.exists() else None
    rows = saved["rows"] if saved else []
    _d, dd_t, d2_t, dv = reference(cfg, cfg["s_target"])
    lam = dd_t / dv  # reference optimum at s_target
    eta = cfg["step_scale"] / d2_t
    s = rows[-1]["s_next"] if rows else cfg["s0"]
    while len(rows) < cfg["iterations"]:
        t0 = time.time()
        per = [seed_gradient(cfg, s, i) for i in range(cfg["seeds_per_iterate"])]
        drag = np.array([p[0] for p in per])
        grad = np.array([p[1] for p in per])
        d_ref, dd_ref, _, _ = reference(cfg, s)
        jprime = float(grad.mean()) - lam * dv
        s_next = s - eta * jprime
        row = {
            "iterate": len(rows),
            "s": s,
            "drag": float(drag.mean()),
            "drag_se": _se(drag),
            "dD_ds": float(grad.mean()),
            "dD_ds_se": _se(grad),
            "parts": {k: float(np.mean([p[2][k] for p in per])) for k in per[0][2]},
            "J": float(drag.mean()) - lam * (dv * s),
            "J_prime": jprime,
            "D_ref": d_ref,
            "dD_ref_ds": dd_ref,
            "J_prime_ref": dd_ref - lam * dv,
            "s_next": s_next,
            "hits": float(np.mean([p[3]["hits"] for p in per])),
            "stuck": float(np.sum([p[3]["stuck"] for p in per])),
            "seconds": time.time() - t0,
        }
        rows.append(row)
        path.write_text(
            json.dumps(
                {
                    "config": cfg,
                    "lam": lam,
                    "eta": eta,
                    "s_star_ref": cfg["s_target"],
                    "rows": rows,
                },
                indent=1,
            )
            + "\n"
        )
        print(
            f"iterate {row['iterate']}: s {s:.4f}  D {row['drag']:.4e} (ref {d_ref:.4e})  "
            f"dD/ds {row['dD_ds']:.4e} ± {row['dD_ds_se']:.1e} (ref {dd_ref:.4e})  "
            f"J' {jprime:+.3e}  -> s {s_next:.4f}  {row['seconds']:.0f}s",
            flush=True,
        )
        s = s_next


def plot(out: Path, path_fig: str):
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    h = json.loads((out / "history.json").read_text())
    cfg, rows, lam = h["config"], h["rows"], h["lam"]
    it = np.array([r["iterate"] for r in rows])
    s = np.array([r["s"] for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    blue, orange, grey = "#2a78d6", "#eb6834", "#8a8a86"
    ax = axes[0]
    ax.plot(it, s, "o-", color=blue, ms=4, label="iterate")
    ax.axhline(h["s_star_ref"], color=grey, ls="--", lw=1, label="reference optimum")
    ax.set_xlabel("iterate")
    ax.set_ylabel("y semi-axis factor s")
    ax.legend(fontsize=7, frameon=False)
    ax = axes[1]
    grid = np.linspace(min(0.15, s.min()), max(1.0, s.max()), 200)
    ref = np.array([reference(cfg, x)[1] for x in grid])
    ax.plot(grid, ref * 1e20, color=grey, lw=1.5, label="free-molecular reference dD/ds")
    ax.errorbar(
        s, [r["dD_ds"] * 1e20 for r in rows], yerr=[2 * np.nan_to_num(r["dD_ds_se"]) * 1e20 for r in rows],
        fmt="o", color=blue, ms=4, capsize=2, label="adjoint dD/ds (+-2 SE)",
    )  # fmt: skip
    ax.axhline(lam * reference(cfg, 1.0)[3] * 1e20, color=orange, lw=1, ls=":", label="lam dV/ds")
    ax.set_xlabel("s")
    ax.set_ylabel("dD/ds  [1e-20]")
    ax.legend(fontsize=7, frameon=False)
    ax = axes[2]
    ax.plot(s, [r["drag"] * 1e20 for r in rows], "o", color=blue, ms=4, label="in-box drag")
    ax.plot(
        grid, [reference(cfg, x)[0] * 1e20 for x in grid], color=grey, lw=1.5, label="reference"
    )
    ax.set_xlabel("s")
    ax.set_ylabel("windowed drag  [1e-20 N/m]")
    ax.legend(fontsize=7, frameon=False)
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.suptitle(
        f"{cfg['case']} squashed in y: J = D - lam V, reference optimum s* = {h['s_star_ref']}",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path_fig, dpi=150)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    cfg = default_config()
    for k, v in cfg.items():
        p.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    p.add_argument("--pullback", default="virtual", choices=("virtual", "sequential"))
    # collisionless case: the virtual pull-back's partners do no work (optimize.py)
    p.add_argument("--substeps", type=int, default=1)
    p.add_argument("--partners", type=int, default=2)
    p.add_argument("--plot", action="store_true")
    args = p.parse_args(argv)
    cfg = {k: getattr(args, k) for k in cfg}
    ensemble_backward.configure(args.pullback, args.substeps, args.partners, "staged")
    tag = cfg["tag"] or f"{cfg['case']}_S{cfg['seeds_per_iterate']}_st{cfg['s_target']:g}"
    out = Path(RESULTS) / tag
    if args.plot:
        plot(out, os.path.join(FIGURES, f"optimize_squash_{tag}.png"))
        return
    run(cfg, out)


if __name__ == "__main__":
    main()
