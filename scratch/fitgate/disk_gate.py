"""The 2-D disk gates through exactly the 3-D estimator: level-set hits and flight reference, no
analytic circle, no offline disk correction, at any particle density.  The FDs of the same gates
exist (reference_fd ladders); ``--fnum`` sets the density (~250 / fnum per free cell).
``--final``: the paper's adjoint alone; ``--setting``: with one numerical setting changed."""

import argparse
import json
from pathlib import Path
import time

import jax
import numpy as np
import variant_gate as gates
from level_gate import DIFFUSE

from examples import ensemble_mesh as em
from jax_dsmc import ensemble_backward, shape

CONTROLS = ("radius", "mode2", "mode2s", "bump_nose", "bump_side")
GATES = ("c10_spec", "c25_spec_m2", "c10_spec_M3_kn02", "c10_diff_M3_kn02", "c10_hot_m2",
         "c25_diff_m2", "c10_diff_kn10_m2", "c10_spec_kn10", "c10_spec_h1000",
         "c10_spec_M032_h1000", "c10_diff_M032_h1000")  # fmt: skip
OUT = Path("examples/mesh/results/fitgate/disk_level")
PARTS = ("pathwise_x", "pathwise_v", "pathwise_tally", "score", "timing", "silhouette", "order")



def apply_setting(name, cfg, basis):
    """``reference_gate.SETTINGS[name]`` on ``cfg``, the fits' leverage bounds included:
    ``(basis, (substeps, partners))``."""
    from reference_gate import SETTINGS  # noqa: PLC0415 -- these runs only

    changes, sampling, guard = SETTINGS[name]
    if "silhouette_band" in changes and not cfg["silhouette_band"]:
        raise ValueError("this wall has no silhouette band")
    cfg.update(changes)
    if guard != 32:
        for key, spec in shape.WALL_VARIANTS.items():
            shape.WALL_VARIANTS[key] = tuple(
                v.replace("guard32", f"guard{guard}").replace("slope32", f"slope{guard}")
                if isinstance(v, str) else v for v in spec
            )  # fmt: skip
    return basis.replace("guard32", f"guard{guard}"), sampling


def run(args, *, names=None):
    cfg, parameter, _, start, _ = gates.reference_config(args.gate)
    cfg.update(
        fnum_scale=args.fnum, hit_map=True, map_wall_partners=True, compact_frame=True,
        level_map=True, level_flight=True, shape_batch=1, membership_band=0.0,
        order_form=DIFFUSE["order_form"] if cfg["acc"] else "wall",
    )  # fmt: skip
    if args.final:
        cfg["flight_weight"] = "distance"
    basis = ensemble_backward.CELL_BASIS + (":pool1" if args.pooled else "")
    sampling = (4, 8)
    if args.setting:
        basis, sampling = apply_setting(args.setting, cfg, basis)
    ensemble_backward.configure("virtual", *sampling, "staged", basis)
    if args.smoke:
        cfg.update(fnum_scale=32.0, warmup=190 if cfg["mach"] >= 10 else 600, steps=20, window=10)
        cfg.update(timing_band=4.0, a_max=256 if args.gate == "c25_diff_m2" else cfg["a_max"])
    folder = "smoke" if args.smoke else f"f{args.fnum:g}" + ("_pool1" if args.pooled else "")
    dest = args.out / (args.setting or "") / folder
    dest.mkdir(parents=True, exist_ok=True)
    if names is None:
        names = ("wf_arrival", "wf_band") if cfg["acc"] else ("wf_weight_along",)
        names = names[:1] if args.final else names
    for seed in range(*args.seeds):
        path = dest / f"{args.gate}_{seed}.json"
        if path.exists():
            continue
        t0 = time.perf_counter()
        terms, info, setup = em.shape_terms(
            cfg, jax.random.key(start + seed), None, parameter, 32, cfg["timing_band"], names
        )
        assert not info["stuck"]
        controls = {}
        for c in CONTROLS:
            parts, volume = gates.terms_row(cfg, c, terms, setup)
            controls[c] = {
                "terms": parts,
                "volume": volume,
                "total": {k: volume + sum(p[n] for n in PARTS) for k, p in parts.items()},
            }
        row = dict(
            gate=args.gate, seed=seed, seed_start=start, fnum_scale=cfg["fnum_scale"],
            backward_basis=basis, order_form=cfg["order_form"], controls=controls,
            seconds=time.perf_counter() - t0, **info,
        )  # fmt: skip
        stats = jax.devices()[0].memory_stats() or {}
        row["peak_bytes"] = stats.get("peak_bytes_in_use")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, allow_nan=False))
        tmp.replace(path)
        print(args.gate, seed, {c: r["total"] for c, r in controls.items()}, row["seconds"],
              flush=True)  # fmt: skip


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gate", choices=GATES)
    p.add_argument("--seeds", type=int, nargs=2, required=True)
    p.add_argument("--fnum", type=float, default=2.0)
    p.add_argument("--pooled", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--final", action="store_true", help="the paper's adjoint alone")
    p.add_argument("--setting", help="one of reference_gate.SETTINGS")
    p.add_argument("--out", type=Path, default=OUT)
    run(p.parse_args())
