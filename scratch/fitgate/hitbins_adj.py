"""hitsel, the adjoint side (2026-12-11): each estimator's wall-hit slope summed by bin.

The shape VJP's per-step fits (``shape.node_gradients`` / ``shape.frame_gradients``) and the
identities that rebuild their slope (``shape.along_flight``: production; ``shape.wall_split``:
the wall-frame split) are wrapped here, from outside: on every body-hit slot of every
captured step the rebuilt ``g . n`` and ``g . t_aft`` at the post-move state, their parts
proportional to T (the identity evaluated at T and at 0) and the raw fit's, summed on the
device into :data:`hitbins.ROWS` x :data:`hitbins.COLS` (and the tangential regions) and
handed to the host per step (``jax.debug.callback``).  The estimator of each call is its
position in the step's fit loop (VARIANTS order), counted at trace time.  The production
code is untouched; the totals are the gate's own (``terms``, ``volume`` as variant_gate).

    PYTHONPATH=. python3 scratch/fitgate/hitbins_adj.py --gate c10_spec_hm --seeds 0 8
    PYTHONPATH=. python3 scratch/fitgate/hitbins_adj.py --gate c10_spec_hm --seeds 0 1 --smoke
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time

# jax.debug.callback hands its inputs to the host through a CPU device: the cluster's
# JAX_PLATFORMS=cuda has none (hitsel 2026-12-11, every adjoint job); cuda stays the default
if os.environ.get("JAX_PLATFORMS") and "cpu" not in os.environ["JAX_PLATFORMS"]:
    os.environ["JAX_PLATFORMS"] += ",cpu"

import jax  # noqa: E402
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
import hitbins as HB  # noqa: E402
import variant_gate as V  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc import ensemble_backward, shape  # noqa: E402

jax.config.update("jax_enable_x64", True)
NAMES = ("cell_along_pool_plane", "cellwf_split_pool_plane", "cellwf_split_wall_pool_plane")
ORIGINAL = {k: getattr(shape, k) for k in ("node_gradients", "frame_gradients", "along_flight",
                                           "wall_split")}  # fmt: skip
STATE = {"calls": 0, "stash": None, "inside": False, "fits": ()}
ACC = {}


def _accumulate(fit, table, tan):
    name = STATE["fits"][int(fit)]
    b, t = ACC.setdefault(name, [np.zeros(table.shape), np.zeros(tan.shape)])
    b += np.asarray(table)
    t += np.asarray(tan)


def _remember(x, alive, grid, direction):
    """At the fit call (trace time): the estimator's index and the slots' state."""
    if STATE["inside"]:
        return
    fit = STATE["calls"] % len(STATE["fits"])
    STATE["calls"] += 1
    STATE["stash"] = (fit, x, alive, grid, direction)


def node_gradients(x, v, alive, lam, grid, *args, **kw):
    _remember(x, alive, grid, kw.get("direction"))
    STATE["inside"] = True
    try:
        return ORIGINAL["node_gradients"](x, v, alive, lam, grid, *args, **kw)
    finally:
        STATE["inside"] = False


def frame_gradients(x, v, alive, lam, grid, *args, **kw):
    _remember(x, alive, grid, kw.get("direction"))
    STATE["inside"] = True
    try:
        return ORIGINAL["frame_gradients"](x, v, alive, lam, grid, *args, **kw)
    finally:
        STATE["inside"] = False


def _record(identity, gx, v, t_k, out):
    """Bin the rebuilt slope ``out`` (``identity(gx, v, ..., t_k)``) of the stashed slots."""
    fit, x, alive, grid, direction = STATE["stash"]
    STATE["stash"] = None
    hit = alive & jnp.any(direction != 0.0, axis=1)
    n, t_aft, masks = HB.features(x, v, grid)
    zero_t = identity(jnp.zeros_like(t_k))
    cos4, cos2 = HB.control_weights(x)
    g_n = jnp.sum(out * n, axis=1)
    g_t = jnp.sum(out * t_aft, axis=1)
    cols = jnp.stack((jnp.ones_like(g_n), g_n, g_n - jnp.sum(zero_t * n, axis=1),
                      jnp.sum(gx * n, axis=1), g_n * cos4, g_n * cos2), axis=1)  # fmt: skip
    cols = jnp.where(hit[:, None], cols, 0.0)
    table = masks.astype(cols.dtype).T @ cols
    tcols = jnp.stack((g_t, g_t - jnp.sum(zero_t * t_aft, axis=1), jnp.sum(gx * t_aft, axis=1)),
                      axis=1)  # fmt: skip
    tcols = jnp.where(hit[:, None], tcols, 0.0)
    tan = HB.tan_masks(x).astype(cols.dtype).T @ tcols
    jax.debug.callback(_accumulate, fit, table, tan)


def along_flight(gx, v, lam_timing):
    out = ORIGINAL["along_flight"](gx, v, lam_timing)
    if STATE["stash"] is not None and not STATE["inside"]:
        identity = functools.partial(ORIGINAL["along_flight"], gx, v)
        _record(identity, gx, v, lam_timing, out)
    return out


def wall_split(gx, v, normal, lam_timing):
    STATE["inside"] = True  # its fallback calls along_flight
    try:
        out = ORIGINAL["wall_split"](gx, v, normal, lam_timing)
    finally:
        STATE["inside"] = False
    if STATE["stash"] is not None:
        identity = functools.partial(_split_at, gx, v, normal)
        _record(identity, gx, v, lam_timing, out)
    return out


def _split_at(gx, v, normal, lam_timing):
    STATE["inside"] = True
    try:
        return ORIGINAL["wall_split"](gx, v, normal, lam_timing)
    finally:
        STATE["inside"] = False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", required=True, help="an order_form wall gate (_hm / _wf)")
    ap.add_argument("--seeds", type=int, nargs=2, required=True, help="first, end (exclusive)")
    ap.add_argument("--smoke", action="store_true", help="fnum x 16, 150 + 40 steps")
    args = ap.parse_args()
    cfg, parameter, _fd, seed_start, _rows = V.gate_config(args.gate)
    cfg.pop("frame_set", None)
    cfg["membership_band"] = 0.0  # excluded (wfmem); saves its pass
    if cfg.get("order_form") != "wall":
        raise ValueError("the split wall c variant needs order_form wall (an _hm / _wf gate)")
    name = args.gate
    if args.smoke:
        cfg = {**cfg, "fnum_scale": 16.0 * cfg["fnum_scale"], "warmup": 150, "steps": 40,
               "window": 20}  # fmt: skip
        name = f"{args.gate}_smoke"
    # the fit loop's order is VARIANTS' (shape.gradient_variants)
    STATE["fits"] = tuple(k for k in shape.VARIANTS if k in NAMES)
    for k in ORIGINAL:
        setattr(shape, k, globals()[k])
    out = V.OUT_DIR / f"hitadj_{name}_s{args.seeds[0]}-{args.seeds[1]}.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(line)["seed"] for line in out.read_text().splitlines()}
    for seed in range(*args.seeds):
        if seed in done:
            continue
        key = jax.random.key(seed_start + seed)
        sk = cfg.get("virtual", (4, 8))
        ensemble_backward.configure("virtual", sk[0], sk[1], "staged", V.BASES["base"])
        ACC.clear()
        t0 = time.time()
        all_terms, info, s = EM.shape_terms(
            cfg, key, None, parameter, 32, cfg.get("timing_band", 10.0), STATE["fits"]
        )
        jax.effects_barrier()
        terms, volume = V.terms_row(cfg, parameter, all_terms, s)
        row = {
            "gate": args.gate, "seed": seed, "objective": info["objective"], "terms": terms,
            "volume": volume, "hits": info["hits"], "rows": list(HB.ROWS),
            "cols": list(HB.COLS), "tan_rows": list(HB.TAN_ROWS), "tan_cols": list(HB.TAN_COLS),
            "bins": {k: v[0].tolist() for k, v in ACC.items()},
            "tan": {k: v[1].tolist() for k, v in ACC.items()},
            "seconds": time.time() - t0,
        }  # fmt: skip
        with out.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        a = HB.ROWS.index("all")
        msg = " ".join(f"{k[:12]} g.n {ACC[k][0][a, 1]:+.4f} (T {ACC[k][0][a, 2]:+.4f}) px "
                       f"{terms[k]['pathwise_x']:+.4f}" for k in ACC)  # fmt: skip
        print(f"{args.gate} seed {seed}: hits {ACC[STATE['fits'][0]][0][a, 0]:.0f} {msg} "
              f"{row['seconds']:.0f}s", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
