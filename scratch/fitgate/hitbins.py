"""hitsel (2026-12-11): WHERE is the wall-hit normal slope mispriced?  The shift route by bins.

wfmem: with the hit map the specular adjoint still misses the switched FDs in a structured way
(cos 2 theta -2.6 %, nose bump -8 %, M 0.32 +15 %), and at the nose the reflected-particle
shift route reads 0.027 against the adjoint pathwise_x's 0.044-0.052 while the radius closes
(0.052 vs 0.056): mispriced at the nose, compensated elsewhere?  At the nose v_t ~ 0, so the
wall-frame split's normal slope n . g = (-T - v_t . g_t) / v_n is all its flight-advance part
-T / v_n (T = lam_timing + c / dt).  Diffuse (diffsw): production closes radius AND cos 2 theta
against the switched FD (0.97 / 1.01) but the wall-frame split loses 13 % of cos 2 theta
(0.87, paired with production +0.07 at ~4 sigma) and nothing of radius -- an angle-dependent
change that cancels over the circle.

One test for both: the shift route (shift_fd.py: every particle that met the body this step
ends it eps n further out at its end point) restricted to one bin of hits at a time, against
the adjoint's sum of g_x . n over the same hits (no factor 2: the route moves by eps, a wall
move by 2 delta), per estimator, with the T part of the slope separated.  Bins, from the
post-move state (both sides compute them identically, :func:`features`):

* the angle from the nose ``|theta - pi|``: [0, 22.5), [22.5, 45), [45, 90), [90, 180] degrees
  (cos 2 theta changes sign at 45 / 135);
* the outgoing direction cosine ``mu = v . n / |v|`` (3-D speed): < 0.7 oblique, >= 0.7
  near-normal (the split's v_t ~ 0 limit);
* separately: the end point's collision cell cut by the body or full;
* all hits at eps 0.2 and 0.1 (the route's linearity; the bins add up to "all" at 0.2).

Diffuse adds the TANGENTIAL shift by region (eps 0.1, ``t_aft``: along the surface away from
the nose, so the upper and lower halves add rather than cancel): production's along-flight
identity and the split rebuild different components of g_x, and a diffuse re-emission's
position route has a large tangential part ((v_in,t - v_out,t) delta / |v_in,n|).

    # the FD side: shift_fd.py --route sel (selt: tangential, diffuse) --gate <fd gate>
    # the adjoint side: hitbins_adj.py --gate <adjoint gate> --seeds 0 8
    PYTHONPATH=. python3 scratch/fitgate/hitbins.py          # report, every pair present
"""

from __future__ import annotations

import glob
import json
import sys

import jax.numpy as jnp
import numpy as np

from jax_dsmc import grid as grid_mod

CENTRE = (5.0, 5.0)  # the circle's (fitlab lab.CENTRE)
REGION_EDGES = (22.5, 45.0, 90.0)  # degrees from the nose (theta = pi)
REGIONS = ("nose<22", "22-45", "45-90", "aft>90")
MU_EDGE = 0.7
ROWS = (
    *(f"{r}_{m}" for r in range(len(REGIONS)) for m in ("obl", "nrm")),
    "cut",
    "full",
    "all",
)
"""The bins: region x mu (``<region index>_<obl|nrm>``), cut / full end cell, all hits."""
COLS = ("count", "n_tot", "n_T", "n_raw", "n_tot_cos4", "n_tot_cos2")
"""Per bin, summed over hits and steps: the hit count; ``g . n`` of the estimator, its part
proportional to T, the raw fit's ``g . n`` before the identity; ``g . n`` weighted by the nose
bump's cos^4 and by cos 2 theta (the controls' own weights, for orientation)."""
TAN_ROWS = tuple(f"r{r}" for r in range(len(REGIONS))) + ("all",)
TAN_COLS = ("t_tot", "t_T", "t_raw")
"""Per region (and all): ``g . t_aft`` of the estimator, its T part, the raw fit's."""


def features(x, v, grid):
    """``(n, t_aft, masks)`` of post-move states ``x (N, 2)``, ``v (N, 3)``: the circle's
    outward normal and away-from-nose tangent at the end point, and ``bool (N, len(ROWS))``
    bin membership (jnp; the same on the FD and the adjoint side)."""
    rel = x[:, :2] - jnp.asarray(CENTRE)
    n = rel / jnp.linalg.norm(rel, axis=1, keepdims=True)
    theta = jnp.arctan2(rel[:, 1], rel[:, 0])
    from_nose = jnp.degrees(jnp.pi - jnp.abs(theta))  # |theta - pi| wrapped to [0, 180]
    region = sum((from_nose >= e).astype(jnp.int32) for e in REGION_EDGES)
    speed = jnp.maximum(jnp.linalg.norm(v, axis=1), 1e-300)
    normal = (jnp.sum(v[:, :2] * n, axis=1) / speed >= MU_EDGE).astype(jnp.int32)
    b = 2 * region + normal
    grid_bins = b[:, None] == jnp.arange(2 * len(REGIONS))[None, :]
    full_volume = jnp.prod(grid_mod.spacing(grid)) * grid.transverse
    if grid.volume.shape[0]:
        cut = grid.volume[grid_mod.cell_of(x, grid)] < 0.999 * full_volume
    else:
        cut = jnp.zeros(x.shape[0], bool)
    ones = jnp.ones(x.shape[0], bool)
    masks = jnp.concatenate((grid_bins, cut[:, None], ~cut[:, None], ones[:, None]), axis=1)
    # away from the nose: clockwise in the upper half, counter-clockwise in the lower
    side = jnp.where(rel[:, 1] >= 0.0, -1.0, 1.0)
    t_aft = side[:, None] * jnp.stack((-n[:, 1], n[:, 0]), axis=1)
    return n, t_aft, masks


def tan_masks(x):
    """``bool (N, len(TAN_ROWS))``: the region of each end point, and all."""
    rel = x[:, :2] - jnp.asarray(CENTRE)
    from_nose = jnp.degrees(jnp.pi - jnp.abs(jnp.arctan2(rel[:, 1], rel[:, 0])))
    region = sum((from_nose >= e).astype(jnp.int32) for e in REGION_EDGES)
    m = region[:, None] == jnp.arange(len(REGIONS))[None, :]
    return jnp.concatenate((m, jnp.ones((x.shape[0], 1), bool)), axis=1)


def control_weights(x):
    """``(cos4, cos2)``: the nose bump's and cos 2 theta's normal-displacement weights."""
    rel = x[:, :2] - jnp.asarray(CENTRE)
    theta = jnp.arctan2(rel[:, 1], rel[:, 0])
    return jnp.maximum(0.0, -jnp.cos(theta)) ** 4, jnp.cos(2.0 * theta)


# --- report ------------------------------------------------------------------------------

RES = "examples/mesh/results/fitgate"
PAIRS = (  # (FD gate, adjoint gate, estimators)
    ("c10_spec", "c10_spec_hm", ("production", "own c", "wall c")),
    ("c10_spec_M032", "c10_spec_M032_hm", ("production", "own c", "wall c")),
    ("c10_diff", "c10_diff_wf", ("production", "own c", "wall c")),
)
ESTIMATORS = {"production": "cell_along_pool_plane", "own c": "cellwf_split_pool_plane",
              "wall c": "cellwf_split_wall_pool_plane"}  # fmt: skip


def _ms(x):
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / len(x) ** 0.5 if len(x) > 1 else np.nan


def _merged(pattern):
    rows = {}
    for p in sorted(glob.glob(f"{RES}/{pattern}")):
        for line in open(p):
            r = json.loads(line)
            rows.setdefault(r["seed"], {}).update(r)
    return rows


def report_pair(fd_gate, adj_gate, names):
    fd = _merged(f"sel_{fd_gate}_s*.jsonl")
    fdt = _merged(f"selt_{fd_gate}_s*.jsonl")
    adj = _merged(f"hitadj_{adj_gate}_s*.jsonl")
    if not (fd or adj):
        return
    print(f"\n=== {fd_gate}: shift-route FD (sel_, {len(fd)} seeds) vs adjoint sum g.n over the "
          f"bin ({adj_gate}, {len(adj)} seeds); per unit eps")  # fmt: skip
    tab = {}
    for name in names:
        a = [np.asarray(r["bins"][ESTIMATORS[name]]) for r in adj.values()]
        if a:
            tab[name] = np.stack(a)  # (seeds, rows, cols)
    head = f"  {'bin':12s} {'hits/step':>9s} {'FD':>17s}"
    for name in tab:
        head += f" | {name:>9s} {'(T part)':>9s} {'raw fit':>8s} {'adj-FD':>8s}"
    print(head)
    steps = 300.0
    for i, row in enumerate(ROWS):
        k = f"fd_sel_{row}_0.2"
        x = [r[k] for r in fd.values() if k in r]
        m, se = _ms(x) if len(x) > 1 else (np.nan, np.nan)
        cnt = next(iter(tab.values()))[:, i, 0].mean() / steps if tab else np.nan
        line = f"  {row:12s} {cnt:9.1f} {m:+8.4f}±{se:.4f}"
        for name, t in tab.items():
            tot, tp, raw = (t[:, i, c].mean() for c in (1, 2, 3))
            tse = t[:, i, 1].std(ddof=1) / len(t) ** 0.5 if len(t) > 1 else np.nan
            z = (tot - m) / np.hypot(se, tse) if np.isfinite(m) else np.nan
            line += f" | {tot:+9.4f} {tp:+9.4f} {raw:+8.4f} {tot - m:+8.4f}({z:+.1f}σ)"
        print(line)
    for e in (0.1,):
        k = f"fd_sel_all_{e}"
        x = [r[k] for r in fd.values() if k in r]
        if len(x) > 1:
            print(f"  all at eps {e}: FD {_ms(x)[0]:+.4f} ± {_ms(x)[1]:.4f} (linearity vs 0.2)")
    s = [r for r in fd.values() if all(f"fd_sel_{row}_0.2" in r for row in ROWS)]
    if len(s) > 1:
        d = [sum(r[f"fd_sel_{row}_0.2"] for row in ROWS[:8]) - r["fd_sel_all_0.2"] for r in s]
        print(f"  additivity: sum of the 8 bins - all {_ms(d)[0]:+.4f} ± {_ms(d)[1]:.4f}")
    for name, t in tab.items():
        all_i = ROWS.index("all")
        print(f"  {name:10s} all hits: cos^4-weighted g.n {t[:, all_i, 4].mean():+.4f}, "
              f"cos 2θ-weighted {t[:, all_i, 5].mean():+.4f}; per bin cos 2θ-weighted: "
              + " ".join(f"{t[:, i, 5].mean():+.4f}" for i in range(8)))  # fmt: skip
        px = [r["terms"][ESTIMATORS[name]]["pathwise_x"] for r in adj.values()]
        print(f"  {name:10s} pathwise_x (radius) {np.mean(px):+.4f}; 2 x sum g.n "
              f"{2 * t[:, all_i, 1].mean():+.4f}; the flight rest "
              f"{np.mean(px) - 2 * t[:, all_i, 1].mean():+.4f}")  # fmt: skip
    if fdt:
        print(f"  tangential shift (selt_, {len(fdt)} seeds, eps 0.1) vs adjoint sum g.t_aft:")
        tan = {name: np.stack([np.asarray(r["tan"][ESTIMATORS[name]]) for r in adj.values()])
               for name in tab}  # fmt: skip
        for j, row in enumerate(TAN_ROWS):
            k = f"fd_selt_{row}_0.1"
            x = [r[k] for r in fdt.values() if k in r]
            m, se = _ms(x) if len(x) > 1 else (np.nan, np.nan)
            line = f"    {row:5s} FD {m:+8.4f}±{se:.4f}"
            for name, ta in tan.items():
                tot = ta[:, j, 0].mean()
                tse = ta[:, j, 0].std(ddof=1) / len(ta) ** 0.5 if len(ta) > 1 else np.nan
                z = (tot - m) / np.hypot(se, tse)
                line += (f" | {name} {tot:+.4f} (T {ta[:, j, 1].mean():+.4f}, raw "
                         f"{ta[:, j, 2].mean():+.4f}) {z:+.1f}σ")  # fmt: skip
            print(line)


def report_loo(fd_gate, adj_gate):
    loo = _merged(f"loo_{fd_gate}_s*.jsonl")
    adj = _merged(f"hitadj_{adj_gate}_s*.jsonl")
    hm = {}
    for p in glob.glob(f"{RES}/{adj_gate}_base_s*.jsonl"):
        for line in open(p):
            r = json.loads(line)
            hm[r["seed"]] = r
    if not loo:
        return
    print(f"\n=== {fd_gate} leave-one-out ({len(loo)} seeds, one-sided +h): each route in place "
          f"vs the adjoint's term ({adj_gate}, {len(hm)} seeds)")  # fmt: skip
    rs = list(loo.values())

    def line(label, x, pred):
        m, se = _ms(x)
        p = " ".join(f"{k} {v:+.5f}" for k, v in pred.items())
        print(f"  {label:26s} FD {m:+.5f} ± {se:.5f}   adjoint: {p}")

    def term(v, keys):
        return np.mean([sum(r["terms"][v][k] for k in keys) for r in hm.values()]) if hm else 0

    pred_tot, pred_vel, pred_shift, pred_slip = {}, {}, {}, {}
    for name, v in ESTIMATORS.items():
        if not hm or v not in next(iter(hm.values()))["terms"]:
            continue
        px = term(v, ("pathwise_x",))
        sh = 2 * np.mean([r["bins"][v][ROWS.index("all")][1] for r in adj.values()]) if adj else 0
        pred_shift[name] = sh
        pred_vel[name] = term(v, ("pathwise_tally", "pathwise_v")) + px - sh
        okey = "order_alt" if name == "production" else "order"
        pred_slip[name] = term(v, (okey,))
        pred_tot[name] = term(v, ("pathwise_x", "pathwise_v", "pathwise_tally", "score",
                                   "timing", "silhouette", okey)) + np.mean(
            [r["volume"] for r in hm.values()])  # fmt: skip
    vol = {"all": np.mean([r["volume"] for r in hm.values()])} if hm else {}
    line("true move", [r["fd_true"] for r in rs], pred_tot)
    line("composite (all routes)", [r["fd_comp"] for r in rs], {})
    line("true - composite", [r["fd_true"] - r["fd_comp"] for r in rs], {})
    for route, pred in (("vel", pred_vel), ("shift", pred_shift), ("slip", pred_slip),
                        ("vol", vol)):  # fmt: skip
        line(f"route {route} in place", [r["fd_comp"] - r[f"fd_comp_no{route}"] for r in rs],
             pred)  # fmt: skip


def main():
    only = sys.argv[1:]
    for fd_gate, adj_gate, names in PAIRS:
        if only and fd_gate not in only:
            continue
        report_pair(fd_gate, adj_gate, names)
        report_loo(fd_gate, adj_gate)


if __name__ == "__main__":
    main()
