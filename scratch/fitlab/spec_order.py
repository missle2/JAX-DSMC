"""The specular hit-slip (order) term re-estimated (2026-11-29): is it the radius excess's rest?

routefd: the reflection-shift route (pathwise_x's 2 delta n part) is over-priced by about half
of c10_spec's radius excess (0.020 +- 0.007 of 0.047; the kNN's 2 d_n lam+ is within 1.5 se
of its FD).  The rest scales like pathwise_x across radius / bumps / cos 2 theta: weighted by
the normal displacement, as the hit-slip term is.  A wall moved out by delta w makes each hit
tau = delta w / |v_n| earlier, so a share tau / dt of the hits slips into the previous step,
where it collides as the reflected particle instead of the incoming one:

    dJ / d delta = - sum_hits (c(x_w, v_in) - c(x_w, v_out)) w / (|v_n| dt),

c = dt L* lam the step's collision increment (the dumps' node_coll).  Production (order_jump)
fits c in the hit's own cell, k 32; it gives ~+0.002.  Here c from knn3's tuned local linear
fit (spec_jump's machinery) on each side's own nodes (v_n < 0 approaching, > 0 leaving), at
the wall (d = 0) with the hit's v_in / v_out; and a local-mean (zeroth-order) variant.  The
predicted totals swap production's order for this, and also its 2 n shift for the kNN's.

    PYTHONPATH=. python3 scratch/fitlab/spec_order.py --cases spec spec_h1000
"""

import argparse
import json
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, "scratch/fitlab")
import knn  # noqa: E402
import knn3  # noqa: E402
import lab  # noqa: E402
import spec_gv  # noqa: E402
import virtual_emit as VE  # noqa: E402

D_MAX = 0.3  # the incoming slims' band
SLIP_EPS = (0.1, 0.05)  # shift_fd.py --route vslip
CONTROLS = (("radius", "radius"), ("nose", "bump_nose"), ("side", "bump_side"), ("mode2", "mode2"))
# switched FDs (splitsw / bumpsw: the state at the capture's start held fixed), by case
FD = {
    "spec": {"radius": (0.5336, 0.0060), "nose": (-0.2798, 0.0065), "side": (0.6159, 0.0057),
             "mode2": (-0.8909, 0.0092)},
    "spec_h1000": {"radius": (0.5143, 0.0046), "nose": (-0.2127, 0.0072),
                   "side": (0.5980, 0.0086), "mode2": (-0.8040, 0.0070)},
}  # fmt: skip


def weights(theta):
    """Per-hit normal displacement of each control (radius 1, the bumps, cos 2 theta)."""
    bump = {k: np.maximum(0.0, np.cos(theta[:, None] - np.asarray(c)[None, :])) ** 4
            for k, c in (("nose", (np.pi,)), ("side", (0.5 * np.pi, -0.5 * np.pi)))}  # fmt: skip
    return {"radius": np.ones_like(theta), "nose": bump["nose"].sum(1),
            "side": bump["side"].sum(1), "mode2": np.cos(2.0 * theta)}  # fmt: skip


def side_fit(feat_n, y, key_n, feat_q, own, sc):
    """``(linear intercept, local mean)`` of ``y`` at the queries over one side's nodes."""
    tree = cKDTree(feat_n / sc)
    lin = np.zeros(len(feat_q))
    mean = np.zeros(len(feat_q))
    step = 8 * spec_gv.CHUNK
    for a in range(0, len(feat_q), step):
        b = min(a + step, len(feat_q))
        idx = VE.neighbours(tree, feat_q[a:b] / sc, own[a:b], key_n)
        beta, _ = spec_gv.fit_slopes(feat_n, y, feat_q[a:b], idx)
        lin[a:b] = beta[:, 0]
        mean[a:b] = y[idx].mean(axis=1)
    return lin, mean


def run_seed(case, seed, path, metric):
    t0 = time.time()
    meta = json.loads(path.with_suffix(".json").read_text())
    dt = float(meta["config"].get("dt", np.nan))
    z = lab.load(path, ("node_step", "node_slot", "node_x", "node_v", "node_coll"))
    nc, _ = knn.coordinates(z["node_x"], z["node_v"], z["node_step"])
    near = nc[:, 0] < D_MAX
    coll = z["node_coll"][near].astype(np.float64)
    key_all = z["node_step"][near].astype(np.int64) * 1_000_000 + z["node_slot"][near]
    nc = nc[near]
    del z
    out_side = nc[:, 2] > 0
    h = lab.load(path, ("hit_step", "hit_slot", "hit_x", "hit_v", "hit_v_pre"))
    hc, hth = knn.coordinates(h["hit_x"], h["hit_v"], h["hit_step"])
    hc_in, _ = knn.coordinates(h["hit_x"], h["hit_v_pre"], h["hit_step"])
    own = h["hit_step"].astype(np.int64) * 1_000_000 + h["hit_slot"]
    d_hit = float(np.median(hc[:, 0]))
    sel = out_side & (nc[:, 0] < 3 * d_hit)
    sigma_v = float(np.sqrt(np.mean(np.var(nc[sel, 2:5], axis=0))))
    mfp, cell = knn3.wall_mfp(case, nc[out_side][:, :5], len(np.unique(h["hit_step"])), hth)
    sc = knn3.scales(metric, d_hit, sigma_v, mfp, cell)
    c = {}
    for name, mask, q in (("out", out_side, hc), ("in", ~out_side, hc_in)):
        q = q[:, :5].copy()
        q[:, 0] = 0.0  # at the wall
        c[name] = side_fit(nc[mask][:, :5], coll[mask], key_all[mask], q, own, sc)
    vn_in = np.abs(hc_in[:, 2]) * lab.V_REF  # m / s (frame gives V_REF units)
    w = weights(hth)
    row = {"seed": seed, "dt": dt, "hits": len(hth), "vn_dt_median": float(np.median(vn_in) * dt)}
    t = meta["production"]
    for k, control in CONTROLS:
        terms = t[control]["terms"][lab.BASE_VARIANT]
        row[f"{k}_base"] = sum(terms[n] for n in lab.TERMS) + t[control]["volume"]
        row[f"{k}_order_prod"] = terms["order"]
        for j, form in enumerate(("lin", "mean")):
            jump = c["in"][j] - c["out"][j]
            row[f"{k}_order_{form}"] = float(-np.sum(jump * w[k] / (vn_in * dt)))
            # shift_fd's slip route at finite eps (radius): the hits within eps / |v_n| of the
            # step boundary, a share min(1, eps / (|v_n| dt)) of each hit
            for eps in SLIP_EPS:
                rate = np.minimum(1.0 / (vn_in * dt), 1.0 / eps)
                row[f"{k}_order_{form}_e{eps}"] = float(-np.sum(jump * w[k] * rate))
    row["c_in_mean"] = float(np.mean(c["in"][0]))
    row["c_out_mean"] = float(np.mean(c["out"][0]))
    print(f"  {case} seed {seed}: {len(hth)} hits, v_n dt {row['vn_dt_median'] * 1e3:.1f} mm; "
          f"radius order prod {row['radius_order_prod']:+.4f} knn lin "
          f"{row['radius_order_lin']:+.4f} mean {row['radius_order_mean']:+.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
    return row


def report(case, rows):
    shift = {}
    jump_path = lab.OUT / f"spec_jump_{case}.json"
    if jump_path.exists():
        jr = {r["seed"]: r for r in json.loads(jump_path.read_text())["rows"]}
        shift = {s: jr[s]["knn_2out"] - jr[s]["prod_shift"] for s in jr}
    print(f"\n{case} ({len(rows)} seeds): order term and totals against the switched FD")
    for k, _control in CONTROLS:
        fd, fd_se = FD[case][k]
        base = np.array([r[f"{k}_base"] for r in rows])
        prod = np.array([r[f"{k}_order_prod"] for r in rows])
        print(f"  {k:6s} FD {fd:+.4f} +- {fd_se:.4f}; production {base.mean():+.4f} "
              f"(order {prod.mean():+.4f})")  # fmt: skip
        for form in ("lin", "mean"):
            new = np.array([r[f"{k}_order_{form}"] for r in rows])
            tot = base - prod + new
            se = np.hypot(tot.std(ddof=1) / len(tot) ** 0.5, fd_se)
            line = (f"    order {form:4s} {new.mean():+.4f} +- {new.std(ddof=1) / len(new) ** 0.5:.4f}"
                    f" -> total {tot.mean():+.4f} ({(tot.mean() - fd) / se:+.1f} se)")  # fmt: skip
            if k == "radius" and shift:
                both = tot + np.array([shift.get(r["seed"], np.nan) for r in rows])
                line += f"; + kNN shift {np.nanmean(both):+.4f} ({(np.nanmean(both) - fd) / se:+.1f} se)"
            print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=["spec", "spec_h1000"])
    ap.add_argument("--metric", default="C0.5_0.25_0.033_0.3")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    for case in args.cases:
        out = lab.OUT / f"spec_order_{case}.json"
        if not args.report:
            rows = [run_seed(case, s, p, args.metric) for s, p in lab.seed_files(lab.CASES[case])]
            out.write_text(json.dumps({"case": case, "metric": args.metric, "rows": rows}))
        report(case, json.loads(out.read_text())["rows"])


if __name__ == "__main__":
    main()
