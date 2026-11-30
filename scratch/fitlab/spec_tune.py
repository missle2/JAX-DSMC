"""Specular kNN tuning (2026-11-29): the wall fit's free scales tuned against the switched FDs.

The audit (shift_fd / velfd / swh / volh) left c10_spec's adjoint high against the switched FD
(state at the capture's start fixed: what the adjoint differentiates) by 0.047 at L300 under
production's per-cell fit, the fitted near-wall slopes the identified source (the three dumped
variants price the shift 0.031 / 0.039 / 0.053 against its FD 0.028, and the totals track
pathwise_x).  Here both pathwise_x and pathwise_v are refitted at every hit from its k nearest
outgoing nodes (spec_gv's local linear fit in (d, s, v_n, v_t, |v_z|), the hit's own particle
dropped) for a grid of metrics, and each control's total (production's with its px and pv
swapped) scored against the switched FDs of radius, the nose / side bumps and cos 2 theta at
both horizons (L300: c10_spec, L1000: c10_spec_h1000).

Metric ``C<cm>_<cc>_<cs>_<cv>[_T<ct>]``: knn3's (d scale min(cm x wall mfp, cc x cell), s scale
cs R, velocity scales cv sigma_v), and with ``T`` the neighbours also near in time (step scale
ct x the capture's steps: the slope of lambda depends on the time to go, which the pooled fit
mixes).  ``_k<k>`` appended sets the neighbour count.

    PYTHONPATH=. python3 scratch/fitlab/spec_tune.py --cases spec spec_h1000 [--grid G]
    PYTHONPATH=. python3 scratch/fitlab/spec_tune.py --report
"""

import argparse
import itertools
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

CONTROLS = ("radius", "bump_nose", "bump_side", "mode2")
# switched FDs (split_fd --switch; radius pooled over h 0.1 / 0.05 / 0.025), by case
TARGETS = {
    "spec": {"radius": (0.5339, 0.0037), "bump_nose": (-0.2798, 0.0065),
             "bump_side": (0.6159, 0.0057), "mode2": (-0.8909, 0.0092)},
    "spec_h1000": {"radius": (0.5100, 0.0035), "bump_nose": (-0.2127, 0.0072),
                   "bump_side": (0.5980, 0.0086), "mode2": (-0.8040, 0.0070)},
}  # fmt: skip
GRIDS = {
    # the first sweep.  The wall mfp (~3 m at c10_spec) is far above the cell cap, so the d scale
    # is cc x the cell (cm = 100 leaves it unbounded); s and velocity scales, time locality, k
    "b": [f"C100_{cc}_{cs}_{cv}{t}_k{k}"
          for cc, cs, cv, t, k in itertools.product(
              (0.0625, 0.125, 0.25, 0.5), (0.033, 0.1), (0.3, 0.6),
              ("", "_T0.01", "_T0.03", "_T0.1", "_T0.3"), (32, 64, 128))],
    # b's low-noise optimum (C100_0.5_0.1_0.6_T0.01_k128) sat on the edge: wider d, tighter T,
    # more neighbours
    "c": [f"C100_{cc}_{cs}_0.6_T{t}_k{k}"
          for cc, cs, t, k in itertools.product(
              (0.5, 1, 2), (0.033, 0.1, 0.3), (0.003, 0.005, 0.01), (128, 256))],
}  # fmt: skip


def parse(metric):
    """``(knn3 metric, time scale fraction or None, k)``."""
    parts = metric.split("_")
    k = knn3.K
    t = None
    base = []
    for p in parts:
        if p.startswith("k") and p[1:].isdigit():
            k = int(p[1:])
        elif p.startswith("T"):
            t = float(p[1:])
        else:
            base.append(p)
    return "_".join(base), t, k


def load_seed(case, path):
    meta = json.loads(path.with_suffix(".json").read_text())
    z = lab.load(path, ("node_step", "node_slot", "node_x", "node_v", "node_lam"))
    nc, _ = knn.coordinates(z["node_x"], z["node_v"], z["node_step"])
    keep = (nc[:, 2] > 0) & (nc[:, 0] < knn3.D_MAX)
    lam = lab.demeaned({"node_lam": z["node_lam"][keep], "node_step": z["node_step"][keep]})
    key_n = z["node_step"][keep].astype(np.int64) * 1_000_000 + z["node_slot"][keep]
    nc = nc[keep]
    del z
    h = lab.load(path, ("hit_step", "hit_slot", "hit_x", "hit_v", "hit_dx", "hit_dv", "hit_gv",
                        "hit_gx"))  # fmt: skip
    hc, hth = knn.coordinates(h["hit_x"], h["hit_v"], h["hit_step"])
    own = h["hit_step"].astype(np.int64) * 1_000_000 + h["hit_slot"]
    d_hit = float(np.median(hc[:, 0]))
    near = nc[:, 0] < 3 * d_hit
    sigma_v = float(np.sqrt(np.mean(np.var(nc[near, 2:5], axis=0))))
    steps = len(np.unique(h["hit_step"]))
    mfp, cell = knn3.wall_mfp(case, nc[:, :5], steps, hth)
    prod = meta["variants"].index(lab.BASE_VARIANT)
    base = {}
    for c in CONTROLS:
        i = meta["controls"].index(c)
        t = meta["production"][c]["terms"][lab.BASE_VARIANT]
        base[c] = {"total": sum(t[k] for k in lab.TERMS) + meta["production"][c]["volume"],
                   "px": t["pathwise_x"], "pv": t["pathwise_v"], "dx": h["hit_dx"][i],
                   "dv": h["hit_dv"][i]}  # fmt: skip
    return {"nc": nc, "lam": lam, "key_n": key_n, "hc": hc, "hth": hth, "own": own,
            "d_hit": d_hit, "sigma_v": sigma_v, "mfp": mfp, "cell": cell, "steps": steps,
            "base": base, "hit_v": h["hit_v"], "prod": prod}  # fmt: skip


def evaluate(s, metric):
    """``{control: total}`` with this metric's px and pv."""
    m, t, k = parse(metric)
    sc = knn3.scales(m, s["d_hit"], s["sigma_v"], s["mfp"], s["cell"])
    feat_n, feat_q = s["nc"][:, :5], s["hc"][:, :5]
    if t is not None:
        sc = np.append(sc, t * s["steps"])
        feat_n, feat_q = s["nc"][:, :6], s["hc"][:, :6]
    tree = cKDTree(feat_n / sc)
    VE.K_NB = k
    beta = np.zeros((len(feat_q), 6))
    for a in range(0, len(feat_q), 8 * spec_gv.CHUNK):
        b = min(a + 8 * spec_gv.CHUNK, len(feat_q))
        idx = VE.neighbours(tree, feat_q[a:b] / sc, s["own"][a:b], s["key_n"])
        beta[a:b], _ = spec_gv.fit_slopes(s["nc"][:, :5], s["lam"], s["hc"][a:b, :5], idx)
    hth = s["hth"]
    n_hat = np.stack((np.cos(hth), np.sin(hth)), axis=1)
    t_hat = np.stack((-np.sin(hth), np.cos(hth)), axis=1)
    gx = beta[:, 1:2] * n_hat + beta[:, 2:3] * t_hat
    gv = np.zeros((len(feat_q), 3))
    gv[:, :2] = (beta[:, 3:4] * n_hat + beta[:, 4:5] * t_hat) / lab.V_REF
    gv[:, 2] = beta[:, 5] * np.sign(s["hit_v"][:, 2]) / lab.V_REF
    out = {}
    for c, b in s["base"].items():
        px = float(np.sum(gx * b["dx"]))
        pv = float(np.sum(gv * b["dv"]))
        out[c] = {"total": b["total"] - b["px"] - b["pv"] + px + pv, "px": px, "pv": pv}
    return out


def run(cases, metrics):
    for case in cases:
        out = lab.OUT / f"spec_tune_{case}.json"
        done = json.loads(out.read_text()) if out.exists() else {}
        for seed, path in lab.seed_files(lab.CASES[case]):
            todo = [m for m in metrics if m not in done.get(str(seed), {})]
            if not todo:
                continue
            t0 = time.time()
            s = load_seed(case, path)
            row = done.setdefault(str(seed), {})
            row["production"] = {c: {"total": b["total"], "px": b["px"], "pv": b["pv"]}
                                 for c, b in s["base"].items()}  # fmt: skip
            for j, m in enumerate(todo):
                row[m] = evaluate(s, m)
                if j % 12 == 11 or j == len(todo) - 1:
                    out.write_text(json.dumps(done))
                    print(f"  {case} seed {seed}: {j + 1}/{len(todo)} metrics "
                          f"({time.time() - t0:.0f}s; mfp {s['mfp']:.3f}, d_hit "
                          f"{s['d_hit']:.3f})", flush=True)  # fmt: skip


def table(cases):
    """``{metric: {(case, control): (mean total, se over seeds)}}`` over every metric that all
    seeds of every case have."""
    data = {c: json.loads((lab.OUT / f"spec_tune_{c}.json").read_text()) for c in cases}
    common = set.intersection(*(set(r) for d in data.values() for r in d.values()))
    out = {}
    for m in sorted(common):
        out[m] = {}
        for case, d in data.items():
            for c in CONTROLS:
                x = np.array([r[m][c]["total"] for r in d.values()])
                out[m][case, c] = (x.mean(), x.std(ddof=1) / len(x) ** 0.5)
    return out


def score(row, cases):
    """``(chi2 over the targets, RMS relative error)``: adjoint and FD standard errors."""
    chi, rel = [], []
    for case in cases:
        for c, (fd, fd_se) in TARGETS[case].items():
            a, a_se = row[case, c]
            chi.append((a - fd) ** 2 / (fd_se**2 + np.nan_to_num(a_se) ** 2))
            rel.append((a - fd) / abs(fd))
    return float(np.sum(chi)), float(np.sqrt(np.mean(np.square(rel))))


def report(cases, top):
    tab = table(cases)
    ranked = sorted(tab, key=lambda m: score(tab[m], cases)[0])
    print(f"{len(tab)} metrics on {cases}; switched-FD targets "
          + ", ".join(f"{case} {c} {fd:+.4f}" for case in cases
                      for c, (fd, _se) in TARGETS[case].items()))  # fmt: skip
    head = "  ".join(f"{case[-5:]}:{c[-6:]:>6s}" for case in cases for c in CONTROLS)
    print(f"{'metric':32s} {'chi2':>7s} {'rms%':>5s}  {head}   (adjoint / FD)")
    for m in [*[r for r in ranked if r != "production"][:top], "production"]:
        chi, rel = score(tab[m], cases)
        cols = "  ".join(f"{tab[m][case, c][0] / TARGETS[case][c][0]:12.3f}"
                         for case in cases for c in CONTROLS)  # fmt: skip
        print(f"{m:32s} {chi:7.1f} {100 * rel:5.1f}  {cols}")


def holdout(cases, metrics):
    """Adjoint / FD on dumps outside the tuning, against their own (unswitched) FDs: radius and
    cos 2 theta over the seeds with an FD.  The unswitched FD carries the capture-start
    truncation (c10_spec: radius 0.507 against the switched 0.534), so c10_spec's own ratio is
    the reference row: a transfer keeps the case's ratio near it."""
    print(f"{'case':14s} {'metric':32s} {'radius':>14s} {'mode2':>14s}  (adjoint / unswitched FD)")
    for case in cases:
        data = json.loads((lab.OUT / f"spec_tune_{case}.json").read_text())
        fd = lab.finite_differences(case)
        for m in ["production", *metrics]:
            cols = []
            for c in ("radius", "mode2"):
                seeds = [s for s in data if m in data[s] and int(s) in fd.get(c, {})]
                if not seeds:
                    cols.append(f"{'-':>14s}")
                    continue
                a = np.array([data[s][m][c]["total"] for s in seeds])
                f = np.array([fd[c][int(s)] for s in seeds])
                se = (np.std(a - f, ddof=1) / len(a) ** 0.5 if len(a) > 1 else np.nan) / abs(
                    f.mean()
                )
                cols.append(f"{a.mean() / f.mean():7.3f}+-{se:.3f}" + ("*" if len(a) < 3 else ""))
            print(f"{case:14s} {m:32s} {' '.join(cols)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=["spec", "spec_h1000"])
    ap.add_argument("--grid", default="b")
    ap.add_argument("--metrics", nargs="*", help="explicit metrics instead of a grid")
    ap.add_argument("--seeds", type=int, default=None, help="only the first n seeds per case")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--holdout", action="store_true", help="held-out report on --cases")
    args = ap.parse_args()
    if args.holdout:
        holdout(args.cases, args.metrics or [])
        return
    if not args.report:
        if args.seeds:
            full = lab.seed_files

            def first(gate):  # scratch: the first n seeds only
                return full(gate)[: args.seeds]

            lab.seed_files = first
        run(args.cases, args.metrics or GRIDS[args.grid])
    report(args.cases, args.top)


if __name__ == "__main__":
    main()
