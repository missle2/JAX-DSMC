"""Diffuse wallframe read (2026-12-10): the wall-frame split with the FITTED order form.

On diffuse walls the user keeps the two-sided fitted order form (``order_alt``); this reads
c10_diff_wf (radius) and c10_diff_m2_wf (cos 2 theta) with every slope variant summed with
``order_alt`` (and, for reference, with the wall form ``order``), against the parents'
UNSWITCHED central FDs at h 0.1 and h 0.05 (no switched FD exists at production fnum), plus

* the per-term budget over |FD|;
* per-seed scatter, leave-one-out and t(n-1) intervals (8 seeds);
* the truncation evidence: the switched FD at L 300 / L 1000 on the f16 gates (128 seeds,
  diffuse and specular), the h600 vs h300 adjoint on c10_diff's forwards, and c10_spec's
  switched vs unswitched at production fnum.

    python3 scratch/fitgate/diffuse_summary.py
"""

import glob
import json
from pathlib import Path

import numpy as np

RES = Path("examples/mesh/results/fitgate")
BASE = "cell_along_pool_plane"
TERMS = ("pathwise_x", "pathwise_v", "pathwise_tally", "score", "timing", "silhouette")
EST = (
    ("production", BASE),
    ("lab split", "cell_split_wall_pool_plane"),
    ("frame split, wall c", "cellwf_split_wall_pool_plane"),
    ("frame split, own c", "cellwf_split_pool_plane"),
)
GATES = (("c10_diff_wf", "c10_diff", "radius"), ("c10_diff_m2_wf", "c10_diff_m2", "cos 2θ"))
T975 = {7: 2.365, 11: 2.201, 15: 2.131}


def rows(gate, basis="base"):
    out = {}
    for p in glob.glob(str(RES / f"{gate}_base*_s*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            if r.get("gate") == gate and r.get("basis", "base") == basis and "terms" in r:
                out[r["seed"]] = r
    return out


def total(r, variant, okey):
    t = r["terms"][variant]
    return sum(t[k] for k in TERMS) + t[okey] + r["volume"]


def paired(a, f):
    """``(ratio, se, sigma_from_1)``: 1 + mean(a - f) / mean(f), the paired s.e. with the
    FD mean's own error in the denominator (delta method)."""
    d = a - f
    n = len(d)
    fm = f.mean()
    r = a.mean() / fm
    # var of mean(a)/mean(f) by the delta method on the pairs
    va, vf, cv = np.var(a, ddof=1) / n, np.var(f, ddof=1) / n, np.cov(a, f)[0, 1] / n
    se = abs(r) * np.sqrt(va / a.mean() ** 2 + vf / fm**2 - 2 * cv / (a.mean() * fm))
    return r, se, (r - 1) / se


def fmt(x):
    r, se, z = x
    return f"{r:.3f} ± {se:.3f} ({z:+.1f}σ)"


def main():
    for gate, parent, label in GATES:
        rs, fp = rows(gate), rows(parent)
        seeds = sorted(set(rs) & set(fp))
        f = {h: np.array([fp[s]["fd"][i] for s in seeds]) for i, h in enumerate((0.1, 0.05))}
        f["avg"] = 0.5 * (f[0.1] + f[0.05])
        same = all(abs(rs[s]["objective"] - fp[s]["objective"]) < 1e-9 for s in seeds)
        print(f"\n=== {gate} ({label}); FD from {parent}; seeds {seeds}; CRN-paired: {same}")
        for h, x in f.items():
            print(f"  FD h{h}: mean {x.mean():+.4f} sd {x.std(ddof=1):.4f} "
                  f"se {x.std(ddof=1) / len(x) ** 0.5:.4f}")  # fmt: skip
        # order terms identical across variants?
        for k in ("order", "order_alt"):
            spread = max(np.ptp([rs[s]["terms"][v][k] for _, v in EST]) for s in seeds)
            print(f"  max spread of {k} across variants: {spread:.2e}")
        print("  | estimator | order | adj mean | /FD h0.1 | /FD h0.05 | /FD avg |")
        adjs = {}
        for name, var in EST:
            for okey in ("order_alt", "order"):
                a = np.array([total(rs[s], var, okey) for s in seeds])
                adjs[(name, okey)] = a
                cells = " | ".join(fmt(paired(a, f[h])) for h in (0.1, 0.05, "avg"))
                print(f"  | {name} | {okey} | {a.mean():+.4f} ± "
                      f"{a.std(ddof=1) / len(a) ** 0.5:.4f} | {cells} |")  # fmt: skip
        # against the switched FD (study group diffsw), when it exists: unpaired
        for h in ("0.05", "0.1"):
            sw = load_sw(f"splitsw_{parent}_h{h}_s*.jsonl" if h == "0.05"
                         else f"splitsw_{parent}_s*.jsonl")  # fmt: skip
            if not sw:
                continue
            x = np.array([r["fd_L300"] for r in sw.values()])
            m, e = x.mean(), x.std(ddof=1) / len(x) ** 0.5
            print(f"  switched FD h{h} L300 (n {len(x)}): {m:+.4f} ± {e:.4f}")
            for (name, okey), a in adjs.items():
                if okey != "order_alt":
                    continue
                r = a.mean() / m
                se = abs(r) * np.hypot(a.std(ddof=1) / len(a) ** 0.5 / a.mean(), e / m)
                print(f"    {name}: adjoint / switched {r:.3f} ± {se:.3f} ({(r - 1) / se:+.1f}σ)")
        # paired differences between estimators (no FD noise)
        p = adjs[("production", "order_alt")]
        fm = abs(f[0.1].mean())
        print("  paired estimator - production (order_alt), over |FD h0.1|:")
        for name, _ in EST[1:]:
            d = adjs[(name, "order_alt")] - p
            print(f"    {name}: {d.mean() / fm:+.3f} ± {d.std(ddof=1) / len(d) ** 0.5 / fm:.3f}")
        d = adjs[("production", "order")] - p
        print(f"    order wall (production fit): {d.mean() / fm:+.3f} ± "
              f"{d.std(ddof=1) / len(d) ** 0.5 / fm:.3f}")  # fmt: skip
        # term budget
        print("  term budget / |FD h0.1| (mean ± se):")
        keys = (*TERMS, "order_alt", "order", "volume")
        for name, var in (EST[0], EST[3], EST[2]):
            parts = []
            for k in keys:
                x = np.array([rs[s]["volume"] if k == "volume" else rs[s]["terms"][var][k]
                              for s in seeds])  # fmt: skip
                if np.all(x == 0):
                    continue
                parts.append(f"{k} {x.mean() / fm:+.3f}±{x.std(ddof=1) / len(x) ** .5 / fm:.3f}")
            print(f"    {name}: " + ", ".join(parts))
        # per-seed table
        print("  per seed: seed | FD h0.1 | FD h0.05 | prod | own c | wall c | lab")
        for i, s in enumerate(seeds):
            vals = [adjs[(n, "order_alt")][i] for n, _ in (EST[0], EST[3], EST[2], EST[1])]
            print(f"    {s:3d} | {f[0.1][i]:+.4f} | {f[0.05][i]:+.4f} | "
                  + " | ".join(f"{v:+.4f}" for v in vals))  # fmt: skip
        # leave-one-out and t intervals
        n = len(seeds)
        for name in ("production", "frame split, own c", "frame split, wall c"):
            a = adjs[(name, "order_alt")]
            loo = [paired(np.delete(a, i), np.delete(f[0.1], i))[0] for i in range(n)]
            d = a - f[0.1]
            z = (d - d.mean()) / d.std(ddof=1)
            r, se, _ = paired(a, f[0.1])
            t = T975[n - 1]
            print(f"  {name}: LOO ratio range {min(loo):.3f}..{max(loo):.3f}; "
                  f"max |z| of (adj-FD) {np.max(np.abs(z)):.2f} (seed {seeds[int(np.argmax(np.abs(z)))]}); "
                  f"95% t-interval {r - t * se:.3f}..{r + t * se:.3f}")  # fmt: skip
    truncation()


def load_sw(pattern):
    out = {}
    for p in glob.glob(str(RES / pattern)):
        for line in open(p):
            r = json.loads(line)
            out[r["seed"]] = r
    return out


def truncation():
    print("\n=== truncation evidence")
    for g in ("c10_diff_f16", "c10_spec_f16"):
        sw = load_sw(f"splitsw_{g}_h0.05_s*.jsonl")
        if not sw:
            print(f"  {g}: no switched rows")
            continue
        s = sorted(sw)
        a = np.array([sw[k]["fd_L300"] for k in s])
        b = np.array([sw[k]["fd_L1000"] for k in s])
        r, se, _ = paired(b, a)
        print(f"  {g} switched FD (n {len(s)}): L300 {a.mean():.4f} ± "
              f"{a.std(ddof=1) / len(a) ** .5:.4f}, L1000 {b.mean():.4f} ± "
              f"{b.std(ddof=1) / len(b) ** .5:.4f}; L1000/L300 {r:.3f} ± {se:.3f}; "
              f"corr {np.corrcoef(a, b)[0, 1]:.2f}")  # fmt: skip
        adj = rows(g)
        if adj:
            x = np.array([total(adj[k], BASE, "order") for k in sorted(adj)])
            print(f"    {g} production adjoint (base, n {len(x)}): {x.mean():.4f} ± "
                  f"{x.std(ddof=1) / len(x) ** .5:.4f} -> / switched L300 "
                  f"{x.mean() / a.mean():.3f}")  # fmt: skip
    # h600 vs h300 adjoint on c10_diff's forwards (same seeds, same forwards)
    a3, a6 = rows("c10_diff"), rows("c10_diff_h600")
    s = sorted(set(a3) & set(a6))
    same = all(abs(a3[k]["objective"] - a6[k]["objective"]) < 1e-9 for k in s)
    x3 = np.array([total(a3[k], BASE, "order") for k in s])
    x6 = np.array([total(a6[k], BASE, "order") for k in s])
    d = x6 - x3
    fd = np.array([a3[k]["fd"][0] for k in s])
    print(f"  c10_diff production adjoint h300 {x3.mean():.4f}, h600 {x6.mean():.4f} "
          f"(n {len(s)}, same forwards {same}); paired h600 - h300 {d.mean():+.4f} ± "
          f"{d.std(ddof=1) / len(d) ** .5:.4f} = {d.mean() / fd.mean():+.3f} ± "
          f"{d.std(ddof=1) / len(d) ** .5 / fd.mean():.3f} of FD h0.1")  # fmt: skip
    for k in ("pathwise_x", "silhouette", "order", "timing", "score", "pathwise_tally"):
        y3 = np.array([a3[j]["terms"][BASE][k] for j in s])
        y6 = np.array([a6[j]["terms"][BASE][k] for j in s])
        dd = y6 - y3
        print(f"    Δ{k}: {dd.mean():+.4f} ± {dd.std(ddof=1) / len(dd) ** .5:.4f}")
    y3 = np.array([a3[j]["volume"] for j in s])
    y6 = np.array([a6[j]["volume"] for j in s])
    print(f"    Δvolume: {(y6 - y3).mean():+.4f} ± {(y6 - y3).std(ddof=1) / len(s) ** .5:.4f}")
    # the same on specular (h300 vs h1000 adjoint, c10_spec forwards), as calibration
    for long_ in ("c10_spec_h600", "c10_spec_h1000"):
        b3, b6 = rows("c10_spec"), rows(long_)
        s = sorted(set(b3) & set(b6))
        if not s:
            continue
        x3 = np.array([total(b3[k], BASE, "order") for k in s])
        x6 = np.array([total(b6[k], BASE, "order") for k in s])
        d = x6 - x3
        same = all(abs(b3[k]["objective"] - b6[k]["objective"]) < 1e-9 for k in s)
        print(f"  c10_spec production adjoint h300 vs {long_}: {x3.mean():.4f} -> "
              f"{x6.mean():.4f} (n {len(s)}, same forwards {same}); ratio "
              f"{x6.mean() / x3.mean():.3f}, paired d {d.mean():+.4f} ± "
              f"{d.std(ddof=1) / len(d) ** .5:.4f}")  # fmt: skip
    sp = rows("c10_spec")
    f1 = np.array([sp[k]["fd"][0] for k in sp])
    f2 = np.array([sp[k]["fd"][1] for k in sp])
    print(f"  c10_spec unswitched FD (n {len(sp)}): h0.1 {f1.mean():.4f} ± "
          f"{f1.std(ddof=1) / len(f1) ** .5:.4f}, h0.05 {f2.mean():.4f} ± "
          f"{f2.std(ddof=1) / len(f2) ** .5:.4f}; switched L300 0.5346 ± 0.0046, "
          f"L1000 0.5051 ± 0.0054")  # fmt: skip


if __name__ == "__main__":
    main()
