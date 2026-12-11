"""wfmem (2026-12-10): the hit-map adjoint plus the cell-membership term on every switched-FD
gate, against the switched FDs; the sin 2 theta symmetry check; the 1000-step gate at virtual
8 x 16 (paired); the cos 2 theta switched FD by h.

    PYTHONPATH=. python3 scratch/fitgate/wfmem_summary.py
"""
import glob
import json
import sys

import numpy as np

sys.path.insert(0, "scratch/fitgate")
import wallframe_summary as W  # noqa: E402

RES = "examples/mesh/results/fitgate"
EST = (("production", "cell_along_pool_plane", "order_alt"),
       ("frame own c", "cellwf_split_pool_plane", "order"),
       ("frame wall c", "cellwf_split_wall_pool_plane", "order"))  # fmt: skip
TERMS = ("pathwise_x", "pathwise_v", "pathwise_tally", "score", "timing", "silhouette")


def load(pattern, key):
    x = np.array([json.loads(line)[key] for p in glob.glob(f"{RES}/{pattern}")
                  for line in open(p) if key in json.loads(line)])  # fmt: skip
    return x


def ms(x):
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / len(x) ** 0.5, len(x)


def pool(*parts):
    w = np.array([1 / p[1] ** 2 for p in parts])
    m = np.array([p[0] for p in parts])
    return float(np.sum(w * m) / w.sum()), float(w.sum() ** -0.5), sum(p[2] for p in parts)


def switched():
    sw = {}
    for g in ("M032", "M1", "M3", "M5", "M20", "M3_kn02"):
        sw[f"c10_spec_{g}"] = ms(load(f"splitsw_c10_spec_{g}_h0.05_s*.jsonl", "fd_L300"))
    for g in ("bn", "bs"):
        sw[f"c10_spec_{g}"] = ms(load(f"splitsw_c10_spec_{g}_s*.jsonl", "fd_L300"))
    sw["c10_spec"] = pool(ms(load("splitsw_c10_spec_h0.05_s*.jsonl", "fd_L300")),
                          ms(load("splitsw_c10_spec_h0.025_s*.jsonl", "fd_L300")))  # fmt: skip
    sw["c10_spec_h1000"] = pool(ms(load("splitsw_c10_spec_h0.05_s*.jsonl", "fd_L1000")),
                                ms(load("splitsw_c10_spec_h0.025_s*.jsonl", "fd_L1000")))  # fmt: skip
    m01 = ms(load("splitsw_c10_spec_m2_s*.jsonl", "fd_L300"))
    m005 = ms(load("splitsw_c10_spec_m2_h0.05_s*.jsonl", "fd_L300"))
    sw["c10_spec_m2"] = pool(m01, m005)
    return sw, {"h0.1": m01, "h0.05": m005}


def total(r, v, okey, mem):
    t = r["terms"][v]
    out = sum(t[k] for k in TERMS) + t[okey] + r["volume"]
    return out + (t.get("membership", 0.0) if mem else 0.0)


def main():
    sw, m2fd = switched()
    print("cos 2θ switched FD: h0.1 %.4f ± %.4f (%d), h0.05 %.4f ± %.4f (%d)"
          % (*m2fd["h0.1"], *m2fd["h0.05"]))  # fmt: skip
    print(f"\n{'gate':20s} {'FD':>17s} {'n':>3s} " + " ".join(
        f"{e[0] + s:>22s}" for e in EST for s in ("", " +mem")) + f" {'mem/|FD|':>15s}")
    res = {}
    for g in ("c10_spec", "c10_spec_m2", "c10_spec_h1000", "c10_spec_M3_kn02", "c10_spec_M032",
              "c10_spec_M1", "c10_spec_M3", "c10_spec_M5", "c10_spec_M20", "c10_spec_bn",
              "c10_spec_bs"):  # fmt: skip
        rs = W.rows(f"{g}_hm")
        if not rs:
            continue
        s = sorted(rs)
        f, fse, fn = sw[g]
        cells = []
        for name, v, okey in EST:
            for mem in (False, True):
                a = np.array([total(rs[x], v, okey, mem) for x in s])
                r = a.mean() / f
                se = abs(r) * np.hypot(a.std(ddof=1) / len(a) ** 0.5 / abs(a.mean()), fse / abs(f))
                res[g, name, mem] = (r, se)
                z = (r - 1) / se
                cells.append(f"{r:6.3f}±{se:.3f}({z:+.1f}σ)")
        mem = np.array([rs[x]["terms"][EST[1][1]].get("membership", np.nan) for x in s])
        print(f"{g:20s} {f:+8.4f}±{fse:.4f} {len(s):3d} " + " ".join(f"{c:>22s}" for c in cells)
              + f" {mem.mean() / abs(f):+.4f}±{mem.std(ddof=1) / len(mem) ** 0.5 / abs(f):.4f}")
    # chi2 over gates
    for name, _v, _o in EST:
        for mem in (False, True):
            z = np.array([(res[k][0] - 1) / res[k][1] for k in res if k[1] == name and k[2] == mem])
            print(f"chi2 {name:12s} {'+mem' if mem else '    '}: {np.sum(z**2):6.1f} / {len(z)}"
                  f"  (|z|>2: {np.sum(np.abs(z) > 2)})")
    # term budgets (frame own c) over |FD|
    print("\nterm budget, frame own c, / |FD| (sign kept):")
    for g in ("c10_spec", "c10_spec_m2", "c10_spec_h1000", "c10_spec_M3_kn02", "c10_spec_M032",
              "c10_spec_M1", "c10_spec_M3", "c10_spec_M5", "c10_spec_M20", "c10_spec_bn",
              "c10_spec_bs"):  # fmt: skip
        rs = W.rows(f"{g}_hm")
        s = sorted(rs)
        f = abs(sw[g][0])
        t = {k: np.mean([rs[x]["terms"][EST[1][1]][k] for x in s]) / f
             for k in ("pathwise_x", "pathwise_v", "pathwise_tally", "timing", "order",
                       "membership")}  # fmt: skip
        t["volume"] = np.mean([rs[x]["volume"] for x in s]) / f
        resid = res[g, "frame own c", True][0] - 1
        print(f"  {g:18s} resid {resid:+.3f} | " + " ".join(f"{k[:8]} {x:+.3f}" for k, x in t.items()))
    # symmetry
    rs = W.rows("c10_spec_m2s_hm")
    s = sorted(rs)
    print(f"\nsin 2θ (exact 0 by symmetry), {len(s)} seeds:")
    for name, v, okey in EST:
        for k in (*TERMS, okey, "membership"):
            x = np.array([rs[i]["terms"][v].get(k, 0.0) for i in s])
            if np.abs(x).max() > 0:
                m, se, _ = ms(x)
                print(f"  {name:12s} {k:15s} {m:+.5f} ± {se:.5f} ({m / se if se else 0:+.1f}σ)")
        tot = np.array([total(rs[i], v, okey, True) for i in s])
        m, se, _ = ms(tot)
        print(f"  {name:12s} TOTAL+mem       {m:+.5f} ± {se:.5f} ({m / se:+.1f}σ)  vol {ms([rs[i]['volume'] for i in s])[0]:+.5f}")
    # virtual 8x16, paired with the 4x8 1000-step rows
    a, b = W.rows("c10_spec_h1000_hm"), W.rows("c10_spec_h1000_hm_v8x16")
    s = sorted(set(a) & set(b))
    f = sw["c10_spec_h1000"][0]
    print(f"\n1000 steps, virtual 8x16 - 4x8 (paired, {len(s)} seeds) / FD:")
    for name, v, okey in EST:
        d = np.array([total(b[i], v, okey, True) - total(a[i], v, okey, True) for i in s]) / f
        print(f"  {name:12s} total {d.mean():+.4f} ± {d.std(ddof=1) / len(d) ** .5:.4f}", end="")
        for k in ("pathwise_x", "pathwise_v", "order", "membership"):
            dk = np.array([b[i]["terms"][v][k] - a[i]["terms"][v][k] for i in s]) / f
            print(f"  {k[:8]} {dk.mean():+.4f}", end="")
        dv = np.array([b[i]["volume"] - a[i]["volume"] for i in s]) / f
        print(f"  volume {dv.mean():+.4f}")
        r8 = np.mean([total(b[i], v, okey, True) for i in s]) / f
        print(f"               8x16 ratio {r8:.3f}")


if __name__ == "__main__":
    main()
