"""Sparse group summary: f16 shape gradient (base / pool1) vs switched FD; diffuse volume gate."""
import json
from pathlib import Path

import numpy as np

D = Path("examples/mesh/results/fitgate")


def load(pat):
    return [json.loads(x) for p in sorted(D.glob(pat)) for x in p.read_text().splitlines() if x]


def ms(x):
    x = np.asarray(x, float)
    return f"{x.mean():+.4f} +- {x.std(ddof=1) / len(x) ** 0.5:.4f} (n {len(x)})"


for g in ("c10_spec_f16", "c10_diff_f16"):
    fd = load(f"splitsw_{g}_h0.05_s*.jsonl")
    f3, f10 = [r["fd_L300"] for r in fd], [r["fd_L1000"] for r in fd]
    print(f"== {g}: switched FD L300 {ms(f3)}  L1000 {ms(f10)}")
    rows = load(f"{g}_base-pool1_s*.jsonl")
    for b in ("base", "pool1"):
        rs = [r for r in rows if r["basis"] == b]
        tot = [r["volume"] + sum(next(iter(r["terms"].values())).values()) for r in rs]
        terms = {k: np.mean([next(iter(r["terms"].values()))[k] for r in rs])
                 for k in next(iter(rs[0]["terms"].values()))}
        terms["volume"] = np.mean([r["volume"] for r in rs])
        print(f"  {b:6s} adjoint {ms(tot)}  / FD L300 {np.mean(tot) / np.mean(f3):.3f}  "
              + " ".join(f"{k[:6]} {v:+.4f}" for k, v in terms.items() if abs(v) > 0))
for g in ("c10_diff_h600_f16", "c10_spec_f16"):
    print(f"== volume gate {g} (pred / FD at eps 0.2, 0.1)")
    for f in ("", "_pool1", "_noadapt", "_nocap"):
        rs = load(f"volume_{g}{f}_s*.jsonl")
        if not rs:
            continue
        for s in ("all", "cut"):
            p = np.array([r[f"pred_{s}"] for r in rs])
            fd = np.array([r[f"fd_{s}"] for r in rs])
            print(f"  {f or '_base':9s} {s:3s} n {len(rs)} pred {p.mean():+.4f}  FD {fd.mean(0).round(4)}"
                  f" +- {(fd.std(0, ddof=1) / len(rs) ** .5).round(4) if len(rs) > 1 else '-'}  "
                  f"ratio {p.mean() / fd.mean(0)[1]:.3f}")
