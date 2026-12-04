"""Pair loo's in-place routes with the isolated route FDs on common seeds (one-sided +0.05)."""
import json
from pathlib import Path

import numpy as np

D = Path("examples/mesh/results/fitgate")


def rows(prefix):
    out = {}
    for p in sorted(D.glob(f"{prefix}_c10_spec_s*.jsonl")):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            out.setdefault(r["seed"], {}).update(r)
    return out


loo, vel, slipt, volo, shf = rows("loo"), rows("vel"), rows("slipt"), rows("volo"), rows("shiftf")
print("files: loo", len(loo), "vel", len(vel), "slipt", len(slipt), "volo", len(volo), "shiftf", len(shf))
if shf:
    print("shiftf keys", [k for k in next(iter(shf.values())) if k.startswith(("fd", "j_"))])
if volo:
    print("volo keys", list(next(iter(volo.values())).keys()))


def ms(x):
    x = np.asarray(x)
    return f"{x.mean():+.4f} +- {x.std(ddof=1) / len(x) ** 0.5:.4f} (n {len(x)})"


inplace = {r: {s: v["fd_comp"] - v[f"fd_comp_no{r}"] for s, v in loo.items()}
           for r in ("vel", "shift", "slip", "vol")}
pairs = (("vel", vel, "fd_vel_radius_0.05"), ("slip", slipt, "fd_slipt_radius_0.05"),
         ("vol", volo, "fd_volo_0.05"))
for r, iso, key in pairs:
    common = [s for s in iso if key in iso[s] and s in loo]
    if not common:
        print(r, "no common seeds"); continue
    a = [inplace[r][s] for s in common]
    b = [iso[s][key] for s in common]
    print(f"{r:5s} in place {ms(a)}  isolated {ms(b)}  diff {ms(np.subtract(a, b))}")
# singles: each route alone from the composites? only all-minus-one available; also the
# pure sums: route alone ~ comp - comp_no; interaction = comp - sum(in place)
s = list(loo)
c = np.array([loo[k]["fd_comp"] for k in s])
t = np.array([loo[k]["fd_true"] for k in s])
tot = sum(np.array([inplace[r][k] for k in s]) for r in inplace)
print("true", ms(t), " comp", ms(c), " sum in-place", ms(tot), " comp - sum", ms(c - tot))
