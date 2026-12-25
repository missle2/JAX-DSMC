"""python3 scratch/flank/carried_report.py GATE WIDTH STATE...   (rows of carried_sweep.py run)"""
import json, sys
import numpy as np
gate, width, states = sys.argv[1], sys.argv[2], sys.argv[3:]
meta = json.load(open(f"/mnt/c/fitlab_incoming/{gate}_s0.json")); W = meta["config"]["window"]
unit = 3.0/meta["objective"]*W; CT = ("radius", "mode2", "nose", "side")
rows = {s: [json.loads(l) for l in open(f"/tmp/own/carried/{gate}_{s}_w{width}_rows.jsonl")] for s in states}
def term(r, t, c):
    g = lambda k: r[f"{k}_{c}"]
    return {"vol": g("vol"), "order": g("out")-g("in"), "slope": g("split")+g("score"), "silhouette": g("silh")+g("silm"),
            "split pair": g("vol")+g("out")-g("in")+g("split")+g("score")+g("silh")+g("silm"),
            "along pair": g("vol")+g("out")-g("in")+g("along")+g("score")+g("silh")+g("silm")}[t]
n = min(len(r) for r in rows.values()); edges = [0, 10, 20, 40, 60, n] if n > 60 else [0, 10, 20, n]
print(gate, "states", states, "steps back", n, "| R/J units, value error applied to every step of the window")
for t in ("vol", "order", "slope", "silhouette", "split pair", "along pair"):
    for c in CT:
        a = [np.array([term(r, t, c) for r in rows[s][:n]])*unit for s in states]; out = f"  {t:11s}{c:7s}"
        for lo, hi in zip(edges, edges[1:]):
            b = np.concatenate([[q.mean() for q in np.array_split(x[lo:hi], max((hi-lo)//10, 2))] for x in a])   # 10-step blocks
            out += f" [{lo}-{hi}) {b.mean():+.4f}+-{b.std(ddof=1)/len(b)**.5:.4f}"
        print(out)
print("rms error / rms L*:", {k: round(float(np.mean([rows[s][k-1]["rms"]/rows[s][k-1]["star_rms"] for s in states])), 4) for k in (1, 2, 5, 10, 20, 40, 60, n) if k <= n})
half = [r for s in states for r in rows[s][n//2:n]]; N, E, S = (np.array([r[k] for r in half]).sum(0).reshape(9, 5, 2) for k in ("reg_n", "reg_e", "reg_s"))
print("signed mean error / mean |L*| (last half), angle from the stream's far side 0..180 (180 = nose) x distance 0-.05, .05-.2, .2-.5, .5-1.5")
for d, name in ((0, "incoming"), (1, "leaving")):
    print(name)
    for j in range(4): print("  ", np.round(E[:, j, d]/np.maximum(S[:, j, d], 1e-300), 3))
early = [r for s in states for r in rows[s][:1]]; print("one-step error by distance [n, mean, sd] of", early and [r.get("one") for r in half if r.get("one")][:2])
