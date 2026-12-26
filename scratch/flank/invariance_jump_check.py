"""Is the 'jump' of invariance_wall.py zero where no collision happened, and the reward's bookkeeping exact?"""
import json, sys
import numpy as np
f = "/mnt/c/fitlab_incoming/" + sys.argv[1]
M = json.load(open(f + ".json")); z = np.load(f + ".npz"); dt = M["dt"]; m = len(M["steps"])
st, sk, x, v, l = (z[k] for k in ("node_step", "node_slot", "node_x", "node_v", "node_lam")); c = z["node_coll"].astype(float)
w = (st > 200) & (st < 216); st, sk, x, v, l, c = (a[w] for a in (st, sk, x, v, l, c))
N = 10**6; key = st * N + sk; o = np.argsort(key); ks = key[o]; p = np.clip(np.searchsorted(ks, key + N), 0, len(ks) - 1); has = ks[p] == key + N; q = o[p]
hs, hk, vp, vh = z["hit_step"], z["hit_slot"], z["hit_v_pre"], z["hit_v"]
h = np.isin(key + N, hs * N + hk)
r = {k: a for k, a in zip(hs * N + hk, zip(vp, vh))}
d = np.hypot(*(x - 5.0).T) - 3
same = has & ~h & (np.abs(v[q] - v).max(1) == 0); moved = has & ~h & ~same
j = l - l[q] - c
print("steps", st.min(), st.max(), "capture", m, "| near d<.3 no hit, no collision:", same.sum(), "max |jump|", np.abs(j[same]).max(), " vs |lam|", np.abs(l).mean())
print("collided", moved.sum(), "mean jump", j[moved].mean(), "sum", j[moved].sum(), "sum C/2", 0.5 * c.sum())
unit = M["objective"] / 1.0
hh = has & h; vpre = np.array([r[k][0] for k in (key + N)[hh]]); vpost = np.array([r[k][1] for k in (key + N)[hh]])
u = hs >= m - M["config"]["window"]; unit = M["objective"] / (vp[u, 0] - vh[u, 0]).sum(); rr = unit * (vpre[:, 0] - vpost[:, 0]); jj = j[hh] - rr; un = np.abs(vpre - v[hh]).max(1) == 0
print("hits: no collision before", un.sum(), "max|jump|", np.abs(jj[un]).max(), "| collided before", (~un).sum(), "mean jump", jj[~un].mean() if (~un).any() else None)
