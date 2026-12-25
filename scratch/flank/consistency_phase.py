"""Leftovers of the collision terms on the dumps, side control unless said, R / J units:

  graze   what the 0.01 |v| floor removes from the incoming / outgoing order sums
  cell    incoming increment rescaled from the would-be hitter's cell to the impact cell and to
          the arrival cell (rate per particle ~ mean count / flow volume of the cell)
  phase   sum w/(|v_in| dt) (dV/du + C_wall), same with the lift's 1/v_out,n: the along-flight
          identity with the hits' actual phases u (0 for uniform phases)

    python3 scratch/flank/consistency_phase.py CASE
"""
import glob
import json
import sys

import numpy as np

R, X, G = 3.0, np.array([5.0, 5.0]), 0.01
CT = {"radius": np.ones_like, "mode2": lambda t: np.cos(2 * t),
      "nose": lambda t: np.maximum(-np.cos(t), 0) ** 4, "side": lambda t: np.sin(t) ** 4}
case = sys.argv[1]
out, head = [], None
for f in sorted(glob.glob(f"/mnt/c/fitlab_incoming/{case}_s*.npz"))[:4]:
    M = json.load(open(f[:-4] + ".json"))
    dt, S, m = M["dt"], R / M["objective"], len(M["steps"])
    z = np.load(f)
    if head is None:
        head = (M["config"].get("grid_scale"), z["node_x"].min(0), z["node_x"].max(0), len(z["node_x"]) / m)
    n, vp, vo, hx = (z[k][:, :2] for k in ("hit_normal", "hit_v_pre", "hit_v", "hit_x"))
    co, lam = z["hit_coll"].astype(float), z["hit_lam"]
    xw = X + R * n
    u = ((hx - xw) * vo).sum(1) / (vo * vo).sum(1) / dt
    ok = (u > 0) & (u < 1)
    th = np.arctan2(n[:, 1], n[:, 0])
    vn0 = -(vp * n).sum(1)
    vn = np.maximum(vn0, G * np.hypot(*vp.T))
    von = (vo * n).sum(1)
    x, v = z["node_x"] - X, z["node_v"][:, :2]
    b = (x * v).sum(1)
    q = np.flatnonzero(b < 0)
    a, c0 = (v[q] ** 2).sum(1), (x[q] ** 2).sum(1) - R * R
    disc = b[q] ** 2 - a * c0
    t = np.where(disc > 0, (-b[q] - np.sqrt(np.maximum(disc, 0))) / a, 9)
    k = (t >= 0) & (t < dt)
    q, t, a = q[k], t[k], a[k]
    ni = (x[q] + t[:, None] * v[q]) / R
    wn0 = -(v[q] * ni).sum(1)
    wn = np.maximum(wn0, G * np.sqrt(a))
    ti, ci = np.arctan2(ni[:, 1], ni[:, 0]), z["node_coll"][q].astype(float)
    # cells: mean density = count / flow volume (volume by sampling the cell)
    h = 0.5
    ij = lambda p: np.floor(p / h + 1e-9).astype(int)
    size = 20
    cnt = np.zeros((size, size))
    e = ij(z["node_x"])
    good = ((e >= 0) & (e < size)).all(1)
    np.add.at(cnt, tuple(e[good].T), 1.0 / m)
    g = (np.arange(40) + 0.5) / 40 * h
    cx = np.arange(size) * h
    px, py = cx[:, None] + g, cx[:, None] + g
    vol = (((px[:, None, :, None] - X[0]) ** 2 + (py[None, :, None, :] - X[1]) ** 2) > R * R).mean((2, 3)) * h * h
    den = np.where((vol > 0.02 * h * h) & (cnt > 0), cnt / np.maximum(vol, 1e-9), np.nan)
    at = lambda p: den[tuple(np.clip(ij(p), 0, size - 1).T)]
    d_up, d_im = at(z["node_x"][q]), at(X + (R + 1e-6) * ni)
    rat = np.where(np.isfinite(d_im / d_up) & (d_up > 0), d_im / d_up, 1.0)
    # rate the arrival cell would give, per hit: average ratio arrival / impact by angle
    r2 = at(hx) / at(X + (R + 1e-6) * n)
    r2 = np.where(np.isfinite(r2) & (r2 > 0), r2, 1.0)
    row = []
    for d in CT.values():
        wi, wo = S * d(ti) / dt, S * d(th) / dt
        gin = -(wi * ci * (1 / np.maximum(wn0, 1e-9) - 1 / wn))
        gin = gin[wn0 > 1e-4 * np.sqrt(a)].sum()
        base = -(wi * ci / wn).sum()
        imp = -(wi * ci * (rat - 1) / wn).sum()
        # hit-mean of C_out: arrival cell -> impact cell, in the lift (-C/(v_on dt)) and the order (+C/(v_in dt))
        lift = -(wo * co / np.maximum(von, 1.0))[ok]
        dl = (lift * (1 / r2[ok] - 1)).sum()
        res = [base, gin, imp, lift.sum(), dl]
        for w in (wo / vn, wo / np.maximum(von, 20.0)):
            y, p, cc, ww = lam[ok], u[ok], co[ok], w[ok]
            th_ = th[ok]
            D = np.stack([np.ones_like(p), np.cos(th_), np.cos(2 * th_), np.cos(3 * th_), np.cos(4 * th_), p - .5, (p - .5) ** 2], 1)
            aw = np.abs(ww)
            co_ = np.linalg.solve((D * aw[:, None]).T @ D, (D * aw[:, None]).T @ y)
            dV = (ww * (co_[5] + 2 * co_[6] * (p - .5))).sum()
            cw = ((4 - 6 * p) * ww * cc).sum()
            res += [dV + cw, cw, 2 * ww[p < .5].sum() / ww.sum()]
        row.append(res)
    out.append(row)
o = np.array(out)
mean, se = o.mean(0), o.std(0, ddof=1) / len(o) ** 0.5
print(case, len(o), "seeds; grid", head)
lab = ("C_in order", "graze", "to impact cell", "lift C_out", "lift to impact", "phase(in)", "C_wall/vin", "early share*2",
       "phase(lift)", "C_wall/von", "early share*2")
for i, c in enumerate(CT):
    print(f"  {c:7s}" + " ".join(f"{l} {a:+.4f}({s:.4f})" for l, a, s in zip(lab, mean[i], se[i])))
