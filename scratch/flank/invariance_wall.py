"""Exact invariances of the forward at the wall, as residuals of the dumps' adjoint quantities.

  slide    a diffuse wall sliding along itself changes nothing: fitted tangential slope + score of the
           value against d/dtheta of the hits' own mean value, weighted by the hits' slide v_t / |v_n|
  phase    a hit's time within its step is uniform: the change of the carried value with the time after
           (before) the hit must equal the stored collision increment (C + T dt), weights 1 / |v_n|
  balance  a collision's two partners: half the summed increments = the summed value jumps of the
           collisions that really happened, per angle, within D of the wall
  shift    a body moved along the stream has the same drag: all terms of the cos(theta) control
  graze    what the floor on |v_n| (0.01 of the speed) removes from the own-slot order term

R / J units of the drag derivative.  python3 scratch/flank/invariance_wall.py CASE [ROOT] [n]
"""

import glob
import json
import sys

import numpy as np

R, X, BAND = 3.0, np.array([5.0, 5.0]), 0.03
case = sys.argv[1]
root = sys.argv[2] if len(sys.argv) > 2 else "/mnt/c/fitlab_incoming"
most = int(sys.argv[3]) if len(sys.argv) > 3 else 99
CT = {"radius": (np.ones_like, np.zeros_like), "mode2": (lambda t: np.cos(2 * t), lambda t: -2 * np.sin(2 * t)),
      "nose": (lambda t: np.maximum(-np.cos(t), 0) ** 4, lambda t: 4 * np.maximum(-np.cos(t), 0) ** 3 * np.sin(t)),
      "side": (lambda t: np.sin(t) ** 4, lambda t: 4 * np.sin(t) ** 3 * np.cos(t)),
      "shift": (np.cos, lambda t: -np.sin(t))}  # fmt: skip
PN = {"radius": "radius", "mode2": "mode2", "nose": "bump_nose", "side": "bump_side"}
EDGE = np.array([0, 0.6, 1.1, 1.4, 1.75, 2.2, np.pi + 1e-9])  # angle from the nose
out = {}


def add(k, v):
    out.setdefault(k, []).append(v)


def fourier(t, n, d=False):
    k = np.arange(1, n + 1) * t[:, None]
    j = np.arange(1, n + 1)
    if d:
        return np.concatenate([0 * t[:, None], -j * np.sin(k), j * np.cos(k)], 1)
    return np.concatenate([np.ones((len(t), 1)), np.cos(k), np.sin(k)], 1)


def smooth(t, vel, lam, w):
    """Control variate: any function of angle and velocity (independent of the hit's phase)."""
    f = fourier(t, 6)
    s = np.sqrt((vel**2).mean(0)) + 1e-9
    q = vel / s
    B = np.concatenate([f, f[:, :7] * q[:, :1], f[:, :7] * q[:, 1:2], f[:, :7] * (q**2).sum(1)[:, None]], 1)
    B = np.concatenate([B, B[:, :13] * w[:, None]], 1)
    return lam - B @ np.linalg.lstsq(B, lam, rcond=None)[0]


def cuts(n=50, cells=None):
    """arc-weighted d(theta) / volume helper: per 0.2 m cell its free area and wall samples."""
    h = cells
    sub = (np.arange(40) + 0.5) / 40 * h
    lo = np.floor((X - R - 1) / h).astype(int)
    m = int(np.ceil((2 * R + 2) / h)) + 1
    V = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            a = ((lo[0] + i) * h + sub - X[0])[:, None]
            b = ((lo[1] + j) * h + sub - X[1])[None]
            V[i, j] = (np.hypot(a, b) > R).mean() * h * h
    t = (np.arange(200000) + 0.5) / 200000 * 2 * np.pi - np.pi
    p = X + R * np.stack([np.cos(t), np.sin(t)], 1)
    ij = np.floor(p / h).astype(int) - lo
    return lo, m, V, t, ij[:, 0] * m + ij[:, 1], 2 * np.pi * R / len(t)


files = sorted(glob.glob(f"{root}/{case}_s*.npz"))[:most]
for f in files:
    M = json.load(open(f[:-4] + ".json"))
    dt, J, cfg, m = M["dt"], M["objective"], M["config"], len(M["steps"])
    S, spec = R / J, cfg["acc"] == 0
    z = np.load(f)
    hs, hk, n, vp, v, hx, lam, lt, c = (z[k] for k in ("hit_step", "hit_slot", "hit_normal", "hit_v_pre", "hit_v",
                                        "hit_x", "hit_lam", "hit_lt", "hit_coll"))  # fmt: skip
    c, n = c.astype(float), n[:, :2]
    s0 = hs.min() if hs.min() > m else 0
    inw = (hs - s0) >= m - cfg["window"]
    unit = J / (vp[inw, 0] - v[inw, 0]).sum()
    rew = unit * inw * (vp[:, 0] - v[:, 0])
    t = np.stack([-n[:, 1], n[:, 0]], 1)
    th = np.arctan2(n[:, 1], n[:, 0])
    sp = np.hypot(vp[:, 0], vp[:, 1])
    raw = np.maximum(-(vp[:, :2] * n).sum(1), 1e-6 * sp)
    wn = np.maximum(raw, 0.01 * sp)
    vt = (vp[:, :2] * t).sum(1)
    left = np.clip(((hx - X - R * n) * v[:, :2]).sum(1) / (v[:, :2] ** 2).sum(1) / dt, 0, 1)
    vo = np.stack([(v[:, :2] * n).sum(1), (v[:, :2] * t).sum(1), v[:, 2]], 1)
    ot, on = vo[:, 1], np.maximum(vo[:, 0], 0.01 * np.linalg.norm(v, axis=1))
    G = z["hit_gx"]
    bin_h = np.digitize(np.abs(np.arctan2(n[:, 1], -n[:, 0])), EDGE) - 1
    tot = {}
    sl = -vt / wn / R
    # --- slide (diffuse only)
    d4 = np.sin(th) ** 4
    if not spec:
        B, Bd = fourier(th, 10), fourier(th, 10, True)
        # value just after the hit: undo the flight's collision increment
        dl = Bd @ np.linalg.lstsq(B, lam, rcond=None)[0]
        fit = lam * ot / on + R * (G[1] * t).sum(1)
        for k, (d, _) in CT.items():
            a, b = S * d(th) * sl * fit, S * d(th) * sl * dl
            add(("slide fit", k), a.sum()), add(("slide free", k), b.sum()), add(("slide fit - free", k), (a - b).sum())
        for K in (6, 14, 20):
            dK = fourier(th, K, True) @ np.linalg.lstsq(fourier(th, K), lam, rcond=None)[0]
            add((f"slide fit - free K={K}", "side"), (S * d4 * sl * (fit - dK)).sum())
        for j, nm in ((0, "along-proj"), (2, "knn")):
            f2 = lam * ot / on + R * (G[j] * t).sum(1)
            add((f"slide fit[{nm}] - free", "side"), (S * d4 * sl * (f2 - dl)).sum())
        add(("slide score part", "side"), (S * d4 * sl * lam * ot / on).sum())
        add(("slide slope part", "side"), (S * d4 * sl * R * (G[1] * t).sum(1)).sum())
        q = S * np.sin(th) ** 4 * sl * (fit - dl)
        add(("slide fit - free", "bins"), np.bincount(bin_h, q, 6))
    # --- incoming slots that would hit in the next move
    st, sk = z["node_step"], z["node_slot"]
    x, nv, nl = z["node_x"] - X, z["node_v"], z["node_lam"]
    nc = z["node_coll"].astype(float)
    b = (x * nv[:, :2]).sum(1)
    near = np.flatnonzero(b < 0)
    a2 = (nv[near, :2] ** 2).sum(1)
    disc = b[near] ** 2 - a2 * ((x[near] ** 2).sum(1) - R * R)
    ti = np.where(disc > 0, (-b[near] - np.sqrt(np.maximum(disc, 0))) / a2, np.inf)
    ok = (ti >= 0) & (ti < dt)
    idx, ti = near[ok], ti[ok] / dt
    ni = (x[idx] + (ti * dt)[:, None] * nv[idx, :2]) / R
    thi = np.arctan2(ni[:, 1], ni[:, 0])
    si = np.hypot(nv[idx, 0], nv[idx, 1])
    rawi = np.maximum(-(nv[idx, :2] * ni).sum(1), 1e-6 * si)
    wi = np.maximum(rawi, 0.01 * si)
    vti = nv[idx, 1] * ni[:, 0] - nv[idx, 0] * ni[:, 1]
    vin = np.stack([rawi, vti, nv[idx, 2]], 1)
    inwi = (st[idx] - s0 + 1) >= m - cfg["window"]
    Tin = fourier(thi, 6) @ np.linalg.lstsq(fourier(th, 6), lt, rcond=None)[0]
    last = st[idx] < st.max()  # the last step's nodes hold no hit yet
    ro = smooth(th, vo if not spec else vin[:0].reshape(0, 3) if False else np.stack([raw, vt, v[:, 2]], 1), lam, inw * 1.0)
    ri = smooth(thi, vin, nl[idx], inwi * 1.0)
    add(("would-be / hits", "bins"), np.bincount(np.digitize(np.abs(np.arctan2(ni[:, 1], -ni[:, 0])), EDGE) - 1, minlength=6)
        / np.bincount(bin_h, minlength=6))  # fmt: skip
    for tag, fl in (("all", 0.0), ("|vn|>300", 300.0)):
        go, gi = 1 / np.maximum(wn, fl) / dt, 1 / np.maximum(wi, fl) / dt
        for k in ("side", "nose", "radius"):
            d = CT[k][0]
            yo = S * d(th) * go
            add((f"C_out stored {tag}", k), (yo * (c + lt * dt)).sum())
            add((f"C_out phase - stored {tag}", k), (-12 * yo * ro * (left - 0.5) - yo * (c + lt * dt)).sum())
            yi = S * d(thi) * gi * last
            add((f"C_in stored {tag}", k), (yi * (nc[idx] + Tin * dt)).sum())
            add((f"C_in phase - stored {tag}", k), (12 * yi * ri * (ti - 0.5) - yi * (nc[idx] + Tin * dt)).sum())
    for k in ("side", "nose", "radius"):
        d = CT[k][0]
        full = S * ((d(th) * c / raw).sum() - (d(thi) * nc[idx] / rawi).sum()) / dt
        add(("order lost to the floor", k), full - S * ((d(th) * c / wn).sum() - (d(thi) * nc[idx] / wi).sum()) / dt)
    # --- balance: value jumps of the realised collisions
    N = int(sk.max()) + 1
    key = st * N + sk
    order = np.argsort(key)
    ks = key[order]
    pos = np.clip(np.searchsorted(ks, key + N), 0, len(ks) - 1)
    has = ks[pos] == key + N
    nxt = order[pos]
    rs = np.zeros(len(key))
    hkey = hs * N + hk
    p = np.clip(np.searchsorted(ks, hkey), 0, len(ks) - 1)
    good = ks[p] == hkey
    rs[order[p[good]]] = rew[good]
    dist = np.hypot(x[:, 0], x[:, 1]) - R
    ang = np.digitize(np.abs(np.arctan2(x[:, 1], -x[:, 0])), EDGE) - 1
    jump = np.where(has, nl - nl[nxt] - rs[nxt] - nc, 0.0)
    for D in (0.1, 0.3):
        q = has & (dist < D)
        half, jj = (S * np.bincount(ang[q], u[q], 6) for u in (0.5 * nc, jump))
        add((f"balance d<{D} half C", "bins"), half)
        add((f"balance d<{D} half C + jumps", "bins"), half + jj)
        add((f"balance d<{D} nodes without next", "bins"), np.bincount(ang[(dist < D) & ~has & (st < st.max())], minlength=6)
            / np.bincount(ang[dist < D], minlength=6))  # fmt: skip
    # --- all terms, every control
    if not spec:
        h = float(cfg["grid_scale"]) and 0.2
        lo, mm, V, tw, cw_, arc = cuts(cells=h)
        ci = np.floor((x + X) / h).astype(int) - lo
        inb = ((ci >= 0) & (ci < mm)).all(1)
        CC = np.bincount(ci[inb, 0] * mm + ci[inb, 1], 0.5 * nc[inb], mm * mm)
        rate = np.where(V.ravel() > 0.02 * h * h, CC / np.maximum(V.ravel(), 1e-9), 0.0)
        JJ = np.bincount(ci[inb, 0] * mm + ci[inb, 1], -jump[inb], mm * mm)
        rj = np.where(V.ravel() > 0.02 * h * h, JJ / np.maximum(V.ravel(), 1e-9), 0.0)
        g = G[1]
        gt = (g * t).sum(1)
        gn = (-(lt + c / dt) - ot * gt) / np.maximum(vo[:, 0], 1e-9)
        gs = gt[:, None] * t + gn[:, None] * n
        ps = -1 / wn * (gs * (vp[:, :2] - v[:, :2])).sum(1)
        px = -1 / wn * (G[0] * (vp[:, :2] - v[:, :2])).sum(1)
        therm = np.sqrt(2 * 1.380649e-23 * cfg["t_wall"] / 6.63e-26) * np.sqrt(np.pi) / 2
        vh = vp[:, :2] / sp[:, None]
        cp = -(n * vh).sum(1)
        dep = R * (1 - np.sqrt(np.clip(1 - cp**2, 0, 1)))
        hb = dep < BAND
        nt = n + cp[:, None] * vh
        nt /= np.maximum(np.hypot(*nt.T), 1e-12)[:, None]
        s2 = (nv[:, :2] ** 2).sum(1)
        qm = np.flatnonzero((b > 0) & (b < s2 * dt))
        ft = x[qm] - (b[qm] / s2[qm])[:, None] * nv[qm, :2]
        ds = np.hypot(*ft.T)
        e = (ds > R) & (ds < R + BAND)
        qm, ft, ds = qm[e], ft[e], ds[e]
        tm, tn = np.arctan2(ft[:, 1], ft[:, 0]), np.arctan2(nt[hb, 1], nt[hb, 0])
        mw = (st[qm] - s0) >= m - cfg["window"]
        for k, (d, dd) in CT.items():
            rot = d(th) * sl - dd(th) / R
            T = dict(tally=S * (rot * unit * inw * v[:, 1]).sum(), score=S * (rot * lam * ot / on).sum(),
                     slope=S * (d(th) * ps).sum(), along=S * (d(th) * px).sum(),
                     order=S * ((d(th) * c / wn).sum() - (d(thi) * nc[idx] / wi).sum()) / dt,
                     sil=S / BAND * (0.5 * (d(tn) * (unit * inw * (vp[:, 0] - therm * nt[:, 0]))[hb]).sum()
                     + 0.5 * (d(tm) * unit * mw * (nv[qm, 0] - therm * np.cos(tm))).sum()
                     + (d(tn) * lam[hb]).sum() - (d(tm) * nl[qm]).sum()),
                     volume=S * arc * (rate[cw_] * d(tw)).sum())  # fmt: skip
            add(("volume from jumps - from C", k), S * arc * ((rj - rate)[cw_] * d(tw)).sum())
            T["total"] = sum(u for q, u in T.items() if q != "along")
            for q, u in T.items():
                add((f"term {q}", k), u)
            if k in PN:
                P = M["production"][PN[k]]
                pr = P["terms"]["cell_along_pool_plane"]
                add(("check tally", k), T["tally"] - S * pr["pathwise_tally"])
                add(("check score", k), T["score"] - S * pr["score"])
                add(("check along", k), T["along"] - S * pr["pathwise_x"])
                add(("check volume", k), T["volume"] - S * P["volume"])
    del z, x, nv, nl, nc, st, sk, key, ks, order
print(case, len(files), "seeds; bins from the nose (rad)", EDGE.round(2))
for k, val in out.items():
    a = np.atleast_2d(np.array(val).T)
    e = a.std(1, ddof=1) / max(len(val), 1) ** 0.5 if len(val) > 1 else a[:, 0] * np.nan
    print(f"  {k[0]:34s} {k[1]:7s}", " ".join(f"{u:+.4f}({1e3 * w:.1f})" for u, w in zip(a.mean(1), e, strict=True)))
