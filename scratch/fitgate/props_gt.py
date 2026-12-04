"""Property check 5 (2026-12-03): the slope of lam along the wall at the hits, from the hits
themselves (pooled over seeds), against the raw fit's -- and pathwise_x through the exact
wall-frame split of the specular shift.

The radius shift moves a reflected particle 2 delta n = (2 delta / v_n) v - (2 delta v_t / v_n) t:
a flight advance (priced exactly: -T per unit time, T = lt + c / dt) plus a slide along the
wall.  So n . g = (-T - v_t g_t) / v_n exactly, and only g_t (lab velocity fixed) is fitted.
With F(s, u) = lam(x_w(s), u_n n(s) + u_t t(s) + u_z z) (wall-frame velocity u held),

    g_t = d_s F|_u - grad_v lam . (u_n t - u_t n) / R :

d_s F|_u is the flow's variation along the body (scale R, the hit population stationary in the
wall frame), the second the frame rotation through grad_v lam (the dumps' hit_gv, closed by
the vgas route FD).  d_s F|_u from the hits' wall values lam_w = lam_post - step mean + tau T
(tau = flight time from the wall point), pooled over every seed per (step block, theta sector):
least squares on [cubic in u] + (theta - theta_c) [1, u_n, u_t].

    PYTHONPATH=. python3 scratch/fitgate/props_gt.py --gate c10_spec [--block 25 --sector 7.5]
"""
import argparse
import itertools
import json
import sys

import numpy as np

sys.path.insert(0, "scratch/fitlab")
sys.path.insert(0, "scratch/fitgate")
import lab  # noqa: E402
from props_tan import CENTRE, R, SLIM, hit_points  # noqa: E402


def load(gate):
    out = []
    for p in sorted(SLIM.glob(f"{gate}_s*.npz")):
        m = json.loads(p.with_suffix(".json").read_text())
        z = np.load(p)
        dt = m["dt"]
        step = z["node_step"]
        mean = (np.bincount(step, z["node_lam"], minlength=step.max() + 1)
                / np.maximum(np.bincount(step, minlength=step.max() + 1), 1))
        xw = hit_points(z["hit_x"], z["hit_v"])
        n2 = (xw - CENTRE) / R
        v = z["hit_v"]
        T = z["hit_lt"] + z["hit_coll"].astype(float) / dt
        tau = np.linalg.norm(z["hit_x"] - xw, axis=1) / np.linalg.norm(v[:, :2], axis=1)
        out.append(dict(seed=m["seed"], dt=dt, step=z["hit_step"], xw=xw, n=n2,
                        t=np.stack([-n2[:, 1], n2[:, 0]], 1), v=v, T=T,
                        lam_w=z["hit_lam"] - mean[np.minimum(z["hit_step"], len(mean) - 1)]
                        + tau * T,
                        gv=z["hit_gv"][0], gx=z["hit_gx"], dx=z["hit_dx"],
                        c=z["hit_coll"].astype(float),
                        controls=m["controls"]))
    return out


def ubasis(un, ut, uz):
    s = 238.5 * 4
    a, b, c = un / s, ut / s, (uz / s) ** 2
    cols = [np.ones_like(a)]
    var = [a, b, c]
    for deg in (1, 2, 3):
        for comb in itertools.combinations_with_replacement(range(3), deg):
            if sum(1 for i in comb if i == 2) * 2 + sum(1 for i in comb if i != 2) > 3:
                continue
            cols.append(np.prod([var[i] for i in comb], axis=0))
    return np.stack(cols, 1)


def estimate(gate, block=25, sector=7.5, ridge=1e-6, verbose=True, c_hit=None):
    """Per seed and control: pathwise_x under prod / tan_raw / tan_ref.  ``c_hit`` (optional,
    per hit in the concatenated order, NaN = keep the backward's): replaces the hits' c in T."""
    a = argparse.Namespace(gate=gate, block=block, sector=sector, ridge=ridge)
    data = load(a.gate)
    cat = {k: np.concatenate([d[k] for d in data]) for k in
           ("step", "xw", "n", "t", "v", "T", "lam_w", "gv")}
    gx = np.concatenate([d["gx"] for d in data], axis=1)
    dx = np.concatenate([d["dx"] for d in data], axis=1)
    sid = np.concatenate([np.full(len(d["step"]), i) for i, d in enumerate(data)])
    if c_hit is not None:
        dts = np.concatenate([np.full(len(d["step"]), d["dt"]) for d in data])
        c_old = np.concatenate([d["c"] for d in data])
        cat["T"] = np.where(np.isfinite(c_hit), cat["T"] + (c_hit - c_old) / dts, cat["T"])
    v, n, t = cat["v"], cat["n"], cat["t"]
    un = (v[:, :2] * n).sum(1)
    ut = (v[:, :2] * t).sum(1)
    uz = v[:, 2]
    theta = np.degrees(np.arctan2(cat["xw"][:, 1] - CENTRE[1], cat["xw"][:, 0] - CENTRE[0]))
    dsF = np.full(len(un), np.nan)
    U = ubasis(un, ut, uz)
    blocks = cat["step"] // a.block
    sec = np.floor((theta + 180.0) / a.sector).astype(int)
    for b in np.unique(blocks):
        for s in np.unique(sec[blocks == b]):
            k = np.flatnonzero((blocks == b) & (sec == s))
            if len(k) < 4 * U.shape[1]:
                continue
            th_c = -180.0 + (s + 0.5) * a.sector
            dth = np.radians(theta[k] - th_c)
            # seed-specific offsets (each seed's own level) + shared u and theta structure
            S = (sid[k][:, None] == np.arange(len(data))[None]).astype(float)
            X = np.concatenate([S, U[k][:, 1:], dth[:, None] * np.stack(
                [np.ones(len(k)), un[k] / 954.0, ut[k] / 954.0], 1)], 1)
            M = X.T @ X
            M += a.ridge * np.trace(M) / len(M) * np.eye(len(M))
            coef = np.linalg.solve(M, X.T @ cat["lam_w"][k])
            c3 = coef[-3:]
            dsF[k] = (c3[0] + c3[1] * un[k] / 954.0 + c3[2] * ut[k] / 954.0) / R
    rot = -((cat["gv"][:, :2] * (un[:, None] * t - ut[:, None] * n)).sum(1)) / R
    gt_ref = dsF + rot
    gt_raw = (gx[1] * t).sum(1)
    ok = np.isfinite(gt_ref)
    out = {"seeds": [d["seed"] for d in data], "controls": data[0]["controls"][:2]}
    gt_use = np.where(ok, gt_ref, gt_raw)
    for ci, cname in enumerate(out["controls"]):
        for name, gt in (("tan_raw", gt_raw), ("tan_ref", gt_use)):
            gn = (-cat["T"] - ut * gt) / np.maximum(un, 1e-9)
            g = gn[:, None] * n + gt[:, None] * t
            out[cname, name] = np.array(
                [(g[sid == i] * dx[ci][sid == i]).sum() for i in range(len(data))])
        out[cname, "prod"] = np.array(
            [(gx[0][sid == i] * dx[ci][sid == i]).sum() for i in range(len(data))])
    if not verbose:
        return out
    print(f"{a.gate}: {len(data)} seeds, {ok.sum()} / {len(ok)} hits with a sector fit")
    w = 2.0 * ut / np.maximum(un, 1e-9)  # radius weight of g_t in n . g (times -1)
    print(f"  weighted means (radius weight 2 v_t/v_n): g_t raw {np.sum((w * gt_raw)[ok]) / len(data):+.4f}"
          f"  ref {np.sum((w * gt_ref)[ok]) / len(data):+.4f}  (dsF {np.sum((w * dsF)[ok]) / len(data):+.4f}"
          f", rotation {np.sum((w * rot)[ok]) / len(data):+.4f})")
    gt_use = np.where(ok, gt_ref, gt_raw)
    for ci, cname in enumerate(data[0]["controls"][:2]):
        res = {}
        for name, gt in (("tan_raw", gt_raw), ("tan_ref", gt_use)):
            gn = (-cat["T"] - ut * gt) / np.maximum(un, 1e-9)
            g = gn[:, None] * n + gt[:, None] * t
            res[name] = np.array([(g[sid == i] * dx[ci][sid == i]).sum() for i in range(len(data))])
        res["prod"] = np.array([(gx[0][sid == i] * dx[ci][sid == i]).sum() for i in range(len(data))])
        print(f"  {cname:6s} px per seed: " + "  ".join(
            f"{k} {x.mean():+.4f}+-{x.std(ddof=1) / len(x) ** .5:.4f}" for k, x in res.items()))
    E = np.array([0, 50, 100, 200, 400, 800, 1600, 1e9])
    print("  grazing test: numerator -T - v_t g_t by v_n (raw | ref)")
    for i in range(len(E) - 1):
        k = ok & (un >= E[i]) & (un < E[i + 1])
        if k.sum() < 10:
            continue
        nr = -cat["T"][k] - ut[k] * gt_raw[k]
        nf = -cat["T"][k] - ut[k] * gt_ref[k]
        print(f"   v_n {E[i]:5.0f}-{E[i + 1]:<6.0f} {k.sum():7d}  {nr.mean():+.2e}+-{nr.std() / k.sum() ** .5:.0e}"
              f" | {nf.mean():+.2e}+-{nf.std() / k.sum() ** .5:.0e}   (-T {-cat['T'][k].mean():+.2e}, "
              f"rot {(-ut[k] * rot[k]).mean():+.2e})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", default="c10_spec")
    ap.add_argument("--block", type=int, default=25)
    ap.add_argument("--sector", type=float, default=7.5)
    ap.add_argument("--ridge", type=float, default=1e-6)
    a = ap.parse_args()
    estimate(a.gate, a.block, a.sector, a.ridge)


if __name__ == "__main__":
    main()
