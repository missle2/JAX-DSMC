"""What the known-value network (known_wall.py) leaves out of the dumps' carried values: mean of
value - network over all seeds, binned.  Units: J x 1e-6 (as fits_turn.py's angle table); also saves
the binned residual as a table for fits_known.py.
  bash ../run_locked.sh cpu env JAX_PLATFORMS=cpu PYTHONPATH=.:scratch/fitgate python3 scratch/flank/fits_net.py GATE SEEDS"""
import argparse, json, sys, pickle
sys.path[:0] = [".", "scratch/fitgate"]
import numpy as np, jax, jax.numpy as jnp
import circle_reference, known_value as K, known_wall as W, variant_gate as V
from examples import ensemble_mesh as EM
from jax_dsmc.constants import K_BOLTZ

gate, seeds = sys.argv[1], int(sys.argv[2])
dump = {"c10_diff_kn10": "c10_diff_kn10_m2"}.get(gate, gate)
cfg = V.reference_config(gate)[0]
grid, mesh, sp, params, _, faces, _, wall, _ = EM.build(cfg, "radius", float(EM.nominal(cfg, "radius")), 1)
dt, mass, fnum = float(params.dt), float(sp.mass[0]), float(params.fnum[0])
ref = circle_reference.build({**cfg, "hit_map": True, "circle_hit_map": True}, "flight", dt, fnum)
at = jax.tree.map(lambda q: q[K.STEP], ref)
th = float(np.sqrt(K_BOLTZ * cfg["t_wall"] / mass)); st = float(EM.stream_speed(cfg))
net, scale = W.trained(argparse.Namespace(gate=gate, dump=dump, train_seeds=3), at.flight, th, st, dt)
kn = K.Known(net, scale, None, th, st, None, dt, None)
f = jax.jit(lambda x, v: (kn.rest(x, v), at.flight(x, v)[:, 0]))
TE = np.arange(0, 181, 7.5); DE = np.array([0, .02, .06, .15, .31]); 
VE = np.array([0, .25, .6, 1, 1.5, 2.2, 99]); TT = np.array([-99, -2, -1, -.3, .3, 1, 2, 5, 99])
shape = (3, 24, 4, 6, 8); num = np.zeros(shape); s1 = np.zeros((seeds,) + shape); n1 = np.zeros((seeds,) + shape)
tot = np.zeros((3, 3)); 
for s in range(seeds):
    p = f"{K.ROOT}/{dump}_s{s}"; J = json.load(open(p + ".json"))["objective"]
    z = np.load(p + ".npz"); m = np.flatnonzero(np.abs(z["node_step"] - K.STEP) <= 24)
    x, v, y = (z[k][m] for k in ("node_x", "node_v", "node_lam")); del z
    r = []; fl = []
    for a in range(0, len(x), 200000):
        X, U = x[a:a+200000], v[a:a+200000]; k = 200000 - len(X)
        q, g = f(jnp.asarray(np.pad(X, ((0, k), (0, 0)), constant_values=1.)), jnp.asarray(np.pad(U, ((0, k), (0, 0)), constant_values=1.)))
        r.append(np.asarray(q)[:len(X)]); fl.append(np.asarray(g)[:len(X)])
    pred = np.concatenate(r); y = y - np.concatenate(fl)
    d = x - 5; rr = np.hypot(*d.T); n = d / rr[:, None]; vn = (v[:, :2] * n).sum(1)
    vt = (-v[:, 0] * n[:, 1] + v[:, 1] * n[:, 0]) * np.sign(-n[:, 1])   # > 0 downstream
    t = np.degrees(np.arccos(np.clip(n[:, 0], -1, 1)))
    kind = np.where(vn > 0, 0, np.where(K.meets(x, v), 2, 1))
    e = (y - pred) / J * 1e6
    ix = (kind, np.clip(np.digitize(t, TE) - 1, 0, 23), np.clip(np.digitize(rr - 3, DE) - 1, 0, 3),
          np.digitize(np.abs(vn) / th, VE) - 1, np.digitize(vt / th, TT) - 1)
    fi = np.ravel_multi_index(ix, shape); L = int(np.prod(shape))
    n1[s] = np.bincount(fi, minlength=L).reshape(shape); s1[s] = np.bincount(fi, e, L).reshape(shape)
    for k in range(3): tot[k] += [(kind == k).sum(), (e[kind == k]**2).sum(), ((pred[kind == k] / J * 1e6)**2).sum()]
def ms(ax):   # mean and seed error over the axes ax (after seed)
    a, b = s1.sum(ax), n1.sum(ax); m = a.sum(0) / b.sum(0); q = np.where(b > 0, a / np.maximum(b, 1), np.nan)
    return m, np.nanstd(q - m, 0, ddof=1) / seeds**.5, b.sum(0)
print(gate, "sd residual / sd net by kind (leaving, passing, about to meet):", np.sqrt(tot[:, 1] / tot[:, 0]).round(2), np.sqrt(tot[:, 2] / tot[:, 0]).round(2))
np.set_printoptions(linewidth=200, suppress=True)
for k, nm in enumerate(("leaving", "passing", "meeting")):
    m, e, c = ms((3, 4, 5)); print(f"{nm}: residual by angle  " + " ".join(f"{a+3.75:.0f}:{x:+.2f}({y:.2f})" for a, x, y in zip(TE, m[k], e[k])))
    # coherent variance beyond noise, count weighted, 4-D bins and marginals
    for name, ax in (("angle x vn", (3, 5)), ("angle x vt", (3, 4)), ("angle x d", (4, 5)), ("all", ())):
        m, e, c = ms(ax); w = c[k] * np.isfinite(e[k]) * (c[k] > 50 * seeds)
        print(f"   {name:11s} rms mean {np.sqrt(np.nansum(w*m[k]**2)/w.sum()):.3f}  expected from noise {np.sqrt(np.nansum(w*e[k]**2)/w.sum()):.3f}")
m, e, c = ms((3, 5)); print("leaving, rows angle 71 79 86 94 101 109, cols vn/thermal bins\n", m[0][9:15].round(2), "\n se\n", e[0][9:15].round(2))
m, e, c = ms((3, 4)); print("leaving, cols vt/thermal bins (downstream > 0)\n", m[0][9:15].round(2), "\n se\n", e[0][9:15].round(2))
m, e, c = ms((3, 4)); print("passing, cols vt\n", m[1][9:15].round(2), "\n se\n", e[1][9:15].round(2))
np.savez(f"/tmp/own/flank_net_{gate}.npz", s1=s1, n1=n1, TE=TE, DE=DE, VE=VE, TT=TT)
