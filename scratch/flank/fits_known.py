"""known_value.py / known_wall.py with a value function that holds the dumps' flank structure: richer
inputs (angle harmonics to 8, a thin distance scale, flight time from the wall, emission or passing
angle), trained on every seed and 49 steps.  Modes: resid (what is still left out, by fits_net.py's bins
in angle x distance), coll (production collision fits - exact), slope (tangential wall slope - exact).
  bash ../run_locked.sh cpu env JAX_PLATFORMS=cpu PYTHONPATH=.:scratch/fitgate python3 scratch/flank/fits_known.py MODE GATE [known_* options]"""
import glob, pickle, sys, time
from pathlib import Path
sys.path[:0] = [".", "scratch/fitgate"]
import numpy as np, jax, jax.numpy as jnp
import known_value as K, known_wall as W

BASE = K.features
def rich(x, v, thermal, stream):
    p = x - K.C; r = jnp.linalg.norm(p, axis=1); n = p / r[:, None]; d = jnp.maximum(r - K.R, 0.)
    t = jnp.arctan2(n[:, 1], n[:, 0]); k = jnp.arange(2, 9)
    vn = (v[:, :2] * n).sum(1); sp2 = jnp.maximum((v[:, :2]**2).sum(1), 1.)
    b = (p * v[:, :2]).sum(1); disc = b * b - sp2 * (r * r - K.R**2)
    hit = disc > 0                                  # the line meets the disk: where; else closest point
    tau = jnp.where(hit, (-b + jnp.sign(-b) * -jnp.sqrt(jnp.where(hit, disc, 0.))) / sp2, -b / sp2)
    q = p + tau[:, None] * v[:, :2]; e = q / jnp.linalg.norm(q, axis=1, keepdims=True)
    dev = jnp.cross(n, e)                           # sine of the angle to that point
    cp = jnp.sqrt(jnp.clip(1 - jnp.minimum((q**2).sum(1) / K.R**2, 1.) + 0. + jnp.where(hit, disc / sp2 / K.R**2, 0.), 0, None))
    return jnp.concatenate([BASE(x, v, thermal, stream), jnp.cos(k * t[:, None]), jnp.sin(k * t[:, None]),
        jnp.tanh(d / .02)[:, None], jnp.tanh(d / 1.)[:, None], jnp.tanh(jnp.abs(tau) * thermal / .1)[:, None],
        e, jnp.tanh(dev * 3)[:, None], cp[:, None]], 1)
K.features = rich

def learn(gate, flight, thermal, stream, seeds):
    dump = {"c10_diff_kn10": "c10_diff_kn10_m2"}.get(gate, gate)
    path = Path(f"/tmp/own/flank_rich_{dump}.pkl")
    if path.exists(): return pickle.load(path.open("rb"))
    every = 4 if dump.startswith("c25") else 1
    X, U, Y, M = [], [], [], []; t0 = time.time()
    fl = jax.jit(lambda x, v: flight(x, v)[:, 0])
    for f in sorted(glob.glob(f"{K.ROOT}/{dump}_s*.npz")):
        with np.load(f) as z:
            m = np.flatnonzero(np.abs(z["node_step"] - K.STEP - z["node_step"].min() * 0) <= 24)[::every]
            x, v, y = z["node_x"][m], z["node_v"][m], z["node_lam"][m]
        n = 100000; g = []
        for a in range(0, len(x), n):
            k = n - len(x[a:a+n]); g.append(np.asarray(fl(jnp.asarray(np.pad(x[a:a+n], ((0, k), (0, 0)), constant_values=1.)), jnp.asarray(np.pad(v[a:a+n], ((0, k), (0, 0)), constant_values=1.))))[:n-k])
        X.append(x.astype(np.float32)); U.append(v.astype(np.float32)); Y.append(y - np.concatenate(g)); M.append(K.meets(x, v))
    x, v, y, m = (np.concatenate(q) for q in (X, U, Y, M)); scale = float(y.std())
    print("training", len(y), f"{time.time()-t0:.0f}s", flush=True)
    x, v, y, m = jnp.asarray(x), jnp.asarray(v), jnp.asarray((y / scale).astype(np.float32)), jnp.asarray(m)
    nf = rich(x[:2], v[:2], thermal, stream).shape[1]; key = jax.random.split(jax.random.key(0), 3); sizes = (nf, 96, 96, 96, 1)
    params = [K.fresh(key[0], sizes), K.fresh(key[1], sizes)]
    steps = 9000
    @jax.jit
    def run(params):
        zero = jax.tree.map(jnp.zeros_like, params)
        def body(c, i):
            p, a, b = c; q = jax.random.randint(jax.random.fold_in(key[2], i), (8192,), 0, len(y))
            val, g = jax.value_and_grad(K.loss)(p, rich(x[q], v[q], thermal, stream).astype(jnp.float32), y[q], m[q])
            a = jax.tree.map(lambda u, h: .9 * u + .1 * h, a, g); b = jax.tree.map(lambda u, h: .999 * u + .001 * h * h, b, g)
            t = i + 1.; lr = 2e-3 * .5 * (1 + jnp.cos(jnp.pi * i / steps))
            p = jax.tree.map(lambda p, u, h: p - (lr * u / (1 - .9**t) / (jnp.sqrt(h / (1 - .999**t)) + 1e-8)).astype(p.dtype), p, a, b)
            return (p, a, b), val
        (p, _, _), vals = jax.lax.scan(body, (params, zero, zero), jnp.arange(steps)); return p, vals
    params, vals = run(params)
    print(f"unexplained variance {float(vals[:50].mean()):.3f} -> {float(vals[-500:].mean()):.4f}  {time.time()-t0:.0f}s", flush=True)
    out = (jax.tree.map(np.asarray, params), scale); pickle.dump(out, path.open("wb")); return out

class NoSave:
    def __getattr__(self, k): return (lambda *a, **q: None) if k == "save" else getattr(np, k)
if __name__ == "__main__":
    mode, gate = sys.argv[1:3]; rest = sys.argv[3:]
    dump = {"c10_diff_kn10": "c10_diff_kn10_m2"}.get(gate, gate)
    if mode == "resid":
        W.trained = lambda a, fl, th, st, dt: learn(a.gate, fl, th, st, 8)
        src = open("scratch/flank/fits_net.py").read().replace("/tmp/own/flank_net_", "/tmp/own/flank_richres_")
        sys.argv = ["fits_net.py", gate, rest[0]]; exec(compile(src, "fits_net", "exec"))
    elif mode == "coll":
        K.learn = learn; K.np = NoSave()
        sys.argv = ["known_value.py", "--gate", gate, "--dump", dump, *rest]; K.main()
    else:
        W.trained = lambda a, fl, th, st, dt: learn(a.gate, fl, th, st, 8)
        sys.argv = ["known_wall.py", "--gate", gate, "--dump", dump, *rest]; W.main()
