"""Error of the value production's backward CARRIES over many steps, against a known value L*
(fits_known.py's rich network + next-hit flight), by manufactured source: at each step L* is made the
exact solution, so what the sweep carries minus L* obeys
    e_k = A_fit(L* + e_{k+1}) - A_exact(L*),
A = one captured step backward (staged 4 x 8 virtual partners, same draws in both).
  make   GATE STATE STEPS         nominal capture, saved step by step
  run    GATE STATE STEPS [STOP]  sweep, resumable; per-step rows to /tmp/own/carried/
  check  GATE STATE STEPS         against ensemble_device.backward_virtual with phi_step
  report GATE STATE...  """
import os; os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
import dataclasses, functools, json, pickle, sys, time
from pathlib import Path
sys.path[:0] = [".", "scratch/fitgate", "scratch/flank"]
import numpy as np, jax, jax.numpy as jnp
import fits_known as FK, known_value as K, known_wall as W, circle_reference, cell_rate
import variant_gate as V
from examples import ensemble_mesh as EM
from jax_dsmc import ensemble_backward as EB, ensemble_device as ED, shape
from jax_dsmc.constants import K_BOLTZ
from jax_dsmc.mesh.types import AnalyticBody
from jax_dsmc.mesh import levelset as ls

OUT = Path("/tmp/own/carried"); OUT.mkdir(exist_ok=True)
CT = {"radius": (lambda t: 1 + 0*t, lambda t: 0*t), "mode2": (lambda t: np.cos(2*t), lambda t: -2*np.sin(2*t)),
      "nose": (lambda t: np.maximum(-np.cos(t), 0)**4, lambda t: 4*np.maximum(-np.cos(t), 0)**3*np.sin(t)),
      "side": (lambda t: np.sin(t)**4, lambda t: 4*np.sin(t)**3*np.cos(t))}
BAND = .03; DB = np.array([0, .05, .2, .5, 1.5, 99.])
mode, gate, state = sys.argv[1], sys.argv[2], sys.argv[3]
base = OUT / f"{gate}_{state}"

def make(M, seg=10):
    cfg = V.reference_config(gate)[0]; p0 = float(EM.nominal(cfg, "radius")); t0 = time.time(); restart = None
    for j in range(0, M, seg):      # the same run, captured in segments (its own final state carried on)
        run = {**cfg, "warmup": 1200+j, "steps": seg, "window": 1, "timing_band": 1., "restart_steps": 0}
        out = EM.forward(run, "radius", p0, jax.random.key(9100 + int(state)), True, restart=restart)
        restart = out[5]["final"]; rec = jax.tree.map(np.asarray, out[3]); del out
        for i in range(seg): pickle.dump(jax.tree.map(lambda q: q[i].copy(), rec), open(f"{base}_rec{j+i}.pkl", "wb"))
        print("captured", j+seg, f"{time.time()-t0:.0f}s", flush=True)
    print("made", M, flush=True)

class Setup: pass
def setup():
    s = Setup(); cfg = V.reference_config(gate)[0]; p0 = float(EM.nominal(cfg, "radius"))
    s.grid, s.mesh, s.sp, params, _, s.faces, _, wall, _ = EM.build(cfg, "radius", p0, 1)
    s.dt, mass, fnum = float(params.dt), float(s.sp.mass[0]), float(params.fnum[0])
    ref = circle_reference.build({**cfg, "hit_map": True, "circle_hit_map": True}, "flight", s.dt, fnum)
    s.at = jax.tree.map(lambda q: q[K.STEP], ref); after = jax.tree.map(lambda q: q[K.STEP+1], ref).flight
    th = float(np.sqrt(K_BOLTZ*cfg["t_wall"]/mass)); st = float(EM.stream_speed(cfg))
    net, sc = FK.learn(gate, s.at.flight, th, st, 8)
    s.hit = ED.HitMap(None, jnp.zeros((3, 2)).at[0, 0].set(fnum/(s.dt*cfg["window"])), s.dt, wall, mass, 0.,
                      AnalyticBody(jnp.asarray(K.C), jnp.float64(K.R)))
    s.known = K.Known(net, sc, after, th, st, s.hit, s.dt, None)
    dx = (np.asarray(s.grid.hi)-np.asarray(s.grid.lo))/np.asarray(s.grid.n)
    s.scale = jnp.concatenate((jnp.asarray(dx), jnp.full(3, np.sqrt(K_BOLTZ*273.15/mass))))
    s.unit = K.R/json.load(open(f"{K.ROOT}/{gate}_s0.json"))["objective"]*cfg["window"]
    s.basis = V.BASES["base"]
    return s

def load(s, i):
    r = jax.tree.map(jnp.asarray, pickle.load(open(f"{base}_rec{i}.pkl", "rb")))
    n = shape.local_normals(jax.tree.map(lambda q: q[None], r), s.grid, s.mesh, s.faces)[0].astype(jnp.float32)
    return r, n

def load_n(s, r): return shape.local_normals(jax.tree.map(lambda q: q[None], r), s.grid, s.mesh, s.faces)[0].astype(jnp.float32)

def sizes(s, M):
    f = Path(f"{base}_size.json")
    if f.exists(): return json.load(f.open())
    npc = spare = 0
    for i in range(0, M, max(M//6, 1)):
        r, n = load(s, i); r1 = jax.tree.map(lambda q: q[None], r)
        npc = max(npc, int(EB.max_occupancy(r1, s.grid)))
        spare = max(spare, int(ED.fallback_capacity(r1, n[None], s.grid, 4096, s.basis)))
    out = [-(-int(npc*1.06)//64)*64, -(-int(spare*1.1)//1024)*1024]; json.dump(out, f.open("w")); return out

def make_ops(s, npc, spare):
    ops = {}
    def one(mu, key, r, n):
        # the reference must be a leaf pytree of one step
        xs = (r, None, None, n, (jnp.zeros(mu.shape[0], jnp.float32), s.hit.cot), s.at)
        return ED._step_pullback_virtual((mu, key), xs, grid=s.grid, npc_max=npc, scale=s.scale, k=32, basis=s.basis,
            chunk=4096, sp=s.sp, substeps=4, partners=8, nodes="staged", pair_score=None, collision_out=True,
            columns_out=True, fallback_capacity=spare, hit_map=s.hit._replace(cot=None))
    for name in ("fit", "exact"):
        def f(mu, key, r, n, name=name):
            old = ED.mapped_query; ED.mapped_query = K.ORIGINAL if name == "fit" else K.exact_query(s.known)
            try: return one(mu, key, r, n)
            finally: ED.mapped_query = old
        ops[name] = jax.jit(f)
    return ops

NODES = ED.cell_nodes
class Patch:
    """Only the cells within WIDTH of the wall, and their particles, go through the operators; every
    particle elsewhere holds L* exactly (error 0)."""
    def __init__(p, s, width):
        g = s.grid; n = np.asarray(g.n); lo, hi = np.asarray(g.lo), np.asarray(g.hi); h = (hi-lo)/n
        ij = np.stack(np.unravel_index(np.arange(n.prod()), n), 1); c = lo+(ij+.5)*h
        near = np.maximum(np.abs(c-K.C)-h/2, 0); far = np.abs(c-K.C)+h/2
        p.cells = np.flatnonzero((np.hypot(*far.T) > K.R) & (np.hypot(*near.T) < K.R+width))
        order = np.asarray(NODES(jnp.asarray(c), jnp.ones(len(c), bool), g, 1)[2])   # the code's cell numbers
        p.cells = np.sort(order[p.cells]); p.lut = np.full(n.prod()+1, len(p.cells)); p.lut[p.cells] = np.arange(len(p.cells))
        p.m = len(p.cells); p.grid = g; p.size = None
    def nodes(p, x, alive, grid, npc):
        ids, valid, cell, rank, count = NODES(x, alive, grid, npc)
        return ids[p.cells], valid[p.cells], jnp.asarray(p.lut)[cell], rank, count[p.cells]
    def cut(p, r, n, idx=None):
        cell = np.asarray(NODES(r.x, r.alive, p.grid, 1)[2]); inside = p.lut[cell] < p.m; idx = np.flatnonzero(inside) if idx is None else idx
        if p.size is None: p.size = -(-int(len(idx)*1.05)//4096)*4096; print("patch cells", p.m, "slots", p.size, "of", len(cell), flush=True)
        assert len(idx) <= p.size
        full = len(cell); pad = np.concatenate([idx, np.full(p.size-len(idx), 0)]); live = (np.arange(p.size) < len(idx)) & inside[pad]
        inv = np.full(full+1, p.size); inv[idx] = np.arange(len(idx))
        q = r.pairs; pi, pj = inv[np.minimum(np.asarray(q.pi), full)], inv[np.minimum(np.asarray(q.pj), full)]
        used = (np.asarray(q.slot) >= 0) & (pi < p.size) & (pj < p.size)
        pairs = q._replace(n_att=jnp.asarray(np.asarray(q.n_att)[p.cells]), slot=jnp.asarray(np.where(used, q.slot, -1).astype(np.int32)),
            cell=jnp.asarray(np.where(used, p.lut[np.maximum(np.asarray(q.cell), 0)], 0).astype(np.int32)),
            pi=jnp.asarray(np.where(used, pi, p.size).astype(np.int32)), pj=jnp.asarray(np.where(used, pj, p.size).astype(np.int32)))
        g = jnp.asarray(pad)
        small = dataclasses.replace(r, x=r.x[g], v=r.v[g], alive=jnp.asarray(live), born_face=r.born_face[g], pairs=pairs, sigma=r.sigma[p.cells], walls=None)
        return idx, small, n[g]

def star(s, r, n, i):
    mu = s.known.before(r.x, ED.step_v_post(r), n.astype(jnp.float64), jax.random.key(50 + i))
    mu = jnp.where(r.alive, mu, 0.); return jnp.stack((mu, 0*mu), 1)

def volume_patterns(s):
    body = s.mesh.body; w = body.h/4; m = int(np.prod(s.grid.n))
    x, cell, area = shape._cell_samples(jnp.asarray(np.arange(m)), s.grid, 32)
    phi = np.asarray(ls.value(body, x)); x = np.asarray(x)-K.C; cell = np.asarray(cell); t = np.arctan2(x[:, 1], x[:, 0])
    v0 = np.asarray(s.grid.volume); inv = np.where(v0 > 0, 1/np.where(v0 > 0, v0, 1), 0)
    edge = area*.5/w*(1-np.tanh(phi/w)**2)
    return {k: -np.bincount(cell, edge*f(t), m)*inv for k, (f, _) in CT.items()}

QUERIES, QCELLS = 1024, 8; shape.FRAME_QUERY_CELLS = QCELLS    # memory of one slope pass
def measure(s, r, prev, e, dc, cells, pats, npc, slopes):
    """Every term that reads the value, applied to its error e (post-move states) and the increment error dc."""
    row = {}; x, v = np.asarray(r.x), np.asarray(r.v); alive = np.asarray(r.alive)
    for k, p in pats.items(): row["vol_"+k] = -float(cells @ p)
    ok, w, n = K.about_and_left(r, None, s.dt); t = np.arctan2(n[:, 1], n[:, 0])
    for k, (f, _) in CT.items(): row["in_"+k] = float((w*f(t)*dc)[ok].sum())
    v0 = np.asarray(ED.step_v_post(prev)); was = K.dataclass_with(prev, v0)
    ok, w, n = K.about_and_left(was, None, s.dt); ok &= alive & (np.asarray(r.born_face) < 0)
    q = np.flatnonzero(ok); n = n[q]/np.linalg.norm(n[q], axis=1, keepdims=True); w = w[q]; t = np.arctan2(n[:, 1], n[:, 0])
    d = np.zeros((len(ok), 3)); d[q, :2] = n
    g = np.zeros((len(ok), 2)); cq = np.asarray(NODES(r.x, r.alive, s.grid, 1)[2])[q]    # passes of whole cells (the frame is a mean over a cell's hits)
    uc, cnt = np.unique(cq, return_counts=True); assert cnt.max(initial=0) <= QUERIES; part, load_, m_ = np.zeros(len(uc), int), 0, 0
    for a in range(len(uc)):
        if a and (load_+cnt[a] > QUERIES or m_ == QCELLS): part[a:] += 1; load_ = m_ = 0
        load_ += cnt[a]; m_ += 1
    part = part[np.searchsorted(uc, cq)] if len(uc) else part
    for a in range(part.max(initial=-1)+1):
        h = q[part == a]; qs = np.full(QUERIES, -1); qs[:len(h)] = h
        got, lost = slopes(r.x, r.v, r.alive, jnp.asarray(e), jnp.asarray(qs), jnp.asarray(d), s.grid, s.mesh, npc=npc, scale=s.scale)
        assert float(lost) == 0; g += np.asarray(got)
    gx = jnp.asarray(g[q]); vo = v[q]; n3 = jnp.asarray(np.c_[n, 0*n[:, 0]]); T = jnp.asarray(dc[q]/s.dt)
    move = -(v0[q]-vo)[:, :2]*(w*s.dt)[:, None]
    split = (np.asarray(shape.wall_split(gx, jnp.asarray(vo), n3, T))*move).sum(1)
    along = (np.asarray(shape.along_flight(gx, jnp.asarray(vo), T))*move).sum(1)
    tv = -n[:, 1]*vo[:, 0]+n[:, 0]*vo[:, 1]; vn = np.maximum((vo[:, :2]*n).sum(1), 1e-2*np.linalg.norm(vo[:, :2], axis=1))
    sp = np.linalg.norm(v0[q][:, :2], axis=1); cp = -(v0[q][:, :2]*n).sum(1)/sp; dep = K.R*(1-np.sqrt(np.clip(1-cp**2, 0, 1)))
    # misses: closest approach inside this move, not blocked
    p = np.asarray(prev.x)-K.C; u = v0[:, :2]; s2 = (u*u).sum(1); a = -(p*u).sum(1)/np.maximum(s2, 1e-30)
    m = np.asarray(prev.alive) & alive & (np.asarray(r.born_face) < 0) & (a > 0) & (a < s.dt)
    ft = p+a[:, None]*u; dm = np.hypot(*ft.T)-K.R; m &= (dm > 0) & (dm < BAND); tm = np.arctan2(ft[m, 1], ft[m, 0])
    for k, (f, g) in CT.items():
        row["out_"+k] = float((w*f(t)*dc[q]).sum()); row["split_"+k] = float((split*f(t)).sum()); row["along_"+k] = float((along*f(t)).sum())
        row["score_"+k] = float((e[q]*(-g(t)/K.R)*tv/vn).sum())
        row["silh_"+k] = float((e[q]*f(t)*(dep < BAND)).sum()/BAND); row["silm_"+k] = -float((e[np.flatnonzero(m)]*f(tm)).sum()/BAND)
    r_ = np.hypot(*(x-K.C).T); th = np.abs(np.arctan2(x[:, 1]-5, x[:, 0]-5)); vn = ((x-K.C)*v[:, :2]).sum(1)
    b = np.digitize(np.maximum(r_-K.R, 0), DB)-1; ia = np.minimum((th/np.pi*9).astype(int), 8); idx = (ia*5+b)*2+(vn > 0)
    row["reg_n"] = np.bincount(idx[alive], minlength=90).tolist(); row["reg_e"] = np.bincount(idx[alive], e[alive], minlength=90).tolist()
    row["reg_s"] = np.bincount(idx[alive], np.abs(row_star[0])[alive], minlength=90).tolist()
    row["rms"] = float(np.sqrt((e[alive]**2).mean())); row["star_rms"] = float(np.sqrt((row_star[0][alive]**2).mean()))
    return row
row_star = [None]

def run(M, stop=0, width=1.0):
    s = setup(); npc, spare = sizes(s, M); print("npc", npc, "fallback", spare, flush=True)
    P = Patch(s, width); tag = f"{base}_w{width:g}"
    ops, pats = make_ops(s, npc, spare), volume_patterns(s); slopes = functools.partial(jax.jit, static_argnames=("npc",))(W.slopes)
    ck, log = Path(f"{tag}_ck.pkl"), Path(f"{tag}_rows.jsonl")
    if ck.exists(): k, d, key, P.size = pickle.load(ck.open("rb")); key = jax.random.wrap_key_data(jnp.asarray(key))
    else: k, d, key = M-1, None, jax.random.key(777+int(state)); log.unlink(missing_ok=True)
    r, n = load(s, k); t0 = time.time(); N = len(r.alive)
    while k > stop:
        prev, _ = load(s, k-1); idx, sr, sn = P.cut(r, n)
        assert int(EB.max_occupancy(jax.tree.map(lambda q: q[None], r), s.grid)) <= npc
        mu = star(s, sr, sn, k); dd = np.zeros(mu.shape)
        if d is not None: dd[:len(idx)] = d[idx]
        ED.cell_nodes = P.nodes
        (b1, kk), (l1, _, c1) = ops["fit"](mu+jnp.asarray(dd), key, sr, sn); jax.block_until_ready(b1)
        (b0, _), (l0, _, c0) = ops["exact"](mu, key, sr, sn)
        one = None
        if k % 10 == 0: one = np.asarray(ops["fit"](mu, key, sr, sn)[1][0][0]-l0[0])
        ED.cell_nodes = NODES
        def full(q): o = np.zeros(N); o[idx] = np.asarray(q, float)[:len(idx)]; return o
        row_star[0] = full(l0[0]); e = full(l1[0]-l0[0]); cells = np.zeros(int(np.prod(s.grid.n))); cells[P.cells] = np.asarray(c1[1]-c0[1])
        row = measure(s, r, prev, e, full(np.asarray(c1[0], float)-np.asarray(c0[0], float)), cells, pats, npc, slopes)
        if one is not None:
            o = full(one); x = np.asarray(r.x)[idx]; dist = np.hypot(*(x-K.C).T)-K.R; row["one"] = [[int(q.sum()), float(o[idx][q].mean()), float(o[idx][q].std())] for q in (np.digitize(dist, DB)-1 == j for j in range(5)) if q.any()]
        row |= {"k": k, "back": M-k}
        with log.open("a") as fh: fh.write(json.dumps(row)+"\n")
        d = np.zeros((N, 2)); d[idx] = np.asarray(b1-b0)[:len(idx)]; key, k, r = kk, k-1, prev; n = load_n(s, r)
        pickle.dump((k, d, np.asarray(jax.random.key_data(key)), P.size), ck.open("wb"))
        if row["back"] in (1, 2) or row["back"] % 10 == 0: print(row["back"], f"{time.time()-t0:.0f}s rms e/L* {row['rms']/row['star_rms']:.4f}", flush=True)

def check(M):
    s = setup(); npc, spare = sizes(s, M); ops = make_ops(s, npc, spare); key = jax.random.key(5)
    d, kk = 0., key; mus, exacts, dl = {}, {}, {}; R = [load(s, i) for i in range(M)]; P = Patch(s, 1.0)
    union = np.flatnonzero(np.any([P.lut[np.asarray(NODES(r.x, r.alive, s.grid, 1)[2])] < P.m for r, _ in R], 0))
    P.size = -(-len(union)//4096)*4096; R = [P.cut(r, n, union)[1:] for r, n in R]; ED.cell_nodes = P.nodes
    for k in range(M-1, -1, -1):
        mus[k] = star(s, *R[k], k)
        (b1, k2), (l1, _, _) = ops["fit"](mus[k]+d, kk, *R[k]); (b0, _), (l0, _, _) = ops["exact"](mus[k], kk, *R[k])
        d, kk, exacts[k], dl[k] = b1-b0, k2, b0, l1[0]-l0[0]; last = l0[0]
    phi = jnp.stack([mus[k]-(exacts[k+1] if k+1 < M else 0) for k in range(M)])
    rec = jax.tree.map(lambda *q: jnp.stack(q), *[r for r, _ in R]); nn = jnp.stack([n for _, n in R])
    hm = s.hit._replace(dist=jnp.zeros(nn.shape[:2], jnp.float32), cot=jnp.broadcast_to(s.hit.cot, (M, 3, 2)))
    at = jax.tree.map(lambda q: jnp.broadcast_to(jnp.asarray(q), (M, *jnp.shape(q))), s.at)
    for name in ("fit", "exact"):
        ED.mapped_query = K.ORIGINAL if name == "fit" else K.exact_query(s.known); ED.backward_virtual.clear_cache()
        out = ED.backward_virtual(rec, R[0][0].alive, R[-1][0], jnp.zeros_like(mus[0]), s.grid, s.scale, s.sp, key, npc, 32, s.basis, 4096, 4, 8,
                                  "staged", phi_step=phi, normals=nn, collision_out=True, columns_out=True, fallback_capacity=spare, hit_map=hm, reference=at)
        err = np.asarray(out.lam[0][0]-last); print(name, "sweep - L*, step 0: max %.3e rms %.3e" % (abs(err).max(), err.std()), "| recursion rms %.3e, max difference %.3e" % (float(dl[0].std()), float(jnp.abs(out.lam[0][0]-last-dl[0]).max())), "| L* rms %.3e" % float(last.std()), flush=True)
if __name__ == "__main__":
    a = [float(q) if '.' in q else int(q) for q in sys.argv[4:]] if mode != "report" else []
    {"make": make, "run": run, "check": check}[mode](*a)
