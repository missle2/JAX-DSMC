"""The reflected-particle shift route alone (2026-11-28): is the specular pathwise_x right?

volh + bumpsw: c10_spec's radius excess is the wall terms' (the volume channel closes as
h -> 0), at the nose; across radius, the nose / side bumps and cos 2 theta, at both horizons,
excess = ~0.5 x pathwise_x (L 300: 0.58 px - 0.05 pv), pathwise_v right.  pathwise_x is
almost all the reflection's 2 delta n shift of the outgoing particle priced by the fitted
normal slope of lambda+ (spec_jump's prod_shift 0.078 of px 0.077).

Here that route's own FD: the forward's move (``boundary.apply_faces``) patched so that
every particle that met the body this step ends it ``eps w(theta)`` further out along the
body normal at its end point (a specular hit is the only event that changes v in the move;
the body hits are the changed-v particles within one flight of the wall) -- the wall, the
volumes and everything else nominal.  From the capture's start state (the switched FD's), the
windowed drag at eps against eps = 0 (one-sided: -eps would put particles inside the body),
at eps 0.2 and 0.1 (the 2 h of the radius FD's h 0.1 / 0.05) for w = 1 (radius) and the nose
bump's cos^4.  The adjoint's prediction: sum over hits of hit_gx . n w (production fit), the
kNN's (spec_jump knn_2out / 2) alongside.  The patch is read at trace time: each variant
clears the jit caches and runs every seed from the stored start states.

    PYTHONPATH=. python3 scratch/fitgate/shift_fd.py --gate c10_spec --seeds 0 8
    PYTHONPATH=. python3 scratch/fitgate/shift_fd.py --gate c10_spec --report
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
import pulse_fd as P  # noqa: E402
import variant_gate as V  # noqa: E402
import volume_gate as VG  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc import boundary  # noqa: E402
from jax_dsmc.mesh import levelset as levelset_mod  # noqa: E402

jax.config.update("jax_enable_x64", True)
CENTRE = (5.0, 5.0)  # the circle's (fitlab lab.CENTRE)
VARIANTS = (("radius", 0.2), ("radius", 0.1), ("nose", 0.2), ("nose", 0.1))
_ORIGINAL = boundary.apply_faces
_PATCH = {"eps": 0.0, "kind": "radius"}


def weight(kind, theta):
    if kind == "radius":
        return jnp.ones_like(theta)
    return jnp.maximum(0.0, jnp.cos(theta - EM.BUMP_CENTRES["bump_nose"][0])) ** 4


def shifted_apply_faces(x_old, v, alive, grid, faces, wall, mass, dt, key, **kw):
    """``boundary.apply_faces`` with the body's hits moved ``eps w`` out along the normal."""
    out = _ORIGINAL(x_old, v, alive, grid, faces, wall, mass, dt, key, **kw)
    eps, mesh = _PATCH["eps"], kw.get("mesh")
    if eps == 0.0 or mesh is None:
        return out
    x, v_new, alive_new = out[0], out[1], out[2]
    phi, g = levelset_mod.value_and_grad(mesh.body, x)
    n = g / jnp.linalg.norm(g, axis=-1, keepdims=True)
    reach = jnp.linalg.norm(v_new[:, : x.shape[1]], axis=-1) * dt
    changed = jnp.any(v_new != v, axis=-1)
    hit = alive_new & changed & (phi <= 1.05 * reach + 1e-9)
    theta = jnp.arctan2(x[:, 1] - CENTRE[1], x[:, 0] - CENTRE[0])
    step = jnp.where(hit, eps * weight(_PATCH["kind"], theta), 0.0)
    return (x + step[:, None] * n, *out[1:])


boundary.apply_faces = shifted_apply_faces


def capture(state0, obj, key, cfg, scale):
    _c, t = P.segment(state0, obj, key, cfg["warmup"], cfg["steps"])
    return float(t[cfg["steps"] - cfg["window"] :].sum() * scale)


def run_job(gate, cfg, parameter, seed_start, seeds, out):
    p0 = float(EM.nominal(cfg, parameter))
    obj = P.objects(cfg, parameter, p0)
    scale = float(obj[0][2].fnum[0]) / (cfg["window"] * float(obj[0][2].dt))
    done = set()
    if out.exists():
        done = {json.loads(line)["seed"] for line in out.read_text().splitlines()}
    todo = [s for s in seeds if s not in done]
    rows, states = {}, {}
    t0 = time.time()
    for seed in todo:
        key = jax.random.key(seed_start + seed)
        states[seed] = P.initial(cfg, parameter, p0, key, cfg["warmup"])
        rows[seed] = {"gate": gate, "seed": seed,
                      "objective": capture(states[seed], obj, key, cfg, scale)}  # fmt: skip
        print(f"  seed {seed}: start state + nominal ({time.time() - t0:.0f}s)", flush=True)
    for kind, eps in VARIANTS:
        _PATCH.update(eps=eps, kind=kind)
        jax.clear_caches()
        for seed in todo:
            key = jax.random.key(seed_start + seed)
            j = capture(states[seed], obj, key, cfg, scale)
            rows[seed][f"j_{kind}_{eps}"] = j
            rows[seed][f"fd_{kind}_{eps}"] = (j - rows[seed]["objective"]) / eps
        print(f"  {kind} eps {eps} ({time.time() - t0:.0f}s)", flush=True)
    for seed in todo:
        rows[seed]["seconds_total"] = time.time() - t0
        with out.open("a") as fh:
            fh.write(json.dumps(rows[seed]) + "\n")
        print(json.dumps(rows[seed]), flush=True)


def report(gate):
    sys.path.insert(0, "scratch/fitlab")
    import lab  # noqa: PLC0415

    rows = [json.loads(line) for p in sorted(VG.OUT_DIR.glob(f"shift_{gate}_s*.jsonl"))
            for line in p.read_text().splitlines()]  # fmt: skip
    pred = {"radius": [], "nose": []}
    for _seed, path in lab.seed_files(lab.CASES["spec"]):
        meta = json.loads(path.with_suffix(".json").read_text())
        z = lab.load(path, ("hit_x", "hit_gx"))
        prod = meta["variants"].index(lab.BASE_VARIANT)
        rel = z["hit_x"] - np.asarray(CENTRE)
        theta = np.arctan2(rel[:, 1], rel[:, 0])
        n = np.stack((np.cos(theta), np.sin(theta)), axis=1)
        gn = np.sum(z["hit_gx"][prod] * n, axis=1)
        for kind in pred:
            pred[kind].append(float(np.sum(gn * np.asarray(weight(kind, jnp.asarray(theta))))))
    print(f"{gate}: {len(rows)} FD seeds; d J / d eps of the reflected particles' shift "
          f"eps w n, against the adjoint's sum hit_gx . n w (production)")  # fmt: skip
    for kind in pred:
        fd = {eps: np.array([r[f"fd_{kind}_{eps}"] for r in rows]) for _k, eps in VARIANTS
              if _k == kind}  # fmt: skip
        for eps, x in fd.items():
            print(f"  {kind:6s} eps {eps:4.2f}: FD {x.mean():+.4f} +- "
                  f"{x.std(ddof=1) / len(x) ** 0.5:.4f}")  # fmt: skip
        e = sorted(fd)
        rich = 2 * fd[e[0]] - fd[e[1]]
        print(f"  {kind:6s} eps -> 0 (Richardson): {rich.mean():+.4f} +- "
              f"{rich.std(ddof=1) / len(rich) ** 0.5:.4f}   adjoint {np.mean(pred[kind]):+.4f}")  # fmt: skip


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--seeds", type=int, nargs=2, help="first, end (exclusive)")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        return report(args.gate)
    cfg, parameter, _fd, seed_start, _rows = V.gate_config(args.gate)
    out = VG.OUT_DIR / f"shift_{args.gate}_s{args.seeds[0]}-{args.seeds[1]}.jsonl"
    run_job(args.gate, cfg, parameter, seed_start, range(*args.seeds), out)


if __name__ == "__main__":
    main()
