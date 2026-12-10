"""The tally route's geometry, deterministically (2026-11-30): is hit_dv the forward's dv?

pathwise_tally (c10_spec radius 0.629) is sum over hits of -m scale hit_dv_x, hit_dv the
adjoint's derivative of the reflected velocity with respect to the radius (its JVP through the
level set's hit and normal).  Here the forward's own geometry at R +- h: the body rebuilt as
the forward builds it (``EM.build``: the level-set coefficients of the circle at R +- h), every
dumped hit's incoming line (hit_v_pre through the nominal hit point, traced back from the
end-of-step hit_x along the outgoing flight) intersected with it
(Newton on phi along the line from 1 m back, the first crossing checked by sampling), the
reflection about the unit grad phi there; central difference of the outgoing velocity.  Lines
that miss the body at R - h (grazing: the silhouette) keep their incoming velocity -- the forward
does.  No DSMC: per-hit dv_fd against hit_dv, and the tally sum.

    PYTHONPATH=. python3 scratch/fitgate/tally_geom.py [--seeds 2] [--h 1e-3 1e-4] [--control mode2]
"""

import argparse
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
sys.path.insert(0, "scratch/fitlab")
import lab  # noqa: E402
import variant_gate as V  # noqa: E402

from examples import ensemble_mesh as EM  # noqa: E402
from jax_dsmc.mesh import levelset as levelset_mod  # noqa: E402

jax.config.update("jax_enable_x64", True)
BACK = 1.0  # m behind the nominal hit point along the incoming line
NEWTON = 40
SAMPLES = 64  # first-crossing check along the line
CHUNK = 8192


def body_at(cfg, parameter, value):
    return EM.build(cfg, parameter, value, 1)[1].body


def _phi_grad(body, x):
    out_p, out_g = [], []
    for a in range(0, len(x), CHUNK):
        p, g = levelset_mod.value_and_grad(body, jnp.asarray(x[a : a + CHUNK]))
        out_p.append(np.asarray(p))
        out_g.append(np.asarray(g))
    return np.concatenate(out_p), np.concatenate(out_g)


def crossing(body, x0, u, s0):
    """``(s, hit)``: the first zero of phi along ``x0 + s u`` (Newton from ``s0``), ``hit``
    where it converged to a first crossing."""
    s = s0.copy()
    for _ in range(NEWTON):
        p, g = _phi_grad(body, x0 + s[:, None] * u)
        fp = np.sum(g * u, axis=1)
        s = s - np.where(np.abs(fp) > 1e-14, p / np.where(np.abs(fp) > 1e-14, fp, 1.0), 0.0)
    p, g = _phi_grad(body, x0 + s[:, None] * u)
    ok = (np.abs(p) < 1e-11) & (np.sum(g * u, axis=1) < 0.0) & (s > 0.0)
    # no earlier crossing: phi > 0 at samples strictly before s
    frac = np.linspace(0.0, 1.0, SAMPLES, endpoint=False)
    mins = np.full(len(s), np.inf)
    for f in frac:
        pf, _ = _phi_grad(body, x0 + (f * s)[:, None] * u)
        mins = np.minimum(mins, pf)
    return s, ok & (mins > 0.0)


def reflected(body, x0, u, v, s0):
    s, hit = crossing(body, x0, u, s0)
    _p, g = _phi_grad(body, x0 + s[:, None] * u)
    n = g / np.linalg.norm(g, axis=1, keepdims=True)
    vn = np.sum(v[:, :2] * n, axis=1)
    out = v.copy()
    out[:, :2] = v[:, :2] - 2.0 * vn[:, None] * n
    return np.where(hit[:, None], out, v), hit, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--h", type=float, nargs="+", default=[1e-3, 1e-4])
    ap.add_argument("--control", default="radius", help="a dumped control (2026-12-10: modes)")
    args = ap.parse_args()
    cfg, _parameter, *_ = V.gate_config("c10_spec")
    parameter = args.control
    p0 = float(EM.nominal(cfg, parameter))
    bodies = {0.0: body_at(cfg, parameter, p0)}
    for h in args.h:
        bodies[h] = body_at(cfg, parameter, p0 + h)
        bodies[-h] = body_at(cfg, parameter, p0 - h)
    for seed, path in lab.seed_files(lab.CASES["spec"])[: args.seeds]:
        meta = json.loads(path.with_suffix(".json").read_text())
        z = lab.load(path, ("hit_x", "hit_v", "hit_v_pre", "hit_normal", "hit_dv"))
        i = meta["controls"].index(parameter)
        terms = meta["production"][parameter]["terms"][lab.BASE_VARIANT]
        dv_adj = z["hit_dv"][i]
        ctl = terms["pathwise_tally"] / np.sum(-dv_adj[:, 0])
        v = z["hit_v_pre"].astype(np.float64)
        u = v[:, :2] / np.linalg.norm(v[:, :2], axis=1, keepdims=True)
        # hit_x is the end-of-step position: the hit point back along the outgoing flight
        u_out = -z["hit_v"][:, :2] / np.linalg.norm(z["hit_v"][:, :2], axis=1, keepdims=True)
        s_back, back_ok = crossing(bodies[0.0], z["hit_x"], u_out, np.zeros(len(u)))
        p_hit = z["hit_x"] + s_back[:, None] * u_out
        x0 = p_hit - BACK * u
        s0 = np.full(len(u), BACK)
        # nominal: the dumped reflection and normal reproduced
        v0, hit0, n0 = reflected(bodies[0.0], x0, u, v, s0)
        print(f"seed {seed}: {len(v)} hits; hit points traced back {back_ok.mean():.5f}, "
              f"nominal re-hit {hit0.mean():.5f}, "
              f"|v_out - hit_v| max {np.max(np.abs(v0 - z['hit_v'])[hit0]):.2e}, "
              f"|n - hit_normal| max {np.max(np.abs(n0 - z['hit_normal'][:, :2])[hit0]):.2e}, "
              f"ctl {ctl:.4e}")  # fmt: skip
        sn = np.abs(np.sum(u * n0, axis=1))
        bins = (0.0, 0.01, 0.03, 0.1, 0.3, 1.01)
        for h in args.h:
            vp, hp, _ = reflected(bodies[h], x0, u, v, s0)
            vm, hm, _ = reflected(bodies[-h], x0, u, v, s0)
            dv_fd = (vp - vm) / (2.0 * h)
            fd = ctl * np.sum(-dv_fd[:, 0])
            adj = ctl * np.sum(-dv_adj[:, 0])
            print(f"  h {h:g}: tally FD {fd:+.5f} vs adjoint {adj:+.5f} (ratio {fd / adj:.5f}); "
                  f"misses at R+h {np.sum(~hp)}, R-h {np.sum(~hm)}")  # fmt: skip
            for lo, hi in zip(bins[:-1], bins[1:], strict=True):
                m = hit0 & (sn >= lo) & (sn < hi)
                a, f = ctl * np.sum(-dv_adj[m, 0]), ctl * np.sum(-dv_fd[m, 0])
                rel = np.median(np.linalg.norm(dv_fd[m] - dv_adj[m], axis=1)
                                / np.maximum(np.linalg.norm(dv_adj[m], axis=1), 1e-300))  # fmt: skip
                print(f"    |v_n|/|v| [{lo:.2f}, {hi:.2f}): {m.sum():6d} hits, adjoint "
                      f"{a:+.5f}, FD {f:+.5f}, median per-hit rel diff {rel:.2e}")  # fmt: skip


if __name__ == "__main__":
    main()
