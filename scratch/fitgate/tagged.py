"""Exact test bed for the diffuse wall terms: independent particles over a fixed scattering gas around
a diffuse disk, with DSMC's discrete structure (ballistic move with hits, then a collision at the end
of the step with the probability of the CELL the particle ended in).  Units: metres and steps.

Radius derivative of the mean drag impulse per injected particle:
  FD        switched radius, millions of independent histories
  adjoint   every term by its definition with values from brute-force continuations (no fits):
            turn  tangential slide of the hit point, impulse + value after a re-emission, d/dtheta
            lift  start of the outgoing flight moved off the wall by the normal displacement
            order dt_hit * C_in, the collision of the INCOMING state at the wall
            sil   (V_hit - V_miss) times the density of passings at zero distance

    bash ../run_locked.sh gpu env PYTHONPATH=. python3 scratch/fitgate/tagged.py --p 0.25 --where flank
"""

import argparse
import functools
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "scratch/fitgate")
R, DX, U = 3.0, 0.5, 0.077
CB, CW = 0.1 * U, 0.0161  # beam spread; most probable wall speed (1000 K at the M 10 step)
UB, TB = 0.3 * U, 0.25 * U  # drift and spread of the scattering gas
OUT = np.sqrt(np.pi) / 2 * CW


def prob(x, p0, where):
    c = (jnp.floor(x / DX) + 0.5) * DX
    r = jnp.linalg.norm(c, axis=-1)
    p = p0 * jnp.exp(-jnp.maximum(r - R, 0.0) / 0.7) * (r < R + 2.0)
    if where == "flank":
        p = p * (jnp.abs(c[..., 1]) > jnp.abs(c[..., 0]))
    elif where == "nose":
        p = p * (c[..., 0] < -jnp.abs(c[..., 1]))
    return p


def emit(key, n):
    k1, k2 = jax.random.split(key)
    a = jnp.sqrt(-jnp.log(jax.random.uniform(k1, n.shape[:1], minval=1e-12))) * CW
    b = jax.random.normal(k2, n.shape[:1]) * CW / np.sqrt(2)
    return a[:, None] * n + b[:, None] * jnp.stack([-n[:, 1], n[:, 0]], 1)


def scatter(key, shape):
    return jnp.array([UB, 0.0]) + TB / np.sqrt(2) * jax.random.normal(key, shape)


def fly(x, v, left, key, rad):
    """Move for ``left`` of a step: (x, v, hit, point, normal, time of the hit)."""
    a, b, c = (v * v).sum(1), (x * v).sum(1), (x * x).sum(1) - rad**2
    disc = b * b - a * c
    t = jnp.where(disc > 0, (-b - jnp.sqrt(jnp.maximum(disc, 0.0))) / a, jnp.inf)
    t = jnp.where(jnp.abs(c) < 1e-6 * rad, 0.0, t)  # starts on the wall
    hit = (b < 0) & (disc > 0) & (t < left) & (t > -1e-3)
    t = jnp.where(hit, jnp.maximum(t, 0.0), 0.0)
    xw = x + t[:, None] * v
    n = xw / jnp.linalg.norm(xw, axis=1, keepdims=True)
    xw = rad * n
    vo = emit(key, n)
    xe = jnp.where(hit[:, None], xw + vo * (left - t)[:, None], x + v * left[:, None])
    return xe, jnp.where(hit[:, None], vo, v), hit, xw, n, t


@functools.partial(jax.jit, static_argnames=("where", "steps", "skip"))
def value(x, v, left, key, rad, p0, where, steps=500, skip=False):
    """Mean future impulse of each state: a move of ``left``, a collision, then whole steps.
    ``skip``: no collision after the first move of zero length is never needed here."""
    def body(s):
        i, x, v, left, pay, live, key = s
        key, k1, k2, k3 = jax.random.split(key, 4)
        xe, ve, hit, *_ = fly(x, v, left, k1, rad)
        pay = pay + jnp.where(hit & live, v[:, 0] - ve[:, 0], 0.0)
        col = jax.random.uniform(k2, pay.shape) < prob(xe, p0, where)
        ve = jnp.where(col[:, None], scatter(k3, ve.shape), ve)
        gone = (jnp.linalg.norm(xe, axis=1) > R + 2.8) & ((xe * ve).sum(1) > 0)
        return i + 1, xe, ve, jnp.ones_like(left), pay, live & ~gone, key
    s = (0, x, v, left, jnp.zeros(x.shape[0]), jnp.ones(x.shape[0], bool), key)
    return jax.lax.while_loop(lambda s: (s[0] < steps) & s[5].any(), body, s)[4]


def inject(key, n):
    k1, k2, k3 = jax.random.split(key, 3)
    v = jnp.array([U, 0.0]) + CB / np.sqrt(2) * jax.random.normal(k1, (n, 2))
    y = (jax.random.uniform(k2, (n,)) - 0.5) * 12.0
    return jnp.stack([-(R + 3.0) - v[:, 0] * jax.random.uniform(k3, (n,)), y], 1), v


@functools.partial(jax.jit, static_argnames=("where", "steps"))
def history(key, x, v, p0, where, band, steps=500):
    """One random hit and one random near miss per particle (reservoir), with their counts."""
    n = x.shape[0]
    z2, z1 = jnp.zeros((n, 2)), jnp.zeros(n)
    def body(s):
        i, x, v, live, key, nh, h, nm, m = s
        key, k1, k2, k3, k4, k5 = jax.random.split(key, 6)
        # closest approach inside this step of a straight miss
        a, b = (v * v).sum(1), -(x * v).sum(1)
        t = b / a
        foot = x + t[:, None] * v
        dist = jnp.linalg.norm(foot, axis=1)
        near = live & (t > 0) & (t < 1) & (dist > R) & (dist < R + band)
        nm = nm + near
        take = near & (jax.random.uniform(k4, (n,)) * nm < 1)
        m = tuple(jnp.where(take.reshape(-1, *[1] * (o.ndim - 1)), a_, o)
                  for a_, o in zip((foot, v, 1 - t, dist - R), m, strict=True))
        xe, ve, hit, xw, nn, _t = fly(x, v, jnp.ones(n), k1, R)
        hit = hit & live
        nh = nh + hit
        take = hit & (jax.random.uniform(k5, (n,)) * nh < 1)
        h = tuple(jnp.where(take[:, None], a_, o) for a_, o in zip((xw, v), h, strict=True))
        col = jax.random.uniform(k2, (n,)) < prob(xe, p0, where)
        ve = jnp.where(col[:, None], scatter(k3, ve.shape), ve)
        gone = (jnp.linalg.norm(xe, axis=1) > R + 2.8) & ((xe * ve).sum(1) > 0)
        return i + 1, xe, ve, live & ~gone, key, nh, h, nm, m
    s = (0, x, v, jnp.ones(n, bool), key, z1, (z2 + R, z2 - 1.0), z1, (z2 + R, z2 + 1.0, z1, z1))
    s = jax.lax.while_loop(lambda s: (s[0] < steps) & s[3].any(), body, s)
    return s[5:]


LIFTS = (0.0125,)
M = 12  # Fourier modes of the value after a re-emission, over the angle


def design(th, deriv=False):
    k = jnp.arange(1, M + 1)
    c, s = jnp.cos(k * th[:, None]), jnp.sin(k * th[:, None])
    if deriv:
        return jnp.concatenate([jnp.zeros((len(th), 1)), -k * s, k * c], 1)
    return jnp.concatenate([jnp.ones((len(th), 1)), c, s], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=float, default=0.25)
    ap.add_argument("--where", default="all", choices=("all", "flank", "nose"))
    ap.add_argument("--n", type=int, default=1 << 19)
    ap.add_argument("--seconds", type=float, default=80.0)
    ap.add_argument("--band", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    n, p0, w = a.n, a.p, a.where
    val = functools.partial(value, p0=p0, where=w)
    one = jnp.ones(n)
    from tagged_order import sample

    ident, cross, pre = [], [], []
    fd, terms, mom, t0, rep = [], [], None, time.time(), 0
    while time.time() - t0 < a.seconds or rep < 3:
        ks = jax.random.split(jax.random.key(rep + a.seed), 16)
        x, v = inject(ks[0], n)
        j = [float(val(x, v, one, ks[1], R + h).mean()) for h in (0.1, -0.1, 0.05, -0.05, 0.0)]
        fd.append([(j[0] - j[1]) / 0.2, (j[2] - j[3]) / 0.1, j[4]])
        nh, (xw, vi), nm, (foot, vm, left, dist) = history(ks[2], x, v, p0, w, a.band)
        nn = xw / R
        th = jnp.arctan2(nn[:, 1], nn[:, 0])
        # re-emission from the wall and from slightly above it, uniform time left in the step
        u = jax.random.uniform(ks[3], (n,))
        vo = emit(ks[4], nn)
        after = val(xw * (1 + 1e-6), vo, u, ks[5], R)
        lifted = [(nh * (val(xw + q * nn, vo, u, ks[5], R) - after)).mean() / q for q in LIFTS]
        # the same by the flight identity: -C_out / v_n over the flux (half-normal draw of v_n)
        kg = jax.random.split(ks[13], 3)
        gn = jnp.abs(jax.random.normal(kg[0], (n,))) * CW / np.sqrt(2)
        gt = jax.random.normal(kg[1], (n,)) * CW / np.sqrt(2)
        tw = jnp.stack([-nn[:, 1], nn[:, 0]], 1)
        vg = gn[:, None] * nn + gt[:, None] * tw
        vs2 = scatter(ks[14], vi.shape)
        inw = (vs2 * nn).sum(1) < 0
        vr2 = emit(kg[2], nn)
        st2 = jnp.where(inw[:, None], vr2, vs2)
        gain = jnp.where(inw, vs2[:, 0] - vr2[:, 0], 0.0) + val(xw * (1 + 1e-6), st2, one, ks[15], R)
        c_out = prob(xw * (1 + 1e-6), p0, w) * (gain - val(xw * (1 + 1e-6), vg, one, ks[15], R))
        q = 0.15  # shift along the tangent line, same velocity: -(v_t / v_n) dV/ds over the flux
        side = val(xw + q * tw, vg, u, ks[6], R) - val(xw - q * tw, vg, u, ks[6], R)
        cross.append(float(-(np.sqrt(np.pi) / CW) * (nh * gt * side).mean() / (2 * q)))
        ident.append([*map(float, lifted), float(-(np.sqrt(np.pi) / CW) * (nh * c_out).mean())])
        vn = jnp.minimum((vi * nn).sum(1), -0.002 * jnp.linalg.norm(vi, axis=1))
        tang = jnp.stack([-nn[:, 1], nn[:, 0]], 1)
        slide = (vi * tang).sum(1) / vn / R  # d theta per unit radius
        # incoming state at the wall at the end of a step: collision or none, then whole steps
        hit_now = vi[:, 0] - vo[:, 0] + val(xw * (1 + 1e-6), vo, one, ks[6], R)
        vs = scatter(ks[7], vi.shape)
        inward = (vs * nn).sum(1) < 0
        vr = emit(ks[8], nn)
        start = jnp.where(inward[:, None], vr, vs)
        other = jnp.where(inward, vs[:, 0] - vr[:, 0], 0.0) + val(xw * (1 + 1e-6), start, one, ks[9], R)
        c_in = prob(xw * (1 + 1e-6), p0, w) * (other - hit_now)
        # the same over the population the step's collision acts on: states that WOULD hit next
        (_, _, _), _, (nq, xq, vq) = sample(kg[2], x, v, p0, w)
        _, _, will, xc, nc, _ = fly(xq, vq, one, kg[2], R)
        xc, vh, kq = xc * (1 + 1e-6), scatter(kg[0], vi.shape), jax.random.split(kg[1], 4)
        ra, rb = emit(kq[0], nc), emit(kq[1], nc)
        inn = (vh * nc).sum(1) < 0
        go = jnp.where(inn, vh[:, 0] - ra[:, 0], 0.0) + val(xc, jnp.where(inn[:, None], ra, vh), one, kq[2], R)
        c_pre = prob(xc, p0, w) * (go - (vq[:, 0] - rb[:, 0] + val(xc, rb, one, kq[2], R)))
        vnq = jnp.minimum((vq * nc).sum(1), -0.002 * jnp.linalg.norm(vq, axis=1))
        pre.append(float((nq * will * c_pre / vnq).mean()))
        # silhouette from the near misses
        nf = foot / jnp.linalg.norm(foot, axis=1, keepdims=True)
        v2 = emit(ks[10], nf)
        v_hit = vm[:, 0] - v2[:, 0] + val(R * nf * (1 + 1e-6), v2, left, ks[11], R)
        v_miss = val(foot, vm, left, ks[12], R)
        D = design(th)
        rhs = -OUT * nn[:, 0] + after
        part = (D.T @ (nh[:, None] * D), D.T @ (nh * rhs), (nh * slide) @ design(th, True))
        mom = part if mom is None else tuple(map(jnp.add, mom, part))
        terms.append([ident[-1][-1] + cross[-1], float((nh * c_in / vn).mean()),
                      float((nm * (4 - 6 * dist / a.band) * (v_hit - v_miss)).mean() / a.band),
                      float((nh * c_in / vn * (jnp.abs(nn[:, 1]) > 0.7)).mean())])  # fmt: skip
        rep += 1
    fd, terms = np.array(fd), np.array(terms)
    s = R / fd[:, 2].mean()
    coef = np.linalg.solve(np.asarray(mom[0], float) + 1e-9 * np.eye(2 * M + 1), np.asarray(mom[1], float))
    turn = float(np.asarray(mom[2], float) @ coef) / (rep * n)
    se = lambda q: s * q.std(ddof=1) / rep**0.5
    print(f"p {p0} {w}: {rep} x {n}  hits per particle {fd[:, 2].mean() / U:.3f}  "
          f"FD h.1 {s * fd[:, 0].mean():+.4f}+-{se(fd[:, 0]):.4f}  h.05 {s * fd[:, 1].mean():+.4f}+-{se(fd[:, 1]):.4f}")  # fmt: skip
    tot = turn + terms[:, :3].mean(0).sum()
    print(f"   turn {s * turn:+.4f} lift {s * terms[:, 0].mean():+.4f}+-{se(terms[:, 0]):.4f} order {s * terms[:, 1].mean():+.4f}+-{se(terms[:, 1]):.4f} "
          f"(flank part {s * terms[:, 3].mean():+.4f}) sil {s * terms[:, 2].mean():+.4f}+-{se(terms[:, 2]):.4f}")  # fmt: skip
    ident = np.array(ident)
    print("   lift by step", LIFTS, "and -C_out/v_n alone:", np.round(s * ident.mean(0), 3), "+-", np.round([se(q) for q in ident.T], 3))  # fmt: skip
    print(f"   tangential part of the lift {s * np.mean(cross):+.4f}+-{se(np.array(cross)):.4f}")
    alt = terms[:, :3].sum(1) - terms[:, 1] + np.array(pre)
    print(f"   order over the pre-collision population {s * np.mean(pre):+.4f}+-{se(np.array(pre)):.4f}: SUM {s * (turn + alt.mean()):+.4f}+-{se(alt):.4f}, minus FD(.05) {s * (turn + alt.mean() - fd[:, 1].mean()):+.4f}")  # fmt: skip
    print(f"   SUM {s * tot:+.4f}+-{se(terms[:, :3].sum(1)):.4f}   minus FD(.05) {s * (tot - fd[:, 1].mean()):+.4f}", flush=True)


if __name__ == "__main__":
    main()
