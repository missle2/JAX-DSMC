"""Probe conservative corrections to the guarded split fit on fixed near-wall dumps."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from scipy.integrate import quad
from jax_dsmc import cell_fit, ensemble_backward
from jax_dsmc.collide import vss
from jax_dsmc.species_data import ARGON
from projection_data import CASES, ROOT

jax.config.update("jax_enable_x64", True)
BASIS = ensemble_backward.CELL_BASIS
MODES = ("base", "local", "pooled", "protected")
THERMAL = 238.49840532777446
G = ARGON
SP = vss.species_params(
    jnp.array([G.mass]), *[jnp.array([[a]]) for a in (G.diam, G.omega, G.tref, G.alpha)]
)


def phi(v):
    return np.concatenate([v, np.sum(v * v, axis=-1, keepdims=True)], axis=-1)


def center(a, labels):
    counts = np.bincount(labels)
    sums = np.zeros((len(counts), a.shape[1]))
    np.add.at(sums, labels, a)
    return a - sums[labels] / counts[labels, None]


MAX_GAIN = 5.0  # exploratory limit on amplification in the residual, separate from guard32


def amplification(v, labels):
    """Operator norm of the residual projection on mean-zero data."""
    f = phi(v)
    x = f - f.mean(0)
    a = center(f, labels)
    # Thin SVD avoids forming the normal equations in cold beams.
    _, sv, vt = np.linalg.svd(a, full_matrices=False)
    if len(sv) < 4 or sv[-1] <= 1e-11 * sv[0]:
        return np.inf
    return np.linalg.norm((x @ vt.T) / sv, ord=2)


def coefficients(v, y, cells, side):
    # The intercept is already reproduced by the constant in every occupied fit.
    z = np.column_stack([phi(v), y])

    def solve(a):
        return np.linalg.lstsq(a[:, :4], a[:, 4:], rcond=1e-11)[0]

    pooled = solve(z - z.mean(0))
    within = center(z, 2 * cells + side)
    # Leave the baseline alone if a cell-side jump is almost indistinguishable
    # from an invariant. No information about the targets enters the decision.
    gain = amplification(v, 2 * cells + side)
    protected = solve(within) if gain <= MAX_GAIN else np.zeros_like(pooled)
    betas = []
    for idx in np.split(np.arange(len(cells)), np.flatnonzero(np.diff(cells)) + 1):
        block = z[idx]
        local = solve(block - block.mean(0))
        betas.append(np.stack([np.zeros_like(local), local, pooled, protected]))
    return np.stack(betas)


@lru_cache(None)
def volume(i, j):
    def length(x):
        h = np.sqrt(max(0.0, 9.0 - x * x))
        return 0.5 - max(0.0, min(0.5 * j + 0.5, h) - max(0.5 * j, -h))

    return quad(length, 0.5 * i, 0.5 * i + 0.5, epsabs=1e-10)[0]


def snapshot(x, v, y, hit, limit, rng, holdout):
    ij = np.floor(2 * x).astype(int)
    far = np.linalg.norm(np.maximum(abs(ij), abs(ij + 1)), axis=1) * 0.5
    near = np.linalg.norm(np.maximum(abs(ij + 0.5) - 0.5, 0.0), axis=1) * 0.5
    keep = (far <= limit) & (near < 3.0)
    ij, x, v, y, hit = [a[keep] for a in (ij, x, v, y, hit)]
    coords, c = np.unique(ij, axis=0, return_inverse=True)
    order = np.argsort(c, kind="stable")
    x, v, y, hit, c = [a[order] for a in (x, v, y, hit, c)]
    n = x / np.linalg.norm(x, axis=1)[:, None]
    normal = np.stack([np.bincount(c, weights=a) for a in n.T], axis=1)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    side = (v[:, :2] * normal[c]).sum(1) > 0
    valid = np.ones(len(c), bool)
    if holdout:
        valid = rng.random(len(c)) > 0.2
        valid[np.r_[0, np.flatnonzero(np.diff(c)) + 1]] = True
    # Monitor response to a unit jump independently of the archived objective.
    targets = np.column_stack((y, side.astype(float)))
    b = coefficients(v[valid], targets[valid], c[valid], side[valid])
    np.testing.assert_allclose(b[:, 3, :, 1], 0, atol=1e-12)
    vals = targets[:, None, :] - np.einsum("ni,nmij->nmj", phi(v), b[c])
    for k, ix in enumerate(np.split(np.arange(len(c)), np.flatnonzero(np.diff(c)) + 1)):
        if valid[ix].sum() < 2:
            continue
        yield (x[ix] * 2, v[ix], vals[ix], valid[ix], normal[k], b[k], hit[ix], volume(*coords[k]))


@jax.jit
def evaluate(x, v, y, valid, normal, b, partner, angles):
    nc, width = x.shape[:2]
    n = nc * width
    c = jnp.repeat(jnp.arange(nc), width)
    ids = jnp.arange(n).reshape(nc, width)
    rank = jnp.tile(jnp.arange(width), nc)
    norm = jnp.pad(normal, ((0, 0), (0, 1)))
    nn = norm[c]
    scale = jnp.ones(5)
    field = cell_fit.fit_split(
        x,
        v,
        valid,
        y.reshape(nc, width, -1),
        nn.reshape(nc, width, 3),
        norm,
        jnp.zeros(nc, bool),
        scale,
        BASIS,
    )
    x = x.reshape(n, 2)
    v = v.reshape(n, 3)

    def query(ix, u):
        return cell_fit.evaluate(
            field, c, x[ix], u, scale, BASIS, q_normal=nn, layout=(ids, rank)
        ).reshape(n, -1, 2)

    i = jnp.arange(n)
    node = query(i, v)

    def pair(p):
        j, ang = p
        q = vss.collision_rate(v * THERMAL, v[j] * THERMAL, 0, 0, SP)
        u, w = vss.scatter(v * THERMAL, v[j] * THERMAL, 0, 0, SP, ang[:, 0], ang[:, 1])
        u, w = u / THERMAL, w / THERMAL
        a = query(i, u)
        d = query(j, w)
        four = a + d - node - node[j]

        # Single-velocity reconstruction is needed for the boundary move.
        def delta(t, r):
            dv = t - r
            return jnp.concatenate((dv, jnp.sum(dv * (t + r), axis=1, keepdims=True)), axis=1)

        move = a - node + jnp.einsum("ni,nmij->nmj", delta(u, v), b[c])
        radial = x / jnp.maximum(jnp.linalg.norm(x, axis=1, keepdims=True), 1e-15)
        outgoing = (jnp.sum(radial * u[:, :2], axis=1) > 0) & (
            jnp.sum(radial[j] * w[:, :2], axis=1) > 0
        )
        return four, q, move, outgoing

    return node, jax.lax.map(pair, (partner, angles))


def run(groups, rng, draws, holdout):
    # Pack same-cell rows so all modes use identical queries and guard decisions.
    for width in (128, 512, 2048):
        lo = {128: 0, 512: 128, 2048: 512}[width]
        items = [a for a in groups if lo < len(a[0]) <= width]
        batch = 4096 // width
        for start in range(0, len(items), batch):
            chunk = items[start : start + batch]
            n = batch * width

            def pad(k):
                a = np.zeros((batch, width, *chunk[0][k].shape[1:]), dtype=chunk[0][k].dtype)
                for i, g in enumerate(chunk):
                    a[i, : len(g[k])] = g[k]
                return a

            x, v, y, valid, hit = map(pad, (0, 1, 2, 3, 6))
            normals, b, vol = [
                np.stack([g[k] for g in chunk + [chunk[-1]] * (batch - len(chunk))])
                for k in (4, 5, 7)
            ]
            live = (
                np.arange(width)[None, :]
                < np.array([len(a[0]) for a in chunk] + [0] * (batch - len(chunk)))[:, None]
            )
            count = valid.sum(1)
            # In the holdout pass only node predictions are used.
            j = (
                np.arange(width)[None, None, :]
                + rng.integers(1, np.maximum(count, 2)[None, :, None], size=(draws, batch, width))
            ) % np.maximum(count, 1)[None, :, None]
            j = (j + width * np.arange(batch)[None, :, None]).reshape(draws, n)
            node, (four, q, move, outgoing) = jax.device_get(
                evaluate(x, v, y, valid, normals, b, j, rng.random((draws, n, 2)))
            )
            if holdout:
                test = (live & ~valid).ravel()
                yield (node - y.reshape(n, -1, 2))[test]
            else:
                mask = valid.ravel()
                rate = np.repeat((count - 1) / vol, width)[mask]
                yield (
                    four[:, mask],
                    q[:, mask],
                    move[:, mask],
                    hit.ravel()[mask],
                    v.reshape(n, 3)[mask],
                    rate,
                    outgoing[:, mask].T,
                    x.reshape(n, 2)[mask],
                )
    assert max(len(g[0]) for g in groups) <= 2048


def analyze(path, draws):
    cfg = json.loads((ROOT / path.with_suffix(".json").name).read_text())["config"]
    with np.load(path) as data:
        k, x, v, y, hit = [data[key] for key in ("k", "x", "v", "y", "hit")]
    diffuse = cfg["acc"] == 1
    limit = 3.6 if diffuse else 3.3
    rng = np.random.default_rng(113 + int(path.stem.split("_s")[-1]))
    out = {}
    for hold in (False, True):
        groups = [
            g
            for step in np.unique(k)
            for g in snapshot(*(a[k == step] for a in (x, v, y, hit)), limit, rng, hold)
        ]
        results = list(run(groups, rng, 1 if hold else draws, hold))

        def rms(t):
            return np.sqrt(np.mean(t * t, axis=0))

        if hold:
            err = np.concatenate(results, axis=0)
            out.update(
                test_rmse=rms(err[:, :, 0]),
                test_jump=rms(err[:, :, 1]),
                test_p99=np.quantile(abs(err[:, :, 0]), 0.99, axis=0),
            )
            continue
        four, q, move, hits, vel, rate, outgoing, nr = [
            np.concatenate(p, axis=int(i < 3)) for i, p in enumerate(zip(*results))
        ]
        bracket = four[:, :, :, 0]
        included = outgoing.T if diffuse else np.ones_like(q, dtype=bool)
        moves = move[:, :, :, 0][included]
        z = bracket[included]
        delta = z - z[:, :1]
        weighted = (q[:, :, None] * bracket).mean(0) * rate[:, None]
        # Mean NTC intensity, analytic circle volumes. No staged or recursive feedback.
        density = 1 / (
            np.sqrt(2)
            * np.pi
            * G.diam**2
            * (273.15 / G.tref) ** (0.5 - G.omega)
            * cfg["knudsen"]
            * 6
        )
        source = weighted * (0.001 * cfg["fnum_scale"] * density)

        out.update(
            n=len(z),
            rms=rms(z),
            change=rms(delta),
            jump=rms(four[:, :, :, 1][included]),
            p999=np.quantile(abs(z), 0.999, axis=0),
            maximum=abs(z).max(0),
            move_p999=np.quantile(abs(moves), 0.999, axis=0),
            move_max=abs(moves).max(0),
            jump_change=rms((four[:, :, :, 1] - four[:, :, :1, 1])[included]),
        )
        if not diffuse:
            out["C"] = source.sum(0) * cfg["dt"] * 0.5 * 20
            out["hits"] = int(hits.sum())
            nr /= np.linalg.norm(nr, axis=1)[:, None]
            vv = vel[:, :2] * THERMAL
            coef = -np.sum(nr * vv, axis=1) / np.sum(vv * vv, axis=1)
            out["normal"] = (source[hits] * coef[hits, None]).sum(0) * 20
            region = np.searchsorted(
                [22.5, 45.0, 90.0], np.degrees(np.arccos(-nr[:, 0])), side="right"
            )
            near = (nr * vv).sum(1) >= 0.7 * np.linalg.norm(vel * THERMAL, axis=1)
            for label, selected in (
                ("nose", hits & (region == 0) & near),
                ("shoulder", hits & (region == 1) & near),
            ):
                out[label] = (source[selected] * coef[selected, None]).sum(0) * 20
            out["mode2"] = (source[hits] * (coef * (2 * nr[:, 0] ** 2 - 1))[hits, None]).sum(0) * 20
    return {k: np.asarray(a).tolist() for k, a in out.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("--cases", nargs="+", default=CASES)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--draws", type=int, default=4)
    args = p.parse_args()
    for case in args.cases:
        for s in range(args.seeds):
            result = analyze(args.directory / f"{case}_s{s}.npz", args.draws)
            print(json.dumps(dict(case=case, seed=s, draws=args.draws, **result)), flush=True)
