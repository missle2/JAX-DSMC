"""Collect exact same-side order stencils during a mapped-flight reference run."""

from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from jax_dsmc import ensemble_device as dev, shape
from diffuse_order_replay import fit, kinetic_weights, limit
from signed_order import summarize
from order_nose import guard

FIELD = dev.field_query
RECORDS = []
CLIP = {"eps": None}  # slip_diffuse.py's amplitude: also sum the side term with its clipped weights


def instrument(x, v, live, y, qx, qv, scale, k, basis):
    # Record the nearest states from inside the same direction and cell filter.
    value, gx, gv = FIELD(x, v, live, y[..., 0], qx, qv, scale, k, basis)
    points = jnp.concatenate([x, v], -1) / scale
    q = jnp.concatenate([qx, qv], -1) / scale
    d = points - q[:, None]
    dist = jnp.where(live, (d * d).sum(-1), jnp.inf)
    neg, ids = jax.lax.top_k(-dist, k)
    rows = jnp.take_along_axis(jnp.concatenate([d, y], -1), ids[..., None], axis=1)
    rows = jnp.where(jnp.isfinite(neg)[..., None], rows, 0.0)
    return (
        jnp.concatenate([value[:, None], live.sum(1)[:, None], rows.reshape(len(q), -1)], 1),
        gx,
        gv,
    )


def collect(used, n, x, vi, ci, co):
    mask = np.asarray(used)
    RECORDS.append(tuple(np.asarray(a)[mask].copy() for a in (n, x, vi, ci, co)))


def observe(events, survivors, rec_k, coll_k, grid, npc_max, scale, chunk):
    # Same slots and returned increment as shape.order_jump.
    split = shape.as_split(events)
    h = split.head
    slots, _ = shape.lane_slots((h.face[0] >= 4) & survivors, split.slot.shape[0])
    used = slots >= 0
    q = jnp.where(used, slots, 0)
    x, n = h.x_hit[0][q], h.normal[0][q]
    vi, vo = h.v_in[0][q], h.v_out[0][q]
    y = jnp.stack([coll_k.astype(jnp.float64), jnp.arange(len(coll_k))], 1)

    def query(v, direction):
        return dev.value_query(
            rec_k.x,
            rec_k.v,
            rec_k.alive,
            y,
            grid,
            x,
            v,
            npc_max,
            scale,
            chunk=chunk,
            direction=direction,
            **shape.ORDER_FIT,
        )

    with patch.object(dev, "field_query", instrument):
        ci, co = query(vi, -n), query(vo, n)
    jax.debug.callback(collect, used, n, x, vi, ci, co, ordered=True)
    return (
        jnp.zeros_like(y[:, 0])
        .at[jnp.where(used, slots, len(y))]
        .set(jnp.where(used, ci[:, 0] - co[:, 0], 0.0), mode="drop")
    )


def finish(path, cfg, truth):
    jax.effects_barrier()
    if len(RECORDS) != cfg["steps"]:
        raise RuntimeError(f"expected one order trace per step, got {len(RECORDS)}")
    blocks = []
    for batch, (n, x, vi, ci, co) in enumerate(RECORDS):
        if not len(n):
            continue
        u = np.maximum(-(vi * n).sum(1), cfg["grazing"] * np.linalg.norm(vi[:, :2], axis=1))
        w = 1 / (cfg["dt"] * u)
        columns = []
        for obs in (ci, co):
            d = obs[:, 2:].reshape(len(n), 32, 7)
            live = np.arange(32) < obs[:, 1:2]
            a = fit(d[:, :, :5], live)
            if path is None:
                direct = limit(a[:, 0], a[:, 2], 1)
                kinetic = kinetic_weights(d[:, :, :5], live, a)[1]
                a = np.stack([a[:, 0], direct, kinetic], axis=1)
            else:
                alt = guard(d[:, :, :5], live)
                a = np.concatenate([a, alt[:, 3:]], 1)
            vals = np.einsum("ijk,ik->ij", a, d[:, :, 5])
            np.testing.assert_allclose(vals[:, 0], obs[:, 0], rtol=1e-4, atol=1e-11)
            if path is None:
                columns.append(w[:, None] * vals)
                continue
            gain = np.linalg.norm(a[:, 0], axis=1)
            # Total signed coefficients for all hits that reuse this slot at this step.
            ids = d[:, :, 6].astype(int)
            _, inv = np.unique(ids, return_inverse=True)
            shared = np.bincount(inv.ravel(), weights=(w[:, None] * a[:, 0]).ravel())[
                inv.reshape(ids.shape)
            ]
            columns.append(
                np.column_stack([obs[:, 1], gain, (a[:, 0] * shared).sum(1) * w, w[:, None] * vals])
            )
        blocks.append((n, x, w, np.full(len(n), batch), np.stack(columns, 1)))
    RECORDS.clear()
    if not blocks:
        if any(truth):
            raise RuntimeError("missing order data")
        if path is None:
            return summarize(np.zeros((0, 3)), np.zeros((0, 2, 3)), truth)
        return
    n, x, w, batch, table = map(np.concatenate, zip(*blocks))
    if path is None:
        out = summarize(n, table, truth)
        if CLIP["eps"]:
            # w carries 1 / (|v_n| dt); the flips saturate at probability one
            y4 = n[:, 1] ** 4
            ratio = np.minimum(1.0, CLIP["eps"] * y4 * w) / (CLIP["eps"] * w)
            side = ratio @ (table[:, 1] - table[:, 0])
            out["side_clip"] = dict(zip(("fit", "direct1", "kinetic2"), side.tolist(), strict=True))
        return out
    # Analytic disk displacement used only to summarize the diagnostic alternatives.
    np.savez_compressed(
        path,
        n=n,
        x=x,
        batch=batch,
        w=w,
        support=table[:, :, 0],
        gain=table[:, :, 1],
        shared=table[:, :, 2],
        part=table[:, :, 3:],
        complete=np.ones(len(n), bool),
        truth=truth,
    )
