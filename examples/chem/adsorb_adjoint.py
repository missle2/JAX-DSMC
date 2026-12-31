"""Adjoint of the adsorption decks against finite differences (docs/CHEM.md, A7).

    python3 -m examples.chem.adsorb_adjoint --cases cover1_gs_ps beam_gs --seeds 32 --out OUT.json
    python3 -m examples.chem.adsorb_adjoint --cases cover1_gs_ps --seeds 4 --scale 10 --steps 200

The decks of :mod:`.adsorb_case` have no collisions in the gas, so the value of a particle needs no
fit: it flies straight (mirrored at the specular box faces) to its next hit or out of the box, and
:class:`Flight` finds that hit and takes its value from the coverage values of that time.  What this
tests is the whole coverage adjoint with the real tracker, births and lagged syncs.  Hits after the
next one are left out of a value: a particle that returns twice from the side faces.

Objectives: adsorbed O and CO at the end, and the CO2 and O2 molecules the surface has made.
Parameters: the prefactor of every reaction (the sticking coefficients are those of AA and DA), the
wall temperature of the rates and the site density.  FD: the same seed at ``p (1 +- h)``, two ``h``.

Pass criterion, fixed before any run: for each parameter and objective whose standard error of the
paired difference is at most 5 % of the FD, |mean difference| <= 2 standard errors; the others are
"inconclusive".  At most 10 % of the conclusive ones may fail.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import os
import time
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import register_dataclass

from examples.chem import adsorb_case as decks
from jax_dsmc.chem import coverage_adjoint as cov
from jax_dsmc.chem.capture import WallRows
from jax_dsmc.state import static_field

CHUNK = 10
OBJECTIVES = ("covered O", "covered CO", "CO2 made", "O2 made")
R = len(OBJECTIVES)


class Row(NamedTuple):
    """The part of ``capture.WallRows`` the coverage adjoint reads."""

    slot: jax.Array
    kind: jax.Array
    surface: jax.Array
    x: jax.Array
    reaction: jax.Array
    species_in: jax.Array
    v_in: jax.Array
    int_in: object


# --- forward ------------------------------------------------------------------------------


def _step(carry, k, case, params, key, capture):
    state, wcarry = carry
    before = wcarry.model
    args = (case.grid, case.vss, case.faces, case.mesh, params, decks.DT, k, key)
    state, wcarry, _, bad, *made = case.tracker.move(state, wcarry, *args, capture=capture)
    state, wcarry, _, refused = case.tracker.finish(
        state, wcarry, case.grid, case.vss, case.mesh, params, k, key
    )
    failed = sum(v for name, v in bad.items() if name != "wall_hits") + refused
    record = None
    if capture:
        rows: WallRows = made[0]
        failed = failed + rows.lost
        rows = Row(*(getattr(rows, f) for f in Row._fields))
        record = (rows, before.coverage.count, wcarry.model)
    return (state, wcarry), (failed, record)


@functools.partial(jax.jit, static_argnames=("capture", "steps", "case"))
def _steps(carry, first, case, arrays, params, key, capture, steps):
    case = case.case._replace(**arrays)
    step = functools.partial(_step, case=case, params=params, key=key, capture=capture)
    carry, (failed, record) = jax.lax.scan(step, carry, first + jnp.arange(steps))
    return carry, jnp.sum(failed), record


class Static:
    """A case as a static argument: its arrays are passed apart."""

    def __init__(self, case):
        self.arrays = {"grid": case.grid, "mesh": case.mesh, "vss": case.vss}
        self.case = case._replace(grid=None, mesh=None, vss=None, wall=None)


def run(static, case, wall, seed, steps, capture=False):
    """``(J, final wall state, params, [chunk records on the host])``."""
    (state, _, wcarry), params = decks.start(case._replace(wall=wall), seed)
    carry, key, records = (state, wcarry), jax.random.key(seed), []
    size = CHUNK if capture else steps
    for first in range(0, steps, size):
        carry, failed, record = _steps(
            carry, first, static, static.arrays, params, key, capture, size
        )
        if int(failed):
            raise RuntimeError(f"{int(failed)} events did not fit")
        if capture:
            records.append(_shrink(jax.device_get(record), case))
    last = carry[1].model
    if int(last.births_lost):
        raise RuntimeError("desorbed particles did not fit")
    return objective(case, last), last, params, records


def _shrink(record, case):
    """The rows in use, padded to one of a few sizes."""
    rows, count, after = record
    used = int(np.max(np.sum(rows.slot < case.static.N, axis=1), initial=1))
    size = min(rows.slot.shape[1], 4 ** int(np.ceil(np.log(max(used, 64)) / np.log(4))))
    order = np.argsort(rows.slot >= case.static.N, axis=1, kind="stable")[:, :size]
    pick = functools.partial(_take_rows, order=order)
    return jax.tree.map(pick, rows), count, after


def _take_rows(a, order):
    return np.take_along_axis(a, order.reshape(order.shape + (1,) * (a.ndim - 2)), axis=1)


def event_rewards(case, rx):
    """``f64[R_x, R]``: 1 for a reaction that makes CO2 or O2."""
    names = decks.SHAPES[case.shape]["species"]
    out = np.zeros((rx.n_reactions, R))
    for r, gas in enumerate(rx.gas):
        for column, name in ((2, "CO2"), (3, "O2")):
            out[r, column] = sum(s >= 0 and names[s] == name for s in gas)
    return jnp.asarray(out)


def objective(case, last):
    left = jnp.sum(last.coverage.count + last.coverage.delta, axis=0)
    out = last.gs_events @ event_rewards(case, case.wall.gs)
    if case.wall.ps is not None:
        out = out + last.ps_events @ event_rewards(case, case.wall.ps)
    return np.asarray(out + jnp.concatenate([left, jnp.zeros(R - 2)]))


# --- the value of a flying particle -----------------------------------------------------------


class Nothing(NamedTuple):
    """The value of a particle that never hits the surface again."""

    def value(self, points):
        return jnp.zeros((points.species.shape[0], R))


class History(NamedTuple):
    """The coverage of every step, which a hit of that step sees."""

    lam: jax.Array  # f64[M, E, A, R]
    curve: jax.Array  # f64[M, E, A, A, R]
    total: jax.Array  # i32[M, E, A]
    count: jax.Array  # i32[M, E, A]


@register_dataclass
@dataclass(frozen=True)
class Flight:
    """Value of a particle of a 2-D deck at the start of step ``k`` (a convex polygon between
    specular faces ``y = 0`` and ``y = height``, open in ``x``)."""

    params: object
    history: History
    grid: object
    k: jax.Array
    key: jax.Array
    height: jax.Array
    events: jax.Array
    model: object = static_field()

    def value(self, points):
        wait, element, v = self._next(points)
        steps, e = self.history.lam.shape[:2]
        at = self.k + jnp.minimum(wait / decks.DT, steps).astype(jnp.int32)
        on = (points.species >= 0) & (at < steps)
        flat = jax.tree.map(functools.partial(_flatten, size=steps * e), self.history)
        params = self.params._replace(
            corners=jnp.tile(self.params.corners, (steps, 1, 1)),
            normals=jnp.tile(self.params.normals, (steps, 1)),
            sites=cov._replace(self.params.sites, area=jnp.tile(self.params.sites.area, steps)),
        )
        carry = cov.Carry(flat.lam, flat.curve, flat.total, None, None, None)
        zero = jnp.zeros_like(element)
        surface = jnp.where(on, at, 0) * e + element + 2 * points.x.shape[1]
        rows = Row(
            jnp.where(on, 0, 1), zero, surface, points.x, zero, points.species, v, points.internal
        )
        return cov.hit_value(
            self.model, params, carry, rows, flat.count, Nothing(), self.grid, self.key, 1,
            events=self.events,
        )  # fmt: skip

    def _next(self, points):
        """``(time, element, v)`` of the first hit, by mirror images of the particle in ``y``."""
        n = points.x.shape[0]
        best = jnp.full(n, jnp.inf), jnp.zeros(n, jnp.int32), points.v
        for image in range(-2, 3):
            odd = image % 2 != 0
            y, vy = points.x[:, 1], points.v[:, 1]
            y = (image + 1) * self.height - y if odd else y + image * self.height
            x = points.x.at[:, 1].set(y)
            v = points.v.at[:, 1].set(-vy if odd else vy)
            time_, element = _first_hit(x, v[:, :2], self.params.corners, self.params.normals)
            nearer = time_ < best[0]
            best = (
                jnp.where(nearer, time_, best[0]),
                jnp.where(nearer, element, best[1]),
                jnp.where(nearer[:, None], v, best[2]),
            )
        return best


def _first_hit(x, v, corners, normals):
    """First element that the ray meets from outside: ``(time or inf, element)``."""
    a, b = corners[None, :, 0], corners[None, :, 1]
    towards = -jnp.einsum("bd,ed->be", v, normals)
    gap = jnp.einsum("bed,ed->be", x[:, None] - a, normals)
    time_ = gap / jnp.where(towards > 0.0, towards, 1.0)
    along = x[:, None] + time_[..., None] * v[:, None] - a
    share = jnp.sum(along * (b - a), axis=-1) / jnp.sum((b - a) ** 2, axis=-1)
    hit = (towards > 0.0) & (gap > 1e-9) & (share >= 0.0) & (share <= 1.0)
    time_ = jnp.where(hit, time_, jnp.inf)
    first = jnp.argmin(time_, axis=1).astype(jnp.int32)
    return jnp.take_along_axis(time_, first[:, None], axis=1)[:, 0], first


def _flatten(a, size):
    return a.reshape(size, *a.shape[2:])


# --- backward -----------------------------------------------------------------------------


def _back(carry, xs, case, params, key):
    carry, history, grads = carry
    k, (rows, count, after) = xs
    k_sync, k_hits, k_field = jax.random.split(jax.random.fold_in(key, k), 3)
    model, wall = case.model.wall, params.wall
    on_gs = event_rewards(case, wall.gs)
    on_ps = None if wall.ps is None else event_rewards(case, wall.ps)
    field = Nothing()
    if case.shape != "beam":  # nothing comes back to the slab of the beam deck
        height = case.grid.hi[1] - case.grid.lo[1]
        field = Flight(wall, history, case.grid, k + 1, k_field, height, on_gs, model)
    carry, g = cov.back_sync(model, wall, carry, k, after, field, case.grid, k_sync, events=on_ps)
    now = History(carry.lam, carry.curve, carry.total, count)
    history = jax.tree.map(functools.partial(_set_row, k=k), history, now)
    if case.shape != "beam":
        field = cov._replace(field, k=k, history=history)
    n = case.static.N
    gas = cov.branch_values(model, wall, rows, field, case.grid, k_hits, n, events=on_gs)
    carry, _, h = cov.back_hits(model, wall, carry, rows, count, gas, n)
    return (carry, history, jax.tree.map(_add, grads, g, h)), None


def _set_row(a, row, k):
    return a.at[k].set(row)


def _add(*a):
    return sum(a)


@functools.partial(jax.jit, static_argnames=("case",))
def _back_chunk(carry, first, record, case, arrays, params, key):
    case = case.case._replace(**arrays, wall=params.wall)
    body = functools.partial(_back, case=case, params=params, key=key)
    ks = first + jnp.arange(CHUNK)
    return jax.lax.scan(body, carry, (ks, record), reverse=True)[0]


def adjoint(static, case, params, last, records, seed):
    """``Rates`` of a captured run: d(objectives) / d(parameters)."""
    end = jnp.eye(R)[:2]
    e, a = last.coverage.count.shape
    carry = cov.start(params.wall, last, R, jnp.broadcast_to(end, (e, a, R)))
    steps = CHUNK * len(records)
    zero = History(
        jnp.zeros((steps, e, a, R)), jnp.zeros((steps, e, a, a, R)),
        jnp.zeros((steps, e, a), jnp.int32), jnp.zeros((steps, e, a), jnp.int32),
    )  # fmt: skip
    state = (carry, zero, cov._no_sync(params.wall, carry)[1])
    key = jax.random.fold_in(jax.random.key(seed), 77)
    for c in reversed(range(len(records))):
        state = _back_chunk(state, c * CHUNK, records[c], static, static.arrays, params, key)
    return state[2]


# --- parameters and the comparison -----------------------------------------------------------


def parameters(case):
    """``[(name, group, index)]``: the prefactors, the rates' temperature, the site density."""
    out = [(f"a[{f}]", "gs", r) for r, f in enumerate(case.wall.gs.formula)]
    if case.wall.ps is not None:
        out += [(f"a[{f}]", "ps", r) for r, f in enumerate(case.wall.ps.formula)]
    return [*out, ("temperature", "sites", "temp"), ("site density", "sites", "max_cover")]


def moved(wall, group, index, factor):
    """``(wall', value)`` with one parameter multiplied by ``factor``."""
    part = getattr(wall, group)
    if group == "sites":
        new, old = {index: getattr(part, index) * factor}, getattr(part, index)
    else:
        new, old = {"a": part.a.at[index].multiply(factor)}, part.a[index]
    return wall._replace(**{group: cov._replace(part, **new)}), float(old)


def of_rates(grads, group, index):
    part = getattr(grads, group)
    return np.asarray(getattr(part, index) if group == "sites" else part.a[:, index])


def one_seed(static, case, seed, steps, h):
    """Logarithmic derivatives ``p dJ/dp``: ``(J, adjoint [Q, R], fd [Q, 2, R])``."""
    value, last, params, records = run(static, case, case.wall, seed, steps, capture=True)
    names = parameters(case)
    fd = []
    g = adjoint(static, case, params, last, records, seed)
    adj = [of_rates(g, *q[1:]) * moved(case.wall, *q[1:], 1.0)[1] for q in names]
    for _, group, index in names:
        pair = []
        for step in (h, 2.0 * h):
            up, down = (
                run(static, case, moved(case.wall, group, index, f)[0], seed, steps)[0]
                for f in (1.0 + step, 1.0 - step)
            )
            pair.append((up - down) / (2.0 * step))
        fd.append(np.stack(pair).tolist())
    return {"seed": seed, "J": value.tolist(), "adjoint": np.stack(adj).tolist(), "fd": fd}


def report(name, case, runs):
    """The table of one case; returns ``(failed, conclusive)``."""
    failed = conclusive = 0
    fd = np.array([r["fd"] for r in runs])  # [seeds, Q, 2, R]
    root = np.sqrt(len(runs))
    print(f"\n{name}, {len(runs)} seeds: p dJ/dp; J = {np.mean([r['J'] for r in runs], axis=0)}")
    for q, (label, _, _) in enumerate(parameters(case)):
        for j, objective_name in enumerate(OBJECTIVES):
            f = fd[:, q, :, j]
            size = abs(f.mean(axis=0)[0])
            if size == 0.0:
                continue
            text = f"  {label:<34}{objective_name:<12}FD"
            text += "".join(f" {q:>10.4g}" for q in f.mean(axis=0))
            a = np.array([r["adjoint"] for r in runs])[:, q, j]
            diff, sem = (a - f[:, 0]).mean(), (a - f[:, 0]).std(ddof=1) / root
            known = sem <= 0.05 * size
            conclusive += known
            failed += known and abs(diff) > 2.0 * sem
            text += f" | adjoint {a.mean():>10.4g} {diff / max(sem, 1e-300):>6.2f} s.e."
            text += f" ({100 * sem / size:.1f}%{'' if known else ', inconclusive'})"
            print(text)
    print(f"  {name}: {conclusive - failed}/{conclusive} conclusive comparisons pass (90 % asked)")
    return failed, conclusive


def with_clocks(case, clocks):
    """The case with the pure-surface events of ``adsorb_wall.AdsorbWall.clocks``."""
    wall = dataclasses.replace(case.model.wall, clocks=clocks)
    model = dataclasses.replace(case.model, wall=wall)
    return case._replace(model=model, tracker=dataclasses.replace(case.tracker, model=model))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cases", nargs="+", default=["cover1_gs_ps", "cover2_gs_ps", "beam_gs"])
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--h", type=float, default=0.05)
    ap.add_argument("--scale", type=float, default=1.0, help="fewer, heavier particles")
    ap.add_argument("--clocks", choices=("sparta", "poisson"), default="sparta")
    ap.add_argument("--steps", type=int, default=0, help="0: the deck's")
    ap.add_argument("--out", default="examples/mesh/cluster/logs/chemadj/adsorb_adjoint.json")
    ap.add_argument("--report", nargs="+", help="only print the table of these files together")
    args = ap.parse_args()
    if args.report:
        parts = [json.load(open(path)) for path in args.report]  # noqa: SIM115
        for name in dict.fromkeys(n for part in parts for n in part):
            runs = [run_ for part in parts for run_ in part.get(name, [])]
            report(name, decks.build(name, args.scale), runs)
        return
    results = {}
    for name in args.cases:
        case = with_clocks(decks.build(name, args.scale), args.clocks)
        static, runs = Static(case), []
        for i in range(args.seeds):
            begin = time.time()
            steps = args.steps or decks.SHAPES[case.shape]["steps"]
            runs.append(one_seed(static, case, args.seed0 + i, steps, args.h))
            results[name] = runs
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w") as fh:
                json.dump(results, fh)
            print(f"{name} seed {args.seed0 + i}: {time.time() - begin:.1f} s", flush=True)
        if args.seeds > 1:
            report(name, case, runs)


if __name__ == "__main__":
    main()
