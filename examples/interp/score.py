"""Run interpolants through the backward of a case and score them (interface: bench.py).

The backward runs over the case's frames with the method's own field, increments and boundary
moves, and carries the ERROR of every particle's value from step to step, as a real backward does:

    e_k = luck + e_(k+1) + (C_method - C_exact);  after a collision: Method.move - B_exact(before)

Reported per case and method, over the seeds (independent particle histories and draws):

    <term>   error of a gradient term summed over the window, in units of the finite-difference
             derivative (disk) or of 3 m / J (slab): mean +- s.e. is the BIAS, sd the NOISE per run
    rms      rms error of the carried values over all particles, first and last backward step, over
             the rms of the exact values: its growth is the amplification
    ms       time per backward step;  MB: peak memory (GPU only)

    cd /tmp/chem/main_snap && python3 -m examples.interp.score --cases slab --methods main plain \\
        --seeds 0 8 [--module reference_exact] [--out file.jsonl]
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import importlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from examples.interp import bench, cases

jax.config.update("jax_enable_x64", True)
PARTNERS = 32  # virtual collisions per particle and step (production: 4 substeps x 8)
SUMS = (*cases.TERMS, "slope", "slope_side")


class ExactField:
    """Values read from the solution itself: what remains is the harness' own sampling noise."""

    def __init__(self, value, k):
        self.value, self.k = value, k

    def query(self, points, key):
        del key
        return self.value.before(self.k, points.x[:, 0], points.v, points.species)[:, None]


jax.tree_util.register_pytree_node(
    ExactField, lambda f: ((f.value, f.k), None), lambda _, a: ExactField(*a)
)


@dataclasses.dataclass(frozen=True)
class Exact(bench.Method):
    """Control on the slab cases (cheating by definition)."""

    name: str = "exact"
    case: str = "slab"

    def fit(self, nodes, ctx):
        del nodes
        value = cases.slab_value(self.case)[1]
        return ExactField(value, value.own.shape[0] - ctx.left)


def step_context(ctx, k, frame, key, memory):
    """The context of frame ``k`` from frame 0's."""
    last = ctx.push.shape[0] - 1
    row = jnp.minimum(k + jnp.arange(last + 1), last)
    return ctx._replace(push=ctx.push[row], count=ctx.count[row], rate=frame.rate,
                        left=ctx.left - k, key=key, memory=memory)  # fmt: skip


def step_nodes(frame, ctx, error):
    """The method's nodes: exact values plus the particles' luck and the errors they carry."""
    p = bench.make_points(ctx, frame.cell, frame.x, frame.v, frame.species)
    return bench.Nodes(*p, frame.base + frame.luck + error, frame.slot, frame.v_before,
                       frame.species_before)  # fmt: skip


def backward_step(carry, xs, method, case, partners, hits):
    """One step; returns the new carry and the step's scores."""
    error_next, memory, key = carry
    k, frame = xs
    key, k_pairs, k_field, k_move, k_lost = jax.random.split(key, 5)
    ctx = step_context(case.ctx, k, frame, k_field, memory)
    sign = jax.random.rademacher(k_lost, frame.fresh.shape, dtype=jnp.float64)
    error = jnp.where((frame.slot >= 0)[:, None], error_next[frame.slot], frame.fresh * sign)
    nodes = step_nodes(frame, ctx, error)
    pairs = bench.draw_pairs(k_pairs, nodes, ctx, partners, case.width)
    field = method.fit(nodes, ctx)
    inc = method.increments(field, nodes, pairs, ctx)
    miss = jnp.where((frame.cell < ctx.C)[:, None], inc - frame.exact, 0.0)
    moved = jnp.any(frame.v_before != frame.v, 1) | (frame.species_before != frame.species)
    before = nodes.points._replace(v=frame.v_before, species=frame.species_before)
    value = method.move(field, nodes, before, ctx._replace(key=k_move))
    jump = value - frame.base - frame.shifted
    new = miss + jnp.where(moved[:, None], jump, frame.luck + error)
    new = jnp.where((frame.cell < ctx.C)[:, None], new, 0.0)
    memory = method.update(field, nodes, inc, ctx)
    sums, truth = slope_scores(method, frame, nodes, new, miss, ctx, hits)
    out = {
        "terms": jnp.concatenate([frame.weights.T @ miss[:, 0], sums]),
        "exact": jnp.concatenate([frame.weights.T @ frame.exact[:, 0], truth]),
        "rms": _rms(new, frame), "size": _rms(frame.after, frame), "mean": _mean(new, frame),
        "miss": _rms(miss, frame), "inc": _rms(frame.exact, frame),
    }  # fmt: skip
    return (new, memory, key), out


def slope_scores(method, frame, nodes, error, miss, ctx, hits):
    """The wall-slope term's error and exact value (all, and weighted with ``side``)."""
    rows = jnp.nonzero(jnp.any(frame.shift != 0, 1), size=hits, fill_value=-1)[0]
    used = rows >= 0
    r = jnp.where(used, rows, 0)
    left = nodes._replace(v=frame.v_before, species=frame.species_before,
                          value=frame.after + error)  # fmt: skip
    points = jax.tree.map(functools.partial(jnp.take, indices=r, axis=0), left.points)
    points = points._replace(cell=jnp.where(used, points.cell, ctx.C))
    gx = method.slopes(points, left, ctx)
    # main's correction with the exact drift and the method's own increment (as production)
    gx = bench.along_flight(gx, points.v, frame.drift[r] - miss[r] / ctx.dt)
    got = jnp.where(used, jnp.einsum("qd,qd->q", gx[..., 0], frame.shift[r]), 0.0)
    want = jnp.where(used, frame.slope[r, 0], 0.0)
    side = frame.side[r]
    return (jnp.stack([jnp.sum(got - want), jnp.sum((got - want) * side)]),
            jnp.stack([jnp.sum(want), jnp.sum(want * side)]))  # fmt: skip


def _rms(a, frame):
    live = frame.cell < frame.rate.shape[0]
    return jnp.sqrt(jnp.sum(jnp.where(live, a[:, 0] ** 2, 0.0)) / jnp.sum(live))


def _mean(a, frame):
    live = frame.cell < frame.rate.shape[0]
    return jnp.sum(jnp.where(live, a[:, 0], 0.0)) / jnp.sum(live)


@functools.partial(jax.jit, static_argnames=("method", "partners", "hits", "width"))
def backward(case, key, method, partners, hits, width):
    case = case._replace(width=width)
    memory = method.init_memory(case.ctx)
    start = jnp.zeros((case.frames.x.shape[1], 1)) if case.start is None else case.start
    body = functools.partial(backward_step, method=method, case=case, partners=partners, hits=hits)
    steps = jnp.arange(case.frames.x.shape[0])
    return jax.lax.scan(body, (start, memory, key), (steps, case.frames), reverse=True)[1]


def run(method, case, seed, partners=PARTNERS):
    """Scores of one seed (host arrays) and the seconds taken."""
    method = dataclasses.replace(method, width=case.width)
    most = int(jnp.sum(jnp.any(case.frames.shift != 0, -1), 1).max())
    hits = -(-most // 128) * 128
    traced = case._replace(width=0)
    t = time.time()
    out = backward(traced, jax.random.key(1000 + seed), method, partners, hits, case.width)
    out = jax.tree.map(np.asarray, jax.block_until_ready(out))
    return out, time.time() - t


def reduce_seed(out, case, seconds, seed):
    """One seed's row: window sums in FD units and the growth of the carried error."""
    unit = float(case.unit / case.fd)
    row = {"seed": seed, "seconds": seconds, "steps": len(out["rms"])}
    row["error"] = dict(zip(SUMS, (unit * out["terms"].sum(0)).tolist(), strict=True))
    row["exact"] = dict(zip(SUMS, (unit * out["exact"].sum(0)).tolist(), strict=True))
    size = float(np.sqrt(np.mean(out["size"] ** 2)))
    row["rms_first"], row["rms_last"] = float(out["rms"][-1] / size), float(out["rms"][0] / size)
    row["mean_last"] = float(out["mean"][0] / size)
    row["increment"] = float(np.sqrt(np.mean(out["miss"] ** 2) / np.mean(out["inc"] ** 2)))
    return row


def with_sums(row):
    """The order terms as one number: just left minus about to hit."""
    for part in ("error", "exact"):
        for tag in ("", "_side"):
            row[part]["order" + tag] = row[part]["order_in" + tag] + row[part]["order_out" + tag]
        row[part]["all"] = row[part]["order"] + row[part]["slope"] + row[part]["volume"]
    return row


SHOWN = ("volume", "order_in", "order_out", "order", "slope", "all")


def table(rows, shown=SHOWN):
    """Mean +- s.e. (sd) of the errors over the seeds, one line per case and method."""
    lines = []
    for case in dict.fromkeys(r["case"] for r in rows):
        mine = [r for r in rows if r["case"] == case]
        ref = {k: np.mean([r["exact"][k] for r in mine]) for k in shown}
        lines.append(f"{case}: exact " + "  ".join(f"{k} {v:+.4f}" for k, v in ref.items()))
        for name in dict.fromkeys(r["method"] for r in mine):
            own = [r for r in mine if r["method"] == name]
            text = f"  {name:16s}"
            for k in shown:
                e = np.array([r["error"][k] for r in own])
                sd = e.std(ddof=1) if len(e) > 1 else np.nan
                text += f" {k} {e.mean():+.4f}+-{sd / np.sqrt(len(e)):.4f}({sd:.3f})"
            get = functools.partial(_average, own)
            text += (f" | rms {get('rms_first'):.3f}->{get('rms_last'):.3f} C {get('increment'):.2f}"
                     f" | {1e3 * get('step_seconds'):.0f} ms {get('megabytes'):.0f} MB")  # fmt: skip
            lines.append(text)
    return "\n".join(lines)


def _average(rows, key):
    return float(np.mean([r[key] for r in rows]))


def find_methods(names, modules, case):
    found = dict(bench.METHODS)
    for m in modules:
        found |= importlib.import_module(f"examples.interp.{m}").METHODS
    found["exact"] = Exact(case=case)
    return [found[n] for n in names or found if n != "exact" or case in cases.SLABS]


def finished(path):
    """The runs already in ``path``, so that an interrupted comparison goes on where it stopped."""
    if not path or not Path(path).exists():
        return set()
    rows = map(json.loads, Path(path).read_text().splitlines())
    return {(r["case"], r["method"], r["partners"], r["seed"]) for r in rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", nargs="+", default=["slab"])
    ap.add_argument("--methods", nargs="+", default=None, help="default: all found")
    ap.add_argument("--module", nargs="+", default=[], help="files of examples/interp with METHODS")
    ap.add_argument("--seeds", type=int, nargs=2, default=(0, 4), help="first, end (exclusive)")
    ap.add_argument("--partners", type=int, default=PARTNERS)
    ap.add_argument("--out", help="append one json line per case, method and seed")
    a = ap.parse_args()
    rows, done = [], finished(a.out)
    for name in a.cases:
        for method in find_methods(a.methods, a.module, name):
            seeds = [s for s in range(*a.seeds) if (name, method.name, a.partners, s) not in done]
            for seed in seeds:
                case = cases.load(name, seed)
                out, seconds = run(method, case, seed, a.partners)
                if seed == seeds[0]:  # the first run compiles
                    print(f"{name} {method.name}: first run {seconds:.0f} s", flush=True)
                    out, seconds = run(method, case, seed, a.partners)
                row = with_sums(reduce_seed(out, case, seconds, seed))
                stats = jax.devices()[0].memory_stats() or {}
                row |= {"case": name, "method": method.name, "partners": a.partners,
                        "step_seconds": seconds / row["steps"],
                        "megabytes": stats.get("peak_bytes_in_use", 0) / 1e6}  # fmt: skip
                rows.append(row)
                if a.out:
                    with Path(a.out).open("a") as fh:
                        fh.write(json.dumps(row) + "\n")
            if seeds:
                own = [r for r in rows if r["method"] == method.name and r["case"] == name]
                print(table(own), flush=True)


if __name__ == "__main__":
    main()
