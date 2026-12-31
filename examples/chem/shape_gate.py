"""Shape gradient of drag and heat flow of a circle in dissociating air, adjoint against finite
differences (gate A5).

    python -m examples.chem.shape_gate adjoint single --seeds 8 --output adj_single.json
    python -m examples.chem.shape_gate fd single --seeds 8 --output fd_single.json
    python -m examples.chem.shape_gate report adj_*.json fd_*.json

Cases: ``single`` (nitrogen only, inert), ``inert`` (five-species air), ``gas`` (gas chemistry),
``surface`` (wall reactions), ``both``.  Everything but the body and the stream is that of
``examples/chem/circle.py``.  The body is a level set ``r = R + a + b cos 2 theta``; the controls
are ``a`` and ``b``, gradients at ``a = b = 0`` are printed per relative change (times ``R``).

Criteria, fixed before any run.  Per case, objective and control: agreement is a difference within
2 combined standard errors with that error at most 5 % of the finite difference, otherwise
inconclusive; the two finite-difference steps must agree with each other the same way.  A mixture
case passes when its relative gap to the finite difference is within 2 combined standard errors
of the gap of ``single``.  The lead-in is long enough when the last quarter of its steps gives
less than one standard error.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from examples.chem import circle  # noqa: E402
from jax_dsmc import initialize, shape, simulate  # noqa: E402
from jax_dsmc.chem import backward, capture, energy, fields, rounds, wall_adjoint  # noqa: E402
from jax_dsmc.chem import shape_adjoint as sa  # noqa: E402
from jax_dsmc.grid import collision_cell  # noqa: E402
from jax_dsmc.inflow import InflowParams  # noqa: E402
from jax_dsmc.mesh import cut, levelset  # noqa: E402
from jax_dsmc.state import FlowParams  # noqa: E402
from jax_dsmc.validation import require_valid  # noqa: E402

CASES = ("single", *circle.CASES)
CONTROLS = ("radius", "cos2")
OBJECTIVES = ("drag", "heat")
SOUND = 347.2
"""m/s, of air at the stream's 300 K."""
FIRST = 4
"""Surface ids below are the box's."""


# --- the flow ------------------------------------------------------------------------------


def circle_of(setup):
    loop = setup.polygon
    centre = 0.5 * (loop.min(0) + loop.max(0))
    return centre, float(np.linalg.norm(loop - centre, axis=1).max())


def coefficients(control, knots, n, centre, radius):
    rel = knots - centre
    angle = jnp.arctan2(rel[:, 1], rel[:, 0])
    r = radius + control[0] + control[1] * jnp.cos(2.0 * angle)
    return levelset.interpolate((jnp.linalg.norm(rel, axis=1) - r).reshape(n))


def body_of(control, setup, args):
    """``(LevelSet, d coef / d control [2, ..])``."""
    centre, radius = circle_of(setup)
    lo, n = levelset.grid_for_box(np.zeros(2), np.ones(2), args.h)
    blank = levelset.from_values(jnp.ones(n), lo, args.h)
    blank = dataclasses.replace(blank, grazing=args.grazing)
    make = functools.partial(
        coefficients, knots=levelset.knots(blank), n=n, centre=jnp.asarray(centre), radius=radius
    )
    control = jnp.asarray(control, jnp.float64)
    slope = jnp.moveaxis(jax.jacfwd(make)(control), -1, 0)
    body = levelset.from_values(jnp.ones(n), lo, args.h)
    return dataclasses.replace(body, coef=make(control), grazing=args.grazing), slope


def build(case, args, control=(0.0, 0.0)):
    """``(Setup of circle.py on the level set, d coef / d control)``."""
    setup = circle.build("inert" if case == "single" else case, args.nx, args.particles)
    v = setup.v | {"vstream": args.mach * SOUND}
    body, slope = body_of(control, setup, args)
    grid = cut.without_splits(dataclasses.replace(setup.grid, volume=jnp.zeros(0)))
    mesh = cut.build_mesh(body, grid, sub=args.sub)
    fraction = (1.0, 0.0, 0.0, 0.0, 0.0) if case == "single" else circle.FRACTION
    res = InflowParams.uniform(
        2, v["nrho"], v["temp"], vstream=[v["vstream"], 0.0, 0.0], fraction=np.array(fraction)
    )
    centre, radius = circle_of(setup)
    angle = np.linspace(0.0, 2.0 * np.pi, 400, endpoint=False)
    loop = centre + 0.98 * radius * np.c_[np.cos(angle), np.sin(angle)]
    setup = setup._replace(v=v, grid=cut.with_volume(grid, mesh), mesh=mesh, res=res, polygon=loop)
    return setup, slope, fraction


def start(key, setup, fraction):
    state = circle.initial_state(key, setup, setup.v["temp"], setup.v["vstream"])
    outside = levelset.value(setup.mesh.body, state.x) > 0.0
    if fraction[0] == 1.0:  # nitrogen at the same temperature
        t = setup.chem[0]
        species = jnp.zeros_like(state.species)
        scale = jnp.sqrt(t.vss.mass[state.species] / t.vss.mass[0])[:, None]
        drift = jnp.array([setup.v["vstream"], 0.0, 0.0])
        u = jax.random.uniform(
            jax.random.fold_in(key, 77), (species.shape[0], energy.n_uniforms_sample(t, setup.cfg)),
            jnp.float64,
        )  # fmt: skip
        e = energy.sample_internal(t, setup.cfg, species, setup.v["temp"], u)
        state = dataclasses.replace(
            state, species=species, v=drift + scale * (state.v - drift), erot=e.erot, evib=e.evib,
            vlevel=e.vlevel,
        )  # fmt: skip
    state = dataclasses.replace(state, alive=state.alive & outside)
    v = setup.v
    flow = FlowParams(jnp.float64(v["nrho"]), jnp.float64(v["temp"]),
                      jnp.array([v["vstream"], 0.0, 0.0]), jnp.array(fraction))  # fmt: skip
    cstate = initialize.initial_collide_state(flow, setup.grid, setup.chem[0].vss, setup.static)
    return state, cstate, setup.tracker.start(setup.walls, setup.grid, setup.mesh, state)


def drag_heat(rows, setup, steps):
    """N and W per metre of span."""
    s = circle.track.unpack_tally(np.asarray(rows)[FIRST:]).surf
    return np.array([s.force[:, 0].sum(), s.etot.sum()]) * setup.v["fnum"] / setup.v["dt"] / steps


def forward(key, setup, fraction, run_block, steps, warm=0):
    """``(carry, [blocks, 2] drag and heat)`` of ``steps`` steps after the warm-up."""
    carry = start(key, setup, fraction)
    out = []
    for step in range(0, warm + steps, circle.BLOCK):
        *carry, sums, diag = run_block(*carry, step, key)
        require_valid(diag)
        if step >= warm:
            out.append(drag_heat(sums.rows, setup, circle.BLOCK))
    return carry, np.array(out).reshape(-1, 2)


# --- the adjoint of one captured window ------------------------------------------------------


def captured(state, cstate, wcarry, step0, key, setup, steps):
    (state, cstate, wcarry), (_, diag, tally, record) = simulate.run(
        state, cstate, setup.grid, setup.chem[0].vss, setup.params,
        dataclasses.replace(setup.static, n_steps=steps), key, faces=setup.faces, mesh=setup.mesh,
        res=setup.res, capacity=setup.capacity, emit_moments="none", step0=step0,
        collide_fn=functools.partial(rounds.collide, cfg=setup.cfg), collision_params=setup.chem,
        internal_fn=functools.partial(circle.entrant_internal, cfg=setup.cfg),
        move_fn=setup.tracker, move_params=setup.walls, move_state=wcarry, capture=True,
    )  # fmt: skip
    return state, cstate, wcarry, diag, tally, record


def reward_of(setup, columns=2):
    """Drag and heat flow, in units of the window's mean of one step."""
    sr, unit = setup.walls.chem, setup.v["fnum"] / setup.v["dt"]
    force = jnp.zeros((3, 2)).at[0, 0].set(unit)
    return sa.hit_objective(
        setup.chem[0], FIRST + 1, columns, first=FIRST, force=force,
        etot=jnp.array([0.0, unit]), released=None if sr is None else sr.heat,
    )  # fmt: skip


def _twice(a):
    return jnp.concatenate([a, a], axis=-1)


def window_of(args, step0):
    """Weights of the captured steps: 0 in the lead-in, then ``1 / window``."""
    late = jnp.arange(args.lead + args.window) >= args.lead
    now = late / args.window
    edge = sa.edge_weights(now, args.ramp)
    return now, edge


def field_of(step0, setup, args, reward):
    """``(wall part of the sweep, field builder)`` for the values (columns 0, 1) and the timing
    rewards (2, 3)."""
    now, edge = window_of(args, step0)
    late = -edge / setup.v["dt"]
    count = None if setup.walls.chem is None else _twice(reward.count)
    wm = wall_adjoint.WallMap(
        setup.walls, wall_adjoint.Reward(_twice(reward.tally), count), setup.grid, setup.mesh,
        jnp.float64(setup.v["dt"]), cfg=setup.cfg, faces=setup.faces, at="start",
    )  # fmt: skip
    wall = backward.Walls(wm, jnp.stack([now, now, late, late], axis=1), step0, gradients="none")
    config = fields.FieldConfig(levels=args.levels, guard=args.guard)
    builder = backward.Fitted(setup.chem[0], setup.grid, config)
    return wall, backward.WallMapped(builder, wall) if args.wall_map else builder


def sweep(record, final, step0, key, setup, args):
    """``(lam, collision, cell_all, cell_density summed over the steps, rms, lost)``."""
    wall, builder = field_of(step0, setup, args, reward_of(setup))
    gas = backward.Gas.of(*setup.chem, setup.cfg, setup.grid, setup.params)
    opt = backward.Options(
        args.substeps, args.partners, rows=args.rows, keep_lam=True, keep_collision=True,
        boundary=args.boundary,
    )  # fmt: skip
    carry = backward.start(final, jnp.zeros((final.alive.shape[0], 4)), gas, opt, wall)
    carry, out = backward.backward(record, carry, gas, setup.grid, builder, key, opt, walls=wall)
    cells = (jnp.sum(a[..., :2], axis=0) for a in (out.cell_all, out.cell_density))
    return out.lam, out.collision, *cells, out.rms, carry.lost


def _one_sided(pop, nodes, lam, coll, keys, setup, args, plain):
    """``(Leaving, Sided)``: slopes at the wall, and the collision increment on both its sides."""
    out = sa.moves_away(pop.x, pop.v, setup.grid, setup.mesh)
    plan = plain.plan(0, nodes, False)
    base = plain.fit(plan, nodes, lam, keys[0], out)
    leaving = sa.Leaving(lam, base, jnp.float64(setup.v["temp"]), args.width)
    uses = (out, ~out | _far(pop, setup))
    sides = [plain.fit(plan, nodes, coll, k, use) for k, use in zip(keys, uses, strict=True)]
    return leaving, sa.Sided(*sides)


def _far(pop, setup):
    return ~jnp.any(shape._frame_normal(pop.x, setup.grid, setup.mesh) != 0.0, axis=1)


def _first_field(record, lam, key, setup, args, builder):
    """:class:`Start`: the values at the first captured step."""
    rec = jax.tree.map(_first_row, record._replace(events=None, hits=None))
    pop = capture.Population(rec.x, rec.v, rec.species, rec.internal, rec.alive)
    nodes = backward.nodes_of(pop, setup.grid)
    field = builder.fit(builder.plan(rec.step, nodes, False), nodes, lam[0, :, :2], key)
    return sa.Start(field, 1.0 / (record.step.shape[0] * setup.v["dt"]))


def _first_row(a):
    return a[0]


def _shape_step(carry, xs, key, setup, args, reward, builder, slope, last, begin):
    del carry
    rec, lam, coll, now, edge = xs
    k_fit, k_coll, k_term = jax.random.split(jax.random.fold_in(key, rec.step), 3)
    pop = capture.Population(rec.x, rec.v, rec.species, rec.internal, rec.alive)
    nodes = backward.nodes_of(pop, setup.grid)
    plan = builder.plan(rec.step, nodes, rec.step == last)
    value = builder.fit(plan, nodes, lam[:, :2], k_fit)
    plain = builder.inner if args.wall_map else builder
    increment = plain.fit(plain.plan(rec.step, nodes, False), nodes, coll[:, :2], k_coll)
    ctx = sa.Context(setup.mesh, setup.grid, setup.params.dt, setup.chem[0].vss.mass,
                     jnp.asarray(setup.walls.temp))  # fmt: skip
    f = sa.Fields(value, increment, coll[:, :2], lam[:, 2:], sa.WallLaw(setup.walls, setup.cfg))
    if args.one_sided:
        keys = jax.random.split(k_coll)
        leaving, sided = _one_sided(pop, nodes, lam[:, :2], coll[:, :2], keys, setup, args, plain)
        f = f._replace(leaving=leaving, collision=sided)
    if begin is not None:
        f, edge = f._replace(start=begin, timing=None), jnp.zeros_like(edge)
    options = sa.Options(silhouette=args.band, membership=args.membership)
    n = lam.shape[0]
    terms, _, info = sa.step_terms(
        shape.geometry(setup.mesh), rec, lam[:, :2], sa.no_held(n, 2, 2), ctx, f, reward,
        sa.Window(now, edge), k_term, options,
    )  # fmt: skip
    rows = jnp.stack([jnp.einsum("rij,cij->rc", a, slope) for a in (*terms, info.realised)])
    return None, (rows, info._replace(realised=None))


def shape_window(record, lam, collision, step0, key, setup, args, slope):
    """``([M, terms + 1, objectives, controls], Info)``; last: the silhouette's second estimate."""
    reward = reward_of(setup)
    _, builder = field_of(step0, setup, args, reward)
    now, edge = window_of(args, step0)
    if args.wall_map:
        w = builder.walls
        half = wall_adjoint.Reward(*jax.tree.map(_first_two, tuple(w.wm.reward)))
        w = dataclasses.replace(w, wm=dataclasses.replace(w.wm, reward=half), window=now)
        builder = dataclasses.replace(builder, walls=w)
    begin = _first_field(record, lam, key, setup, args, builder) if args.steady else None
    body = functools.partial(
        _shape_step, begin=begin, key=jax.random.fold_in(key, 9), setup=setup, args=args, reward=reward,
        builder=builder, slope=slope, last=record.step[-1],
    )  # fmt: skip
    xs = (record, lam, collision.astype(jnp.float64), now, edge)
    return jax.lax.scan(body, None, xs)[1]


def _first_two(a):
    return a[..., :2]


def volume_part(weights, setup, args, slope):
    geom = shape.geometry(setup.mesh)
    each = [
        shape.volume_cotangent(geom, setup.mesh, setup.grid, weights[:, r], sub=args.sub or 32)
        for r in range(2)
    ]
    return np.asarray(jnp.einsum("rij,cij->rc", jnp.stack(each), slope))


def widest_cell(record, grid):
    """Largest number of particles in a cell at three steps, and a half more."""
    m = record.alive.shape[0]
    cells = [np.asarray(collision_cell(record.x[i], grid))[np.asarray(record.alive[i])]
             for i in (0, m // 2, m - 1)]  # fmt: skip
    return int(1.5 * max(np.bincount(c).max() for c in cells))


def adjoint_seed(seed, setup, fraction, slope, run_block, run_capture, run_sweep, run_shape, args):
    key = jax.random.key(seed)
    carry, _ = timed(forward, key, setup, fraction, run_block, 0, args.warm)
    _, radius = circle_of(setup)
    windows, step = [], args.warm
    for w in range(args.windows):
        *carry, diag, tally, record = timed(run_capture, *carry, step, key)
        require_valid(diag)
        capture.check_record(record)
        state = carry[0]
        final = capture.Population(
            state.x, state.v, state.species, energy.Internal(state.erot, state.evib, state.vlevel),
            state.alive,
        )  # fmt: skip
        k = jax.random.fold_in(key, 1000 + w)
        lam, coll, c_all, c_density, rms, lost = timed(run_sweep, record, final, step, k)
        args.width = args.width or widest_cell(record, setup.grid)
        rows, info = timed(run_shape, record, lam, coll, step, k)
        weights = sa.volume_weights(c_all, c_density, setup.grid.volume)
        print(f"record {capture.record_bytes(record) / 1e9:.2f} GB", flush=True)
        if int(lost) or int(info.lost.sum()) or float(info.error.max()) > 1e-9:
            raise ValueError(f"lost rows {int(lost)}, {info}")
        rows = np.asarray(rows) * radius
        rows, realised = rows[:, :-1], rows[:, -1]
        windows.append({
            "terms": {f: rows[:, i].sum(0).tolist() for i, f in enumerate(sa.Terms._fields)},
            "realised": realised.sum(0).tolist(),
            "volume": (volume_part(weights, setup, args, slope) * radius).tolist(),
            "by_step": rows.sum(1).tolist(),
            "value": drag_heat(tally[args.lead :].sum(0), setup, args.window).tolist(),
            "band": int(info.band.sum()),
            "rms": np.asarray(rms)[::50].tolist(),
        })  # fmt: skip
        step += args.lead + args.window
    return windows


def adjoint(case, args):
    setup, slope, fraction = build(case, args)
    run_block = jax.jit(functools.partial(circle.block, setup=setup))
    steps = args.lead + args.window
    run_capture = jax.jit(functools.partial(captured, setup=setup, steps=steps))
    run_sweep = jax.jit(functools.partial(sweep, setup=setup, args=args))
    run_shape = jax.jit(functools.partial(shape_window, setup=setup, args=args, slope=slope))
    compiled = (run_block, run_capture, run_sweep, run_shape)
    samples = []
    for seed in range(args.first, args.first + args.seeds):
        try:
            samples.append(timed(adjoint_seed, seed, setup, fraction, slope, *compiled, args))
        except (RuntimeError, ValueError) as error:  # invalid: the other seeds still count
            if "RESOURCE_EXHAUSTED" in str(error):
                raise
            print(f"seed {seed} INVALID, left out: {error}", flush=True)
            continue
        save(case, args, samples)


def differences(case, args):
    """Drag and heat at ``+-h`` and ``+-2 h`` of each control, the same random numbers."""
    base, _, _ = build(case, args)
    _, radius = circle_of(base)
    points = [(c, s) for c in range(2) for s in (-2, -1, 1, 2)]
    out = [{} for _ in range(args.seeds)]
    for c, s in points:
        control = [0.0, 0.0]
        control[c] = s * args.step * radius
        setup, _, fraction = build(case, args, control)
        run_block = jax.jit(functools.partial(circle.block, setup=setup))
        for i in range(args.seeds):
            key = jax.random.key(args.first + i)
            try:
                _, values = timed(forward, key, setup, fraction, run_block, args.steps, args.warm)
            except RuntimeError as error:
                if "RESOURCE_EXHAUSTED" in str(error):
                    raise
                print(f"seed {args.first + i} INVALID, left out: {error}", flush=True)
                continue
            out[i][f"{CONTROLS[c]}:{s}"] = values.mean(0).tolist()
    save(case, args, [sample for sample in out if len(sample) == len(points)])


def save(case, args, samples):
    """Everything so far: a job that runs out of time keeps its finished seeds."""
    path = Path(args.output or f"shape_{args.mode}_{case}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(vars(args) | {"case": case, "samples": samples}))
    scratch.replace(path)
    print(f"wrote {path}: {len(samples)} seeds", flush=True)


def timed(fn, *args):
    t = time.time()
    out = jax.block_until_ready(fn(*args))
    memory = (jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 1e9
    print(
        f"{getattr(fn, '__name__', 'jit')}: peak {memory:.1f} GB, {time.time() - t:.1f} s",
        flush=True,
    )
    return out


# --- the verdicts ----------------------------------------------------------------------------


def mean_sem(a):
    a = np.asarray(a, float)
    return a.mean(0), a.std(0, ddof=1) / np.sqrt(len(a)) if len(a) > 1 else np.full(a.shape[1:], np.nan)  # fmt: skip


def _window_total(w, realised):
    terms = w["terms"] | ({"silhouette": w["realised"]} if realised else {})
    return sum(np.array(a) for a in terms.values()) + w["volume"]


def adjoint_samples(data, realised=False):
    """``[seeds, objectives, controls]``: each seed's mean over its windows."""
    return np.array([
        np.mean([_window_total(w, realised) for w in seed], axis=0) for seed in data["samples"]
    ])  # fmt: skip


def fd_samples(data, factor):
    step = 2.0 * factor * data["step"]
    return np.array([
        np.stack([(np.array(s[f"{c}:{factor}"]) - s[f"{c}:{-factor}"]) / step for c in CONTROLS], 1)
        for s in data["samples"]
    ])  # fmt: skip


def verdict(gap, sem, size):
    if not np.isfinite(sem) or sem > 0.05 * abs(size):
        return "inconclusive"
    return "agree" if abs(gap) <= 2 * sem else "DISAGREE"


def report(paths):
    data = {}
    for path in paths:
        d = json.loads(Path(path).read_text())
        data.setdefault((d["mode"], d["case"]), []).append(d)
    joined = {k: v[0] | {"samples": [s for d in v for s in d["samples"]]} for k, v in data.items()}
    relative = {}
    for case in CASES:
        if ("adjoint", case) not in joined or ("fd", case) not in joined:
            continue
        a, a_se = mean_sem(adjoint_samples(joined["adjoint", case]))
        b, b_se = mean_sem(adjoint_samples(joined["adjoint", case], realised=True))
        fd = [mean_sem(fd_samples(joined["fd", case], f)) for f in (1, 2)]
        late = np.array([[w["by_step"] for w in s] for s in joined["adjoint", case]["samples"]])
        quarter = joined["adjoint", case]["lead"] // 4
        early = late[:, :, :quarter].sum(2).mean((0, 1))
        for o, name in enumerate(OBJECTIVES):
            for c, control in enumerate(CONTROLS):
                f, f_se = fd[1][0][o, c], fd[1][1][o, c]
                sem = np.hypot(a_se[o, c], f_se)
                gap = a[o, c] - f
                steps = verdict(fd[0][0][o, c] - f, np.hypot(fd[0][1][o, c], f_se), f)
                relative[case, name, control] = gap / f, sem / abs(f)
                enough = "enough" if abs(early[o, c]) < a_se[o, c] else "TOO SHORT"
                print(f"{case:<8}{name:<6}{control:<7} adjoint {a[o, c]:>11.4g} +- "
                      f"{a_se[o, c]:<9.2g} FD {f:>11.4g} +- {f_se:<9.2g} {verdict(gap, sem, f)}; "
                      f"FD steps {steps}; lead-in {enough}")  # fmt: skip
                both = np.hypot(b_se[o, c], f_se)
                print(f"{'':<21}misses' own values: {b[o, c]:>11.4g} +- {b_se[o, c]:<9.2g} "
                      f"{verdict(b[o, c] - f, both, f)}")  # fmt: skip
    for (case, name, control), (gap, sem) in relative.items():
        base = relative.get(("single", name, control))
        if case == "single" or base is None:
            continue
        both = np.hypot(sem, base[1])
        print(f"{case:<8}{name:<6}{control:<7} gap {100 * gap:>7.2f} % against single "
              f"{100 * base[0]:>7.2f} %, +- {100 * both:.2f}: "
              f"{verdict(gap - base[0], both, 1.0)}")  # fmt: skip


def parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n", maxsplit=1)[0])
    p.add_argument("mode", choices=("adjoint", "fd", "report"))
    p.add_argument("inputs", nargs="+", help="case, or the files to report")
    p.add_argument("--output")
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--first", type=int, default=0, help="first seed")
    p.add_argument("--mach", type=float, default=10.0)
    p.add_argument("--nx", type=int, default=None)
    p.add_argument("--particles", type=float, default=1.0)
    p.add_argument("--h", type=float, default=1.0 / 120.0, help="level-set spacing, m")
    p.add_argument("--sub", type=int, default=32)
    p.add_argument("--grazing", type=float, default=0.01)
    p.add_argument("--warm", type=int, default=1000)
    p.add_argument("--steps", type=int, default=4000, help="averaged steps of a difference")
    p.add_argument("--step", type=float, default=0.02, help="smaller step over the radius")
    p.add_argument("--lead", type=int, default=300)
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--windows", type=int, default=2)
    p.add_argument("--ramp", type=int, default=5, help="steps over which a window edge is spread")
    p.add_argument("--band", type=float, default=0.002, help="half width of the silhouette, m")
    p.add_argument("--membership", type=float, default=0.25)
    p.add_argument("--substeps", type=int, default=2)
    p.add_argument("--partners", type=int, default=4)
    p.add_argument("--rows", type=int, default=1 << 16)
    p.add_argument("--levels", type=int, default=4)
    p.add_argument("--wall-map", type=int, default=1)
    p.add_argument("--guard", type=float, default=fields.FieldConfig.guard, help="largest leverage")
    p.add_argument("--steady", type=int, default=1, help="timing terms from the first step's value")
    p.add_argument("--one-sided", type=int, default=1, help="main's slopes, collisions by side")
    p.add_argument("--width", type=int, default=0, help="table width of a cell (0: measured)")
    p.add_argument("--boundary", choices=("carry", "reset"), default="carry")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.mode == "report":
        report(args.inputs)
        return
    (case,) = args.inputs
    (adjoint if args.mode == "adjoint" else differences)(case, args)


if __name__ == "__main__":
    main()
