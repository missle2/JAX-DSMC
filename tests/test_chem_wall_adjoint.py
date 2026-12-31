"""The adjoint of the reacting walls (``chem/wall_adjoint.py``) against known values.

Criteria, fixed before the first run.  Exact identities: relative 1e-10 (finite differences 1e-6).
Sampled comparisons: every deviation below 4 standard errors (some 100 numbers are compared) with
a standard error of at most 5 % of the number's scale, so a dropped product or branch, which
changes a value by tens of per cent, is caught; the mutants at the end show that it is.
"""

import dataclasses
import functools
import math
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jax_dsmc.boundary import BC, Faces  # noqa: E402
from jax_dsmc.chem import energy, sparta_files, surface, track, value, walls  # noqa: E402
from jax_dsmc.chem import wall_adjoint as wa  # noqa: E402
from jax_dsmc.chem.tables import build_species  # noqa: E402
from jax_dsmc.constants import K_BOLTZ  # noqa: E402
from jax_dsmc.mesh import cut  # noqa: E402
from jax_dsmc.mesh import surface as mesh_surface  # noqa: E402
from jax_dsmc.state import GridSpec, ParticleState  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "examples" / "chem" / "data"
NAMES = ("N2", "O2", "N", "O", "NO")
SPECIES = sparta_files.read_species(DATA / "air.species", DATA / "air.vss", NAMES)
T = build_species(SPECIES)
CFG = energy.ChemStatic(rotate="smooth", vibrate="discrete")
SMOOTH = energy.ChemStatic(rotate="smooth", vibrate="smooth")
O2 = NAMES.index("O2")
KT = K_BOLTZ * 1000.0
SURF = """O2 --> O + N
D S 0.25 3.0e-19

O2 --> NO
E S 0.2 -1.0e-19

O2 --> NULL
R S 0.15 2.0e-19

O --> O2
E S 0.4 8.215e-19

O --> NULL
R S 0.4 0.0
"""


@pytest.fixture(scope="module")
def reactions(tmp_path_factory):
    path = tmp_path_factory.mktemp("surf") / "test.surf"
    path.write_text(SURF)
    return sparta_files.read_surface_reactions(path, SPECIES)


def grid_of(dim, cells=4):
    return GridSpec(jnp.zeros(dim), jnp.ones(dim), (cells,) * dim, jnp.float64(1.0))


def random_reward(seed, n_surfaces, columns=2, n_reactions=None):
    """Weights that make every tally column count about equally."""
    scale = []
    for name in surface.HitTally._fields:
        unit = {"nflux": 1.0, "nflux_in": 1.0, "mflux": 3e-26, "mflux_in": 3e-26}.get(name)
        unit = unit or (5e-23 if name in ("force", "shear", "press") else 5e-20)
        scale += [unit] * (3 if name in ("force", "shear") else 1)
    scale = jnp.array(scale + [1.0] * len(NAMES))
    k = jax.random.split(jax.random.key(seed), 2)
    tally = 0.3 * jax.random.normal(k[0], (n_surfaces, scale.size, columns)) / scale[:, None]
    count = None
    if n_reactions:
        count = 0.3 * jax.random.normal(k[1], (n_reactions, columns))
    return wa.Reward(tally, count)


def no_reward(n_surfaces, columns=1):
    return wa.Reward(jnp.zeros((n_surfaces, track.N_TALLY + len(NAMES), columns)))


def full(internal, n):
    return track._full_internal(internal, n)


def points_of(state, grid):
    internal = energy.Internal(state.erot, state.evib, state.vlevel)
    species = jnp.where(state.alive, state.species, -1)
    return value.Points(wa.collision_cell(state.x, grid), species, state.x, state.v, internal)


def random_state(seed, dim, n, alive, inside=None, temp=3000.0):
    k = jax.random.split(jax.random.key(seed), 5)
    x = jax.random.uniform(k[0], (n, dim), jnp.float64)
    live = jax.random.uniform(k[1], (n,)) < alive
    if inside is not None:
        live = live & (jnp.sum((x - 0.5) ** 2, axis=1) > inside**2)
    s = jax.random.randint(k[2], (n,), 0, len(NAMES)).astype(jnp.int32)
    v = jax.random.normal(k[3], (n, 3), jnp.float64)
    v = v * jnp.sqrt(K_BOLTZ * temp / T.vss.mass[s])[:, None]
    u = jax.random.uniform(k[4], (n, energy.n_uniforms_sample(T, CFG)), jnp.float64)
    e = energy.sample_internal(T, CFG, s, temp, u)
    return ParticleState(x, v, s, live, jnp.zeros(n), erot=e.erot, evib=e.evib, vlevel=e.vlevel)


class Case(NamedTuple):
    tracker: track.Tracker
    params: walls.WallInput
    grid: GridSpec
    mesh: object
    faces: Faces


def move(case: Case, state, carry, dt, k=0, seed=1):
    out = case.tracker.move(
        state, carry, case.grid, T.vss, case.faces, case.mesh, case.params, dt, k,
        jax.random.key(seed), capture=True,
    )  # fmt: skip
    return out


def check_counts(counts, rows):
    assert not {a: int(b) for a, b in counts.items() if "overflow" in a and int(b)}
    assert int(rows.lost) == 0


def wall_map(case: Case, reward, dt, **kw):
    cfg = case.tracker.model.cfg
    return wa.WallMap(
        case.params, reward, case.grid, case.mesh, jnp.float64(dt), cfg, case.faces, **kw
    )


def surface_case(dim, params, faces, cfg=CFG, mesh=None, grid=None, n=4096, passes=32):
    tracker = track.Tracker(
        walls.SurfaceWall.build(T, cfg), lane=n, born=n, max_passes=passes, log=4 * n
    )
    return Case(tracker, params, grid or grid_of(dim), mesh, faces)


def circle_mesh(grid, radius=0.25, segments=24):
    angle = 2 * np.pi * np.arange(segments) / segments
    points = 0.5 + radius * np.c_[np.cos(angle), np.sin(angle)]
    lines = np.c_[(np.arange(segments) + 1) % segments, np.arange(segments)]
    mesh = cut.build_mesh(mesh_surface.make_surface(points, lines), grid)
    return mesh, cut.with_volume(grid, mesh)


# --- the move pull-back is exact ------------------------------------------------------------


def roots(rows, n):
    """By brute force, in the forward's order: which particle each final slot descends from, and
    the row indices charged to each."""
    parent = np.arange(n)
    charged = []
    for b in range(rows.slot.shape[0]):
        slot, second = int(rows.slot[b]), int(rows.slot_j[b])
        if slot == n:
            continue
        charged.append((b, parent[slot]))
        if second < n:
            parent[second] = parent[slot]
    return parent, charged


def test_pull_back_follows_every_descendant(reactions):
    """Several hits per step, 0/1/2 products: tally, sum rule and per-particle values."""
    n = 1024
    params = walls.WallInput(T, jnp.float64(1000.0), jnp.float64(0.8), reactions)
    case = surface_case(2, params, Faces.uniform(BC.DIFFUSE, 2), n=n)
    state = random_state(2, 2, n, 0.5)
    carry = case.tracker.start(params, case.grid, None, state)
    new, carry, tally, counts, rows = jax.jit(functools.partial(move, case))(state, carry, 2.5e-3)
    check_counts(counts, rows)
    assert int(rows.turn.max()) >= 3
    reward = random_reward(3, 4, n_reactions=len(reactions.formula))
    wm = wall_map(case, reward, 2.5e-3)
    field = value.smooth_field(jax.random.key(4), T.vss.mass, 1000.0, 2, 1.0, 2)
    lam = field.value(points_of(new, case.grid))
    before, hv = jax.jit(wa.pull_back)(wm, rows, lam)
    np.testing.assert_allclose(
        hv.gain.sum(0),
        jnp.einsum("es,esr->r", tally, reward.tally) + carry.model @ reward.count,
        rtol=1e-10,
    )
    want = np.zeros((n, 2))
    parent, charged = roots(jax.tree.map(np.asarray, rows), n)
    np.add.at(want, parent, np.asarray(lam))
    for b, who in charged:
        want[who] += np.asarray(hv.gain[b])
    np.testing.assert_allclose(before, want, atol=1e-10)
    assert not np.any(np.asarray(before)[~np.asarray(state.alive)])
    # mutant: the second product taken for a birth
    dropped = rows._replace(slot_j=jnp.full_like(rows.slot_j, n))
    wrong, _ = jax.jit(wa.pull_back)(wm, dropped, lam)
    live = np.asarray(state.alive)
    assert np.abs(np.asarray(wrong) - want)[live].max() > 0.5


# --- the value of a hit is the forward's mean ------------------------------------------------


COPIES = 60_000


def one_state(dim, species, x, v, n=COPIES, born=2):
    """``n`` copies of a particle and room for its products."""
    size = born * n
    level = jnp.zeros((size, T.vibtemp.shape[1]), jnp.int32).at[:, 0].set(1)
    level = level * (T.vibdof[species] > 0)
    return ParticleState(
        jnp.broadcast_to(jnp.asarray(x, float), (size, dim)),
        jnp.broadcast_to(jnp.asarray(v, float), (size, 3)),
        jnp.full(size, species, jnp.int32),
        jnp.arange(size) < n,
        jnp.zeros(size),
        erot=jnp.full(size, 0.7 * KT * (T.rotdof[species] > 0)),
        evib=K_BOLTZ * level[:, 0] * T.vibtemp[species, 0],
        vlevel=level,
    )


def forward_values(case, state, reward, field, dt, table=None):
    """Mean and standard error over the copies of one move's realised reward and value."""
    carry = case.tracker.start(case.params, case.grid, case.mesh, state)
    new, carry, _, counts, rows = jax.jit(functools.partial(move, case))(state, carry, dt)
    check_counts(counts, rows)
    gas = dataclasses.replace(new, alive=new.alive & (carry.held < 0))
    lam = field.value(points_of(gas, case.grid))
    if table is not None:
        on = carry.held >= 0
        lam = jnp.where(on[:, None], table[carry.held, state.species], lam)
    got, _ = wa.pull_back(wall_map(case, reward, dt), rows, lam)
    got = np.asarray(got)[:COPIES]
    return got.mean(0), got.std(0) / math.sqrt(COPIES)


def agree(got, got_se, want, want_se, scale):
    se = np.hypot(got_se, want_se)
    assert np.all(se <= 0.05 * scale), (se, scale)
    assert np.all(np.abs(got - want) <= 4.0 * se + 1e-9 * scale), (got, want, se)


BOX = (BC.DIFFUSE, BC.OUTFLOW)
STATES = {
    # dim, faces, x, v, dt, rehits
    "plate": (1, BOX, [0.1], [-2000.0, 300.0, -100.0], 1e-4, 0),
    "gone": (1, BOX, [0.1], [-2000.0, 300.0, -100.0], 8e-4, 1),
    "channel": (1, (BC.DIFFUSE,) * 2, [0.1], [-2000.0, 300.0, -100.0], 8e-4, 2),
    "body": (2, (BC.OUTFLOW,) * 4, [0.2, 0.55], [2000.0, -200.0, 50.0], 5e-5, 0),
}


@pytest.mark.parametrize("where", list(STATES))
@pytest.mark.parametrize("wall", ["prob", "global", "sticking"])
def test_mapped_value_is_the_forwards_mean(where, wall, reactions):
    if wall == "sticking" and where == "channel":
        pytest.skip("a stuck particle may re-hit more often than the map follows")
    dim, faces, x, v, dt, rehits = STATES[where]
    grid, mesh = grid_of(dim, 8), None
    if where == "body":
        mesh, grid = circle_mesh(grid)
    n_surfaces = 2 * dim + (0 if mesh is None else mesh.n_elements)
    params = walls.WallInput(T, jnp.float64(1000.0), jnp.float64(0.7), reactions)
    model = walls.SurfaceWall.build(T, CFG)
    count, table = len(reactions.formula), None
    if wall == "global":
        chem = surface.GlobalReaction(jnp.float64(0.3), jnp.float64(0.25))
        params, count = dataclasses.replace(params, chem=chem), 2
    if wall == "sticking":
        sw = surface.StickingWall(jnp.full(5, 0.6), jnp.full(5, 1e-4))
        params, count = walls.WallInput(T, jnp.float64(1000.0), 0.7, None, sw), None
        model = walls.StickingWallModel.build(T, CFG)
        table = 1.0 + jax.random.normal(jax.random.key(9), (n_surfaces, 5, 2))
    tracker = track.Tracker(model, lane=4 * COPIES, born=2 * COPIES, max_passes=12, log=6 * COPIES)
    case = Case(tracker, params, grid, mesh, Faces(faces))
    reward = random_reward(5, n_surfaces, n_reactions=count)
    field = value.smooth_field(jax.random.key(6), T.vss.mass, 1000.0, dim, 1.0, 2)
    state = one_state(dim, O2, x, v, born=3)
    got, got_se = forward_values(case, state, reward, field, dt, table)
    draws = 500
    wm = wall_map(case, reward, dt, at="end", draws=draws, rehits=rehits, attached=table)
    one = jax.tree.map(lambda a: a[:32], points_of(state, grid))
    mapped = wa.Mapped(field, wm, jax.random.key(7))
    assert bool(mapped.hits(one).all())
    rows = np.asarray(jax.jit(mapped.value)(one))
    se = rows.std(0, ddof=1) / math.sqrt(len(rows))
    agree(rows.mean(0), se, got, got_se, np.maximum(1.0, np.abs(got)))


class Moved(NamedTuple):
    """The value at the start of a move of a particle that meets nothing."""

    field: object
    dt: float

    def value(self, points):
        d = points.x.shape[1]
        return self.field.value(points._replace(x=points.x + self.dt * points.v[:, :d]))


def test_start_and_end_fields_agree_and_only_hits_are_mapped(reactions):
    """Both conventions give the same number; the rest is the field's; too short a lane is loud."""
    dt, n = 1e-4, 256
    mesh, grid = circle_mesh(grid_of(2, 8))
    params = walls.WallInput(T, jnp.float64(1000.0), jnp.float64(0.6), reactions)
    case = surface_case(2, params, Faces.uniform(BC.SPECULAR, 2), mesh=mesh, grid=grid, n=n)
    reward = random_reward(5, 4 + mesh.n_elements, n_reactions=len(reactions.formula))
    field = value.smooth_field(jax.random.key(6), T.vss.mass, 1000.0, 2, 1.0, 2)
    points = points_of(random_state(8, 2, n, 0.8, inside=0.25), grid)
    key = jax.random.key(3)
    start = wa.Mapped(Moved(field, dt), wall_map(case, reward, dt, scatter="sum"), key)
    end = wa.Mapped(field, wall_map(case, reward, dt, scatter="sum", at="end"), key)
    a, b = np.asarray(start.value(points)), np.asarray(end.value(points))
    hits = np.asarray(start.hits(points))
    assert 5 < hits.sum() < n / 2
    np.testing.assert_allclose(a[hits], b[hits], atol=1e-10)
    np.testing.assert_array_equal(b[~hits], np.asarray(field.value(points))[~hits])
    short = wa.Mapped(field, dataclasses.replace(end.wm, lane=int(hits.sum()) - 1), key)
    assert np.isnan(np.asarray(short.value(points))).all()
    # differentiable in the state, with the draws held fixed
    slope = value.slopes(end, points)
    h = 1e-3
    up, down = (points._replace(v=points.v.at[:, 0].add(s * h)) for s in (1, -1))
    fd = (np.asarray(end.value(up)) - np.asarray(end.value(down))) / (2 * h)
    same = np.asarray(end.hits(up)) & np.asarray(end.hits(down)) & hits
    np.testing.assert_allclose(np.asarray(slope.v)[same, :, 0], fd[same], rtol=1e-5, atol=1e-8)


# --- the free-molecular catalytic plate --------------------------------------------------------


PLATE_T, PLATE_ACC, PLATE_VW = 900.0, 0.7, 250.0


def plate_field():
    m = T.vss.mass
    mu = jnp.array([[0.3], [1.0], [0.6], [-0.8], [1.7]])
    return value.Invariant(
        m, mu, jnp.array([[0.4], [-0.3], [0.2]]) / 3e-23, jnp.array([0.2]) / KT, jnp.zeros(5)
    )


def mean_product(q, incident, p):
    """Closed form: the plate field's mean over a re-emitted particle of species ``q`` leaving the
    wall ``x = 0``; ``incident = (v, erot, evib)`` for the specular branch."""
    f, m, kt = plate_field(), T.vss.mass[q], K_BOLTZ * p["temp"]
    drift = p["velocity"]
    normal_speed = jnp.sqrt(jnp.pi * kt / (2.0 * m))  # flux-weighted Maxwellian
    mean_v = drift + jnp.array([1.0, 0.0, 0.0]) * normal_speed
    on = jnp.arange(T.vibtemp.shape[1]) < T.vibdof[q] // 2
    theta = jnp.where(on, T.vibtemp[q], 1.0)
    vib = jnp.sum(jnp.where(on, K_BOLTZ * theta / jnp.expm1(theta / p["temp"]), 0.0))
    e = 2.0 * kt + 0.5 * m * jnp.sum(drift**2) + 0.5 * T.rotdof[q] * kt + vib
    diffuse = f.mu[q, 0] + m * mean_v @ f.b[:, 0] + f.c[0] * e
    v, erot, evib = incident
    v = v.at[0].multiply(-1.0)
    e = 0.5 * m * jnp.sum(v**2) + erot + evib
    mirror = f.mu[q, 0] + m * v @ f.b[:, 0] + f.c[0] * e
    return p["acc"] * diffuse + (1.0 - p["acc"]) * mirror


HEAT_WEIGHT = 0.3 / 1e-19


def plate_value(p, reactions, v, erot, evib):
    """Closed form of a hit's value, an O2 molecule: products and heat."""
    total = (1.0 - sum(p["prob"][r] for r in reactions.of_species[O2])) * mean_product(
        O2, (v, erot, evib), p
    )
    for r in reactions.of_species[O2]:
        first, second = reactions.products[r]
        worth = HEAT_WEIGHT * p["heat"][r]
        if first >= 0:
            worth = worth + mean_product(first, (v, erot, evib), p)
        if second >= 0:
            worth = worth + mean_product(second, (v, 0.0, 0.0), p)
        total = total + p["prob"][r] * worth
    return total


def plate_setup(reactions, n=4000):
    params = walls.WallInput(
        T, jnp.float64(PLATE_T), jnp.float64(PLATE_ACC), reactions, None,
        jnp.array([0.0, PLATE_VW, 0.0]),
    )  # fmt: skip
    tracker = track.Tracker(walls.SurfaceWall.build(T, CFG), lane=2 * n, born=n, max_passes=4)
    case = Case(tracker, params, grid_of(1), None, Faces(BOX))
    v = jnp.array([-2000.0, 300.0, -100.0])
    state = one_state(1, O2, [0.1], v, n=n)
    reward = no_reward(2)
    reward = reward._replace(tally=reward.tally.at[:, wa.ECHEM].set(HEAT_WEIGHT))
    return case, state, reward, (v, state.erot[0], state.evib[0])


def plate_run(case, state, reward, estimator, seed):
    """``(J, gradients)`` per incident particle of one seed; the exact field is known."""
    n = int(state.alive.shape[0]) // 2
    dt = 1e-4
    carry = case.tracker.start(case.params, case.grid, None, state)
    new, carry, _, counts, rows = move(case, state, carry, dt, seed=seed)
    bad = rows.lost + sum(b for a, b in counts.items() if "overflow" in a)
    field = plate_field()
    wm = wall_map(case, reward, dt, at="end", pathwise=estimator == "pathwise")
    lam = field.value(points_of(new, case.grid))
    before, hv = wa.pull_back(wm, rows, lam)
    if estimator == "score":
        grads = wa.score_gradients(wm, rows, hv)
    else:
        grads = wa.hit_gradients(wm, field, rows, jax.random.fold_in(jax.random.key(17), seed))
    return before.sum() / n, jax.tree.map(lambda a: a / n, grads), bad


SEEDS = 64


@pytest.mark.parametrize("estimator", ["score", "field", "pathwise"])
def test_catalytic_plate_gradients(estimator, reactions):
    """0/1/2 products: J and the derivatives in every wall parameter against closed forms."""
    case, state, reward, incident = plate_setup(reactions)
    values = wa.parameters(case.params)
    want_j, want = jax.value_and_grad(plate_value)(values, reactions, *incident)
    run = jax.jit(functools.partial(plate_run, case, state, reward, estimator))
    got_j, got, bad = jax.lax.map(run, jnp.arange(SEEDS))
    assert int(bad.sum()) == 0
    pick = {
        "prob": list(reactions.of_species[O2]), "heat": list(reactions.of_species[O2]),
        "temp": ..., "acc": ..., "velocity": [0, 1, 2],
    }  # fmt: skip
    # the wall's velocity is tangential: the normal component is no parameter
    pick["velocity"] = [1, 2]
    checks = [("J", np.asarray(got_j)[:, None], np.atleast_1d(want_j))]
    for name, at in pick.items():
        a = np.asarray(got[name]).reshape(SEEDS, -1)
        b = np.asarray(want[name]).reshape(-1)
        if at is not ...:
            a, b = a[:, at], b[at]
        checks.append((name, a, b))
    for name, a, b in checks:
        mean, se = a.mean(0), a.std(0, ddof=1) / math.sqrt(SEEDS)
        scale = np.max(np.abs(b))
        print(f"{estimator:9s} {name:9s} got {mean} want {b} se/scale {se / scale}")
        assert np.all(np.abs(mean - b) <= 4.0 * se + 1e-9 * scale), name
        assert np.all(se <= 0.05 * scale), name


def test_heat_is_the_reaction_count_and_reward_is_pathwise(reactions):
    """Fixed-key finite differences through the Tracker, decisions frozen: exact."""
    n, dt = 2000, 1e-4
    params = walls.WallInput(
        T, jnp.full(2, 900.0), jnp.float64(0.7), reactions, None, jnp.array([0.0, 200.0, 50.0])
    )
    tracker = track.Tracker(walls.SurfaceWall.build(T, SMOOTH), lane=2 * n, born=n, max_passes=4)
    case = Case(tracker, params, grid_of(1), None, Faces(BOX))
    state = one_state(1, O2, [0.1], [-2000.0, 300.0, -100.0], n=n)
    state = dataclasses.replace(state, vlevel=None)
    reward = random_reward(11, 2)
    carry = tracker.start(params, case.grid, None, state)

    @jax.jit
    def total(values):
        moved = case._replace(params=wa.with_parameters(params, values))
        return jnp.einsum("es,esr->r", move(moved, state, carry, dt)[2], reward.tally)

    _, end, _, counts, rows = move(case, state, carry, dt)
    check_counts(counts, rows)
    wm = wall_map(case, reward, dt)
    _, hv = wa.pull_back(wm, rows, jnp.zeros((2 * n, 2)))
    grads = wa.score_gradients(wm, rows, hv)
    weight = reward.tally[0, wa.ECHEM] + reward.tally[0, wa.ETOT]
    np.testing.assert_allclose(grads["heat"], weight[:, None] * end.model[None, :], rtol=1e-12)
    values = wa.parameters(params)
    for name, at, h in (("temp", (0,), 0.5), ("velocity", (1,), 0.5), ("heat", (0,), 1e-20)):
        up, down = ({**values, name: values[name].at[at].add(s * h)} for s in (1, -1))
        fd = (np.asarray(total(up)) - np.asarray(total(down))) / (2 * h)
        np.testing.assert_allclose(grads[name][(slice(None), *at)], fd, rtol=1e-6, err_msg=name)


# --- many hits per step: a population in a specular box ------------------------------------------


class HitsToCome(NamedTuple):
    """Exact value at the end of step ``k``: ``growth`` per wall hit still to come."""

    growth: jax.Array
    time: jax.Array  # s, until the end of the run

    def value(self, points):
        x, v = points.x[:, 0], points.v[:, 0]
        far = jnp.where(v > 0, x, 1.0 - x) + jnp.abs(v) * self.time
        out = self.growth ** jnp.floor(far)
        return jnp.where(points.species >= 0, out, 0.0)[:, None]


def test_population_through_many_specular_hits():
    """A particle crossing a box hits ``n(x)`` times; each hit destroys (0 products) or doubles (2)
    it, so ``E[N(T)] = sum (1 - d + c)^n(x)``, with exact derivatives in ``d`` and ``c``."""
    n, size, steps, dt, speed = 400, 1600, 4, 1e-3, 1300.0
    d, c = 0.3, 0.2
    params = walls.WallInput(
        T, jnp.float64(500.0), jnp.float64(0.0),
        surface.GlobalReaction(jnp.float64(d), jnp.float64(c)),
    )  # fmt: skip
    tracker = track.Tracker(
        walls.SurfaceWall.build(T, CFG), lane=size, born=size, max_passes=6, log=2 * size
    )
    case = Case(tracker, params, grid_of(1), None, Faces.uniform(BC.DIFFUSE, 1))
    base = one_state(1, O2, [0.5], [speed, 0.0, 0.0], n=n, born=size // n)
    x = (jnp.arange(size) % n + 0.5) / n
    base = dataclasses.replace(base, x=x[:, None])
    bounces = np.floor(np.asarray(x[:n]) + speed * steps * dt)
    want = np.sum((1 - d + c) ** bounces)
    slope = np.sum(bounces * (1 - d + c) ** (bounces - 1))
    run = jax.jit(functools.partial(population_run, case, base, steps, dt))
    got = {k: np.asarray(v) for k, v in jax.lax.map(run, jnp.arange(48)).items()}
    assert got["bad"].sum() == 0
    np.testing.assert_allclose(got["pulled"], got["count"], rtol=1e-12)
    exact = {"count": want, "destroy": -slope, "create": slope}
    exact |= {"field_destroy": -slope, "field_create": slope}
    for name, b in exact.items():
        a = got[name]
        se = a.std(ddof=1) / math.sqrt(a.size)
        print(f"{name:14s} got {a.mean():.2f} want {b:.2f} se {se:.2f}")
        assert abs(a.mean() - b) <= 4.0 * se, name
        assert se <= 0.05 * abs(b), name


def population_run(case, state, steps, dt, seed):
    carry = case.tracker.start(case.params, case.grid, None, state)
    records, bad = [], 0
    for k in range(steps):
        state, carry, _, counts, rows = move(case, state, carry, dt, k, seed)
        records.append(rows)
        bad = bad + rows.lost + sum(b for a, b in counts.items() if "overflow" in a)
    lam = state.alive[:, None].astype(float)
    out = {"count": lam.sum(), "bad": bad}
    out |= dict.fromkeys(("destroy", "create", "field_destroy", "field_create"), 0.0)
    chem = case.params.chem
    for k in reversed(range(steps)):
        wm = wall_map(case, no_reward(2), dt, at="end", rehits=1)
        lam, hv = wa.pull_back(wm, records[k], lam)
        score = wa.score_gradients(wm, records[k], hv)
        left = jnp.float64((steps - 1 - k) * dt)
        field = HitsToCome(1.0 - chem.destroy + chem.create, left)
        exact = wa.hit_gradients(wm, field, records[k], jax.random.key(k))
        for name in ("destroy", "create"):
            out[name] = out[name] + score[name][0]
            out["field_" + name] = out["field_" + name] + exact[name][0]
    return out | {"pulled": lam.sum()}


# --- the sticking wall ----------------------------------------------------------------------------


STICK, SPEED, WALL_T = 0.6, 2000.0, 900.0


def stick_exact(stick, tau, n, total, window):
    """A uniform beam arriving at a constant rate for ``total`` seconds: ``(attached population at
    the end, mean normal momentum given to the wall per second during the last ``window``)``."""
    rate = n / total
    m = T.vss.mass[O2]
    out = m * jnp.sqrt(jnp.pi * K_BOLTZ * WALL_T / (2.0 * m))
    held = stick * rate * tau * -jnp.expm1(-total / tau)
    before = stick * rate * tau * -jnp.expm1(-(total - window) / tau)
    released = stick * rate * window - (held - before)
    force = rate * m * SPEED + out * ((1.0 - stick) * rate + released / window)
    return jnp.stack([held, -force])


def test_sticking_beam():
    """Population = s x flux x tau, exponential residence, and a drag that in the steady state does
    not depend on tau; derivatives in ``s`` and ``tau`` by both estimators over all steps."""
    n, steps, window = 3000, 32, 8
    dt = 0.9 / SPEED / steps
    total, tau = steps * dt, 4.0 * dt
    sw = surface.StickingWall(jnp.full(5, STICK), jnp.full(5, tau))
    params = walls.WallInput(T, jnp.float64(WALL_T), jnp.float64(1.0), None, sw)
    tracker = track.Tracker(
        walls.StickingWallModel.build(T, CFG), lane=n, born=8, max_passes=4, log=n
    )
    case = Case(tracker, params, grid_of(1), None, Faces(BOX))
    state = one_state(1, O2, [0.5], [-SPEED, 0.0, 0.0], n=n, born=1)
    state = dataclasses.replace(state, x=((jnp.arange(n) + 0.5) / n * 0.9)[:, None])
    run = jax.jit(functools.partial(stick_run, case, state, steps, window, dt))
    got = {k: np.asarray(v) for k, v in jax.lax.map(run, 100 + jnp.arange(24)).items()}
    assert got["bad"].sum() == 0
    np.testing.assert_allclose(got["pulled"], got["J"], rtol=1e-10)
    exact = functools.partial(stick_exact, n=n, total=total, window=window * dt)
    want = np.asarray(exact(STICK, tau))
    by_s, by_tau = (np.asarray(a) for a in jax.jacfwd(exact, (0, 1))(STICK, tau))
    # the steady force depends on neither (both derivatives are 0): compare them with force / theta
    scales = {"J": np.abs(want), "stick": np.abs(by_s), "tau": np.abs(by_tau)}
    scales["stick"][1], scales["tau"][1] = np.abs(want[1]) / STICK, np.abs(want[1]) / tau
    checks = [("J", want, "J")]
    checks += [(k + name, b, name) for name, b in (("stick", by_s), ("tau", by_tau))
               for k in ("", "field_")]  # fmt: skip
    failed = []
    for name, b, scale in checks:
        a, unit = got[name], scales[scale]
        se = a.std(0, ddof=1) / math.sqrt(len(a))
        print(f"{name:12s} got {a.mean(0)} want {b} se/scale {se / unit}")
        # 1e-6: the closed form has a continuous beam, the run 3000 arrival times (midpoint rule)
        near = np.abs(a.mean(0) - b) <= 4.0 * se + 1e-6 * unit
        failed += [name] * (not np.all(near & (se <= 0.05 * unit)))
    assert not failed


class Nothing(NamedTuple):
    """Released particles never come back: they are worth nothing more."""

    columns: int

    def value(self, points):
        return jnp.zeros((points.species.shape[0], self.columns))


def stick_forward(carry, k, case, steps, window, dt, seed):
    state, wall, force = carry
    state, wall, tally, counts, rows = move(case, state, wall, dt, k, seed)
    bad = rows.lost + sum(b for a, b in counts.items() if "overflow" in a)
    inside = (k >= steps - window) / (window * dt)
    force = force + inside * tally[0, wa._column("force")]
    internal = wa.Internal(state.erot, state.evib, state.vlevel)
    rec = StickRecord(state.x, state.v, state.species, internal, wall.held)
    return (state, wall, force), (k, rows, rec, bad)


def stick_backward(carry, step, case, steps, window, dt, seed):
    lam_after, table = carry
    k, rows, rec, _ = step
    field, reward = Nothing(2), no_reward(2, 2)
    inside = (k >= steps - window) / (window * dt)
    reward = reward._replace(tally=reward.tally.at[:, wa._column("force"), 1].set(inside))
    wm = wall_map(case, reward, dt, at="end", attached=table, draws=4)
    keys = jax.random.split(jax.random.fold_in(jax.random.key(seed), k), 3)
    lam, hv = wa.pull_back(wm, rows, lam_after)
    score = wa.score_gradients(wm, rows, hv, (rec.held, rec.species, lam_after))
    near = wa.hit_gradients(wm, field, rows, keys[0])
    at, lost = wa.attached_at_start(wm, rows, rec, 2000)
    rest = wa.attached_gradients(wm, field, at, keys[1])
    out = {name: score[name][:, O2] for name in ("stick", "tau")}
    out |= {"field_" + name: (near[name] + rest[name])[:, O2] for name in ("stick", "tau")}
    on = jnp.zeros(256, jnp.int32)
    table = wa.attached_table(wm, field, jnp.zeros((256, 1)), on, keys[2])
    return (lam, table), out | {"bad": lost}


def stick_run(case, state, steps, window, dt, seed):
    """Column 0: the population attached at the end.  Column 1: normal force in the window."""
    options = {"case": case, "steps": steps, "window": window, "dt": dt, "seed": seed}
    carry = (state, case.tracker.start(case.params, case.grid, None, state), 0.0)
    carry, record = jax.lax.scan(
        functools.partial(stick_forward, **options), carry, jnp.arange(steps)
    )
    held = carry[1].held >= 0
    lam = jnp.stack([held.astype(float), jnp.zeros(held.shape)], axis=1)
    table = jnp.zeros((2, 5, 2)).at[:, :, 0].set(1.0)
    (lam, _), parts = jax.lax.scan(
        functools.partial(stick_backward, **options), (lam, table), record, reverse=True
    )
    out = jax.tree.map(functools.partial(jnp.sum, axis=0), parts)
    j = jnp.stack([held.sum(), carry[2]])
    return out | {"J": j, "pulled": lam.sum(0), "bad": out["bad"] + record[3].sum()}


class StickRecord(NamedTuple):
    x: jax.Array
    v: jax.Array
    species: jax.Array
    internal: object
    held: jax.Array


# --- mutants -----------------------------------------------------------------------------------------


def _drop(table, what):
    member = table.member.copy()
    if what == "second product":
        member = member * ~table.second[:, None, :]
    else:
        member[:, 1:] = member[:, :1]  # every reaction taken for none
    return table._replace(member=member)


@pytest.mark.parametrize("what", ["second product", "branch"])
def test_the_plate_catches_dropped_terms(what, reactions, monkeypatch):
    case, state, reward, incident = plate_setup(reactions)
    want = jax.grad(plate_value)(wa.parameters(case.params), reactions, *incident)["prob"]
    table = _drop(wa.emission_table(reactions, len(NAMES)), what)
    monkeypatch.setattr(wa, "emission_table", lambda *_: table)
    _, got, _ = jax.jit(functools.partial(plate_run, case, state, reward, "field"))(0)
    off = np.abs(np.asarray(got["prob"][0] - want))[: len(reactions.of_species[O2])]
    assert off.max() > 0.3 * np.abs(want).max()


def test_probability_zero(reactions):
    """The branch difference exists at probability 0; the score says that it does not."""
    case, state, reward, incident = plate_setup(reactions)
    r = reactions.of_species[O2][0]
    chem = dataclasses.replace(reactions, prob=reactions.prob.at[r].set(0.0))
    case = case._replace(params=dataclasses.replace(case.params, chem=chem))
    want = jax.grad(plate_value)(wa.parameters(case.params), chem, *incident)["prob"][r]
    run = jax.jit(functools.partial(plate_run, case, state, reward, "field"))
    got = np.array([run(seed)[1]["prob"][0, r] for seed in range(6)])
    se = got.std(ddof=1) / math.sqrt(got.size)
    assert abs(got.mean() - want) <= 5.0 * se and se <= 0.05 * abs(want)  # 6 seeds: wider tails
    _, score, _ = plate_run(case, state, reward, "score", 0)
    assert np.isnan(np.asarray(score["prob"])[0, r])
