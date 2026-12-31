"""The shape gradient of reacting flow (``chem/shape_adjoint.py``), term by term.

Criteria (fixed before the runs): identities at fixed random numbers agree with central finite
differences to 1e-5; Monte Carlo estimates agree with an exact value within 3 standard errors
(many are tested), with a standard error of at most 5 % of it; each term, dropped or with its
sign flipped, fails its test.
"""

import dataclasses
import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from jax_dsmc import shape  # noqa: E402
from jax_dsmc.boundary import BC, Faces, WallParams  # noqa: E402
from jax_dsmc.chem import (  # noqa: E402
    backward,
    capture,
    energy,
    fields,
    sparta_files,
    surface,
    track,
    walls,
)
from jax_dsmc.chem import shape_adjoint as sa  # noqa: E402
from jax_dsmc.chem.tables import SurfReactionData, build_species  # noqa: E402
from jax_dsmc.chem.value import Points, slopes, smooth_field  # noqa: E402
from jax_dsmc.constants import K_BOLTZ  # noqa: E402
from jax_dsmc.mesh import cut, levelset, types  # noqa: E402
from jax_dsmc.mesh import surface as mesh_surface  # noqa: E402
from jax_dsmc.state import GridSpec, ParticleState  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "examples" / "chem"
NAMES = ("N2", "O2", "N", "O", "NO")
N2, O2, N_, O, NO = range(5)
SPECIES = sparta_files.read_species(DATA / "data" / "air.species", DATA / "data" / "air.vss", NAMES)
T = build_species(SPECIES)
CFG = energy.ChemStatic(rotate="smooth", vibrate="no")
MASS = T.vss.mass
CENTRE, RADIUS = jnp.array([0.5, 0.5]), 0.2
GRID = GridSpec(jnp.full(2, 0.285), jnp.full(2, 0.715), (4, 4), jnp.float64(1.0))
"""A box so tight that many particles hit the body, the box and the body again in one step."""
SPECULAR = Faces.uniform(BC.SPECULAR, 2)
TWALL = 1500.0


def reactions(*rows):
    """Surface reactions ``(reactant, (p, q), probability, heat)``."""
    return SurfReactionData(
        prob=jnp.array([r[2] for r in rows], jnp.float64),
        heat=jnp.array([r[3] for r in rows], jnp.float64),
        formula=tuple(str(r[:2]) for r in rows),
        kind=tuple("E" for _ in rows),
        reactant=tuple(r[0] for r in rows),
        products=tuple(r[1] for r in rows),
        of_species=tuple(
            tuple(i for i, r in enumerate(rows) if r[0] == s) for s in range(len(NAMES))
        ),
    )


CHEM = reactions(
    (N2, (N_, N_), 0.35, -3e-20),  # dissociation
    (O2, (O, -1), 0.3, 1e-20),  # exchange
    (O2, (O, O), 0.3, 2e-20),
    (O, (-1, -1), 0.4, 0.0),  # loss
    (NO, (N_, O), 0.3, 1e-20),
)


def bodies(grazing=0.0):
    circle = types.AnalyticBody(CENTRE, jnp.float64(RADIUS), grazing=grazing)
    ls = levelset.from_analytic(CENTRE, RADIUS, (-0.1, -0.1), 0.02, (62, 62))
    ls = dataclasses.replace(ls, grazing=grazing)
    return {"circle": circle, "levelset": ls, "polygon": mesh_surface.circle(RADIUS, 24, CENTRE)}


@functools.lru_cache
def mesh_of(kind, grazing=0.0):
    return cut.build_mesh(bodies(grazing)[kind], GRID)


def wall_input(chem=CHEM, acc=0.5, **kw):
    return walls.WallInput(T, jnp.float64(TWALL), acc=acc, chem=chem, **kw)


def gas(seed, n, temp=2000.0, drift=(0.0, 0.0, 0.0), ring=0.014, species=None):
    """Uniform in the ring of width ``ring`` around the circle."""
    k = jax.random.split(jax.random.key(seed), 5)
    u = jax.random.uniform(k[0], (n, 2), jnp.float64)
    inner = RADIUS * 1.0001
    r = jnp.sqrt(inner**2 + u[:, 0] * ((RADIUS + ring) ** 2 - inner**2))
    angle = 2.0 * jnp.pi * u[:, 1]
    x = CENTRE + r[:, None] * jnp.stack([jnp.cos(angle), jnp.sin(angle)], axis=1)
    if species is None:
        species = jax.random.randint(k[2], (n,), 0, len(NAMES))
    species = jnp.broadcast_to(jnp.asarray(species, jnp.int32), (n,))
    v = jax.random.normal(k[3], (n, 3), jnp.float64)
    v = v * jnp.sqrt(K_BOLTZ * temp / MASS[species])[:, None] + jnp.asarray(drift)
    e = energy.sample_internal(
        T, CFG, species, temp,
        jax.random.uniform(k[4], (n, energy.n_uniforms_sample(T, CFG)), jnp.float64),
    )  # fmt: skip
    return x, v, species, e


def padded(x, v, species, e, spare):
    """A particle state with ``spare`` dead slots for second products."""
    n = x.shape[0]
    pad = functools.partial(_pad, spare=spare)
    return ParticleState(
        pad(x), pad(v), pad(species), jnp.arange(n + spare) < n, jnp.zeros(n + spare),
        erot=pad(e.erot), evib=pad(e.evib),
    )  # fmt: skip


def _pad(a, spare):
    return jnp.concatenate([a, jnp.zeros((spare, *a.shape[1:]), a.dtype)])


def moved(
    mesh,
    state,
    params,
    dt,
    key,
    held=None,
    model=None,
    faces=SPECULAR,
    passes=16,
    grid=GRID,
    lane=None,
):
    """One captured move: ``(StepRecord, counts)``."""
    n = state.x.shape[0]
    if model is None:
        kind = walls.SurfaceWall if params.sticking is None else walls.StickingWallModel
        model = kind.build(T, CFG)
    tracker = track.Tracker(model, lane=lane or n, born=(lane or n) // 2, max_passes=passes)
    carry = tracker.start(params, grid, mesh, state)
    if held is not None:
        carry = carry._replace(held=held)
    new, carry, _rows, counts, rows = tracker.move(
        state, carry, grid, T.vss, faces, mesh, params, dt, 0, key, capture=True
    )
    stuck = carry.held >= 0
    rec = capture.StepRecord(
        jnp.int32(0), new.x, new.v, new.species, energy.Internal(new.erot, new.evib, None),
        new.alive & ~stuck, carry.held if model.holds else None, None, None, rows, None, None,
    )  # fmt: skip
    return rec, {k: v for k, v in counts.items() if "overflow" in k}


def objective(columns=2, chem=CHEM, seed=5):
    """Random weights on every tally column and reaction count."""
    rng = np.random.default_rng(seed)
    ke = K_BOLTZ * 2000.0
    p = np.sqrt(ke * 5e-26)
    return sa.hit_objective(
        T, 4 + 24, columns, first=4, released=chem.heat,
        count=rng.normal(size=(len(chem.formula), columns)),
        force=jnp.asarray(rng.normal(size=(3, columns)) / p),
        shear=jnp.asarray(rng.normal(size=(3, columns)) / p),
        press=jnp.asarray(rng.normal(size=columns) / p),
        ke=jnp.asarray(rng.normal(size=columns) / ke),
        erot=jnp.asarray(rng.normal(size=columns) / ke),
        etot=jnp.asarray(rng.normal(size=columns) / ke),
        species=jnp.asarray(rng.normal(size=(5, columns))),
    )  # fmt: skip


def end_points(rec):
    n = rec.x.shape[0]
    return Points(
        jnp.zeros(n, jnp.int32), jnp.where(rec.alive, rec.species, -1), rec.x, rec.v, rec.internal,
        jnp.zeros((n, 3)),
    )  # fmt: skip


def move_total(geom, mesh, state, params, dt, key, field, reward, held, value_held):
    """Reward plus value of everything at the end of the move, from the forward itself."""
    mesh = shape.with_geometry(mesh, geom)
    rec, _ = moved(mesh, state, params, dt, key, held)
    fixed = sa._fixed(rec.hits, state.x.shape[0], mesh, GRID)
    r = fixed.rows
    worth = reward.value(sa._strike(r, r.x, fixed.normal, r.v_in, r.v_i, r.v_j))
    total = jnp.sum(jnp.where(fixed.used[:, None], worth, 0.0), axis=0)
    total = total + jnp.sum(field.value(end_points(rec)), axis=0)
    if rec.held is not None:
        total = total + jnp.sum(jnp.where((rec.held >= 0)[:, None], value_held(rec), 0.0), axis=0)
    return total, (rec.hits.slot, rec.hits.reaction)


def direction_of(kind, geom):
    """A smooth change of the geometry: radius plus ``cos 2 theta``."""
    if kind == "circle":
        return dataclasses.replace(geom, centre=jnp.array([0.3, -0.2]), radius=jnp.float64(1.0))
    if kind == "polygon":
        rel = geom - CENTRE
        angle = jnp.arctan2(rel[:, 1], rel[:, 0])
        return rel / RADIUS * (1.0 + 0.5 * jnp.cos(2 * angle))[:, None]
    ls = bodies()["levelset"]
    rel = levelset.knots(ls) - CENTRE
    angle = jnp.arctan2(rel[:, 1], rel[:, 0])
    return -(1.0 + 0.5 * jnp.cos(2 * angle)).reshape(ls.coef.shape)


def along(gradient, direction):
    """``f64[R]``: the directional derivative."""
    parts = jax.tree.map(_contract, gradient, direction)
    return functools.reduce(jnp.add, jax.tree.leaves(parts))


def _contract(g, d):
    return jnp.tensordot(g.reshape(g.shape[0], -1), jnp.ravel(d), 1)


def _held_value(rec, slope):
    return rec.x @ slope


def path_case(kind, sticking, mesh):
    """``(state, held, wall input, attached)``: 200 particles attached at one point if sticking."""
    state, on = padded(*gas(1, 1500), 500), jnp.arange(2000) < 200
    if not sticking:
        return state, None, wall_input(), on & False
    x = CENTRE + RADIUS * jnp.array([1.0, 0.0])
    if kind == "polygon":
        p = mesh.body.points[mesh.body.elements[3]]
        x = 0.7 * p[0] + 0.3 * p[1]
    held = jnp.where(on, 7 if kind == "polygon" else 4, -1).astype(jnp.int32)
    state = dataclasses.replace(state, x=jnp.where(on[:, None], x, state.x))
    wall = surface.StickingWall(jnp.full(5, 0.6), jnp.full(5, 1.2e-5))
    return state, held, wall_input(None, sticking=wall), on


def path_direction(kind, sticking, geom):
    """No motion where the 200 particles are attached to the level set: the difference would
    start them inside the body."""
    w = direction_of(kind, geom)
    if sticking and kind == "levelset":
        rel = levelset.knots(bodies()[kind]) - CENTRE
        away = jnp.maximum(jnp.abs(jnp.arctan2(rel[:, 1], rel[:, 0])) - 0.5, 0.0)
        w = w * (away**2).reshape(w.shape)
    return w


@pytest.mark.parametrize("kind", ["circle", "levelset", "polygon"])
@pytest.mark.parametrize("sticking", [False, True])
def test_paths_match_finite_differences_of_the_forward(kind, sticking):
    """Hit points, times, normals, mirror and diffuse velocities, second products, holds and
    releases, several hits in one step: at fixed random numbers, against the forward's move."""
    mesh, dt = mesh_of(kind), 2e-5
    state, held, params, on = path_case(kind, sticking, mesh)
    slope = jnp.array([[1.0, -2.0], [0.5, 3.0]])
    field = smooth_field(jax.random.key(3), MASS, 2000.0, 2, 0.3, columns=2)
    reward, key = objective(), jax.random.key(7)
    value_held = functools.partial(_held_value, slope=slope)
    rec, counts = moved(mesh, state, params, dt, key, held)
    assert not any(int(v) for k, v in counts.items() if "inside" not in k), counts
    lam = field.value(end_points(rec))
    old = sa.no_held(2000, 2, 2)
    if sticking:
        lam = jnp.where((rec.held >= 0)[:, None], value_held(rec), lam)
        old = old._replace(x=jnp.where((rec.held >= 0)[:, None, None], slope.T[None], 0.0))
    ctx = sa.Context(mesh, GRID, jnp.float64(dt), MASS, jnp.float64(TWALL))
    geom = shape.geometry(mesh)
    options = sa.Options(turning=True)
    window = sa.Window(jnp.float64(1.0), jnp.float64(0.0))
    terms, new, info = sa.step_terms(
        geom, rec, lam, old, ctx, sa.Fields(field), reward, window, key, options
    )
    assert float(info.error) < 1e-9 and int(info.lost) == 0
    w = path_direction(kind, sticking, geom)
    got = np.asarray(along(sa.total_of(terms), w))
    run = functools.partial(
        move_total, mesh=mesh, state=state, params=params, dt=dt, key=key, field=field,
        reward=reward, held=held, value_held=value_held,
    )  # fmt: skip
    h = 1e-7
    (up, a), (down, b) = (
        run(jax.tree.map(functools.partial(_shift, h=s * h), geom, w)) for s in (1, -1)
    )
    for p, q in zip(a, b, strict=True):
        np.testing.assert_array_equal(np.asarray(p), np.asarray(q))
    exact = np.asarray((up - down) / (2 * h))
    np.testing.assert_allclose(got, exact, rtol=1e-5)
    if not sticking:  # second products and chains were met
        assert int(jnp.sum(rec.hits.slot_j < 2000)) > 50
        assert int(jnp.sum(rec.hits.turn > 0)) > 40
    print(kind, sticking, got / exact - 1, int(jnp.sum(rec.hits.slot < 2000)))
    if sticking:
        start = functools.partial(run, geom)
        # a level set takes a particle moved off its surface for one that hits it
        check_attached_start(state, on, start, new, h, jnp.array([0.4 * (kind != "levelset"), 0.7]))


def check_attached_start(state, on, run, new, h, along_wall):
    """The slopes handed to the step before: an attached particle that starts elsewhere."""
    way = on[:, None] * along_wall
    up, down = (run(state=dataclasses.replace(state, x=state.x + s * h * way))[0] for s in (1, -1))
    got = np.asarray(jnp.einsum("nrd,nd->r", new.x, way))
    np.testing.assert_allclose(got, np.asarray((up - down) / (2 * h)), rtol=1e-5)


def _shift(a, d, h):
    return a + h * d


# --- closed forms: a field linear in position and velocity ------------------------------------


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Linear:
    """``c[s] + a . x + g . v``."""

    c: jax.Array  # f64[S, R]
    a: jax.Array  # f64[D, R]
    g: jax.Array  # f64[3, R]

    def value(self, p):
        out = self.c[jnp.maximum(p.species, 0)] + p.x @ self.a + p.v @ self.g
        return jnp.where((p.species >= 0)[:, None], out, 0.0)


def linear(seed, columns=2, dim=2):
    rng = np.random.default_rng(seed)
    return Linear(
        jnp.asarray(rng.normal(size=(5, columns))),
        jnp.asarray(20.0 * rng.normal(size=(dim, columns))),
        jnp.asarray(rng.normal(size=(3, columns)) / 1500.0),
    )


ROOM = GridSpec(jnp.zeros(2), jnp.ones(2), (8, 8), jnp.float64(1.0))
MU = jnp.sqrt(jnp.pi * K_BOLTZ * TWALL / (2.0 * MASS))
"""Mean normal velocity of the diffusely emitted particles of each species."""
X0, V0 = jnp.array([0.5 - 0.26, 0.5 + 0.09]), jnp.array([1800.0, 250.0, 400.0])
TAU, LIFE_DT = 4e-5, 8e-5


def circle_hit(body):
    """``(hit time, point, normal)`` of the ray from ``X0``."""
    rel, v = X0 - body.centre, V0[:2]
    a, b, c = v @ v, rel @ v, rel @ rel - body.radius**2
    t = (-b - jnp.sqrt(b * b - a * c)) / a
    x = X0 + t * v
    return t, x, jnp.append((x - body.centre) / body.radius, 0.0)


def reacting_law(body, field, force, acc):
    """Mean over the outcomes of one N2 hit (:data:`CHEM`), partly specular."""
    t, x, n = circle_hit(body)
    left, mirror = LIFE_DT - t, V0 - 2 * (V0 @ n) * n
    total = MASS[N2] * V0 @ force
    p = CHEM.prob[0]
    for s, count in ((N2, 1 - p), (N_, 2 * p)):
        v = acc * MU[s] * n + (1 - acc) * mirror
        after = field.c[s] + (x + left * v[:2]) @ field.a + v @ field.g
        total = total + count * (after - MASS[s] * v @ force)
    return total


def sticking_law(body, field, force, held_c, held_a):
    """Mean over the residence time and the emission."""
    t, x, n = circle_hit(body)
    left, v = LIFE_DT - t, MU[N2] * n
    stay = jnp.exp(-left / TAU)
    out = field.c[N2] + x @ field.a + v @ field.g - MASS[N2] * v @ force
    flown = left - TAU * (1 - stay)  # integral of (left - s) exp(-s / tau) / tau
    gone = (1 - stay) * out + flown * (v[:2] @ field.a)
    return MASS[N2] * V0 @ force + gone + stay * (held_c + x @ held_a)


FORCE = jnp.array([[1.0, -0.5], [0.4, 1.0], [0.0, 0.0]]) / (4.65e-26 * 1500.0)


def one_ray(key, mesh, chem, sticking, acc, held_c, held_a, field, options, n=6000):
    """The adjoint's mean over ``n`` copies of one N2 particle: ``Terms`` of the circle."""
    e = energy.no_internal(T, CFG, (n,))
    zero = jnp.zeros(n)
    e = energy.Internal(zero if e.erot is None else e.erot, zero, None)
    state = padded(jnp.tile(X0, (n, 1)), jnp.tile(V0, (n, 1)), jnp.full(n, N2, jnp.int32), e, n)
    params = wall_input(chem, acc, sticking=sticking)
    k_move, k_term = jax.random.split(key)
    rec, _ = moved(mesh, state, params, LIFE_DT, k_move, grid=ROOM)
    lam, held = field.value(end_points(rec)), sa.no_held(2 * n, 2, 2)
    if sticking is not None:
        on = rec.held >= 0
        lam = jnp.where(on[:, None], held_c + rec.x @ held_a, lam)
        held = held._replace(x=jnp.where(on[:, None, None], held_a.T[None], 0.0))
    released = None if chem is None else chem.heat
    reward = sa.hit_objective(T, 5, 2, first=4, force=FORCE, released=released)
    ctx = sa.Context(mesh, ROOM, jnp.float64(LIFE_DT), MASS, jnp.float64(TWALL))
    fields = sa.Fields(field, virtual=sa.WallLaw(params, CFG))
    window = sa.Window(jnp.float64(1.0), jnp.float64(0.0))
    terms, _, info = sa.step_terms(
        shape.geometry(mesh), rec, lam, held, ctx, fields, reward, window, k_term, options
    )
    body = types.AnalyticBody(jnp.array([0.6, 1.0]), jnp.float64(0.8))
    rows = [along(getattr(terms, f), body) / n for f in terms._fields]
    return jnp.stack(rows), info


def replicated(fn, seed, count):
    """``[count, n terms, R]``."""
    return np.asarray(jax.lax.map(fn, jax.random.split(jax.random.key(seed), count)))


def judge(samples, exact, names, needed):
    """The criterion of the module docstring; ``needed`` terms must each be necessary."""
    fields = sa.Terms._fields
    total = samples.sum(axis=1)
    mean, se = total.mean(0), total.std(0, ddof=1) / np.sqrt(len(total))
    print(names, "adjoint", mean, "+-", se, "exact", exact)
    print("  ", {f: samples[:, i].mean(0) for i, f in enumerate(fields) if samples[:, i].any()})
    assert np.all(np.abs(mean - exact) <= 3 * se), (mean, se, exact)
    assert np.all(se <= 0.05 * np.abs(exact)), (se, exact)
    for f in needed:
        for factor in (1, 2):  # dropped, sign flipped
            wrong = total - factor * samples[:, fields.index(f)]
            off = np.abs(wrong.mean(0) - exact) / (wrong.std(0, ddof=1) / np.sqrt(len(wrong)))
            assert np.max(off) > 3, (f, factor, off)
    return mean, se


@pytest.mark.parametrize("case", ["reacting", "sticking"])
def test_mean_of_a_hit_matches_its_closed_form(case):
    """Paths, tally, normal score with each product's mass, attached particles and the edge of
    their residence time."""
    field = linear(2)
    held_c, held_a = jnp.array([2.0, -1.0]), jnp.array([[3.0, -8.0], [6.0, 2.0]])
    if case == "reacting":
        law = functools.partial(reacting_law, field=field, force=FORCE, acc=0.6)
        args = (CHEM, None, 0.6)
        needed = ("x", "v", "tally", "score")
    else:
        law = functools.partial(
            sticking_law, field=field, force=FORCE, held_c=held_c, held_a=held_a
        )
        args = (None, surface.StickingWall(jnp.ones(5), jnp.full(5, TAU)), 1.0)
        needed = ("x", "score", "stuck", "held")
    body = types.AnalyticBody(CENTRE, jnp.float64(RADIUS))
    change = types.AnalyticBody(jnp.array([0.6, 1.0]), jnp.float64(0.8))
    exact = np.asarray(jax.jvp(law, (body,), (change,))[1])
    run = jax.jit(
        functools.partial(
            _ray_rows,
            mesh=cut.build_mesh(body, ROOM),
            args=args,
            held=(held_c, held_a),
            field=field,
        )
    )
    judge(replicated(run, 4, 24), exact, case, needed)


def _ray_rows(key, mesh, args, held, field):
    return one_ray(key, mesh, *args, *held, field, sa.DEFAULT)[0]


# --- terms whose mean is a sum over the hits -----------------------------------------------


def hit_rows_case(seed=1, n=4000, kind="circle"):
    mesh = cut.build_mesh(bodies()[kind], ROOM)
    state = padded(*gas(seed, n), n)
    rec, _ = moved(mesh, state, wall_input(), 2e-5, jax.random.key(3), grid=ROOM)
    ctx = sa.Context(mesh, ROOM, jnp.float64(2e-5), MASS, jnp.float64(TWALL))
    return mesh, rec, ctx


def radial_shift_rate(rows, ctx):
    """How much earlier each hit is per unit growth of the radius, by hand."""
    n = (rows.x - CENTRE) / RADIUS
    return np.asarray(1.0 / jnp.abs(jnp.sum(rows.v_in[:, :2] * n, axis=1)))


def test_order_jump_with_loss_exchange_and_dissociation():
    """A growing body takes ``dt_hit / dt`` step ends from the incoming particle and gives them to
    each product; ``c`` differs between species and velocities."""
    _mesh, rec, ctx = hit_rows_case()
    c = smooth_field(jax.random.key(8), MASS, 2000.0, 2, 0.3, columns=2)
    field = Linear(jnp.zeros((5, 2)), jnp.zeros((2, 2)), jnp.zeros((3, 2)))
    reward = sa.hit_objective(T, 5, 2)
    window = sa.Window(jnp.float64(1.0), jnp.float64(0.0))
    lam = jnp.zeros((rec.x.shape[0], 2))
    held = sa.no_held(rec.x.shape[0], 2, 2)
    terms, _, _ = sa.step_terms(shape.geometry(ctx.mesh), rec, lam, held, ctx,
                                sa.Fields(field, c), reward, window, jax.random.key(0))  # fmt: skip
    rows, used = rec.hits, np.asarray(rec.hits.slot < rec.x.shape[0])
    loss = np.zeros((used.size, 2))
    for sign, s, v, e in ((1, rows.species_in, rows.v_in, rows.int_in),
                          (-1, rows.species_i, rows.v_i, rows.int_i),
                          (-1, rows.species_j, rows.v_j, rows.int_j)):  # fmt: skip
        p = Points(jnp.zeros_like(s), s, rows.x, v, e, jnp.zeros((used.size, 3)))
        loss += sign * np.asarray(c.value(p))
    each = -loss[used] * radial_shift_rate(rows, ctx)[used, None] / float(ctx.dt)
    np.testing.assert_allclose(np.asarray(terms.order.radius), each.sum(0), rtol=1e-10)
    kinds = np.asarray(rows.reaction)[used]
    for r in range(5):  # dissociation, exchange, loss ... are all there
        assert (kinds == r).sum() > 5
    # the rule itself: step ends seen by a particle hitting at 6.3 +- steps, averaged over phase
    phase = (np.arange(20000) + 0.5) / 20000
    ends = [np.floor(t + phase) for t in (6.3 - 0.01, 6.3 + 0.01)]
    seen = [(3.0 * e + 1.2 * (20 - e)).mean() for e in ends]
    assert (seen[1] - seen[0]) / 0.02 == pytest.approx(3.0 - 1.2, rel=1e-3)


@pytest.mark.parametrize("band", [1.0, 0.25])
def test_window_edge_timing(band):
    """Hits of the window's last step that come earlier bring hits into the window."""
    _mesh, rec, ctx = hit_rows_case()
    zero = Linear(jnp.zeros((5, 2)), jnp.zeros((2, 2)), jnp.zeros((3, 2)))
    reward = sa.hit_objective(T, 5, 2, first=4, species=jnp.arange(10.0).reshape(5, 2))
    window = sa.Window(jnp.float64(0.0), jnp.float64(1.0), jnp.float64(band))
    n = rec.x.shape[0]
    terms, _, _ = sa.step_terms(
        shape.geometry(ctx.mesh), rec, jnp.zeros((n, 2)), sa.no_held(n, 2, 2), ctx,
        sa.Fields(zero), reward, window, jax.random.key(0),
    )  # fmt: skip
    rows = rec.hits
    on = np.asarray((rows.slot < n) & (rows.left < band * ctx.dt))
    worth = np.arange(10.0).reshape(5, 2)[np.asarray(rows.species_in)[on]]
    each = worth * radial_shift_rate(rows, ctx)[on, None] / (band * float(ctx.dt))
    np.testing.assert_allclose(np.asarray(terms.timing.radius), each.sum(0), rtol=1e-10)
    assert np.all(np.asarray(sa.total_of(terms).radius) == np.asarray(terms.timing.radius))
    weights = sa.edge_weights(jnp.array([0.0, 1.0, 1.0, 1.0]))
    np.testing.assert_allclose(np.asarray(weights), [-1.0, 0.0, 0.0, 1.0])


# --- free-molecular flow about a circle and a sphere -------------------------------------------

TEMP, DRIFT, FM_DT, RING = 1000.0, 1500.0, 2e-5, 0.12


def flux_moments(un, c):
    """``M_k``, the integral of ``w^k f(w)`` over ``w = -v . n > 0``, k = 1, 2, 3."""
    a = -un
    g = np.exp(-0.5 * (a / c) ** 2) / np.sqrt(2 * np.pi)
    p = 0.5 * (1 + np.asarray(jax.scipy.special.erf(a / c / np.sqrt(2))))
    m0, m1 = p, a * p + c * g
    m2 = a * m1 + c**2 * m0
    return m1, m2, a * m2 + 2 * c**2 * m1


def exact_density(nx, acc):
    """Mean of the three objectives per area, time and unit density at a normal with ``n . e_x =
    nx``: force along x, energy ``ke + echem``, reaction count (:data:`COUNTS`)."""
    out, kt = 0.0, K_BOLTZ * TWALL
    ut_x, ut2 = DRIFT * (1 - nx**2), DRIFT**2 * (1 - nx**2)
    for s in range(5):
        m = float(MASS[s])
        c2 = K_BOLTZ * TEMP / m
        m1, m2, m3 = flux_moments(DRIFT * nx, np.sqrt(c2))
        speed2 = m3 + m1 * (ut2 + 2 * c2)
        force, heat, count = m * (-m2 * nx + m1 * ut_x), 0.5 * m * speed2, 0.0
        rest = 1.0
        branch = [(float(CHEM.prob[r]), CHEM.products[r], float(CHEM.heat[r]), COUNTS[r])
                  for r in CHEM.of_species[s]]  # fmt: skip
        rest = 1.0 - sum(b[0] for b in branch)
        for p, made, released, weight in [*branch, (rest, (s, -1), 0.0, 0.0)]:
            heat, count = heat + p * released * m1, count + p * weight * m1
            for q in (q for q in made if q >= 0):
                mq = float(MASS[q])
                force = force - p * mq * (
                    acc * m1 * float(MU[q]) * nx + (1 - acc) * (m2 * nx + m1 * ut_x)
                )
                heat = heat - p * (acc * 2 * kt * m1 + (1 - acc) * 0.5 * mq * speed2)
        out = out + np.stack([force / 5e-23, heat / 3e-20, count]) / 5.0
    return out  # [3, points]


COUNTS = (1.0, 0.5, 2.0, 1.5, -1.0)


def exact_change(kind, acc, speed=None):
    """``(J, dJ)`` per time and unit density; ``speed(angle)``: outward velocity of the surface."""
    if kind == "sphere":
        x, w = np.polynomial.legendre.leggauss(400)
        value = 2 * np.pi * RADIUS**2 * (exact_density(x, acc) * w).sum(1)
        return value, 2 * value / RADIUS
    angle = 2 * np.pi * (np.arange(2000) + 0.5) / 2000
    values = []
    for h in (0.0, 1e-5, -1e-5):
        r = RADIUS + h * speed(angle)
        dr = np.real(np.fft.ifft(1j * np.fft.fftfreq(2000, 1 / 2000) * np.fft.fft(r)))
        arc = np.hypot(r, dr)
        nx = (r * np.cos(angle) + dr * np.sin(angle)) / arc
        values.append((exact_density(nx, acc) * arc).sum(1) * 2 * np.pi / 2000)
    return values[0], (values[1] - values[2]) / 2e-5


def shadowed(x, v, centre):
    """The way back meets the body: no such particle in steady flow."""
    rel, d = x - centre, x.shape[1]
    speed2 = jnp.sum(v[:, :d] ** 2, axis=1)
    back = jnp.sum(rel * v[:, :d], axis=1) / speed2
    near = jnp.linalg.norm(rel - back[:, None] * v[:, :d], axis=1)
    return (back > 0) & (near < RADIUS)


def fm_sample(key, mesh, grid, acc, n, band, later=None):
    """``(terms along the change [n terms + 1, 3])`` per time and unit density; last: J itself.
    With ``later``, a :class:`Linear` value of the state after the move: the two silhouettes."""
    d = grid.lo.shape[0]
    k = jax.random.split(key, 6)
    direction = jax.random.normal(k[0], (n, d), jnp.float64)
    direction = direction / jnp.linalg.norm(direction, axis=1)[:, None]
    u = jax.random.uniform(k[1], (n,), jnp.float64)
    r = (RADIUS**d + u * ((RADIUS + RING) ** d - RADIUS**d)) ** (1 / d)
    size = (jnp.pi if d == 2 else 4 * jnp.pi / 3) * ((RADIUS + RING) ** d - RADIUS**d)
    x = 0.5 + r[:, None] * direction
    species = jax.random.randint(k[2], (n,), 0, 5, jnp.int32)
    v = jax.random.normal(k[3], (n, 3), jnp.float64)
    v = v * jnp.sqrt(K_BOLTZ * TEMP / MASS[species])[:, None] + jnp.array([DRIFT, 0.0, 0.0])
    zero = jnp.zeros(n)
    state = padded(x, v, species, energy.Internal(zero, zero, None), n // 4)
    state = dataclasses.replace(
        state, alive=state.alive & ~_pad(shadowed(x, v, jnp.full(d, 0.5)), n // 4)
    )
    params = wall_input(CHEM, acc)
    rec, counts = moved(mesh, state, params, FM_DT, k[4], grid=grid, passes=3, lane=n // 4,
                        faces=Faces.uniform(BC.SPECULAR, d))  # fmt: skip
    first = 2 * d
    columns = jnp.eye(3)
    reward = sa.hit_objective(
        T, first + 1, 3, first=first, released=CHEM.heat, count=jnp.outer(jnp.array(COUNTS), columns[2]),
        force=jnp.outer(columns[0], columns[0]) / 5e-23, ke=columns[1] / 3e-20,
        echem=columns[1] / 3e-20,
    )  # fmt: skip
    ctx = sa.Context(mesh, grid, jnp.float64(FM_DT), MASS, jnp.float64(TWALL))
    nothing = Linear(jnp.zeros((5, 3)), jnp.zeros((d, 3)), jnp.zeros((3, 3)))
    fields = sa.Fields(nothing if later is None else later, virtual=sa.WallLaw(params, CFG))
    window = sa.Window(jnp.float64(1.0), jnp.float64(0.0))
    slots, lam = state.x.shape[0], jnp.zeros((state.x.shape[0], 3))
    if later is not None:
        lam = value_at_end(later, rec)
    options = sa.Options(silhouette=band, silhouette_rows=8192)
    terms, _, info = sa.step_terms(
        shape.geometry(mesh), rec, lam, sa.no_held(slots, 3, d), ctx, fields,
        reward, window, k[5], options,
    )  # fmt: skip
    change = fm_change(mesh, d)
    if later is not None:
        both = jnp.stack([along(a, change) for a in (terms.silhouette, info.realised)])
        return jnp.where(info.lost + sum(counts.values()) == 0, both, jnp.nan)
    fixed = sa._fixed(rec.hits, slots, mesh, grid)
    h = fixed.rows
    worth = reward.value(sa._strike(h, h.x, fixed.normal, h.v_in, h.v_i, h.v_j))
    total = jnp.sum(jnp.where(fixed.used[:, None], worth, 0.0), axis=0)
    rows = [along(getattr(terms, f), change) for f in terms._fields] + [total]
    lost = info.lost + sum(counts.values())
    return jnp.where(lost == 0, jnp.stack(rows), jnp.nan) * size / (n * FM_DT)


def fm_change(mesh, d):
    if mesh.kind == "levelset":
        rel = levelset.knots(mesh.body) - CENTRE
        angle = jnp.arctan2(rel[:, 1], rel[:, 0])
        return -(0.5 + jnp.cos(2 * angle)).reshape(mesh.body.coef.shape)
    return dataclasses.replace(mesh.body, centre=jnp.zeros(d), radius=jnp.float64(1.0))


@pytest.mark.parametrize(
    ("kind", "acc"), [("levelset", 1.0), ("levelset", 0.0), ("circle", 0.5), ("sphere", 1.0)]
)
def test_free_molecular_drag_heat_and_yield(kind, acc):
    """Tally and silhouette of a reacting body in steady collisionless flow, against quadrature.
    Specular scattering keeps a silhouette term when the wall reacts (acc = 0)."""
    d = 3 if kind == "sphere" else 2
    grid = dataclasses.replace(ROOM, lo=jnp.zeros(d), hi=jnp.ones(d), n=(8,) * d)
    if kind == "levelset":
        body = levelset.from_analytic(CENTRE, RADIUS, (-0.1, -0.1), 0.03, (42, 42))
    else:
        body = types.AnalyticBody(jnp.full(d, 0.5), jnp.float64(RADIUS))
    mesh = cut.build_mesh(body, grid)
    speed = np.ones_like
    if kind == "levelset":
        speed = functools.partial(surface_speed, mesh=mesh)
    value, change = exact_change(kind, acc, speed)
    n = 100_000
    run = jax.jit(functools.partial(fm_sample, mesh=mesh, grid=grid, acc=acc, n=n, band=0.006))
    samples = replicated(run, 11, 24 if d == 2 else 40)
    mean = samples[:, -1].mean(0)
    se = samples[:, -1].std(0, ddof=1) / np.sqrt(len(samples))
    assert np.all(np.abs(mean - value) < 3.5 * se), (mean, se, value)
    judge(samples[:, :-1], change, (kind, acc), ("silhouette",) + (() if d == 3 else ("tally",)))


def value_at_end(field, rec):
    species, zero = jnp.where(rec.alive, rec.species, -1), jnp.zeros_like(rec.species)
    points = Points(zero, species, rec.x, rec.v, rec.internal, jnp.zeros_like(rec.v))
    return jnp.where(rec.alive[:, None], field.value(points), 0.0)


def test_silhouette_with_the_misses_own_values():
    """Both estimates have the same mean where the field is exact, and neither is zero.  The value
    does not depend on x: a real one is constant along a free flight, and only then does it not
    matter that a hit is counted where it happens and a miss at its closest point."""
    body = levelset.from_analytic(CENTRE, RADIUS, (-0.1, -0.1), 0.03, (42, 42))
    mesh = cut.build_mesh(body, ROOM)
    rng = np.random.default_rng(3)
    later = Linear(
        jnp.asarray(rng.uniform(1.0, 2.0, (5, 3))), jnp.zeros((2, 3)),
        jnp.asarray(rng.normal(size=(3, 3))) / 1000.0,
    )  # fmt: skip
    run = functools.partial(fm_sample, mesh=mesh, grid=ROOM, acc=1.0, n=100_000, band=0.006)
    samples = replicated(jax.jit(functools.partial(run, later=later)), 11, 24)
    assert not np.isnan(samples).any(), np.isnan(samples).any((1, 2)).sum()  # rows lost
    fitted, gap = samples[:, 0], samples[:, 1] - samples[:, 0]
    print(
        "fitted", fitted.mean(0), "gap", gap.mean(0), "+-", gap.std(0, ddof=1) / np.sqrt(len(gap))
    )
    se = gap.std(0, ddof=1) / np.sqrt(len(gap))
    assert np.all(np.abs(gap.mean(0)) < 3.5 * se), (gap.mean(0), se)
    assert np.all(se < 0.1 * np.abs(fitted.mean(0)).max()), (se, fitted.mean(0))


def surface_speed(angle, mesh):
    x = CENTRE + RADIUS * jnp.stack([jnp.cos(angle), jnp.sin(angle)], axis=1)
    moving = dataclasses.replace(mesh.body, coef=fm_change(mesh, 2))
    slope = levelset.value_and_grad(mesh.body, x)[1]
    return np.asarray(-levelset.value(moving, x) / jnp.linalg.norm(slope, axis=1))


# --- the terms without wall rows -------------------------------------------------------------


def collided(n, v):
    """``(expected change, its derivative in log density over the probabilities)``."""
    worth, two, p3 = np.array([1.3, -0.4, 2.0]), np.array([0.3, 0.2]), n / v
    room = min(1.0, (1.0 - p3) / two.sum())
    slope = np.append(-two / two.sum() * p3 * (room < 1.0), p3)
    return 5.0 / v * np.append(two * room, p3) @ worth, 5.0 / v * slope @ worth


@pytest.mark.parametrize("n", [0.4, 0.8])
def test_volume_with_and_without_clipping(n):
    """``J(V) = pairs(V) sum_r p_r D_r`` with ``p_3 = k N / V``; clipped, the recombination
    displaces the other channels."""
    h = 1e-6
    fd = (collided(n, 1 + h)[0] - collided(n, 1 - h)[0]) / (2 * h)
    c_all, c_density = (jnp.full((1, 1), a) for a in collided(n, 1.0))
    got = float(sa.volume_weights(c_all, c_density, jnp.ones(1))[0, 0])
    assert got == pytest.approx(fd, rel=1e-6)
    without = float(sa.volume_weights(c_all, 0 * c_density, jnp.ones(1))[0, 0])
    assert abs(without - fd) > 0.05 * abs(fd)


def test_membership_of_uniform_end_points():
    """A lattice of end points shifted through the cells: ``sum over faces of the jump``."""
    table = jnp.asarray(np.random.default_rng(0).normal(size=(64, 2)))
    m = 160
    at = (jnp.arange(m) + 0.5) / m
    x = jnp.stack(jnp.meshgrid(at, at, indexing="ij"), axis=-1).reshape(-1, 2)
    n = x.shape[0]
    rec = capture.StepRecord(jnp.int32(0), x, jnp.ones((n, 3)), jnp.zeros(n, jnp.int32),
                             energy.Internal(None, None, None), jnp.ones(n, bool),
                             *([None] * 6))  # fmt: skip
    ctx = sa.Context(None, ROOM, jnp.float64(1.0), MASS, jnp.float64(TWALL))
    got = sa.membership_slopes(PerCell(table), rec, jnp.arange(n), jnp.zeros((n, 3)),
                               jnp.ones(n, bool), ctx, 0.5)  # fmt: skip
    t = np.asarray(table).reshape(8, 8, 2)
    exact = np.stack([(t[-1] - t[0]).sum(0), (t[:, -1] - t[:, 0]).sum(0)], axis=-1) * m * m / 8
    np.testing.assert_allclose(np.asarray(got.sum(0)), exact, rtol=1e-9)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class PerCell:
    table: jax.Array

    def value(self, p):
        return self.table[p.cell]


@pytest.mark.parametrize("kind", ["circle", "levelset", "polygon"])
def test_area(kind):
    mesh = cut.build_mesh(bodies()[kind], ROOM)
    e = mesh.n_elements if kind == "polygon" else 1
    by_area = jnp.asarray(np.random.default_rng(1).normal(size=(e, 2)))
    box = (jnp.zeros(2), jnp.ones(2), 8)
    geom = shape.geometry(mesh)
    w = direction_of(kind, geom)
    if kind == "levelset":
        w = -jnp.ones_like(geom)
    got = np.asarray(along(sa.area_term(geom, mesh, 2, by_area, box), w))
    if kind == "polygon":
        areas = functools.partial(mesh_surface.areas, elements=mesh.body.elements)
        up, down = (areas(geom + s * 1e-6 * w) for s in (1, -1))
        np.testing.assert_allclose(got, np.asarray((up - down) @ by_area) / 2e-6, rtol=1e-6)
    else:
        np.testing.assert_allclose(got, 2 * np.pi * np.asarray(by_area[0]), rtol=1e-2)


def birth_sample(key, mesh, share, element, field, w, n):
    """Particles released from fixed shares of polygon elements, flying a whole step."""
    k_u, k_move, k_term = jax.random.split(key, 3)
    corners = mesh.body.points[mesh.body.elements[element]]
    x = jnp.sum(share[:, :, None] * corners, axis=1)
    normal = sa._three(mesh.normals[element])
    species = jnp.where(jnp.arange(n) % 2 == 0, O2, O).astype(jnp.int32)
    u = jax.random.uniform(k_u, (n, surface.n_uniforms_reemit(T, CFG)), jnp.float64)
    cold = energy.Internal(jnp.zeros(n), jnp.zeros(n), None)
    wall = surface.Wall(jnp.float64(TWALL), 1.0)
    out = surface.reemit(T, CFG, wall, species, -normal, cold, normal, u)
    slot, left = jnp.arange(n), jnp.full(n, 2e-5)
    born = capture.Emitted(slot, element * 0 - 1, species, x, out.v, cold, left, slot * 0 - 1)
    start = x + 1e-9 * normal[:, :2]
    state = padded(start, out.v, species, cold, 8)
    rec, _ = moved(mesh, state, wall_input(None, 1.0), 2e-5, k_move, grid=ROOM)
    ctx = sa.Context(mesh, ROOM, jnp.float64(2e-5), MASS, jnp.float64(TWALL))
    zero = sa.hit_objective(T, 4 + 24, 2)
    window = sa.Window(jnp.float64(1.0), jnp.float64(0.0))
    lam = field.value(end_points(rec))
    terms, _, _ = sa.step_terms(
        shape.geometry(mesh), rec, lam, sa.no_held(n + 8, 2, 2), ctx, sa.Fields(field), zero,
        window, k_term, sa.DEFAULT, born,
    )  # fmt: skip
    return jnp.stack([along(getattr(terms, f), w) / n for f in terms._fields])


def birth_law(points, mesh, share, element, field, normals=None):
    corners = points[mesh.body.elements[element]]
    x = jnp.sum(share[:, :, None] * corners, axis=1)
    normals = shape.with_geometry(mesh, points).normals if normals is None else normals
    normal = sa._three(normals[element])
    species = jnp.where(jnp.arange(x.shape[0]) % 2 == 0, O2, O)
    v = MU[species][:, None] * normal
    p = Points(species * 0, species, x + 2e-5 * v[:, :2], v, energy.Internal(None, None, None),
               normal)  # fmt: skip
    return jnp.mean(field.value(p), axis=0)


def test_particles_released_by_a_moving_polygon():
    mesh, n = cut.build_mesh(bodies()["polygon"], ROOM), 6000
    rng = np.random.default_rng(3)
    s = jnp.asarray(rng.uniform(0.05, 0.95, n))
    share = jnp.stack([s, 1 - s], axis=1)
    element = jnp.asarray(rng.integers(0, 9, n), jnp.int32)
    field, w = linear(6), direction_of("polygon", mesh.body.points)
    field = dataclasses.replace(field, c=jnp.tile(-CENTRE @ field.a, (5, 1)))
    law = functools.partial(birth_law, mesh=mesh, share=share, element=element, field=field)
    exact = np.asarray(jax.jvp(law, (mesh.body.points,), (w,))[1])
    run = functools.partial(birth_sample, mesh=mesh, share=share, element=element, field=field,
                            w=w, n=n)  # fmt: skip
    mean, se = judge(replicated(jax.jit(run), 5, 24), exact, "births", ("birth",))
    still = functools.partial(law, normals=mesh.normals)  # without the turning of the velocity
    exact = np.asarray(jax.jvp(still, (mesh.body.points,), (w,))[1])
    assert np.max(np.abs(mean - exact) / se) > 3


# --- one inert species: the shape gradient of the single-species code ---------------------------


def one_species():
    zero, none = jnp.zeros(1), jnp.zeros((1, 0))
    vss = jax.tree.map(functools.partial(_first_species, n=len(NAMES)), T.vss)
    return dataclasses.replace(
        T, vss=vss, rotrel=zero, vibrel=none, vibtemp=none, zrot_inf=zero, tstar=zero, vibc1=zero,
        vibc2=zero, names=("A",), rotdof=(0,), vibdof=(0,),
    )  # fmt: skip


def _first_species(a, n):
    for axis in range(a.ndim):
        if a.shape[axis] == n:
            a = jnp.take(a, jnp.array([0]), axis=axis)
    return a


def rows_of_events(events, slots, dt):
    """The single-species code's body hits as ``WallRows``, in pass order."""
    e = jax.tree.map(np.asarray, events)
    k, i = np.nonzero(e.face >= 4)
    zero = np.zeros(k.size)
    cold = energy.Internal(zero, zero, None)
    none, idle = np.full(k.size, -1), np.zeros((k.size, 3))
    rows = capture.WallRows(
        i, none * 0 + capture.HIT, k, e.face[k, i], e.x_hit[k, i], dt - e.time[k, i], none,
        none * 0, e.v_in[k, i], cold, none * 0, e.v_out[k, i], cold, zero > 0,
        np.full(k.size, slots), none, idle, cold, 0,
    )  # fmt: skip
    return jax.tree.map(jnp.asarray, rows)


def main_terms(geom, state, setup, gx, gv, lam, weights, order):
    """The single-species pull-back, term by term (``shape._gradient_step``)."""
    move = functools.partial(shape.wall_map, x=state.x, v=state.v, alive=state.alive, **setup)
    out, pull = jax.vjp(move, geom)
    zero = jax.tree.map(_no_cotangent, out)
    events, mesh, dt = out[5], setup["mesh"], setup["dt"]
    force, heat = weights
    reward = (events.v_in - events.v_out) @ (setup["mass"][0] * force)
    ke = 0.5 * setup["mass"][0] * (jnp.sum(events.v_in**2, -1) - jnp.sum(events.v_out**2, -1))
    reward = jnp.where(events.face >= 4, reward + heat * ke, 0.0)
    after = lam + jnp.cumsum(reward[::-1], axis=0)[::-1] - reward
    score = shape.normal_score(events, after, setup["wall"], mesh, setup["mass"], 2)
    tally = zero[4]._replace(
        momentum=jnp.where(jnp.arange(out[4].momentum.shape[0])[:, None] >= 4, force, 0.0),
        energy=jnp.where(jnp.arange(out[4].energy.shape[0]) >= 4, heat, 0.0),
    )
    timing = shape.timing_cotangent(events, jnp.where(events.face >= 4, reward, 0.0), dt, 0.3)
    late = shape.timing_cotangent(events, -order, dt, 1.0)
    cotangents = {
        "x": (gx, *zero[1:]),
        "v": (zero[0], gv, *zero[2:]),
        "tally": (*zero[:4], tally, zero[5]),
        "score": (*zero[:5], zero[5]._replace(normal=score)),
        "timing": (*zero[:5], zero[5]._replace(time=timing)),
        "order": (*zero[:5], zero[5]._replace(time=late)),
    }
    return out, {name: pull(c)[0] for name, c in cotangents.items()}


def _no_cotangent(a):
    if jnp.issubdtype(a.dtype, jnp.inexact):
        return jnp.zeros_like(a)
    return np.zeros(a.shape, jax.dtypes.float0)


@pytest.mark.parametrize("kind", ["levelset", "polygon"])
def test_one_inert_species_is_mains_shape_gradient(kind):
    mesh, t, dt, n = cut.build_mesh(bodies(0.05)[kind], ROOM), one_species(), 2e-5, 3000
    x, v, species, _ = gas(9, n, species=N2)
    state = ParticleState(x, v, species * 0, jnp.ones(n, bool), jnp.zeros(n))
    wall = WallParams.uniform(2, TWALL, acc=0.5, n_models=1)
    setup = {
        "key": jax.random.key(2), "grid": ROOM, "faces": SPECULAR, "wall": wall,
        "mass": t.vss.mass, "dt": dt, "mesh": mesh,
    }  # fmt: skip
    field = smooth_field(jax.random.key(3), t.vss.mass, 2000.0, 2, 0.3)
    coll = smooth_field(jax.random.key(4), t.vss.mass, 2000.0, 2, 0.3)
    geom = shape.geometry(mesh)
    out = shape.wall_map(geom, state.x, state.v, state.alive, **setup)
    cold = energy.Internal(jnp.zeros(n), jnp.zeros(n), None)
    rec = capture.StepRecord(jnp.int32(0), out[0], out[1], state.species, cold, out[2], None, None,
                             None, rows_of_events(out[5], n, dt), None, None)  # fmt: skip
    points = end_points(rec)
    lam, slope = field.value(points), slopes(field, points)
    hit = jnp.any(out[5].face >= 4, axis=0)[:, None]
    gx, gv = (jnp.where(hit, a[:, 0], 0.0) for a in (slope.x, slope.v))
    weights = (FORCE[:, 0], 2e19)
    e = out[5]
    at = Points(jnp.zeros(n, jnp.int32), state.species, None, None, cold, None)
    order = jnp.stack([
        jnp.where(e.face[k] >= 4, (coll.value(at._replace(x=e.x_hit[k], v=e.v_in[k]))
                                   - coll.value(at._replace(x=e.x_hit[k], v=e.v_out[k])))[:, 0], 0.0)
        for k in range(e.face.shape[0])
    ])  # fmt: skip
    _, ref = main_terms(geom, state, setup, gx, gv, lam[:, 0], weights, order)
    reward = sa.hit_objective(
        t, 4 + max(1, mesh.n_elements), 1, first=4, force=weights[0][:, None],
        ke=jnp.full(1, weights[1]),
    )  # fmt: skip
    ctx = sa.Context(mesh, ROOM, jnp.float64(dt), t.vss.mass, jnp.float64(TWALL))
    window = sa.Window(jnp.float64(1.0), jnp.float64(1.0), jnp.float64(0.3))
    terms, _, info = sa.step_terms(
        geom, rec, lam, sa.no_held(n, 1, 2), ctx, sa.Fields(field, coll), reward, window,
        jax.random.key(0),
    )  # fmt: skip
    assert float(info.error) < 1e-9
    off = {}
    for name, theirs in ref.items():
        size = float(jnp.max(jnp.abs(theirs)))
        assert size > 0
        off[name] = float(jnp.max(jnp.abs(getattr(terms, name)[0] - theirs))) / size
    print(kind, off)
    assert max(off.values()) < 1e-9, off


# --- the quiet slopes at the wall --------------------------------------------------------------


FINE = GridSpec(jnp.full(2, 0.2), jnp.full(2, 0.8), (30, 30), jnp.float64(1.0))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class NearWall:
    """A value with a slope in x that depends on the velocity and the species, a part linear in
    the rotational energy, and a jump for what flies into the circle."""

    jump: float = dataclasses.field(default=3.0, metadata={"static": True})

    def value(self, p):
        rel, s = p.x - CENTRE, jnp.maximum(p.species, 0)
        u = p.v / 1000.0
        tilt = 1.0 + 0.5 * s
        out = (
            5.0 * tilt * rel[:, 0] * (1.0 + u[:, 1])
            - 4.0 * rel[:, 1] * u[:, 0]
            + 0.2 * u[:, 0] ** 2
        )
        out = out + tilt * p.internal.erot / (K_BOLTZ * 2000.0)
        inward = jnp.sum(rel * p.v[:, :2], axis=1) < 0.0
        out = out + jnp.where(inward, self.jump * (1.0 + u[:, 0]), 0.0)
        return jnp.stack([out, -2.0 * out], axis=1)


def near_wall_case():
    """``(record, slots, normals, context, node list, points)``; half the hits per species."""
    mesh = cut.build_mesh(bodies()["circle"], FINE)
    x, v, species, e = gas(3, 80000, ring=0.06, species=jnp.arange(80000) % 2)
    rec = capture.StepRecord(
        jnp.int32(0), x, v, species, e, jnp.ones(x.shape[0], bool), *(None,) * 6
    )  # fmt: skip
    rel = x - CENTRE
    r = jnp.linalg.norm(rel, axis=1)
    near = (r < RADIUS + 0.004) & (jnp.sum(rel * v[:, :2], axis=1) > 0.0)
    slot = jnp.nonzero(near, size=64)[0].astype(jnp.int32)
    normal = jnp.pad(rel[slot] / r[slot][:, None], ((0, 0), (0, 1)))
    ctx = sa.Context(mesh, FINE, jnp.float64(1e-5), MASS[:2], jnp.float64(TWALL))
    nodes = backward.nodes_of(capture.Population(x, v, species, e, rec.alive), FINE)
    return rec, slot, normal, ctx, nodes


def two_species():
    return build_species(
        sparta_files.read_species(
            DATA / "data" / "air.species", DATA / "data" / "air.vss", NAMES[:2]
        )
    )


def test_wall_slopes_of_a_mixture_beside_a_jump():
    rec, slot, normal, ctx, nodes = near_wall_case()
    field, on = NearWall(), jnp.ones(slot.shape[0], bool)
    lam = field.value(nodes.points)
    builder = backward.Fitted(two_species(), FINE, fields.FieldConfig(levels=4))
    plan = builder.plan(0, nodes, False)
    out = sa.moves_away(rec.x, rec.v, FINE, ctx.mesh)
    base = builder.fit(plan, nodes, lam, None, out)
    fit = sa.Leaving(lam, base, jnp.float64(2000.0), 4000)
    points = sa._points(rec, slot, normal, FINE)
    exact = slopes(field, points).x
    x, _, lost = sa.end_slopes(sa.Fields(base, leaving=fit), rec, slot, normal, on, ctx)
    both = builder.fit(plan, nodes, lam, None)  # one fit of both sides, as before
    old, _, _ = sa.end_slopes(sa.Fields(both), rec, slot, normal, on, ctx)
    size = float(jnp.median(jnp.linalg.norm(exact[:, 0], axis=1)))
    wrong, before = (np.linalg.norm(np.asarray(a - exact)[:, 0], axis=1) / size for a in (x, old))
    print("median error", np.median(wrong), "of one fit of both sides", np.median(before))
    assert float(lost) == 0.0
    assert np.median(wrong) < 0.1
    assert np.median(before) > 0.5


def test_first_steps_value_is_the_sum_of_the_timing_parts():
    """Steps ``k = 0 .. M-1`` with values ``g_k F``, ``g_M = 0``, and the same hits in each: the
    timing ``(g_{k+1} - g_k) F / dt`` summed over the steps equals the first value's part."""
    rec, slot, normal, ctx, nodes = near_wall_case()
    on, field = jnp.ones(slot.shape[0], bool), linear(4)
    zero = dataclasses.replace(field, c=0 * field.c, a=0 * field.a, g=0 * field.g)
    lam, g = field.value(nodes.points), np.array([1.3, 0.9, 1.1, 0.4, 0.0])
    m, total = len(g) - 1, 0.0
    for k in range(m):
        late = (g[k + 1] - g[k]) * lam / ctx.dt
        total = total + sa.end_slopes(sa.Fields(zero, timing=late), rec, slot, normal, on, ctx)[0]
    first = dataclasses.replace(field, c=g[0] * field.c, a=g[0] * field.a, g=g[0] * field.g)
    start = sa.Start(first, 1.0 / (m * ctx.dt))
    got = sa.end_slopes(sa.Fields(zero, start=start), rec, slot, normal, on, ctx)[0]
    assert float(jnp.abs(total).max()) > 0.0
    np.testing.assert_allclose(m * got, total, rtol=1e-10)


def test_collision_increment_by_side():
    """Order and along-flight parts read the side of the wall they are on."""
    rec, slot, normal, ctx, _ = near_wall_case()
    away, toward = linear(1), linear(2)
    sided, points = sa.Sided(away, toward), sa._points(rec, slot, normal, FINE)
    np.testing.assert_array_equal(sided.value(points), away.value(points))
    back = points._replace(v=points.v - 2.0 * jnp.sum(points.v * normal, 1, keepdims=True) * normal)
    np.testing.assert_array_equal(sided.value(back), toward.value(back))
    on = jnp.ones(slot.shape[0], bool)
    x = sa.end_slopes(sa.Fields(away, sided), rec, slot, normal, on, ctx)[0]
    along = jnp.einsum("bd,brd->br", points.v[:, :2], x)
    np.testing.assert_allclose(along, -away.value(points) / ctx.dt, rtol=1e-9)
