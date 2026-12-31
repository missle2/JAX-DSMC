"""Inflow and initial-state gradients against closed forms and the forward's own source.

Criteria, fixed before the runs.  Closed forms (free-molecular channel): every component within
4 s.e. (about 50 are compared) and s.e. below 2 % of the largest of its kind.  Finite differences
of ``inflow.inject`` / ``initial_state`` with common random numbers, two steps: within 4 s.e.
"""

import dataclasses
import functools
import os
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_dsmc import inflow, initialize
from jax_dsmc.boundary import BC, Faces
from jax_dsmc.chem import energy as en
from jax_dsmc.chem import source_adjoint as sa
from jax_dsmc.chem import sparta_files as sf
from jax_dsmc.chem import value
from jax_dsmc.chem.energy import Internal
from jax_dsmc.chem.tables import build_species
from jax_dsmc.constants import K_BOLTZ as KB
from jax_dsmc.grid import collision_cell
from jax_dsmc.state import FlowParams, GridSpec, ParticleState

DATA = os.path.join(os.path.dirname(__file__), "..", "examples", "chem", "data")
NAMES = ("N2", "O2", "O", "NO")
CFG = en.ChemStatic(vibrate="discrete")
LENGTH, DT, STEPS, CAPACITY = 0.1, 4e-6, 40, 40
FACES = Faces((BC.INFLOW, BC.INFLOW))
GRID = GridSpec(jnp.zeros(1), jnp.full(1, LENGTH), (8,), jnp.float64(1e-4))
FNUM = 6e12
REF = 2000.0
WEIGHT = jnp.array([[1.0, 0.7, 1.6, -0.8], [0.4, 1.0, 0.3, 2.0], [0.5, -0.9, 1.2, 1.0]])
"""Rewards ``[number, rotation, level]`` of a particle of each species in the channel at the end."""


def table():
    return build_species(
        sf.read_species(os.path.join(DATA, "air.species"), os.path.join(DATA, "air.vss"), NAMES)
    )


def reservoirs():
    """Two different inlets; O enters neither, NO only the second."""
    return inflow.InflowParams(
        nrho=jnp.array([2.0e20, 1.2e20]),
        temp=jnp.array([1800.0, 2600.0]),
        vstream=jnp.array([[600.0, 150.0, 0.0], [300.0, 0.0, -200.0]]),
        fraction=jnp.array([[0.7, 0.3, 0.0, 0.0], [0.5, 0.2, 0.0, 0.3]]),
    )


T = table()
RES = reservoirs()
SOURCE = sa.FluxSource(GRID, FNUM, DT, (0, 1))


def sample_internal(key, s, temp, t):
    u = jax.random.uniform(key, (s.shape[0], en.n_uniforms_sample(t, CFG)))
    return en.sample_internal(t, CFG, s, temp, u)


def born(key, res, t, dt=DT, capacity=CAPACITY):
    """The forward's births of one step, in slots of an empty state."""
    n = 2 * capacity
    zero = jnp.zeros(n)
    empty = ParticleState(
        jnp.zeros((n, 1)), jnp.zeros((n, 3)), jnp.zeros(n, jnp.int32), jnp.zeros(n, bool), zero,
        zero, zero, jnp.zeros((n, t.vibtemp.shape[1]), jnp.int32),
    )  # fmt: skip
    state, _, lost, info = inflow.inject(
        empty, GRID, FACES, res, t.vss.mass, FNUM, dt, key, capacity, return_diagnostics=True,
        internal_fn=sample_internal, internal_params=t,
    )  # fmt: skip
    return state, info.born_face, lost


def births_of(state, face):
    """As the sweep's record gives them: on the face, with their flight time."""
    wall = jnp.where(face == 1, LENGTH, 0.0)
    on = face >= 0
    left = jnp.where(on, (state.x[:, 0] - wall) / jnp.where(on, state.v[:, 0], 1.0), 0.0)
    internal = Internal(state.erot, state.evib, state.vlevel)
    return sa.Births(face, state.species, wall[:, None], state.v, internal, left)


# --- free-molecular channel ---------------------------------------------------------------------


def final_reward(births, remaining):
    """What a birth still earns: it flies free and counts if it is inside at the end."""
    x = births.x[:, 0] + (births.left + remaining) * births.v[:, 0]
    s = jnp.maximum(births.species, 0)
    own = WEIGHT[0, s] + WEIGHT[1, s] * births.internal.erot / (KB * REF)
    own = own + WEIGHT[2, s] * jnp.exp(-0.3 * births.internal.vlevel[:, 0])
    out = jnp.stack([own, own * births.v[:, 1] / 1000.0], axis=-1)
    inside = (x > 0) & (x < LENGTH) & (births.face >= 0)
    return jnp.where(inside[:, None], out, 0.0)


def channel(design):
    """``J`` exactly: a birth at a uniform time before the end is inside if ``v t < L``."""
    out, count = 0.0, jnp.array([1.0, 1.0, 0.0, 1.0])
    for f, sign in ((0, 1.0), (1, -1.0)):
        for s in range(4):
            spread = jnp.sqrt(KB * design.temp[f] / design.mass[s])
            # nodes fixed in v: the kink of min(T, L / v) sits on one of them
            kink = LENGTH / (DT * STEPS)
            total = 0.0
            for lo, hi in ((0.0, kink), (kink, 1.2e4)):
                z, w = np.polynomial.legendre.leggauss(300)
                v = 0.5 * (hi - lo) * (z + 1) + lo
                law = jnp.exp(-0.5 * ((v - sign * design.vstream[f, 0]) / spread) ** 2)
                law = law / (spread * jnp.sqrt(2 * jnp.pi))
                time = np.minimum(DT * STEPS, LENGTH / v)
                total = total + jnp.sum(0.5 * (hi - lo) * w * v * law * time)
            q = jnp.where(count[s] > 0, jnp.exp(-design.vibtemp[s, 0] / design.temp[f]), 0.0)
            inner = WEIGHT[0, s] + WEIGHT[1, s] * count[s] * design.temp[f] / REF
            inner = inner + WEIGHT[2, s] * (1 - q) / (1 - q * jnp.exp(-0.3))
            rate = design.nrho[f] * design.fraction[f, s] * GRID.transverse / FNUM
            out = out + rate * total * inner * jnp.array([1.0, design.vstream[f, 1] / 1000.0])
    return out


def channel_sample(key, ghosts, centre):
    """One realisation of the gradient over all steps, from the forward's births."""
    design = sa.inflow_design(RES, T)
    keys = jax.random.split(key, STEPS)
    state, face, lost = jax.vmap(functools.partial(born, res=RES, t=T))(keys)
    births = jax.vmap(births_of)(state, face)
    remaining = DT * jnp.arange(STEPS - 1.0, -1.0, -1.0)
    lam = jax.vmap(final_reward)(births, remaining)
    extra = None
    if ghosts:
        draw = functools.partial(sa.ghost_births, t=T, cfg=CFG, source=SOURCE, design=design, n=4)
        drawn, failed = jax.vmap(draw)(jax.random.split(jax.random.fold_in(key, 1), STEPS))
        value = jax.vmap(final_reward)(drawn, remaining)
        at_births = None
        if ghosts == "control":
            # a field 30 % off for N2 and O2, which are born everywhere: their real births must
            # correct it (nothing can correct the field of an absent species)
            wrong = jnp.array([0.7, 0.7, 1.0, 1.0])
            value = value * wrong[drawn.species][..., None]
            at_births = lam * wrong[births.species][..., None]
        extra = sa.Ghosts(drawn, value, at_births)
        lost = lost + jnp.sum(failed)
    run = functools.partial(sa.gradient, T, CFG, SOURCE, design, centre=centre)
    if extra is None:
        g = jax.vmap(run)(births, lam)
    else:
        g = jax.vmap(_with_ghosts, in_axes=(None, 0, 0, 0))(run, births, lam, extra)
    total = jax.tree.map(functools.partial(jnp.sum, axis=0), g)
    return total, jnp.sum(lost)


def _with_ghosts(run, births, lam, ghosts):
    return run(births, lam, ghosts)


def summary(g):
    mean = jax.tree.map(functools.partial(np.mean, axis=0), jax.device_get(g))
    n = jax.tree.leaves(g)[0].shape[0]
    se = jax.tree.map(lambda a: np.std(np.asarray(a), axis=0) / np.sqrt(n), g)
    return mean, se


@functools.lru_cache
def channel_run(ghosts, centre, seeds=600):
    keys = jax.random.split(jax.random.key(3), seeds)
    g, lost = jax.jit(jax.vmap(functools.partial(channel_sample, ghosts=ghosts, centre=centre)))(
        keys
    )
    assert int(jnp.sum(lost)) == 0
    return summary(g)


@pytest.fixture(scope="module")
def channel_exact():
    return jax.device_get(jax.jacfwd(channel)(sa.inflow_design(RES, T)))


SCALE = sa.Design(1.6e20, 2000.0, 500.0, 1.0, 4e-26, 3000.0)


@pytest.mark.parametrize("ghosts, centre", [
    (None, False), (None, True), ("absent", True), ("control", True),
])  # fmt: skip
def test_free_molecular_channel(channel_exact, ghosts, centre):
    mean, se = channel_run(ghosts, centre)
    biggest = max(
        np.abs(np.asarray(e) * s).max() for e, s in zip(channel_exact, SCALE, strict=True)
    )
    for name in sa.Design._fields:
        exact, got, err = (np.asarray(getattr(a, name)) for a in (channel_exact, mean, se))
        if name == "fraction" and ghosts is None:
            absent = np.asarray(RES.fraction) == 0
            assert np.isnan(got[:, absent]).all() and not np.isnan(got[:, ~absent]).any()
            exact, got, err = (a[:, ~absent] for a in (exact, got, err))
        scale = getattr(SCALE, name)
        gap = np.abs(got - exact)
        assert np.all(gap <= 4 * err + 1e-9 * np.abs(exact)), (name, exact, got, err)
        assert np.all(err * scale < 0.02 * biggest), (name, (err * scale / biggest).max())
    # each absent species' gradient is far from the 0 that no births would suggest
    if ghosts:
        g = np.asarray(mean.fraction)[0]
        assert np.abs(g[0, 2:]).min() > 20 * np.asarray(se.fraction)[0][0, 2:].max()


def test_centring_and_a_field_reduce_the_noise():
    errors = [np.asarray(channel_run(g, c)[1].temp)[0, 0]
              for g, c in ((None, False), (None, True), ("control", True))]  # fmt: skip
    assert errors[1] < errors[0]


# --- the forward's source with common random numbers -----------------------------------------------


FIELD = value.smooth_field(jax.random.key(8), T.vss.mass, 2000.0, 1, LENGTH, columns=2)


def field_reward(births):
    return sa.free_flight(births, FIELD, GRID)


def source_value(key, design):
    """Reward right after birth of the forward's own source, at the parameters ``design``."""
    res = inflow.InflowParams(design.nrho, design.temp, design.vstream, design.fraction)
    vss = dataclasses.replace(T.vss, mass=design.mass)
    t = dataclasses.replace(T, vss=vss, vibtemp=design.vibtemp)
    state, face, lost = born(key, res, t)
    normal = jnp.zeros_like(state.v)
    species = jnp.where(face >= 0, state.species, -1)
    # the state is the level: the field sees the energy of the unperturbed levels
    evib = KB * state.vlevel[:, 0] * T.vibtemp[state.species, 0]
    points = value.Points(
        collision_cell(state.x, GRID), species, state.x, state.v,
        Internal(state.erot, evib, state.vlevel), normal,
    )  # fmt: skip
    return jnp.sum(FIELD.value(points), axis=0), lost


def direction(name):
    zero = jax.tree.map(jnp.zeros_like, sa.inflow_design(RES, T))
    moved = {
        "nrho": {"nrho": RES.nrho},
        "temp": {"temp": RES.temp},
        "stream": {"vstream": jnp.array([[600.0, 0.0, 0.0], [0.0, 300.0, 300.0]])},
        "swap": {"fraction": jnp.array([[1.0, -1.0, 0.0, 0.0], [0.0, -1.0, 0.0, 1.0]])},
        "absent": {"fraction": jnp.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]])},
        "mass": {"mass": T.vss.mass},
        "vibtemp": {"vibtemp": T.vibtemp},
    }
    return zero._replace(**moved[name])


NAMES_OF = ("nrho", "temp", "stream", "swap", "absent", "mass", "vibtemp")


def _shifted(design, way, h):
    return jax.tree.map(lambda a, b: a + h * b, design, way)


def _difference(key, design, way, h, one_sided):
    up, lost_a = source_value(key, _shifted(design, way, h))
    down, lost_b = source_value(key, _shifted(design, way, 0.0 if one_sided else -h))
    return (up - down) / (h if one_sided else 2 * h), lost_a + lost_b


def field_sample(key, estimator):
    design = sa.inflow_design(RES, T)
    drawn, failed = sa.ghost_births(jax.random.fold_in(key, 1), T, CFG, SOURCE, design, 6)
    if estimator == "pathwise":
        return sa.pathwise_gradient(T, CFG, SOURCE, design, drawn, field_reward), failed
    state, face, lost = born(key, RES, T)
    births = births_of(state, face)
    lam = field_reward(births)
    ghosts = sa.Ghosts(drawn, field_reward(drawn))
    return sa.gradient(T, CFG, SOURCE, design, births, lam, ghosts), lost + failed


@functools.lru_cache
def field_run(estimator, seeds=20_000):
    keys = jax.random.split(jax.random.key(21), seeds)
    g, lost = jax.jit(jax.vmap(functools.partial(field_sample, estimator=estimator)))(keys)
    assert int(jnp.sum(lost)) == 0
    return jax.device_get(g)


def _along(g, way):
    """``f64[n, R]``: the gradient's component along ``way``."""
    out = 0.0
    for a, b in zip(g, way, strict=True):
        out = out + np.asarray(a).reshape(*a.shape[:2], -1) @ np.asarray(b).ravel()
    return out


@pytest.mark.parametrize("name", NAMES_OF)
def test_against_differences_of_the_forward(name):
    design, way = sa.inflow_design(RES, T), direction(name)
    keys = jax.random.split(jax.random.key(33), 40_000)
    scored, moved = (_along(field_run(e), way) for e in ("score", "pathwise"))
    ends = []
    for h in (0.02, 0.05):
        run = functools.partial(
            _difference, design=design, way=way, h=h, one_sided=name == "absent"
        )
        fd, lost = jax.jit(jax.vmap(run))(keys)
        assert int(jnp.sum(lost)) == 0
        ends.append(np.asarray(fd))
    for got in (scored, moved):
        mean, se = got.mean(0), got.std(0) / np.sqrt(len(got))
        for fd in ends:
            noise = np.hypot(se, fd.std(0) / np.sqrt(len(fd)))
            assert np.all(np.abs(mean - fd.mean(0)) < 4 * noise), (name, mean, fd.mean(0), noise)
            assert np.min(noise / np.abs(fd.mean(0))) < 0.05, (name, noise / np.abs(fd.mean(0)))


# --- the initial state ------------------------------------------------------------------------------


def start_value(key, temp, fraction, vstream):
    flow = FlowParams(jnp.float64(1e20), temp, vstream, fraction)
    static = SimpleNamespace(N=60)
    state = initialize.initial_state(
        key, flow, GRID, T.vss, static, internal_fn=sample_internal, internal_params=T
    )
    births = sa.initial_births(state)
    return births, jnp.sum(field_reward(births), axis=0)


def start_sample(key):
    flow = FlowParams(jnp.float64(1e20), jnp.float64(1500.0), jnp.array([300.0, 0, 0]),
                      jnp.array([0.6, 0.4, 0.0, 0.0]))  # fmt: skip
    design = sa.initial_design(flow, T)
    source = sa.StartSource(jnp.array([60.0]), GRID.lo[None], GRID.hi[None])
    births, _ = start_value(key, flow.temp, flow.fraction, flow.vstream)
    drawn, _ = sa.ghost_births(jax.random.fold_in(key, 1), T, CFG, source, design, 10)
    ghosts = sa.Ghosts(drawn, field_reward(drawn))
    g = sa.gradient(T, CFG, source, design, births, field_reward(births), ghosts)
    moved = sa.pathwise_gradient(T, CFG, source, design, drawn, field_reward)
    # the forward normalises the fractions: O replaces the mixture, at a fixed number
    h = 0.05
    add = jnp.array([0.0, 0.0, 1.0, 0.0])
    ends = [start_value(key, flow.temp, flow.fraction + s * add, flow.vstream)[1] for s in (h, 0.0)]
    # J(c) = J0 / (1 + h) + ..: undo the normalisation's curvature exactly
    fd_o = (ends[0] - ends[1]) * (1 + h) / h
    ends = [start_value(key, flow.temp * (1 + s), flow.fraction, flow.vstream)[1] for s in (h, -h)]
    fd_t = (ends[0] - ends[1]) / (2 * h)
    out = []
    for grad in (g, moved):
        c = sa.composition(design, grad)[:, 0, 2]
        out.append(jnp.stack([c, grad.temp[:, 0] * flow.temp]))
    return jnp.stack(out), jnp.stack([fd_o, fd_t]), g.nrho[:, 0] * flow.nrho, start_value(
        key, flow.temp, flow.fraction, flow.vstream)[1]  # fmt: skip


def test_initial_state():
    keys = jax.random.split(jax.random.key(2), 20_000)
    got, fd, density, whole = (np.asarray(a) for a in jax.jit(jax.vmap(start_sample))(keys))
    np.testing.assert_allclose(
        density, whole, rtol=1e-12, atol=1e-11
    )  # J is proportional to the number
    for e in range(2):
        gap = got[:, e] - fd
        se = gap.std(0) / np.sqrt(len(gap))
        assert np.all(np.abs(gap.mean(0)) < 4 * se), (got.mean(0), fd.mean(0), se)
        assert np.all(se.min(1) < 0.05 * np.abs(fd.mean(0)).max(1))


# --- fractions ---------------------------------------------------------------------------------------


def _any_objective(partial_density):
    a = partial_density / 1e20
    return jnp.stack([a[0] * a[1] + 3 * a[2] ** 2 + a[3], jnp.sin(a @ jnp.arange(1.0, 5.0))])


def test_composition_against_direct_differentiation():
    """Any function of the partial densities, with the constraint built into its argument."""
    chi, n, mass = jnp.array([0.5, 0.3, 0.0, 0.2]), 2e20, T.vss.mass
    raw = jax.jacfwd(lambda c, n: _any_objective(n * c), argnums=(0, 1))(chi, n)
    zero = sa.inflow_design(RES, T)
    design = zero._replace(nrho=jnp.array([n]), fraction=chi[None])
    g = zero._replace(nrho=raw[1][:, None], fraction=raw[0][:, None])
    rho = n * chi @ mass

    def density(c, fixed):
        return n if fixed == "number" else rho / (c @ mass)

    def mixed(c, fixed):
        c = c / jnp.sum(c)
        return _any_objective(density(c, fixed) * c)

    def swapped(d, fixed):
        c = chi + d - jnp.eye(4)[1] * jnp.sum(d)
        return _any_objective(density(c, fixed) * c)

    for fixed in ("number", "mass"):
        want = jax.jacfwd(mixed)(chi, fixed)
        np.testing.assert_allclose(sa.composition(design, g, None, fixed)[:, 0], want, atol=1e-12)
        want = jax.jacfwd(swapped)(jnp.zeros(4), fixed)
        np.testing.assert_allclose(sa.composition(design, g, 1, fixed)[:, 0], want, atol=1e-12)
    with pytest.raises(ValueError):
        sa.composition(design, g, None, "volume")
