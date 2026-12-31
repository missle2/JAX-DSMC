"""Adjoint of the adsorbing wall against exact answers (docs/CHEM.md, A7)."""

import functools
import itertools

import coverage_model as cm
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_dsmc.chem import adsorb as ads
from jax_dsmc.chem import coverage_adjoint as cov
from jax_dsmc.chem import value

GS = """
O(g) --> O(s)
AA  A  0.7 0.1 50.0 1.5 kisliuk 2.0 0.1 30.0

O2(g) --> 2O(s)
DA  A  0.5 0 0 2

O(g) + O(s) --> O2(g)
LH1  A  0.9 0 20.0 1
td 300.0

CO(g) + O(s) --> CO2(g)
ER  A  0.8 0 0
cll 300 1 1 1 1

CO(g) --> CO(s)
AA  A  0.5 0 0 1

O(g) + CO(s) --> CO2(g)
ER  A  0.6 0 0
cll 300 1 1 1 1
"""
KINDS = (0, 1, 3)  # O, CO, O2
WINDOWS, HITS = 3, 2


# --- the exact chain: every sequence of outcomes is one element ---------------------------


def chain(sites, count0, seed=0):
    """All outcome sequences of ``WINDOWS`` windows of ``HITS`` hits (O or CO, alternating)."""
    n_branch = 4  # none and three reactions of O; CO has two, its fourth branch is empty
    paths = np.array(list(itertools.product(range(n_branch), repeat=WINDOWS * HITS)))
    species = np.array([0, 1] * (WINDOWS * HITS // 2))
    paths = paths[np.all((species == 0) | (paths < 3), axis=1)]
    model, params = cm.make(GS, None, elements=len(paths), sites=sites, count0=count0)
    rng = np.random.default_rng(seed)
    gas = jnp.asarray(rng.normal(size=(WINDOWS * HITS, n_branch, 1)))
    end = jnp.asarray(rng.normal(size=(2, 1)))
    ids = np.asarray(cov.branch_reactions(params.gs, jnp.asarray(species, jnp.int32)))
    return model, params, paths, species, ids, gas, end


def states(params, paths, species, ids, count0):
    """Counts each window sees, and before the clamp at its end, by the forward's own rules."""
    change = ads.delta_table(params.gs)
    count, seen, total = count0, [], []
    for w in range(WINDOWS):
        seen.append(count)
        for h in range(HITS):
            at = w * HITS + h
            count = count + change[ids[at][paths[:, at]]]
        total.append(count)
        count = jnp.maximum(count, 0)
    return seen, total, count


def chain_value(theta, count0, setup):
    """``(J, p f64[paths])``, exact and differentiable in ``theta``."""
    _model, params, paths, species, ids, gas, end = setup
    seen, _, last = states(params, paths, species, ids, count0)
    e = jnp.arange(len(paths))
    p, reward = 1.0, 0.0
    for at in range(WINDOWS * HITS):
        s = jnp.full(len(paths), species[at])
        v = jnp.ones((len(paths), 3))
        prob = cov._branch_p(theta, seen[at // HITS] * 1.0, params.species, s, e, v, v)
        p = p * prob[e, paths[:, at]]
        reward = reward + gas[at][paths[:, at], 0]
    return jnp.sum(p * (reward + last @ end[:, 0])), p


def chain_adjoint(setup, count0, first_order):
    """The estimator's exact mean: values are weighted by the probability of the path."""
    model, params, paths, species, ids, gas, end = setup
    theta = cov.rates_of(params)
    _, p = chain_value(theta, count0, setup)
    seen, total, last = states(params, paths, species, ids, count0)
    n = len(paths)
    wall = model.start(params, n + cm.FACES)
    wall = wall._replace(coverage=wall.coverage._replace(count=last.astype(jnp.int32)))
    carry = cov.start(params, wall, 1, p[:, None, None] * end)
    grads = cov._no_sync(params, carry)[1]
    for w in reversed(range(WINDOWS)):
        after = wall._replace(last=wall.last._replace(total=total[w].astype(jnp.int32)))
        carry, _ = cov.back_sync(model, params, carry, w, after, None, None, None)
        for h in range(HITS):
            at = w * HITS + h
            slots = jnp.arange(n, dtype=jnp.int32)
            rows = cm.as_rows(
                cm.track.Hits(
                    None, slots + cm.FACES, jnp.full(n, species[at], jnp.int32),
                    jnp.ones((n, 3)), None, None, None, None, slots, None,
                ),
                jnp.asarray(ids[at][paths[:, at]], jnp.int32),
            )  # fmt: skip
            worth = p[:, None, None] * gas[at][None]
            carry, _, g = cov.back_hits(
                model, params, carry, rows, seen[w].astype(jnp.int32), worth, n
            )
            if first_order:
                carry = cm.no_curve(carry)
            grads = jax.tree.map(cm._add, grads, g)
    lam, curve = cov.at_start(carry)
    return lam.sum(axis=(0, 2)), curve.sum(axis=(0, 3)), grads


PARAMETERS = {
    "a": lambda t: t.gs.a,
    "b": lambda t: t.gs.b,
    "ea": lambda t: t.gs.ea,
    "order": lambda t: t.gs.order,
    "kisliuk": lambda t: t.gs.kisliuk[..., 0, :],
    "area": lambda t: t.sites.area.sum(axis=-1, keepdims=True),
    "max_cover": lambda t: jnp.atleast_1d(t.sites.max_cover),
    "temp": lambda t: jnp.atleast_1d(t.sites.temp),
}


def chain_errors(sites, count0, first_order):
    """Largest error of each parameter's gradient relative to its largest entry."""
    setup = chain(sites, count0)
    n = len(setup[2])
    count = jnp.tile(jnp.asarray(count0, jnp.int32), (n, 1))
    theta = cov.rates_of(setup[1])
    exact = jax.grad(lambda t: chain_value(t, count, setup)[0])(theta)
    lam, curve, got = chain_adjoint(setup, count, first_order)
    out = {}
    for name, pick in PARAMETERS.items():
        want, have = np.ravel(pick(exact)), np.ravel(pick(got))
        out[name] = float(np.max(np.abs(have - want)) / np.max(np.abs(want)))
    base = chain_value(theta, count, setup)[0]
    step = [chain_value(theta, count.at[:, s].add(1), setup)[0] - base for s in (0, 1)]
    whole = lam + 0.5 * jnp.diagonal(curve)
    out["count"] = float(np.max(np.abs(whole - jnp.stack(step))) / np.max(np.abs(step)))
    return out


def test_exact_chain_and_the_second_order():
    """Exact gradients of 6 hits in 3 windows, every outcome enumerated: the error falls faster than
    1 / sites, and is much larger without the curvature."""
    e12, e24 = (chain_errors(n, (n // 3, n // 4), False) for n in (12, 24))
    plain = chain_errors(24, (8, 6), True)
    for name in e24:
        assert e24[name] < 1e-3, name
        assert e24[name] < 0.35 * e12[name] or e24[name] < 1e-5, name
    assert plain["a"] > 5.0 * e24["a"]
    assert plain["count"] > 20.0 * e24["count"]


def test_exact_chain_at_the_clamps():
    """An empty element (count and clamp at 0) and a nearly full one (coverage clamped at 1)."""
    for count0 in ((0, 0), (23, 1)):
        for name, error in chain_errors(24, count0, False).items():
            assert error < 1e-2, (count0, name)


# --- Langmuir: adsorption with 1 - theta, desorption of first order ------------------------


LANGMUIR = ("O(g) --> O(s)\nAA A 0.4 0 0 1\n", "O(s) --> O(g)\nDS A 300.0 0 0\ntd 300.0\n")


def langmuir(stick, k, sites, n0, hits, steps):
    """Mean count after ``steps`` of the lagged process, linear in the count, so exact."""
    n = n0
    for _ in range(steps):
        n = (n + hits * stick * (1.0 - n / sites)) * (1.0 - k * cm.DT)
    return n


@pytest.mark.parametrize(("steps", "n0"), [(10, 40), (120, 100)])
def test_langmuir(steps, n0):
    """The transient (10 steps) and the isotherm (120 steps: the start is forgotten)."""
    elements, sites, hits = 300, 400.0, 20
    model, params = cm.make(
        *LANGMUIR, elements=elements, sites=sites, count0=(n0, 0), max_births=20 * elements
    )
    zero = jax.tree.map(
        jnp.zeros_like, value.smooth_field(jax.random.key(0), jnp.ones(5), 1.0, 2, 1.0)
    )
    field = zero._replace(mass=params.species.vss.mass, temp=jnp.float64(300.0))
    end = jnp.array([[1.0], [0.0]])
    j, last, records = cm.forward(model, params, field, end, steps, hits, (0,), jax.random.key(3))
    lam, curve, got = cm.backward(model, params, field, end, last, records)
    f = functools.partial(langmuir, sites=sites, n0=n0, hits=hits, steps=steps)
    want = jax.grad(f, argnums=(0, 1))(0.4, 300.0)
    decay = ((1.0 - hits * 0.4 / sites) * (1.0 - 300.0 * cm.DT)) ** steps
    np.testing.assert_allclose(lam[:, 0, 0], decay, rtol=1e-10)
    np.testing.assert_allclose(curve, 0.0, atol=1e-10)
    np.testing.assert_allclose(j[0] / elements, f(0.4, 300.0), rtol=0.02)
    np.testing.assert_allclose(got.gs.a[0, 0] / elements, want[0], rtol=0.02)
    np.testing.assert_allclose(got.ps.a[0, 0] / elements, want[1], rtol=0.02)
    if steps == 120:
        ratio = hits * 0.4 / (sites * 300.0 * cm.DT)  # theta = K / (1 + K), up to one step's change
        np.testing.assert_allclose(j[0] / elements / sites, ratio / (1.0 + ratio), rtol=0.05)


# --- the clocks ---------------------------------------------------------------------------------


@pytest.mark.parametrize(("rate", "share"), [(150.0, 0.0), (400.0, 1.0), (2500.0, 1.0)])
def test_clocks_wait_for_their_first_event(rate, share):
    """SPARTA's clocks start at 0, so a reaction needs ``rate x time >= 1`` to happen at all; from
    then on ``events = rate x time`` and ``d(events) / da = time``.  Here ``time`` is 4 ms."""
    field = value.Invariant(
        jnp.ones(5), jnp.ones((5, 1)), jnp.zeros((3, 1)), jnp.zeros(1), jnp.zeros(5)
    )
    end, steps, n = jnp.zeros((2, 1)), 40, 4000
    text = f"C(b) --> C(g)\nSB A {rate} 0 0\ntd 300.0\n"
    model, params = cm.make(
        None, text, elements=n, sites=50.0, count0=(0, 0), max_births=4 * n, clocks="sparta"
    )
    _, last, records = cm.forward(model, params, field, end, steps, 1, (4,), jax.random.key(1))
    got = cm.backward(model, params, field, end, last, records)[2].ps.a[0, 0]
    assert float(got) / (n * steps * cm.DT) == pytest.approx(share, abs=1e-9)
    assert float(last.ps_events[0]) / n == pytest.approx(rate * 4e-3 * share, rel=0.03)


# --- the whole forward wall with a known field -----------------------------------------------


PS = """
O(s) --> O(g)
DS A 400.0 0 0
td 300.0

2O(s) --> O2(g)
LH2 A 3000.0 0 200.0
td 300.0

O(s) + C(b) --> CO(s)
LH4 A 200.0 0 0

CO(s) --> CO(g)
DS A 100.0 0.2 0
td 300.0

C(b) --> C(g)
SB A 3000.0 0 0
td 300.0
"""


def moved(params, group, name, index, factor):
    part = getattr(params, group)
    old = getattr(part, name)
    new = old * factor if index is None else old.at[index].multiply(factor)
    return params._replace(**{group: cov._replace(part, **{name: new})})


def log_gradient(params, grads, group, name, index):
    """``p dJ/dp`` of the first objective."""
    got = getattr(getattr(grads, group), name)[0]
    old = getattr(getattr(params, group), name)
    return float(jnp.sum(got * old) if index is None else got[index] * old[index])


def full_wall(elements, steps, per_element=6):
    model, params = cm.make(
        GS, PS, elements=elements, sites=40.0, count0=(10, 8), nsync=2, max_births=20 * elements
    )
    field = value.smooth_field(jax.random.key(5), params.species.vss.mass, 300.0, 2, 1.0)
    end = jnp.array([[0.7], [-0.4]])
    run = functools.partial(
        cm.forward, model, field=field, end=end, steps=steps, per_element=per_element, kinds=KINDS
    )
    back = functools.partial(cm.backward, model, field=field, end=end)
    return model, params, field, run, back


CHECKED = [("gs", "a", 0), ("gs", "a", 2), ("ps", "a", 0), ("ps", "a", 1), ("ps", "a", 2),
           ("sites", "max_cover", None), ("sites", "area", None)]  # fmt: skip


def test_known_field_against_finite_differences():
    """Paired FD through :class:`AdsorbWall` itself: GS and PS reactions, a sync every 2 steps."""
    _, params, _, run, back = full_wall(elements=400, steps=16)
    diff = np.zeros((6, len(CHECKED) + 1))
    size = np.zeros_like(diff)
    for seed in range(diff.shape[0]):
        key = jax.random.key(200 + seed)
        base, last, records = run(params=params, key=key)
        assert int(last.births_lost) == 0
        lam, curve, grads = back(params=params, last=last, records=records)
        for i, which in enumerate(CHECKED):
            up, down = (run(params=moved(params, *which, f), key=key)[0][0] for f in (1.1, 0.9))
            size[seed, i] = (up - down) / 0.2
            diff[seed, i] = log_gradient(params, grads, *which) - size[seed, i]
        more = params._replace(count0=params.count0.at[:, 0].add(1))
        size[seed, -1] = run(params=more, key=key)[0][0] - base[0]
        diff[seed, -1] = float(jnp.sum(lam[:, 0] + 0.5 * curve[:, 0, 0])) - size[seed, -1]
    sem = diff.std(axis=0, ddof=1) / np.sqrt(diff.shape[0])
    assert np.all(np.abs(diff.mean(axis=0)) <= 3.0 * sem + 0.01 * np.abs(size.mean(axis=0)))


def test_scatter_temperatures_and_hit_value():
    """Fixed random numbers: the pathwise gradient of the scatter coefficients is the derivative
    of the branch values, and ``hit_value`` is their mean over the branches."""
    model, params, field, run, _ = full_wall(elements=50, steps=2)
    _, last, records = run(params=params, key=jax.random.key(0))
    rows = jax.tree.map(lambda a: a[1], records.rows)
    count, key, n = records.before.coverage.count[1], jax.random.key(9), rows.slot.shape[0]
    args = (rows, field, cm.GRID, key, n)
    surface, scatter = cov.scatter_gradient(model, params, rows, count, *args[1:])
    on, element, s = cov._hit_rows(params, rows)
    p = cov._branch_p(
        cov.rates_of(params), count[element] * 1.0, params.species, s, element, rows.v_in,
        cov._three(params.normals[element]),
    )  # fmt: skip
    assert bool(jnp.all(on))

    total = functools.partial(_mean_value, model, params, args, p)
    h = 1e-3
    for i in (0, 1, 2):
        fd = total(params.surface.at[i].add(h), None) - total(params.surface.at[i].add(-h), None)
        np.testing.assert_allclose(surface[0, i], fd / (2 * h), rtol=1e-4)
    td = params.gs.scatter
    fd = total(None, td.at[2, 0, 0].add(h)) - total(None, td.at[2, 0, 0].add(-h))
    np.testing.assert_allclose(scatter[0, 2, 0, 0], fd / (2 * h), rtol=1e-4)
    carry = cov.start(params, last, 1)  # no value on the surface
    got = cov.hit_value(model, params, carry, rows, count, field, cm.GRID, key, n)
    np.testing.assert_allclose(jnp.sum(got), total(None, None), rtol=1e-12)


def _mean_value(model, params, args, p, surface, scatter):
    if surface is not None:
        params = params._replace(surface=surface)
    if scatter is not None:
        params = params._replace(gs=cov._replace(params.gs, scatter=scatter))
    return jnp.sum(p * cov.branch_values(model, params, *args)[..., 0])
