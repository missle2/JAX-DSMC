"""Surface reactions ``prob`` / ``global``, re-emission, tally, sticking wall (docs/CHEM.md, F5)."""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from jax_dsmc.chem import sparta_files as sf
from jax_dsmc.chem import surface as sfc
from jax_dsmc.chem.energy import ChemStatic, Internal
from jax_dsmc.chem.tables import build_species
from jax_dsmc.constants import K_BOLTZ

DATA = os.path.join(os.path.dirname(__file__), "..", "examples", "chem", "data")
NAMES = ("O2", "N2", "O", "N", "NO")
O2, N2, O, N, NO = range(5)
SMOOTH = ChemStatic(vibrate="smooth")
P_MIN = 1e-4  # fixed keys: a pass is reproducible, a false alarm needs a 1-in-10^4 draw

REACTIONS = """# test surface
O2 --> O + O
D S 0.2 -8.0e-19

O --> O2
E S 0.5 4.0e-19

O --> NO
E S 0.2 1.0e-19

O --> NULL
R S 0.1 2.0e-19

NO --> N + O
D S 0.7 0.0
"""


@pytest.fixture(scope="module")
def species():
    data = sf.read_species(os.path.join(DATA, "air.species"), os.path.join(DATA, "air.vss"), NAMES)
    return data, build_species(data)


@pytest.fixture(scope="module")
def table(species):
    return species[1]


@pytest.fixture(scope="module")
def sr(species, tmp_path_factory):
    f = tmp_path_factory.mktemp("surf") / "test.surf"
    f.write_text(REACTIONS)
    return sf.read_surface_reactions(f, species[0])


def uniforms(seed, *shape):
    return jax.random.uniform(jax.random.key(seed), shape, dtype=jnp.float64)


def incoming(seed, n, normal, speed=900.0):
    """Velocities moving into the wall, and arbitrary internal energies."""
    v = speed * jax.random.normal(jax.random.key(seed), (n, 3), dtype=jnp.float64)
    vn = jnp.sum(v * normal, axis=1, keepdims=True)
    v = v - (vn + jnp.abs(vn)) * normal
    e = K_BOLTZ * 700.0 * -jnp.log(uniforms(seed + 1, n, 2))
    return v, Internal(e[:, 0], e[:, 1])


def tilted(n):
    normal = np.array([0.6, -0.48, 0.64])
    return jnp.broadcast_to(jnp.asarray(normal / np.linalg.norm(normal)), (n, 3))


# --- the choice ---------------------------------------------------------------------


def test_choice_is_sparta_s_cumulative_test(sr):
    """Against a scalar transcription of ``SurfReactProb::react``."""
    s = np.array(jax.random.randint(jax.random.key(0), (3000,), 0, 5))
    u = np.array(uniforms(1, 3000))
    expected = []
    for one, draw in zip(s, u, strict=True):
        react_prob, chosen = 0.0, -1
        for r in sr.of_species[one]:
            react_prob += float(sr.prob[r])
            if react_prob > draw:
                chosen = r
                break
        expected.append(chosen)
    np.testing.assert_array_equal(sfc.react(sr, jnp.asarray(s), jnp.asarray(u)), expected)


def test_branch_frequencies_and_products(sr):
    n = 200_000
    s = jnp.full(n, O)
    r = np.array(sfc.react(sr, s, uniforms(2, n)))
    counts = [np.sum(r == k) for k in (1, 2, 3, -1)]
    p = np.array(sfc.probabilities(sr, jnp.array([O]))[0])
    np.testing.assert_allclose(p, [0.5, 0.2, 0.1])
    assert stats.chisquare(counts, n * np.array([*p, 1 - p.sum()])).pvalue > P_MIN
    got = [tuple(int(q[0]) for q in sfc.products(sr, jnp.array([a]), jnp.array([b])))
           for a, b in ((O2, 0), (O, 1), (O, 3), (NO, 4), (N2, -1))]  # fmt: skip
    assert got == [(O, O), (O2, -1), (-1, -1), (N, O), (N2, -1)]
    assert float(sfc.reaction_heat(sr, jnp.array([0]))[0]) == -8.0e-19
    assert float(sfc.reaction_heat(sr, jnp.array([-1]))[0]) == 0.0


def test_global_reaction():
    n = 200_000
    gr = sfc.GlobalReaction(0.25, 0.15)
    s = jnp.full(n, N2)
    r = sfc.choose(sfc.global_probabilities(gr, s), uniforms(3, n))
    counts = [int(jnp.sum(r == k)) for k in (0, 1, -1)]
    assert stats.chisquare(counts, n * np.array([0.25, 0.15, 0.6])).pvalue > P_MIN
    s_i, s_j = sfc.global_products(jnp.array([N2] * 3), jnp.array([0, 1, -1]))
    assert s_i.tolist() == [-1, N2, N2] and s_j.tolist() == [-1, N2, -1]


# --- re-emission -------------------------------------------------------------------


@pytest.mark.parametrize("s", [O2, O])
def test_diffuse_reemission_distribution(table, s):
    """Rayleigh normal, Gaussian tangential at the *product* mass; erot, evib exponential."""
    n, temp = 100_000, 650.0
    normal = tilted(n)
    v, internal = incoming(4, n, normal)
    u = uniforms(5, n, sfc.n_uniforms_reemit(table, SMOOTH))
    out = sfc.reemit(table, SMOOTH, sfc.Wall(temp), jnp.full(n, s), v, internal, normal, u)
    kt, mass = K_BOLTZ * temp, float(table.vss.mass[s])
    sigma = np.sqrt(kt / mass)
    vn = jnp.sum(out.v * normal, axis=1)
    t1, t2 = sfc._tangent_frame(normal, v)
    assert float(vn.min()) > 0.0
    assert stats.kstest(np.array(vn), stats.rayleigh(scale=sigma).cdf).pvalue > P_MIN
    for t in (t1, t2):
        vt = np.array(jnp.sum(out.v * t, axis=1))
        assert stats.kstest(vt, stats.norm(scale=sigma).cdf).pvalue > P_MIN
    ke = 0.5 * mass * np.sum(np.array(out.v) ** 2, axis=1)
    assert stats.kstest(ke / kt, stats.gamma(2.0).cdf).pvalue > P_MIN  # mean 2 k T
    for e in out.internal[:2]:
        if s == O:
            assert float(jnp.max(jnp.abs(e))) == 0.0
        else:
            assert stats.kstest(np.array(e) / kt, stats.expon.cdf).pvalue > P_MIN


def test_accommodation_and_the_specular_branch(table, sr):
    """Specular: mirror, internal energy kept; J is born with none (SPARTA)."""
    n = 50_000
    normal = tilted(n)
    v, internal = incoming(6, n, normal)
    u = uniforms(7, n, sfc.n_uniforms_hit(table, SMOOTH))
    s = jnp.full(n, NO)
    r, i, j = sfc.wall_hit(
        table, SMOOTH, sr, sfc.Wall(400.0, 0.0), s, v, internal, normal, u.at[:, 0].set(0.0)
    )
    mirror = v - 2 * jnp.sum(v * normal, axis=1, keepdims=True) * normal
    assert (np.array(r) == 4).all()
    np.testing.assert_array_equal(i.v, mirror)
    np.testing.assert_array_equal(j.v, mirror)
    np.testing.assert_array_equal(i.internal.erot, internal.erot)
    assert not np.any(j.internal.erot) and not np.any(j.internal.evib)

    _, i, _ = sfc.wall_hit(table, SMOOTH, None, sfc.Wall(400.0, 0.3), s, v, internal, normal, u)
    kept = int(jnp.sum(jnp.all(i.v == mirror, axis=1)))
    assert stats.binomtest(kept, n, 0.7).pvalue > P_MIN


# --- tally -------------------------------------------------------------------------


def test_tally_matches_a_transcription_of_compute_surf(table, sr):
    n = 4000
    normal = tilted(n)
    s = jax.random.randint(jax.random.key(8), (n,), 0, 5)
    v, internal = incoming(9, n, normal)
    u = uniforms(10, n, sfc.n_uniforms_hit(table, SMOOTH))
    r, i, j = sfc.wall_hit(table, SMOOTH, sr, sfc.Wall(500.0, 0.8), s, v, internal, normal, u)
    heat = sfc.reaction_heat(sr, r)
    got = sfc.tally(table, sfc.Outgoing(s, v, internal), i, j, heat, normal)
    mass = np.array(table.vss.mass)
    seen = set()
    for k in range(n):
        parts = [p for p in (i, j) if int(p.species[k]) >= 0]
        seen.add((int(r[k]) >= 0, len(parts)))
        m0, v0, nk = mass[int(s[k])], np.array(v[k]), np.array(normal[k])
        pdelta, dke, drot, dvib = -m0 * v0, -m0 * v0 @ v0, 0.0, 0.0
        for p in parts:
            m, w = mass[int(p.species[k])], np.array(p.v[k])
            pdelta, dke = pdelta + m * w, dke + m * w @ w
            drot, dvib = drot + float(p.internal.erot[k]), dvib + float(p.internal.evib[k])
        drot, dvib = drot - float(internal.erot[k]), dvib - float(internal.evib[k])
        etot = 0.5 * dke + drot + dvib - float(heat[k])
        expected = [1 - len(parts), pdelta @ nk, -0.5 * dke, -drot, -dvib, -etot]
        row = [got.nflux, got.press, got.ke, got.erot, got.evib, got.etot]
        scale = [1.0, m0 * 1e3, *[1e-20] * 4]
        for a, b, c in zip(row, expected, scale, strict=True):
            assert float(a[k]) == pytest.approx(b, abs=1e-11 * c, rel=1e-11)
        np.testing.assert_allclose(got.force[k], -pdelta, rtol=1e-11, atol=1e-34)
        np.testing.assert_allclose(got.shear[k], -(pdelta - (pdelta @ nk) * nk), atol=1e-34)
        if k >= 400 and len(seen) == 4:
            break
    assert seen == {(False, 1), (True, 0), (True, 1), (True, 2)}


def test_tally_conserves_mass_and_sums_by_element(table, species, tmp_path):
    f = tmp_path / "balanced.surf"
    f.write_text("NO --> N + O\nD S 1.0 0.0\n")
    sr = sf.read_surface_reactions(f, species[0])
    n = 512
    normal, s = tilted(n), jnp.full(n, NO)
    v, internal = incoming(11, n, normal)
    u = uniforms(12, n, sfc.n_uniforms_hit(table, SMOOTH))
    r, i, j = sfc.wall_hit(table, SMOOTH, sr, sfc.Wall(500.0), s, v, internal, normal, u)
    hits = sfc.tally(table, sfc.Outgoing(s, v, internal), i, j, sfc.reaction_heat(sr, r), normal)
    # the data file's masses: NO 4.98e-26, N + O 4.975e-26 -- the file, not the tally
    np.testing.assert_allclose(hits.mflux, 4.98e-26 - (2.325e-26 + 2.65e-26), rtol=1e-9)
    np.testing.assert_array_equal(hits.nflux, -1.0)
    element = jnp.arange(n) % 7
    on = jnp.arange(n) % 3 > 0
    total = sfc.sum_tally(hits, element, on, 7)
    pick = np.array(on & (element == 4))
    np.testing.assert_allclose(total.force[4], np.array(hits.force)[pick].sum(0), rtol=1e-12)
    np.testing.assert_allclose(total.etot.sum(), np.array(hits.etot)[np.array(on)].sum())


def test_pure_emission_tally(table):
    """Stick (incident only) plus release (outgoing only) is the ordinary re-emission tally."""
    n = 64
    normal, s = tilted(n), jnp.full(n, O2)
    v, internal = incoming(13, n, normal)
    u = uniforms(14, n, sfc.n_uniforms_reemit(table, SMOOTH))
    out = sfc.reemit(table, SMOOTH, sfc.Wall(300.0), s, v, internal, normal, u)
    none, came = sfc.nobody(table, SMOOTH, n), sfc.Outgoing(s, v, internal)
    zero = jnp.zeros(n)
    both = sfc.tally(table, came, out, none, zero, normal)
    stick = sfc.tally(table, came, none, none, zero, normal)
    leave = sfc.tally(table, none, out, none, zero, normal)
    jax.tree.map(
        lambda a, b, c: np.testing.assert_allclose(a, b + c, rtol=1e-9, atol=1e-32),
        both, stick, leave,
    )  # fmt: skip


# --- sticking wall ------------------------------------------------------------------


STICKY = sfc.StickingWall(jnp.array([0.4, 0.0, 0.7, 0.1, 1.0]), jnp.array([3e-6, 1, 1e-5, 1, 1]))


def test_residence_time_is_exponential_for_any_step():
    """Hits at a random time in a step of the order of tau; released by later steps."""
    n, dt, tau = 40_000, 4e-6, 3e-6
    s = jnp.full(n, O2)
    available = dt * uniforms(15, n)
    residence, stuck = np.zeros(n), np.ones(n, bool)
    for step in range(60):
        released, left = sfc.release(STICKY, s, available, uniforms(100 + step, n))
        released = np.array(released) & stuck
        residence += np.where(stuck, np.array(available - left), 0.0)
        stuck &= ~released
        available = jnp.full(n, dt)
    assert not stuck.any()
    assert stats.kstest(residence / tau, stats.expon.cdf).pvalue > P_MIN


def test_sticking_wall_steady_population():
    """Mean attached number = s * (hits per second) * tau."""
    dt, hits, n_steps, slots = 1e-6, 40, 6000, 1200
    s_o = float(STICKY.stick[O])
    expected = s_o * hits / dt * 1e-5
    key = jax.random.key(16)
    s = jnp.full(slots, O)
    _, history = jax.lax.scan(
        lambda c, k: _population_step(c, k, s, dt, hits), jnp.zeros(slots, bool),
        jax.random.split(key, n_steps),
    )  # fmt: skip
    attached, dropped = history
    assert int(dropped.sum()) == 0
    mean = float(attached[200:].mean())
    # correlation time tau = 10 steps: about (n_steps - 200) / 20 independent samples
    assert mean == pytest.approx(expected, abs=4.5 * np.sqrt(expected / 290))


def _population_step(stuck, key, s, dt, hits):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    n = stuck.shape[0]
    released, _ = sfc.release(STICKY, s, dt, jax.random.uniform(k1, (n,)))
    stuck = stuck & ~released
    free = jnp.argsort(stuck)[:hits]  # stable: the empty slots first
    dropped = jnp.sum(stuck[free])
    lands = sfc.sticks(STICKY, s[:hits], jax.random.uniform(k2, (hits,)))
    left, _ = sfc.release(
        STICKY, s[:hits], dt * jax.random.uniform(k3, (hits,)), jax.random.uniform(k4, (hits,))
    )
    stuck = stuck.at[free].set(lands & ~left)
    return stuck, (jnp.sum(stuck), dropped)


def test_desorption_probability():
    n, dt = 100_000, 2e-6
    s = jnp.full(n, O2)
    p = sfc.desorption_probability(STICKY, s, dt)
    assert float(p[0]) == pytest.approx(1 - np.exp(-2 / 3), rel=1e-14)
    released, left = sfc.release(STICKY, s, dt, uniforms(17, n))
    assert stats.binomtest(int(released.sum()), n, float(p[0])).pvalue > P_MIN
    assert float(left.min()) >= 0.0 and float(left.max()) <= dt


# --- gradients ----------------------------------------------------------------------


def _wall_energy(temp, table, sr, args):
    s, v, internal, normal, u = args
    r, i, j = sfc.wall_hit(table, SMOOTH, sr, sfc.Wall(temp, 0.8), s, v, internal, normal, u)
    hits = sfc.tally(table, sfc.Outgoing(s, v, internal), i, j, sfc.reaction_heat(sr, r), normal)
    return jnp.sum(hits.etot) * 1e18 + jnp.sum(hits.force[:, 0]) * 1e22


def test_wall_temperature_gradient_is_pathwise(table, sr):
    n = 500
    normal = tilted(n)
    s = jax.random.randint(jax.random.key(18), (n,), 0, 5)
    v, internal = incoming(19, n, normal)
    args = (s, v, internal, normal, uniforms(20, n, sfc.n_uniforms_hit(table, SMOOTH)))
    grad = float(jax.grad(_wall_energy)(500.0, table, sr, args))
    h = 0.05
    fd = _wall_energy(500.0 + h, table, sr, args) - _wall_energy(500.0 - h, table, sr, args)
    assert grad == pytest.approx(float(fd) / (2 * h), rel=1e-7)


def _expected_reward(prob, sr, s, reward):
    """``E[reward of the branch]``: what the branch-difference term differentiates."""
    p = sfc.probabilities(type(sr)(**{**vars(sr), "prob": prob}), s)
    return jnp.sum(p * reward[:, :-1]) + jnp.sum((1 - p.sum(axis=1)) * reward[:, -1])


def test_probability_gradient(sr):
    s = jnp.array([O, O2, NO, N2, O])
    width = sfc.reaction_array(sr.of_species).shape[1]
    reward = uniforms(21, 5, width + 1)
    grad = np.array(jax.grad(_expected_reward)(sr.prob, sr, s, reward))
    for r in range(sr.prob.size):
        e = jnp.zeros_like(sr.prob).at[r].set(1e-4)
        fd = _expected_reward(sr.prob + e, sr, s, reward)
        fd = (fd - _expected_reward(sr.prob - e, sr, s, reward)) / 2e-4
        assert grad[r] == pytest.approx(float(fd), abs=1e-10)


def _attached_after(tau, s, dt):
    return jnp.sum(1 - sfc.desorption_probability(sfc.StickingWall(tau, tau), s, dt))


def test_residence_time_gradients():
    s, dt = jnp.array([O2, O]), 2e-6
    tau = STICKY.tau
    grad = jax.grad(_attached_after)(tau, s, dt)
    np.testing.assert_allclose(grad[O2], np.exp(-dt / 3e-6) * dt / 3e-6**2, rtol=1e-12)
    assert float(grad[N2]) == 0.0
    # the release time is pathwise in tau: left = available + tau log(1 - u)
    left = lambda x: sfc.release(sfc.StickingWall(x, x), s[:1], dt, jnp.array([0.2]))[1][0]  # noqa: E731
    assert float(jax.grad(left)(tau)[O2]) == pytest.approx(np.log(0.8), rel=1e-12)
