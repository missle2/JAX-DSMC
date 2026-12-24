"""``surf_react adsorb``: readers, coverage, GS and PS reactions, td/cll (docs/CHEM.md, F6)."""

import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import integrate, stats

from jax_dsmc.chem import adsorb as ads
from jax_dsmc.chem import sparta_files as sf
from jax_dsmc.chem import surface as sfc
from jax_dsmc.chem.energy import ChemStatic, Internal
from jax_dsmc.chem.tables import build_species
from jax_dsmc.constants import K_BOLTZ

DATA = os.path.join(os.path.dirname(__file__), "..", "examples", "chem", "data")
NAMES = ("O2", "N2", "O", "N", "NO")
O2, N2, O, N, NO = range(5)
ADSORBED = ("O", "N")
SMOOTH = ChemStatic(vibrate="smooth")
DISCRETE = ChemStatic(vibrate="discrete")
P_MIN = 1e-4

# every GS kind and option; numbers chosen so that no factor is trivially 1
GS_FILE = """# adsorption
O(g) --> O(s)
AA A 0.9 0.1 120.0 1.5

O(g) --> O(s)
AA S 0.05 2 kisliuk 3.0 0.2 200.0

O2(g) --> 2O(s)
DA A 0.4 0 0 2
O2(g) --> O(s) + O(g)
DA S 0.2 1
cll 300 0.8 0.7 0.6 0.5
NO(g) --> N(b) + O(g) + N(g)
DA S 0.3 1
td 500 barrier 100
cll 300 0.0 0.0 0 0
O2(g) --> O(s) + 2O(g)
DA S 0.01 1
none
O(g) + O(s) --> O2(g)
LH1 A 5.0 0 100.0 1
td 300.0 bond 10 20 30 initenergy 0.1 0.2 0.3
O(g) + N(s) --> N(s) + O(s)
LH3 S 0.7 1
N(g) --> N(b)
CD S 0.25 0.5
N(g) --> NO(g)
ER S 0.5
diffuse 400 0.5
N(g) + 2N(s) --> N2(g)
ER S 3.0
td 300
O(g) + N(sc) --> O(g) + N(g)
CI S 1.0e8 energy 0.4 1.5
specular
td 300
O2(g) --> O(g) + O(g)
D S 0.05
none
none
NO(g) --> NULL
R S 0.1
N2(g) --> NO(g)
E S 0.3
cll 300 1 1 1 1
XX(g) --> O(s)
AA S 1.0 1
"""
PS_FILE = """
O(s) --> O(g)
DS A 0.02 1 100
td 300
2O(s) --> O2(g)
LH2 S 40.0
cll 300 1 1 1 1
O(s) + N(s) --> NO(g)
LH2 S 25.0
none
N(s) + N(sc) --> O(s)
LH4 S 10.0
N(b) --> N(g)
SB S 30.0
td 900 barrier 300
"""


@pytest.fixture(scope="module")
def species():
    data = sf.read_species(os.path.join(DATA, "air.species"), os.path.join(DATA, "air.vss"), NAMES)
    return data, build_species(data)


@pytest.fixture(scope="module")
def table(species):
    return species[1]


@pytest.fixture(scope="module")
def files(species, tmp_path_factory):
    folder = tmp_path_factory.mktemp("adsorb")
    return partial(_read, folder, species[0])


def _read(folder, data, text, kinds=ads.GS_KINDS, adsorbed=ADSORBED):
    f = folder / "reactions.surf"
    f.write_text(text)
    return ads.read_reactions(f, data, adsorbed, kinds)


@pytest.fixture(scope="module")
def gs(files):
    return files(GS_FILE)


@pytest.fixture(scope="module")
def ps(files):
    return files(PS_FILE, ads.PS_KINDS)


def make_sites(area=(2e-6, 3e-6, 1e-6), sites=90.0, temp=420.0, nsync=1):
    """``sites`` simulated particles fill an element of area 1e-6."""
    return ads.Sites(jnp.array(area), jnp.array(1e19), jnp.array(temp), jnp.array(1e13 / sites),
                     nsync)  # fmt: skip


def uniforms(seed, *shape):
    return jax.random.uniform(jax.random.key(seed), shape, dtype=jnp.float64)


def tilted(n):
    normal = np.array([0.6, -0.48, 0.64])
    return jnp.broadcast_to(jnp.asarray(normal / np.linalg.norm(normal)), (n, 3))


def incoming(seed, n, normal, temp, mass):
    """The flux of an equilibrium gas at ``temp`` onto the wall."""
    scale = jnp.sqrt(2 * K_BOLTZ * temp / mass) * jnp.ones(n)
    start = jnp.zeros((n, 3)).at[:, 0].set(1.0)
    return -sfc.half_maxwellian(start, normal, scale, scale, uniforms(seed, n, 3))


# --- readers -------------------------------------------------------------------------


def test_reader_gs(gs):
    assert gs.kind == ("AA", "AA", "DA", "DA", "DA", "DA", "LH1", "LH3", "CD", "ER", "ER", "CI",
                       "D", "R", "E")  # fmt: skip
    assert gs.of_species[O] == (0, 1, 6, 7, 11) and gs.surface_species == (O, N)
    assert gs.gas[2:7] == ((-1, -1), (O, -1), (O, N), (O, O), (O2, -1))
    assert gs.gas[11:] == ((O, N), (O, O), (-1, -1), (NO, -1))
    assert gs.model[4] == (ads.TD, ads.CLL) and gs.model[5] == (0, 0)
    assert gs.model[14] == (0, 0)  # SPARTA ignores the scatter line of D and E
    np.testing.assert_allclose(gs.scatter[6, 0], [300, 0, 0.1, 0.2, 0.3, 10, 20, 30])
    np.testing.assert_allclose(gs.scatter[3, 0, :5], [300, 0.8, 0.7, 0.6, 0.5])
    change = ads.delta_table(gs)
    expected = [[1, 0], [1, 0], [2, 0], [1, 0], [0, 0], [1, 0], [-1, 0], [1, 0], [0, 0], [0, 0],
                [0, -2], [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]]  # fmt: skip
    np.testing.assert_array_equal(change, expected)


def test_reader_ps(ps):
    assert ps.kind == ("DS", "LH2", "LH2", "LH4", "SB")
    assert ps.gas == ((O, -1), (O2, -1), (NO, -1), (-1, -1), (N, -1))
    np.testing.assert_array_equal(
        ads.delta_table(ps), [[-1, 0], [-2, 0], [-1, -1], [1, -1], [0, 0], [0, 0]]
    )


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("O(g) --> O(s)\nAA S 1.0\n", (ValueError, IndexError)),  # no exponent
        ("O(g) --> O(g)\nAA S 1.0 1\nnone\n", ValueError),  # wrong phase
        ("O(s) --> O(g)\nER S 1.0\nnone\n", ValueError),  # first reactant not gas
        ("O(g) --> O2(g)\nER S 1.0\n", ValueError),  # scatter line missing
        ("O(g) + O(s) --> 2O(g)\nER S 1.0\nnone\n", ValueError),  # SPARTA would make one O
        ("O2(g) --> O(g) + O(s)\nD S 1.0\nnone\n", ValueError),  # SPARTA would make two O
        ("O(g) --> O2(g)\nER S 1.0\nimpulsive 1 2 3\n", NotImplementedError),
        ("O(g) --> O2(g)\nER S 1.0\ncll 300 1 1 1 1 partial 0.5\n", NotImplementedError),
        ("O(g) --> O(s)\nAA S 1.0 1 energy 1 1\n", ValueError),
        ("O --> O(s)\nAA S 1.0 1\n", ValueError),
        ("O(g) --> \nAA S 1.0 1\n", ValueError),
    ],
)
def test_reader_rejects(files, text, error):
    with pytest.raises(error):
        files(text)


# --- GS probabilities against a transcription ------------------------------------------


def reference_probability(line, coeff, species, count, area, sites, mass, v, normal):
    """``SurfReactAdsorb::react`` for one reaction, from the text of the file."""
    kind, style, *w = coeff.split()
    tw, maxc, fnum = float(sites.temp), float(sites.max_cover), float(sites.fnum)
    ms_inv = fnum / area / maxc
    total = sum(count.values())
    n = 3 if style == "A" else 1
    k = float(w[0]) * (tw ** float(w[1]) * np.exp(-float(w[2]) / tw) if style == "A" else 1)
    if kind in ("AA", "DA", "LH1", "LH3", "CD"):
        cover = min(total * ms_inv, 1.0)
        power = float(w[n])
        if "kisliuk" in w:
            a, b, e = map(float, w[w.index("kisliuk") + 1 :])
            k_ads = a * tw**b * np.exp(-e / tw)
            k *= ((1 - cover) / (1 - cover + k_ads * cover)) ** power if cover < 1 else 0.0
        else:
            k *= (1 - cover) ** power
    left = line.split("-->")[0].split(" + ")
    if kind == "ER" and len(left) == 1:
        k *= max(np.ceil(maxc * area / fnum) - total, 0) * ms_inv
    if "energy" in w:
        m, q = map(float, w[w.index("energy") + 1 :])
        k *= (0.5 * mass * v @ v) ** m * (abs(v @ normal) / np.sqrt(v @ v)) ** q
    for word in left[1:]:
        name, phase = word.strip().rstrip(")").split("(")
        if phase[0] != "s":
            continue
        times = int(name[0]) if name[0].isdigit() else 1
        have = total if phase == "sc" else count[name.lstrip("0123456789")]
        ways = have if times == 1 else 0.5 * have * (have - 1)
        k *= (ways if have >= times else 0.0) * ms_inv**times
    return k


def _hits(table, n, seed, sites):
    normal = tilted(n)
    s = np.array(jax.random.randint(jax.random.key(seed), (n,), 0, 5))
    v = incoming(seed + 1, n, normal, 1500.0, table.vss.mass[s])
    element = np.arange(n) % 3
    count = np.array(jax.random.randint(jax.random.key(seed + 2), (3, 2), 0, 45))
    count[2] = [70, 60]  # over capacity (90): coverage clamped, no empty sites
    count[1, 1] = 1  # too few for 2N(s)
    return s, v, normal, element, count


def test_gs_probabilities_match_the_transcription(gs, table):
    sites = make_sites()
    n = 300
    s, v, normal, element, count = _hits(table, n, 0, sites)
    p = np.array(
        ads.gs_probabilities(gs, sites, table, s, count[element], sites.area[element], v, normal)
    )
    lines = [q for q in GS_FILE.splitlines() if q and not q.startswith("#")]
    coeffs = {(q, i): lines[i + 1] for i, q in enumerate(lines) if "-->" in q}
    active = [(q, c) for (q, _), c in coeffs.items() if "XX" not in q]
    assert [q for q, _ in active] == list(gs.formula)
    for b in range(n):
        have = dict(zip(ADSORBED, count[element[b]].tolist(), strict=True))
        args = (have, float(sites.area[element[b]]), sites, float(table.vss.mass[s[b]]))
        expected = [
            reference_probability(*active[r], NAMES, *args, np.array(v[b]), np.array(normal[b]))
            for r in gs.of_species[s[b]]
        ]
        np.testing.assert_allclose(p[b, : len(expected)], expected, rtol=1e-12)
        assert not p[b, len(expected) :].any()
    assert (p.sum(axis=1) > 1).any() and (p.sum(axis=1) < 1).any()


def test_gs_choice_matches_the_transcription(gs):
    n = 4000
    s = np.array(jax.random.randint(jax.random.key(5), (n,), 0, 5))
    width = max(len(q) for q in gs.of_species)
    columns = np.arange(width) < np.array([len(gs.of_species[q]) for q in s])[:, None]
    p = np.array(uniforms(6, n, width)) * columns * np.array(uniforms(7, n, 1))
    u = np.array(uniforms(8, n))
    expected = []
    for b in range(n):
        total, chosen = p[b].sum(), -1
        correction, start = (1 / total, 0.0) if total > 1 else (1.0, 1 - total)
        react_prob = start
        if not start > u[b]:
            for k, r in enumerate(gs.of_species[s[b]]):
                react_prob += p[b, k] * correction
                if react_prob > u[b]:
                    chosen = r
                    break
        expected.append(chosen)
    np.testing.assert_array_equal(ads.gs_react(gs, s, jnp.asarray(p), jnp.asarray(u)), expected)


def test_gs_branch_frequencies(gs, table):
    n = 200_000
    sites = make_sites()
    s, normal = jnp.full(n, O), tilted(n)
    v = jnp.broadcast_to(-700.0 * normal[0], (n, 3))
    count = jnp.broadcast_to(jnp.array([30, 25]), (n, 2))
    p = ads.gs_probabilities(gs, sites, table, s, count, jnp.full(n, 1e-6), v, normal)
    r = np.array(ads.gs_react(gs, s, p, uniforms(9, n)))
    used, none = ads.gs_branches(p[:1])
    expected = np.array([*used[0], none[0]])
    counts = [np.sum(r == k) for k in (*gs.of_species[O], -1)]
    keep = expected > 0
    assert keep.sum() >= 5
    assert stats.chisquare(np.array(counts)[keep], n * expected[keep]).pvalue > P_MIN
    assert np.array(counts)[~keep].sum() == 0


# --- scatter models ---------------------------------------------------------------------


def _cll(acc, temp, n):
    c = jnp.zeros((n, ads.N_COEFF)).at[:, 0].set(temp)
    return c.at[:, 1:5].set(jnp.asarray(acc))


@pytest.mark.parametrize("cfg", [SMOOTH, DISCRETE])
def test_cll_keeps_equilibrium(table, cfg):
    """Detailed balance: a gas in equilibrium with the wall leaves with the law it came with."""
    n, temp = 100_000, 900.0
    normal, s = tilted(n), jnp.full(n, O2)
    mass = float(table.vss.mass[O2])
    v = incoming(20, n, normal, temp, mass)
    u_int = uniforms(21, n, sfc.energy.n_uniforms_sample(table, cfg))
    internal = sfc.energy.sample_internal(table, cfg, s, temp, u_int)
    c = _cll([0.35, 0.6, 0.45, 1.0 if cfg is DISCRETE else 0.3], temp, n)
    u = uniforms(22, n, ads.n_uniforms_scatter(table, cfg))
    w, out = ads.cll_scatter(table, cfg, c, s, v, internal, normal, u)
    kt = K_BOLTZ * temp
    vn = np.array(jnp.sum(w * normal, axis=1))
    assert vn.min() > 0
    assert stats.kstest(vn, stats.rayleigh(scale=np.sqrt(kt / mass)).cdf).pvalue > P_MIN
    vt2 = np.array(jnp.sum(w * w, axis=1)) - vn**2
    assert stats.kstest(0.5 * mass * vt2 / kt, stats.expon.cdf).pvalue > P_MIN
    assert stats.kstest(np.array(out.erot) / kt, stats.expon.cdf).pvalue > P_MIN
    if cfg is SMOOTH:
        assert stats.kstest(np.array(out.evib) / kt, stats.expon.cdf).pvalue > P_MIN
        return
    level = np.array(out.vlevel[:, 0])
    x = float(table.vibtemp[O2, 0]) / temp
    p = np.exp(-x * np.arange(4)) * -np.expm1(-x)
    counts = [np.sum(level == k) for k in range(4)] + [np.sum(level > 3)]
    assert stats.chisquare(counts, n * np.array([*p, 1 - p.sum()])).pvalue > P_MIN
    np.testing.assert_allclose(out.evib, level * K_BOLTZ * x * temp, rtol=1e-12)


def test_cll_three_dimensional_internal_energy():
    """dof > 2: the update keeps Gamma(3/2), and reaches it from anything at acc = 1."""
    n, kt = 100_000, 1e-20
    e = kt * stats.gamma(1.5).ppf(np.array(uniforms(23, n)))
    for acc, start in ((0.4, e), (1.0, 5 * e)):
        out = ads._cll_energy(jnp.asarray(start), jnp.full(n, 3), acc, kt, uniforms(24, n, 4))
        assert stats.kstest(np.array(out) / kt, stats.gamma(1.5).cdf).pvalue > P_MIN


def test_cll_matches_the_transcription(table):
    """``SurfCollideCLL::cll`` line by line, in the frame of the incident velocity."""
    n, temp = 400, 350.0
    normal, s = tilted(n), jnp.arange(n) % 5
    v = incoming(25, n, normal, 2000.0, table.vss.mass[s])
    e = Internal(*(4e-21 * uniforms(26, 2, n)))
    acc_n, acc_t, acc_r, acc_v = 0.3, 0.8, 0.55, 0.2
    u = uniforms(27, n, ads.n_uniforms_scatter(table, SMOOTH))
    w, out = ads.cll_scatter(
        table, SMOOTH, _cll([acc_n, acc_t, acc_r, acc_v], temp, n), s, v, e, normal, u
    )
    t1, t2 = sfc._tangent_frame(normal, v)
    vrm = np.sqrt(2 * K_BOLTZ * temp / np.array(table.vss.mass)[np.array(s)])
    u, dot = np.array(u), np.array(jnp.sum(v * normal, axis=1))
    r_1, th_1 = np.sqrt(-acc_n * np.log(u[:, 0])), 2 * np.pi * u[:, 1]
    dn = dot / vrm * np.sqrt(1 - acc_n)
    perp = vrm * np.sqrt(r_1**2 + dn**2 + 2 * r_1 * dn * np.cos(th_1))
    r_2, th_2 = np.sqrt(-acc_t * np.log(u[:, 2])), 2 * np.pi * u[:, 3]
    tan1 = np.array(jnp.sum(v * t1, axis=1)) * np.sqrt(1 - acc_t) + vrm * r_2 * np.cos(th_2)
    tan2 = vrm * r_2 * np.sin(th_2)
    for axis, expected in ((normal, perp), (t1, tan1), (t2, tan2)):
        np.testing.assert_allclose(jnp.sum(w * axis, axis=1), expected, rtol=1e-9, atol=1e-8)
    kt = K_BOLTZ * temp
    for got, old, acc, k in ((out.erot, e.erot, acc_r, 4), (out.evib, e.evib, acc_v, 8)):
        m, r = np.sqrt(np.array(old) * (1 - acc) / kt), np.sqrt(-acc * np.log(u[:, k]))
        expected = kt * (r * r + m * m + 2 * r * m * np.cos(2 * np.pi * u[:, k + 3]))
        molecule = np.array(table.rotdof)[np.array(s)] == 2
        np.testing.assert_allclose(got, np.where(molecule, expected, 0.0), rtol=1e-9, atol=1e-32)


def test_cll_without_accommodation_is_specular(table):
    n = 500
    normal, s = tilted(n), jnp.full(n, NO)
    v = incoming(28, n, normal, 800.0, table.vss.mass[NO])
    level = jnp.tile(jnp.arange(n)[:, None] % 9, (1, table.vibtemp.shape[1])).astype(jnp.int32)
    level = level.at[:, 1:].set(0)
    e = Internal(1e-21 * uniforms(29, n), level[:, 0] * K_BOLTZ * table.vibtemp[NO, 0], level)
    u = uniforms(30, n, ads.n_uniforms_scatter(table, DISCRETE))
    w, out = ads.cll_scatter(table, DISCRETE, _cll([0.0] * 4, 300.0, n), s, v, e, normal, u)
    np.testing.assert_allclose(w, sfc.specular(v, normal), rtol=1e-9, atol=1e-8)
    np.testing.assert_allclose(out.erot, e.erot, rtol=1e-12)
    np.testing.assert_array_equal(out.vlevel, level)  # no quantum lost to round-off


def test_td_energies(table):
    """``td``: normal temperature with barrier, tangential, rotational and vibrational ones."""
    n = 100_000
    normal, s = tilted(n), jnp.full(n, N2)
    mass = float(table.vss.mass[N2])
    v = jnp.broadcast_to(-1500.0 * normal[0], (n, 3))
    e_i = 0.5 * mass * 1500.0**2 / K_BOLTZ
    c = jnp.broadcast_to(jnp.array([300.0, 250.0, 0.1, 0.2, 0.05, 40.0, 80.0, 120.0]), (n, 8))
    u = uniforms(31, n, ads.n_uniforms_scatter(table, SMOOTH))
    w, out = ads.td_scatter(table, SMOOTH, c, s, v, normal, u)
    trans = 300 + 40 + 0.1 * e_i
    vn = np.array(jnp.sum(w * normal, axis=1))
    vt2 = np.array(jnp.sum(w * w, axis=1)) - vn**2
    for energy, temp in (
        (0.5 * mass * vn**2, trans + 250),
        (0.5 * mass * vt2, trans),
        (np.array(out.erot), 300 + 80 + 0.2 * e_i),
        (np.array(out.evib), 300 + 120 + 0.05 * e_i),
    ):
        assert stats.kstest(energy / (K_BOLTZ * temp), stats.expon.cdf).pvalue > P_MIN


def test_gs_scatter_uses_the_model_of_the_reaction(gs, table):
    n = 6
    normal = tilted(n)
    s = jnp.array([NO, O2, O, O, N2, O2])
    r = jnp.array([4, 5, 0, -1, 14, 3])
    v = incoming(32, n, normal, 1000.0, table.vss.mass[s])
    e = Internal(jnp.full(n, 1e-21), jnp.full(n, 2e-21))
    wall = ads.WallModel(ads.SPECULAR, jnp.zeros(ads.N_COEFF))
    u = uniforms(33, n, 2, ads.n_uniforms_scatter(table, SMOOTH))
    i, j = ads.gs_scatter(table, SMOOTH, gs, wall, s, v, e, normal, r, u)
    assert i.species.tolist() == [O, O, -1, O, NO, O]
    assert j.species.tolist() == [N, O, -1, -1, -1, -1]
    mirror = sfc.specular(v, normal)
    # NO: O by td; then N by a cll without accommodation from O's outgoing velocity
    np.testing.assert_allclose(j.v[0], i.v[0], rtol=1e-9)
    # O2 -> 2O with "none", no reaction, and E (its cll line is ignored): the wall's own model
    for row in (1, 3, 4):
        np.testing.assert_array_equal(i.v[row], mirror[row])
    np.testing.assert_array_equal(j.v[1], mirror[1])
    assert not np.any(i.v[2]) and not np.allclose(i.v[5], mirror[5])
    assert float(j.internal.erot[1]) == 0.0 and float(i.internal.erot[4]) == 1e-21


# --- the surface state --------------------------------------------------------------------


def test_counts_lag_until_the_sync_and_never_go_negative(gs):
    coverage = ads.empty_coverage(3, 2)._replace(count=jnp.array([[1, 5], [0, 1], [4, 0]]))
    reaction = jnp.array([2, 2, 6, 6, 10, 0, -1, 0])  # DA +2 O, LH1 -1 O, ER -2 N, AA +1 O
    element = jnp.array([0, 0, 2, 2, 1, 1, 0, 2])
    on = jnp.array([1, 1, 1, 1, 1, 1, 1, 0], bool)
    after = ads.record(gs, coverage, element, reaction, on)
    np.testing.assert_array_equal(after.count, coverage.count)
    np.testing.assert_array_equal(after.delta, [[4, 0], [1, -2], [-2, 0]])
    done, invented = ads.commit(after)
    np.testing.assert_array_equal(done.count, [[5, 5], [1, 0], [2, 0]])
    np.testing.assert_array_equal(invented, [[0, 0], [0, 1], [0, 0]])
    assert not np.any(done.delta)
    sites = make_sites(area=(1e-6, 1e-6, 1e-6), sites=5.0)
    assert ads.over_capacity(sites, done.count).tolist() == [True, False, False]


def reference_ps(rx, sites, count, clock, dt, u):
    """``SurfReactAdsorb::PS_react`` for one element, from the static formula terms."""
    e_area, count, clock = float(sites.area[0]), list(count), list(clock)
    ms_inv = float(sites.fnum) / e_area / float(sites.max_cover)
    total, temp = sum(count), float(sites.temp)
    ways = {0: lambda n: 1.0, 1: float, 2: lambda n: 0.5 * n * (n - 1)}
    nu, occurs = [], []
    for r, side in enumerate(rx.reactants):
        surface = [q for q in side if q.state == "s"]
        occurs.append(all(count[q.column] >= q.count for q in surface))
        clock[r] += dt * sites.nsync if occurs[r] else 0.0
        k = float(rx.a[r]) * temp ** float(rx.b[r]) * np.exp(-float(rx.ea[r]) / temp)
        if rx.kind[r] == "SB":
            k *= (1 - total * ms_inv) ** side[0].count
        else:
            for q in surface:
                k *= ways[q.count](count[q.column] if q.consumed else total)
            k *= ms_inv ** (sum(q.count for q in surface) - 1)
        nu.append(k if occurs[r] else 0.0)
    done = []
    while True:
        due = [max(np.floor(a * b), 0) for a, b in zip(nu, clock, strict=True)]
        if sum(due) == 0:
            return done, clock
        draw, wait = u[len(done)]
        react_prob = 0.0
        for r, q in enumerate(due):
            react_prob += q / sum(due)
            if react_prob > draw:
                clock[r] += np.log(wait) / nu[r]
                done.append(r)
                break


def test_ps_loop_matches_the_transcription(ps):
    trips, dt = 160, 0.05
    lengths, react = set(), jax.jit(ads.ps_react)
    for case in range(25):
        sites = make_sites(area=(1.3e-6,), nsync=2)
        count = np.array(jax.random.randint(jax.random.key(40 + case), (1, 2), 0, 30))
        clock = 0.03 * uniforms(80 + case, 1, 5)
        u = uniforms(120 + case, trips, 1, 2)
        done, clock_ref = reference_ps(ps, sites, count[0].tolist(), np.array(clock[0]), dt,
                                       np.array(u[:, 0]))  # fmt: skip
        state = ads.Coverage(jnp.asarray(count), jnp.zeros((1, 2), int), clock)
        new, reactions, left_over = react(ps, sites, state, dt, u)
        assert reactions[:, 0].tolist() == done + [-1] * (trips - len(done))
        np.testing.assert_allclose(new.clock[0], clock_ref, rtol=1e-10, atol=1e-15)
        assert float(left_over[0]) == 0.0
        expected = ads.delta_table(ps)[done].sum(axis=0) if done else np.zeros(2)
        np.testing.assert_array_equal(new.delta[0], expected)
        lengths.add(len(done))
    assert len(lengths) > 5 and max(lengths) > 10


def test_ps_overflow_is_counted_and_happens_later(ps):
    sites = make_sites(area=(1e-6,))
    state = ads.empty_coverage(1, 2, 5)._replace(count=jnp.array([[20, 20]]))
    full, all_, zero = ads.ps_react(ps, sites, state, 0.2, uniforms(50, 200, 1, 2))
    cut, some, left = ads.ps_react(ps, sites, state, 0.2, uniforms(50, 200, 1, 2)[:4])
    assert float(zero[0]) == 0.0 and float(left[0]) > 0
    np.testing.assert_array_equal(some, all_[:4])
    rest, more, zero = ads.ps_react(ps, sites, cut, 0.0, uniforms(50, 200, 1, 2)[4:])
    np.testing.assert_array_equal(more, all_[4:])
    np.testing.assert_array_equal(rest.delta, full.delta)
    assert float(zero[0]) == 0.0


# --- coverage history against the mean field ------------------------------------------------


GAS_FILE = "O(g) --> O(s)\nAA S 0.8 1\nO(g) + O(s) --> O2(g)\nLH1 S 0.5 0\ntd 300\n"
OUT_FILE = "O(s) --> O(g)\nDS S 60.0\ntd 300\n2O(s) --> O2(g)\nLH2 S 90.0\ntd 300\n"


def _history_step(state, key, rx, table, sites, dt, hits):
    gas, ps = rx
    coverage, balance = state
    k1, k2 = jax.random.split(key)
    e = sites.area.shape[0]
    element = jnp.repeat(jnp.arange(e), hits)
    s, normal = jnp.full(e * hits, O), tilted(e * hits)
    count, area = coverage.count[element], sites.area[element]
    p = ads.gs_probabilities(gas, sites, table, s, count, area, -normal, normal)
    reaction = ads.gs_react(gas, s, p, jax.random.uniform(k1, s.shape))
    coverage = ads.record(gas, coverage, element, reaction, jnp.ones(s.shape, bool))
    u = jax.random.uniform(k2, (24, e, 2))
    coverage, events, left_over, invented = ads.sync(ps, sites, coverage, dt, u)
    atoms = jnp.array([1, 2, 0])  # O atoms leaving per PS event (last: none)
    # net O atoms absorbed: AA keeps one, LH1 returns two for one
    net = jnp.sum(reaction == 0) - jnp.sum(reaction == 1) - jnp.sum(atoms[events])
    balance = balance + net + jnp.sum(invented)
    return (coverage, balance), (coverage.count[:, 0], left_over, invented.sum())


def _mean_field(_time, theta, hits, dt, capacity):
    n = theta * capacity
    gain = hits / dt * (0.8 * (1 - theta) - 0.5 * theta)
    return (gain - 60.0 * n - 2 * 90.0 * 0.5 * n * (n - 1) / capacity) / capacity


def test_coverage_history_follows_the_mean_field(files, table):
    """Adsorption, LH1, first- and second-order desorption from a bare surface; and every
    adsorbate is accounted for."""
    rx = files(GAS_FILE), files(OUT_FILE, ads.PS_KINDS)
    elements, capacity, hits, dt, n_steps = 40, 1000, 20, 1e-4, 700
    sites = make_sites(area=(1e-6,) * elements, sites=float(capacity))
    step = partial(_history_step, rx=rx, table=table, sites=sites, dt=dt, hits=hits)
    start = (ads.empty_coverage(elements, 2, 2), jnp.array(0))
    (last, balance), (count, left_over, invented) = jax.lax.scan(
        step, start, jax.random.split(jax.random.key(60), n_steps)
    )
    assert float(left_over.max()) == 0.0 and int(invented.sum()) == 0
    assert int(balance) == int(last.count.sum())
    times = dt * np.arange(1, n_steps + 1)
    ode = integrate.solve_ivp(
        _mean_field, (0, times[-1]), [0.0], args=(hits, dt, capacity), t_eval=times, rtol=1e-9
    )
    theta = np.array(count).mean(axis=1) / capacity
    spread = np.array(count).std(axis=1).max() / capacity / np.sqrt(elements)
    assert ode.y[0, -1] > 0.3
    # the clocks hold up to about one event back: a lag of order 1 count, 1e-3 of coverage
    assert np.abs(theta - ode.y[0]).max() < 4.5 * spread + 2e-3


def test_nsync_window_overshoots_the_sites(files, table):
    """The probabilities see the last sync only: a long window fills past the capacity."""
    gas = files("O(g) --> O(s)\nAA S 1.0 1\n")
    sites = make_sites(area=(1e-6,), sites=50.0, nsync=10)
    coverage, seen = ads.empty_coverage(1, 2), []
    s, element, normal = jnp.full(8, O), jnp.zeros(8, int), tilted(8)
    for step in range(1, 31):
        p = ads.gs_probabilities(
            gas, sites, table, s, coverage.count[element], sites.area[element], -normal, normal
        )
        seen.append(float(p[0, 0]))
        reaction = ads.gs_react(gas, s, p, uniforms(300 + step, 8))
        coverage = ads.record(gas, coverage, element, reaction, jnp.ones(8, bool))
        if step % sites.nsync == 0:
            coverage, events, _, _ = ads.sync(None, sites, coverage, 1.0, None)
            assert events is None
    assert seen == [1.0] * 10 + [0.0] * 20
    assert coverage.count.tolist() == [[80, 0]]
    assert bool(ads.over_capacity(sites, coverage.count)[0])


def _desorb_step(state, key, rx, sites, dt):
    u = jax.random.uniform(key, (16, state.count.shape[0], 2))
    state, _, left_over, _ = ads.sync(rx, sites, state, dt, u)
    return state, left_over


def test_first_order_desorption_is_exponential(files):
    """Many elements from a full start: <n(t)> = n0 exp(-k t)."""
    rx = files("O(s) --> O(g)\nDS S 10.0\ntd 300\n", ads.PS_KINDS)
    elements, n0, dt, n_steps = 400, 200, 1e-3, 150
    sites = make_sites(area=(1e-6,) * elements, sites=400.0)
    state = ads.empty_coverage(elements, 2, 1)._replace(
        count=jnp.tile(jnp.array([[n0, 0]], jnp.int32), (elements, 1))
    )
    step = partial(_desorb_step, rx=rx, sites=sites, dt=dt)
    state, left_over = jax.lax.scan(step, state, jax.random.split(jax.random.key(500), n_steps))
    assert float(left_over.max()) == 0
    n = np.array(state.count[:, 0])
    expected = n0 * np.exp(-10.0 * dt * n_steps)
    # the clock starts empty, so about half an event per element is still owed
    assert n.mean() == pytest.approx(expected, abs=4 * n.std() / np.sqrt(elements) + 1.0)


# --- emission of the desorbed particles -------------------------------------------------------


def test_ps_emission(ps, table):
    """Point on the element, flight time, species and velocity of each event."""
    trips, e = 20_000, 2
    corners = jnp.array([[[0.0, 0.0], [2.0, 1.0]], [[2.0, 1.0], [2.0, 3.0]]])
    normal = jnp.array([[-1.0, 2.0, 0.0], [-1.0, 0.0, 0.0]])
    normal = normal / jnp.linalg.norm(normal, axis=1, keepdims=True)
    reaction = jnp.tile(jnp.array([0, 3, 4, -1]), trips // 4)
    reaction = jnp.stack([reaction, jnp.full(trips, 2)], axis=1)
    wall = ads.WallModel(ads.DIFFUSE, jnp.zeros(8).at[:2].set(jnp.array([700.0, 1.0])))
    u = uniforms(70, trips * e, ads.n_uniforms_emit(table, SMOOTH))
    out, x, left = ads.ps_emit(table, SMOOTH, ps, wall, reaction, corners, normal, 1e-6, u)
    s = np.array(out.species).reshape(trips, e)
    assert s[:4, 0].tolist() == [O, -1, N, -1] and (s[:, 1] == NO).all()
    x, left = np.array(x).reshape(trips, e, 2), np.array(left).reshape(trips, e)
    np.testing.assert_allclose(x[:, 0, 0], 2 * x[:, 0, 1], atol=1e-14)
    assert stats.kstest((x[:, 1, 1] - 1) / 2, stats.uniform.cdf).pvalue > P_MIN
    assert stats.kstest(left[:, 1] / 1e-6, stats.uniform.cdf).pvalue > P_MIN
    assert not left[1::4, 0].any()
    v = np.array(out.v).reshape(trips, e, 3)
    # NO by the wall's own diffuse model at 700 K; N by td at 900 K with a 300 K barrier
    for rows, s_out, temp in ((v[:, 1], NO, 700.0), (v[2::4, 0], N, 1200.0)):
        n = np.array(normal[1 if s_out == NO else 0])
        energy = 0.5 * float(table.vss.mass[s_out]) * (rows @ n) ** 2 / (K_BOLTZ * temp)
        assert (rows @ n).min() > 0
        assert stats.kstest(energy, stats.expon.cdf).pvalue > P_MIN


def test_random_point_on_a_triangle():
    n = 50_000
    corners = jnp.array([[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [0.0, 3.0, 1.0]])
    x = np.array(ads.random_point(jnp.broadcast_to(corners, (n, 3, 3)), uniforms(71, n, 2)))
    a, b = x[:, 0] / 2, x[:, 1] / 3
    assert (a >= 0).all() and (b >= 0).all() and (a + b <= 1 + 1e-12).all()
    np.testing.assert_allclose(x[:, 2], 1.0)
    # each barycentric coordinate of a uniform point has the law 1 - (1 - a)^2
    for q in (a, b, 1 - a - b):
        assert stats.kstest(q, stats.beta(1, 2).cdf).pvalue > P_MIN


# --- gradients -----------------------------------------------------------------------------------


def _directional_check(f, x, seed, h=1e-6, rel=1e-6):
    """``grad f`` against a central difference along a random relative direction, per leaf."""
    grad = jax.grad(f)(x)
    leaves, tree = jax.tree.flatten(x)
    checked = 0
    for k, (leaf, g) in enumerate(zip(leaves, jax.tree.leaves(grad), strict=True)):
        assert bool(jnp.all(jnp.isfinite(g)))
        d = leaf * jax.random.normal(jax.random.key(seed + k), leaf.shape, dtype=jnp.float64)
        up = f(jax.tree.unflatten(tree, [*leaves[:k], leaf + h * d, *leaves[k + 1 :]]))
        down = f(jax.tree.unflatten(tree, [*leaves[:k], leaf - h * d, *leaves[k + 1 :]]))
        exact = float(jnp.sum(g * d))
        assert exact == pytest.approx(float(up - down) / (2 * h), rel=rel, abs=1e-7), k
        checked += exact != 0.0
    return checked


def _gs_objective(x, table, hits, weight):
    rx, sites, count, v = x
    s, normal, element = hits
    p = ads.gs_probabilities(rx, sites, table, s, count[element], sites.area[element], v, normal)
    used, none = ads.gs_branches(p)
    return jnp.sum(used * weight[:, 1:]) + jnp.sum(none * weight[:, 0])


def test_gs_gradients(gs, table):
    """In the file constants, wall temperature, site density, area, coverage and velocity."""
    # the sites are an integer number of simulated particles only up to `ceil`, whose jump the
    # derivative replaces; ER on empty sites is therefore excluded here and checked below
    sites = make_sites()
    s, v, normal, element, count = _hits(table, 200, 80, sites)
    keep = s != N
    s, v, normal, element = s[keep], v[keep], normal[keep], element[keep]
    count = jnp.asarray(count, float).at[2].set(jnp.array([20.0, 15.0]))
    weight = uniforms(83, len(s), 1 + sfc.reaction_array(gs.of_species).shape[1])
    f = partial(_gs_objective, table=table, hits=(s, normal, element), weight=weight)
    # a b ea order kisliuk energy | area max_cover temp fnum | count | v
    assert _directional_check(f, (gs, sites, count, v), 84) == 12


def _empty_sites(max_cover, gs, sites, table, smooth):
    sites = ads.Sites(sites.area, max_cover, sites.temp, sites.fnum, sites.nsync)
    if smooth:
        n = max_cover * sites.area[0] / sites.fnum
        return 0.5 * (n - 40.0) / n
    p = ads.gs_probabilities(gs, sites, table, jnp.array([N]), jnp.array([[30.0, 10.0]]),
                             sites.area[:1], jnp.array([[0.0, 0, -1]]), jnp.array([[0.0, 0, 1]]))  # fmt: skip
    return p[0, 1]


def test_gradient_of_the_empty_sites_ignores_the_ceiling(gs, table):
    sites = make_sites()
    grad = float(jax.grad(_empty_sites)(sites.max_cover, gs, sites, table, False))
    smooth = float(jax.grad(_empty_sites)(sites.max_cover, gs, sites, table, True))
    assert grad > 0 and grad == pytest.approx(smooth, rel=1e-9)


def _ps_objective(x, weight):
    rx, sites, count = x
    return jnp.sum(ads.ps_rates(rx, sites, count) * weight)


def test_ps_rate_gradients(ps):
    sites = make_sites()
    count = jnp.array([[12.0, 7.0], [30.0, 22.0], [15.0, 40.0]])
    f = partial(_ps_objective, weight=1e-3 * uniforms(90, 3, 5))
    assert _directional_check(f, (ps, sites, count), 91) == 8


def test_ps_rate_step_of_one_adsorbate(ps):
    """The exact effect of one more O(s) on 2 O(s): n / N, not the derivative (n - 1/2) / N."""
    sites = make_sites(area=(1e-6,))
    step = ads.ps_rates(ps, sites, jnp.array([[9, 3]])) - ads.ps_rates(
        ps, sites, jnp.array([[8, 3]])
    )
    assert float(step[0, 1]) == pytest.approx(40.0 * 8 / 90, rel=1e-12)


def _scattered(c, table, code, args):
    s, v, internal, normal, u = args
    c = jnp.broadcast_to(c, (len(s), ads.N_COEFF))
    out = ads.scatter(table, SMOOTH, (code,), jnp.full(len(s), code), c, s, v, internal, normal, u)
    return 1e-3 * jnp.sum(out.v[:, 0]) + 1e20 * jnp.sum(out.internal.erot + 2 * out.internal.evib)


@pytest.mark.parametrize(
    ("code", "c"),
    [(ads.CLL, [350.0, 0.4, 0.7, 0.3, 0.6, 0, 0, 0]),
     (ads.TD, [350.0, 90.0, 0.1, 0.2, 0.3, 50.0, 60.0, 70.0])],
)  # fmt: skip
def test_scatter_gradients_are_pathwise(table, code, c):
    n = 200
    normal, s = tilted(n), jnp.arange(n) % 5
    v = incoming(95, n, normal, 900.0, table.vss.mass[s])
    internal = Internal(*(3e-21 * uniforms(96, 2, n) * (jnp.asarray(table.rotdof)[s] > 0)))
    args = (s, v, internal, normal, uniforms(97, n, ads.n_uniforms_scatter(table, SMOOTH)))
    grad = jax.grad(_scattered)(jnp.array(c), table, code, args)
    for k, value in enumerate(c):
        if value == 0.0:
            continue
        h = 1e-6 * value
        up = _scattered(jnp.array(c).at[k].add(h), table, code, args)
        down = _scattered(jnp.array(c).at[k].add(-h), table, code, args)
        assert float(grad[k]) == pytest.approx(float(up - down) / (2 * h), rel=1e-5, abs=1e-6)
