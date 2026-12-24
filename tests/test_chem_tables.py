"""The SPARTA file readers and derived tables (docs/CHEM.md, F0)."""

import os

import jax
import numpy as np
import pytest

from jax_dsmc.chem import sparta_files as sf
from jax_dsmc.chem.tables import build_species

DATA = os.path.join(os.path.dirname(__file__), "..", "examples", "chem", "data")
AIR = ("O2", "N2", "O", "N", "NO")


def path(name):
    return os.path.join(DATA, name)


def air(names=AIR, vss="air.vss"):
    vss = vss if os.path.isabs(str(vss)) else path(vss)
    return sf.read_species(path("air.species"), vss, names)


def test_species_and_mean_cross_pairs():
    data = air()
    t = build_species(data)
    assert t.rotdof == (2, 2, 0, 0, 2)
    assert float(t.vss.mass[1]) == 4.65e-26
    assert float(t.vss.diam[0, 1]) == pytest.approx(0.5 * (3.96e-10 + 4.07e-10))
    assert float(t.vss.omega[0, 1]) == pytest.approx(0.755)
    assert float(t.vss.mr[0, 2]) == pytest.approx(5.31e-26 * 2.65e-26 / (5.31e-26 + 2.65e-26))


def test_explicit_cross_pair_replaces_the_mean(tmp_path):
    f = tmp_path / "cross.vss"
    f.write_text(open(path("air.vss")).read() + "\nN2 O2 5e-10 0.7 300 1.2\n")
    t = build_species(air(vss=str(f)))
    assert float(t.vss.diam[0, 1]) == float(t.vss.diam[1, 0]) == 5e-10
    assert float(t.vss.tref[0, 1]) == 300.0
    assert float(t.vss.diam[0, 2]) == pytest.approx(0.5 * (3.96e-10 + 3e-10))


def test_reaction_topology_keeps_file_order():
    rx = sf.read_reactions(path("air.tce"), air())
    assert set(rx.kind) <= {"D", "E", "R"}
    assert rx.formula[0] == "O2 + N --> O + O + N"
    assert rx.products[0] == (2, 2, 3)
    assert rx.pairs[0][3] == rx.pairs[3][0]
    assert all(list(c) == sorted(c) for row in rx.pairs for c in row)
    assert rx.pair_array().shape == (5, 5, rx.max_per_pair)


def test_inactive_species_drop_reactions():
    rx = sf.read_reactions(path("air.tce"), air(("N2", "N")))
    assert rx.formula and all(
        set(f.replace("+", " ").replace("-->", " ").split()) <= {"N2", "N"} for f in rx.formula
    )


def test_most_specific_recombination(tmp_path):
    f = tmp_path / "r.tce"
    c = "\nR A 0 0 1e-45 -1 8e-19\n"
    f.write_text("O + O --> O2" + c + "O + O --> O2 atom" + c + "O + O --> O2 N2" + c)
    rx = sf.read_reactions(str(f), air())
    o = AIR.index("O")
    assert rx.recomb_of[o][o] == (0, 2, 1, 1, 0)
    assert rx.recomb_of[0][0] == (-1,) * 5
    assert sf.read_reactions(str(f), air(), recombination=False).n_reactions == 0


def test_surface_reactions():
    sr = sf.read_surface_reactions(path("air.surf"), air(("O2", "O")))
    assert [sr.formula[r] for r in sr.of_species[1]] == ["O --> O2", "O --> NULL", "O --> NULL"][
        : len(sr.of_species[1])
    ]
    assert sr.products[0] == (0, -1)


def test_shipped_surface_file_is_over_unity_for_full_air():
    """SPARTA's ``SurfReactProb::init_reactions`` rejects this set too (O sums to 1.5)."""
    with pytest.raises(ValueError, match="exceed 1"):
        sf.read_surface_reactions(path("air.surf"), air())


def test_gradient_reaches_the_primitive_diameter():
    def prefactor(data):
        return build_species(data).vss.prefactor[0, 1]

    g = jax.grad(prefactor)(air())
    d = 0.5 * (3.96e-10 + 4.07e-10)
    assert float(g.diam[0]) == pytest.approx(float(prefactor(air())) / d)
