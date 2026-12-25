"""``rounds.collide`` against ``collide.collide``: the same decisions, values to round-off.

They are bitwise equal without fused multiply-add (``XLA_FLAGS=--xla_cpu_max_isa=AVX``); with it
the compiler rounds the two programs differently, so values are compared to 1e-9."""

import functools

import jax
import numpy as np
import pytest
import test_chem_collide as box

from jax_dsmc import sample, sort
from jax_dsmc.chem import collide, rounds
from jax_dsmc.chem.energy import ChemStatic

SMALL = rounds.Lanes(1 << 9, 1 << 9, commit=1 << 5, born=1 << 10, reactions=3, shrink=(1, 4))
CELLS, A_MAX = 40, 500
DENSE = (2e-15, 7.07e12)  # dt, fnum: dense enough for recombination


def both(cfg, t, rx, mix, per_cell, dt, fnum, lanes):
    case = box.make(t, cfg, CELLS, per_cell, 2000, A_MAX, mix, dt=dt, fnum=fnum)
    state, cstate, grid, params, static = case
    table = sort.build_table(state, grid)
    temp = sample.cell_temperature(state, table, grid, t.vss)
    out = []
    for f in (collide.collide, functools.partial(rounds.collide, lanes=lanes, stats=True)):
        run = jax.jit(functools.partial(f, static=static, cfg=cfg, capture=True))
        args = (state, table, cstate, grid, t.vss, params)
        key = jax.random.key(7)
        out.append(run(*args, cell_temp=temp, step=3, base_key=key, chem=(t, rx)))
    # as a run uses it: nothing recorded, so discarded collisions are undone from the log
    run = functools.partial(
        rounds.collide, lanes=lanes, cell_temp=temp, step=3, base_key=key, chem=(t, rx)
    )
    plain = jax.jit(functools.partial(run, static=static, cfg=cfg))(*args)
    stats = {k: int(out[1][2].chem.pop(k)) for k in ("passes", "rounds", "waves")}
    for a, b in zip(out[0], plain, strict=False):
        assert_same(a, b)
    assert float(out[0][2].decision_checksum) == float(plain[2].decision_checksum)
    return (*out, stats)


def assert_same(a, b, mask=None):
    for pair in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        x, y = (np.asarray(z) if mask is None else np.asarray(z)[mask] for z in pair)
        if x.dtype.kind == "f":
            scale = np.max(np.abs(x[np.isfinite(x)]), initial=0.0)
            np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-9 * scale)
        else:
            assert np.array_equal(x, y)


def compare(scan, wide):
    state, cstate, diag, pairs, sigma = scan
    assert_same(state, wide[0])
    assert_same(cstate, wide[1])
    assert_same(diag, wide[2])
    assert float(diag.decision_checksum) == float(wide[2].decision_checksum)
    assert np.array_equal(sigma, wide[4])
    new = wide[3]
    used = np.asarray(pairs.pi) < state.v.shape[0]
    assert np.array_equal(used, np.asarray(new.pi) < state.v.shape[0])
    always = ("pi", "pj", "pk", "accept", "reaction", "total", "count", "third")
    for f in (*always, "vi", "vj", "int_i", "int_j"):
        assert_same(getattr(pairs, f), getattr(new, f), used)
    hit = used & np.asarray(pairs.accept)
    for f in ("vi_post", "vj_post", "int_i_post", "int_j_post"):
        assert_same(getattr(pairs, f), getattr(new, f), hit)
    three = hit & (np.asarray(pairs.pk) < state.v.shape[0])
    for f in ("species", "species_post", "vk_post", "int_k_post"):
        assert_same(getattr(pairs, f), getattr(new, f), three)


@pytest.mark.parametrize("lanes", [rounds.DEFAULT_LANES, SMALL], ids=["default", "small"])
@pytest.mark.parametrize("vibrate", ["no", "discrete"])
def test_many_reactions(tmp_path, vibrate, lanes):
    """Dissociation, exchange and recombination, several per cell; small lanes defer work."""
    t, rx = box.tables(tmp_path, scale=30.0)
    cfg = ChemStatic(vibrate=vibrate, recomb_boost=1.0, spare_rows=40)
    scan, wide, stats = both(cfg, t, rx, [0.2] * 5, 100, *DENSE, lanes)
    done = np.asarray(scan[2].chem["reactions"])
    kind = np.array(rx.kind)
    done = {k: int(done[kind == k].sum()) for k in "DER"}
    assert min(done.values()) >= 50, done
    assert stats["passes"] > 2
    compare(scan, wide)


def test_full_lists_and_no_free_rows(tmp_path):
    t, rx = box.tables(tmp_path, scale=30.0)
    cfg = ChemStatic(vibrate="discrete", recomb_boost=1.0, spare_rows=1)
    scan, wide, _ = both(cfg, t, rx, [0.4, 0.3, 0.1, 0.1, 0.1], 100, *DENSE, SMALL)
    assert int(scan[2].chem["list_overflow"]) > 0
    compare(scan, wide)


def test_inert_gas(tmp_path):
    t, _ = box.tables(tmp_path)
    cfg = ChemStatic(vibrate="discrete")
    scan, wide, stats = both(cfg, t, None, [0.4, 0.3, 0.1, 0.1, 0.1], 100, *DENSE, SMALL)
    assert int(scan[2].chem["collisions"]) > 1000
    assert stats["rounds"] < int(scan[2].max_attempts)
    compare(scan, wide)
