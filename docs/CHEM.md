# JAX-DSMC-chem: scope, interfaces, status

Multispecies flow, internal energy, gas chemistry and surface chemistry, forward and adjoint.
The full approved plan is outside the repository
(`~/.claude/plans/pure-cuddling-salamander-of-1121daea-9d06-42a2-85c1-764109b9379d.md`); this file
holds what code must agree on. Project rules are in `HANDOFF.md` and `PLAN.md`.

## Rules

- `chem=None` is main's code path: forward and gradient bitwise equal to main on fixed seeds.
- SPARTA's algorithms and defaults are the reference. Deviations are static options, off by default.
- Kernels are pure and batched: draws come in as uniforms, one batched draw per stage, never inside
  the slot scan. No Python branch on a traced value. No nested functions (use `functools.partial`).
- Energies in J, SI throughout, f64. Overflow is counted, never silent.
- Physics kernels (`energy`, `tce`, `surface`) are shared by forward and adjoint: every probability
  is returned by a function that JAX can differentiate, not only a sampled decision.

## Particle state

`ParticleState` gains optional fields, `None` when unused:

| Field | Shape | Meaning |
|---|---|---|
| `erot` | `f64[N]` | rotational energy |
| `evib` | `f64[N]` | total vibrational energy |
| `vlevel` | `i32[N, M]` | vibrational levels, discrete style only; `evib` is always their energy |

`species` is `i32[N]` and is an index into `SpeciesTable`. A revived slot must set all of them.

## Kernel interfaces

`B` is any batch shape; `isp`, `jsp`, `ksp` are `i32[B]`; `t` is a `SpeciesTable`, `rx` a
`ReactionData`, `cfg` a frozen static dataclass `ChemStatic`.

| Module | Function | Returns |
|---|---|---|
| `energy` | `exchange(t, cfg, isp, jsp, etrans, int_i, int_j, u)` | `etrans', int_i', int_j'` (LB, no reaction) |
| `energy` | `exchange_probabilities(...)` | the rotational/vibrational exchange probabilities |
| `energy` | `dispose(t, cfg, isp, jsp, ksp, etotal, u)` | `etrans', int_i', int_j', int_k'` after a reaction |
| `energy` | `sample_internal(t, cfg, s, temp, u)` | equilibrium internal energy at `temp` |
| `tce` | `probabilities(t, rx, cfg, isp, jsp, etrans, int_i, int_j, third, n_third)` | `f64[B, L]`, `L = rx.max_per_pair`, in file order |
| `tce` | `choose(p, u, cfg)` | `i32[B]`: column of the pair's list, `-1` for none |
| `collide` | `scatter_two`, `scatter_three` | post-collision velocities for given `etrans'` |
| `collide` | `collide(...)` | the reacting NTC step with dynamic cell membership |
| `surface` | `react(sr, s, u)`, `reemit(...)` | reaction id; product species, velocities, internal energies |

`int_x` is the pytree `Internal(erot, evib, vlevel)` defined in `energy.py`.
`ChemStatic` (in `energy.py`): `rotate = "smooth" | "no"`, `vibrate = "no" | "smooth" | "discrete"`,
`relax = "constant" | "variable"`, `partial_energy = True`, `recomb_boost = 1000.0`,
`dissociation_scatter = "sparta" | "two_stage"`, `channel_choice = "sparta" | "normalised"`,
`cap_margin`, `spare_rows`.

## Wall interface (F5, F5b, F6)

The forward with chemistry moves particles in its own module, `chem/track.py`, so main's tracker
(`wall_adjoint.py`) is untouched. It reuses `mesh.geometry.first_hit`, `surface_normal`, box faces
from `boundary.py`, and works on packed static lanes; what does not fit is counted and fails
`require_valid`, never dropped silently. `simulate.run(move_fn=None, ...)` selects it, like
`collide_fn`; `None` is today's path, bitwise.

```
class Hits(NamedTuple):      # one row per lane, B rows; rows with on=False are ignored
    on; element; species; v; internal; normal; x; remaining; slot; u   # u: f64[B, model.n_uniforms]

class HitResult(NamedTuple):
    out_i: Outgoing          # species -1: the particle is gone
    out_j: Outgoing          # species -1: none; else a new particle at Hits.x, flying `remaining`
    heat: f64[B]             # reaction energy, for the tally
    hold: bool[B] | None     # sticking wall: I stays on `element`

class Births(NamedTuple):    # particles a surface releases after the collisions
    out: Outgoing; x; left; element; normal    # each flies `left` seconds in the next move

class WallModel:             # frozen static dataclass; subclasses in chem/walls.py, chem/adsorb_wall.py
    n_uniforms: int
    start(params, n_elements) -> wstate                             # a pytree, () if none
    hit(params, wstate, hits) -> (wstate, HitResult)                # may run several times a step
    finish(params, wstate, step, key) -> (wstate, Births | None)    # after collisions
```

`wstate` and the per-element `HitTally` are carried by the step scan. `hit` must add to `wstate`
only through sums over `on` rows (order must not matter). New particles take dead slots in
(pass, lane) order; a refused one is counted.

Surface ids: box faces `0..2D-1`, then mesh element `e` as `2D + e`. A model that holds particles sets
`holds = True` and provides `release(params, species, available, u)` and `emit(params, wstate, hits)`.
The scan carries `WallCarry(model, left, held)`. The docstring of `chem/track.py` is the reference.
`simulate.run(move_fn=, move_params=, move_state=)` returns
`((state, cstate, wall_carry), (out, diag, tally))`.

## File ownership while the parts are built in parallel

All parts share this one worktree. Edit only your own files. **No git writes** (commit, add,
branch, stash, checkout, worktree): the user runs those. Propose changes to other files (and to
this one, `chem/tables.py`, `chem/sparta_files.py`, `examples/chem/bench/groups.py`) to the lead.

| Part | Files |
|---|---|
| Walls (F5, F5b) | `chem/track.py`, `chem/walls.py`, `chem/surface.py`, `simulate.py` (hook only), `examples/chem/circle.py`, `tests/test_chem_track.py`, `tests/test_chem_surface.py` |
| Adsorbing wall (F6) | `chem/adsorb_wall.py`, `chem/adsorb.py`, `examples/chem/adsorb_case.py`, `tests/test_chem_adsorb.py`, `tests/test_chem_adsorb_wall.py` |
| H2/O2 (F4b) | `examples/chem/h2o2/` |
| Remaining gas gates (F1-F4a) | `examples/chem/gas_gates.py`, `examples/chem/gas_boxes.py`, `examples/chem/mixture.py`, `examples/chem/reference/`, `examples/chem/sparta/`, `tests/test_chem_gates.py`; fixes in `chem/energy.py`, `chem/tce.py`, `chem/collide.py`, `chem/rounds.py` |

## Findings

- The shipped `air.surf` gives O a total probability above 1 (1.25 with O2 and O, 1.5 with all of
  O, N, O2, N2, NO); SPARTA rejects that and so does the reader. The circle needs its own file.
- `react_qk.cpp` and `react_tce_qk.cpp` appear to accept exchange levels with probability `1 - p`:
  do not use SPARTA's QK as a reference.
- **SPARTA's starting collision cap biases short transients.** `vremax` starts everywhere from the
  temperature of the mixture given to `collide` (`all`: 273 K). In the cold end of the shock tube
  there are too few attempts for it to catch up, so fast particles cross without colliding: 790 K
  at the end wall instead of 455 K. `decks/in.shock_tube` now sets `mixture all temp 40000`. Our
  collision step floors the cap by a bound at the cell temperature. Set the cap in any new
  transient deck.

- **SPARTA's relaxation numbers are not the relaxation rate.** Rotation relaxes 1.024 times faster
  than 1/Z (omega 0.74), cold N2 vibration (smooth) 2 to 8 times faster than Landau-Teller at 12 to 3 kK.
  Our kernels use the same formulas; the ensemble check through the collision step is being built. Theory and numbers: `examples/chem/sparta/README.md`, `theory.py`.
- **Attempt counts:** SPARTA carries the fractional attempt over to the next step (`remain yes`);
  ours rounds it at random. Same mean.
- `surf_react adsorb` reports no reaction heat (`reaction_coeff` returns 0 in SPARTA too), so `echem`
  is zero there.

- `create_particles ... n N region R` places only the part of `N` that falls inside `R`: use `n 0`
  (the density and `fnum` then set the number).

- A particle desorbed by `surf_react adsorb` flies a whole `dt` in the next step in SPARTA (it draws
  `dt U`, then overwrites it), and is left out of `compute surf`. Ours does both by default; a wall
  model leaves births out of the tally by giving them `Births.element = n_elements`.

## Status of the forward gates

| Gate | Result |
|---|---|
| F1 slabs | Ar viscosity, Ar and Ar-He conductivity agree (8 seeds); Ar-He viscosity was +2.3 s.e. at 8 seeds, -0.3 s.e. with 16 new seeds, +0.9 s.e. with all 24. Diffusion not measured |
| F3 N2/N reactor, 12 seeds | agrees at all 11 times |
| F4a reacting tube, 64 seeds vs 96 of SPARTA | all profiles pass; 19 reaction counts agree (chi-square 15). Open: the coldest tenth of the tube is 4.5 % cooler than SPARTA (2.6 s.e. on the block mean, worst of ten blocks); not SPARTA's starting cap |
| F4a inert tube, 16 seeds | all pass |

Laptop results of 2026-12-25, to be settled by the `chemfwd` cluster job (`examples/chem/bench/groups.py`):

| Part | So far | Open |
|---|---|---|
| F1 diffusion | driver only | everything |
| F3 rates, air 20 kK partial, 8 seeds | 18 of 20 pass, N2+O -1.1 % (2.5 s.e.) | other temperatures, recombination |
| F2 CO2 levels, 8 seeds | temperatures 7 of 7; levels 22 pass, 8 fail (up to 4.9 s.e., 0.8 %) | the failures are unexplained |
| Inflow, 16 seeds | fluxes and energies 6 of 6; tube profiles 9 of 11 (u, t_vib off 0.4 %) | O2+N dissociation -7 % (2.6 s.e.) |
| F4a cold end of the tube | no cause found by reading | pre-registered test, 256 new seeds per code |
| F4b H2/O2 | ran to 0.2 us only; main reaction counts agree | ignition; Ar total (1.0 +- 0.65 %) |
| F5 circle, both chemistries, 1 seed | drag +0.04 %, heat +0.06 % | 16 seeds, the other three cases |
| F5b sticking wall | balances exact, population within a loose limit | 16 seeds |
| F6 adsorb, 16 seeds | coverage cases 40 of 41 each | `beam_ps` 18 of 22; `beam_gs`, `circle_gs_ps` need seeds |

`cap_margin` 1.2 can be exceeded in hot dense cells, which fails the run; the new cases use 1.6.

## Speed

`chem/rounds.py` replaces the scan over attempts (`chem/collide.py`, kept as the reference; same
draws, same decisions, `tests/test_chem_rounds.py`). The collision cap now comes from the cell's
own particle speeds times `cap_margin` (1.2): fewer attempts than SPARTA, but a noisier accept/reject
score, so raise it for gradient runs if needed. Vibrational levels are drawn in closed form
(`chem/levels.py`), without a highest level.

Laptop, whole 500-step tube per seed, compilation (about 45 s, once per process) excluded:

| Tube | SPARTA, 1 core | JAX, RTX 3050 Ti | Ratio | JAX before |
|---|---|---|---|---|
| reacting | 4.6 s | 11.2 s | 2.4 | 410 s |
| inert | 3.5 s | 5.5 s | 1.6 | 130 s |

The GPU time is launches and loop tests, not particles: lane sizes from 2^15 to 2^16 and more
fixed-point iterations per loop test change nothing.

Trace of steps 250-300 on the laptop (`examples/chem/bench/profile_gpu.py trace`):

| Tube | ms/step | GPU busy | GPU idle | Kernels + copies per step |
|---|---|---|---|---|
| reacting | 21.0 | 6.9 | 14.1 | 1137 + 299 |
| inert | 10.4 | 3.1 | 7.3 | 488 + 122 |

Two thirds of a step is launch overhead, so fewer launches is what helps here. The A100 job is the
`chemprof` group (`examples/chem/bench/groups.py`): traces, times at 1-64 times the tube length,
lane sizes, and SPARTA Kokkos on the same steps, one line per GPU of a node.

### A100 (Perlmutter job 63843330, 2026-12-24, before the fixes below)

ms/step averaged over the 500 steps, one 40 GB A100, tube lengthened 1-64 times:

| Length (particles) | inert JAX | inert SPARTA Kokkos | Ratio | reacting JAX |
|---|---|---|---|---|
| 1 (0.11 M) | 2.16 | 1.82 | 1.19 | 5.37 |
| 4 (0.44 M) | 3.09 | 2.23 | 1.39 | 9.18 |
| 16 (1.8 M) | 5.43 | 2.94 | 1.85 | 19.3 |
| 64 (7.0 M) | 15.6 | 5.82 | 2.68 | 54.7 |

SPARTA's reacting runs aborted at the start (no `react/retry yes`; the error text was not kept), so
there is no reacting ratio yet. Other lane sizes change the time by at most 8 %.

Fixes made from the traces, none of which changes a decision:
- `collision_cap` took 4.7 of the 17.7 busy ms (reacting, length 16): all dead slots updated one
  address. They are now dropped, and the maximum is an integer one on the bits.
- The diagnostic sums of `_reaction_step` had the whole energy disposal fused into them (1.4 ms).
- The dense event table is carried only with `capture`; the checksum is summed as it goes, in
  integers, so it no longer depends on the order of the sum.
- No second copy of the particle arrays: a reaction's discarded collisions are undone from the
  values each one logged before it. The reactions run at the start of the next pass, because a
  `lax.cond` around them copied the arrays too.
- One wide log write per batch of collisions instead of ten; none in an inert gas.
- The certainty loop returns its last test instead of repeating it.

Reacting tube, 16 times the length, laptop (steps 250-300, same collisions):

| Version | ms/step | GPU busy | Kernels | Copies | Copy ms |
|---|---|---|---|---|---|
| before the fixes | 101.6 | 82.0 | 1903 | 427 | 16.8 |
| cap, event table, sums | 91.3 | 75.2 | 1909 | 418 | 13.8 |
| all | 86.5 | 65.5 | 1604 | 366 | 3.1 |

### A100 after the fixes (job 63859056, 2026-12-24)

ms/step averaged over the 500 steps; SPARTA Kokkos: median of 3 seeds, `react/retry yes` when reacting
(without it those runs aborted; its cost to SPARTA is not measured).

| Length | Inert JAX (before) | SPARTA | Ratio | Reacting JAX (before) | SPARTA | Ratio |
|---|---|---|---|---|---|---|
| 1 | 1.76 (2.17) | 1.83 | 0.96 | 4.30 (5.37) | 5.14 | 0.84 |
| 4 | 2.25 (3.10) | 2.25 | 1.00 | 6.29 (9.20) | 5.85 | 1.08 |
| 16 | 4.11 (5.46) | 2.92 | 1.41 | 11.01 (19.28) | 8.29 | 1.33 |
| 64 | 11.61 (15.61) | 5.81 | 2.00 | 28.92 (54.72) | 21.44 | 1.35 |

Reacting trace at length 16: busy 17.7 -> 9.7 ms, `collision_cap` 4.7 -> 0.3, `_reaction_step`
2.0 -> 0.7, copies 2.6 -> 1.0, launches (kernels) 1754 -> 1462.
