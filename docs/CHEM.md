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
`max_level`, `spare_rows`.

## File ownership while the parts are built in parallel

| Part | Files | Branch |
|---|---|---|
| F0/F1 plumbing, inert mixtures, inflow | every existing file under `jax_dsmc/`, `tests/test_chem_mixture.py`, `tests/test_chem_gate.py` | `chem/mixture` |
| F2 internal energy | `chem/energy.py`, `tests/test_chem_energy.py` | `chem/energy` |
| F3 gas chemistry | `chem/tce.py`, `chem/collide.py`, `tests/test_chem_tce.py`, `tests/test_chem_collide.py` | `chem/gas` |
| F5/F5b/F6 surfaces | `chem/surface.py`, `chem/adsorb.py`, `tests/test_chem_surface.py`, `tests/test_chem_adsorb.py` | `chem/surface` |
| SPARTA and Bird references | `examples/chem/sparta/`, `examples/chem/reference/` | `chem/reference` |
| F4b H2/O2 mechanism | `examples/chem/h2o2/` | `chem/h2o2` |
| Adjoint derivation | `docs/math/chem_adjoint.tex` | `chem/math` |

`chem/tables.py`, `chem/sparta_files.py` and this file are shared: propose changes to the lead.

## Findings

- The shipped `air.surf` gives O a total probability of 1.5 when O, N, O2, N2 and NO are all present;
  SPARTA rejects that and so does the reader. The 5-species circle needs its own surface file.
- `react_qk.cpp` and `react_tce_qk.cpp` appear to accept exchange levels with probability `1 - p`:
  do not use SPARTA's QK as a reference.
