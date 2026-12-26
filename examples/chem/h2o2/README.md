# H2/O2 combustion for SPARTA-style TCE chemistry

Eight reacting species (H2, H, O2, O, OH, H2O, HO2, H2O2) and argon. 105 TCE lines generated from the
25 rate expressions (19 reactions) of Burke et al. (2012).

| file | role |
|---|---|
| `mechanism.dat`, `species.dat`, `burke2012_thermo.dat`, `tn_d6990.dat` | human-readable inputs: audit these |
| `build_h2o2.py` | writes `h2o2.{species,vss,vib,tce}` and prints the audit |
| `ignition.py` | 0-D constant-volume reference, validation, feasibility table, SPARTA comparison |
| `in.ignite` | SPARTA 0-D ignition box |
| `in.tube` | SPARTA preheated tube |
| `reactor.py`, `tube.py` | the same cases with `jax_dsmc.chem.rounds.collide`; comparison with SPARTA |
| `sparta_ref.py` | runs the SPARTA seeds and writes the reference JSON |
| `job.sh` | the whole verification on one GPU |

SPARTA use: `species h2o2.species ... vibfile h2o2.vib`, `collide_modify vibrate discrete`,
`fix ID vibmode`, `react tce h2o2.tce`, with the default `partial_energy yes`.

## Sources

Opened and transcribed:

- **Rates and NASA-7 thermodynamics**: M. P. Burke, M. Chaos, Y. Ju, F. L. Dryer, S. J. Klippenstein,
  "Comprehensive H2/O2 Kinetic Model for High-Pressure Combustion", Int. J. Chem. Kinet.; CHEMKIN listing on
  pp. 107-109 of the authors' revised manuscript (burke.me.columbia.edu). The original source of each rate, as
  cited there, is in the last column of `mechanism.dat`; those originals were not opened. Argon version, because
  the validation data are in argon. For nitrogen, replace the reaction 9 line and the efficiencies.
- **Lennard-Jones data, rotational collision numbers**: GRI-Mech 3.0 transport data in Cantera `data/h2o2.yaml`.
  GRI marks the HO2 transport entry with `*`; HO2 and H2O2 simply reuse the O2 values.
- **H2 and Ar VSS, diatomic vibrational temperatures**: G. A. Bird (1994), Tables A1, A3, A5 (page images checked).
- **O2 VSS, rotational and vibrational relaxation**: SPARTA `data/air.vss`, `data/air.species`.
- **H2O, HO2, H2O2 frequencies**: NIST WebBook, gas-phase values.
- **Induction times**: C. J. Jachimowski, W. M. Houghton, NASA TN D-6990 (1972), Table I.

Not verified or assumed (no published source found or opened):

- `[X]` in `species.dat`: vibrational relaxation probability 0.01 of H2, OH, H2O, HO2, H2O2, and the OH
  rotational collision number 5, are **placeholders**.
- The journal volume/page in the `mechanism.dat` header, the Neufeld et al. (1972) collision-integral
  coefficients, the dipole correction 0.2 delta^2/T* for H2O, and the atomic weights were written from memory.
- No published DSMC VSS table for H, O, OH, H2O, HO2, H2O2 was found. Their VSS values are **derived**: power-law fit
  of the Chapman-Enskog viscosity over 800-3000 K, alpha from the Schmidt number. `d` is thus a fit parameter at
  273.15 K, not the 273 K diameter. The same procedure gives H2 2.86 A / 0.649 (Bird 2.88 / 0.67), but
  Ar 3.60 / 0.651 (Bird 4.11 / 0.81) and O2 3.66 / 0.649 (SPARTA 3.96 / 0.77): Bird's values are fits near 273 K.
  O here is 2.85 A / 0.649; SPARTA's air files use 3.0 / 0.80.
- The GRI rotational number for H2 (280) is a 298 K value used as a constant.

## Conversion

- k in m3/s = A 1e-6/NA, third order m6/s = A 1e-12/NA^2; Ea in J per molecule.
- Heat of reaction = difference of **0 K** energies, H(298.15) minus the thermal enthalpy of the DSMC molecule
  (rigid rotor + harmonic modes), because SPARTA conserves translational + rotational + vibrational energy
  above the ground state. Implied D0: H2 432.2, OH 426.2, O2 494.7 kJ/mol.
- `z` = mean rotational dof of the colliding pair. With `partial_energy yes` this and z = 0 are the only
  choices for which TCE returns the input Arrhenius rate exactly; any other z rescales the
  rotational energy but not its distribution.
- Reverse rates: k_f/Kc fitted to one Arrhenius form over 800-3500 K, uniform in 1/T, least squares in ln k.

## What TCE cannot represent

1. **Falloff.** Reactions 9 and 15 (+M) use their low-pressure limits. Harmless for ignition below about 1 atm.
2. **Threshold above Ea.** SPARTA cuts at max(Ea, -heat, 0). The delivered fraction of the rate is
   Q(z+b+3/2, (cut-Ea)/kT) with Q the regularized upper incomplete gamma function. For the published Ea < 0
   lines (4, 10, 12, 13) the loss is below 1 %, so they are kept; 6a (O+O+Ar) would lose up to 38 % at 1000 K
   and is refitted. Reaction 1 (H+O2 -> O+OH) has Ea 4.5 kJ/mol below its endothermicity (up to 4.5 % loss at 1000 K);
   it is refitted with Ea = 68.5 kJ/mol, b = -0.37 (max error 6.9 % over 800-3500 K).
3. **Steep temperature exponents.** The gamma argument z+b+3/2 must be positive, and z+b+1/2 >= 0 avoids a
   singular threshold.

| line | published b | problem | used | max error, 800-3500 K |
|---|---|---|---|---|
| 8f H2O + H, O, Ar | -3.322, z = 1.5 | gamma argument < 0 | b = -2, Ea = D0 | **54 %** |
| 8f H2O + H2, O2, OH | -3.322, z = 2.5 | singular threshold | b = -3 | 7 % |
| 8r H + OH + M | reverse | too steep for z = 1 | b = -2.25 | **56 %** |
| 15f H2O2 + H, O, Ar | -2.30, z = 1.5 | singular threshold | b = -2 | 34 % |
| 15r OH + OH + M | reverse | Ea >= 0 | b = -1.92 | 21 % |
| 10r H2 + O2 -> HO2 + H | reverse | b = 2.09 curvature | b = 1.72 | 16 % |
| 5r H + H + M | reverse | z = 0, singular at E = 0 | b = -1.25 | 12 % |
| 2f, 2r O + H2 <-> H + OH | two terms | SPARTA rejects duplicate reactions | one fit, b = 2.36 / 2.31 | 20 % |
| 14f, 14r HO2 + HO2 | two terms | same | one fit | 20 % |
| 19f, 19r H2O2 + OH | two terms | same | one fit | 7-9 % |
| all others | | | | see `.tce` comments |

   No choice of z fixes 8f/8r under `partial_energy yes`: the pair has too few rotational dof. A better match needs
   the vibrational energy (`partial_energy no`), which is exact only with smooth vibration, whose heat capacity
   is wrong for H2, OH and H2O here.
4. **Clipping (P > 1).** `build_h2o2.py` prints the rate lost per pair. H2O2 + (Ar, H2O, H2O2) loses 21-78 % at all
   temperatures: its rate exceeds what the collisions above threshold can deliver without vibrational energy. HO2 and H2O2
   barely matter above ~1200 K and below ~1 atm. The recombinations H+H, H+O, H+OH lose rate through the
   boost factor (default 1000): use `react_modify rboost 10` to 100 at n >= 1e24. H+O2+M at 1e25, 1500 K:
   17 % lost at 1000, 2 % at 100, none at 10. H+H still loses about 20-40 %, as b = -1.25 diverges at E = 0.
5. **H2O2 has six modes, SPARTA allows four** (`MAXVIBMODE`). The two O-H stretches (3610, 3618 cm-1) are dropped.
6. Third-body efficiencies **are** representable: one `R` line per special third body, plus a line without a
   named third body for the rest. Dissociation needs one `D` line per partner.

## Continuum reference

`burke` = published mechanism with falloff and NASA thermodynamics; `tce` = the lines of `h2o2.tce`, including loss 2 but
not clipping. Against NASA TN D-6990 (24 shots, 948-1125 K, 1 atm, H2/O2/Ar), geometric means of model/data:

| | burke | tce |
|---|---|---|
| exponential growth rate of OH (data +-15 %) | 0.83 | 0.82 |
| induction time to [OH] = 1e-10 mol/cm3 (data +-15 %) | 1.82 | 1.85 |

The growth rate depends only on the chain reactions and is close to the data. The induction time also depends on the
initiation step and is 1.8 times too long. Faster initiation in the experiment, for example from trace impurities, is a
likely reason but was not shown. **The absolute delay is therefore not validated**, only its chain-branching part.

Stoichiometric H2/O2, no diluent. Delay tau = time of maximum dT/dt:

| T0 (K) | n (m-3) | p (atm) | tau burke (us) | tau tce (us) | collisions per particle to tau | particle-steps |
|---|---|---|---|---|---|---|
| 1000 | 1e24 | 0.14 | 523 | 517 | 457,000 | 5e11 |
| 1000 | 1e25 | 1.36 | 154 | **258** | 2,300,000 | 2.5e12 |
| 1200 | 1e24 | 0.16 | 124 | 120 | 112,000 | 1.2e11 |
| 1500 | 1e24 | 0.20 | 28.2 | 27.6 | 27,500 | 2.8e10 |
| 2000 | 1e24 | 0.27 | 5.56 | 5.55 | 6,000 | 6.0e9 |
| 2500 | 1e24 | 0.34 | 1.85 | 1.84 | 2,100 | 2.1e9 |

Particle-steps: 1e5 particles, dt = 0.2 / collision frequency, run to 2 tau. At 1000 K and 1e25 the tce lines are 70 % off:
the state is near the second explosion limit, where HO2/H2O2 chemistry matters. Do not use it.
Below 1e25, tau scales as 1/n, so lowering the density does **not** make a run cheaper; raising T0 does. At low density the
heat release, which needs three-body recombination, lags far behind branching: use half-consumption of H2 as the marker.

## SPARTA check

`spa_serial` accepts all four files (105 reactions). `in.ignite` at T0 = 2500 K, n = 1e24, stoichiometric, 20,000 particles,
dt = 0.1 ns, 40,000 steps, one seed: 35 s of run time (2.3e7 particle-steps/s).

    python ignition.py LOG 2500 1e24 1e-10

| | SPARTA | ODE (tce) | ODE, frozen vibration |
|---|---|---|---|
| time to half H2 consumption (us) | 2.214 | 2.189 | 2.138 |
| H2 / H / O2 / O / OH / H2O at 4 us, % of initial particles | 16.6 / 24.2 / 7.6 / 8.6 / 9.7 / 33.2 | 17.0 / 23.2 / 7.0 / 8.9 / 11.2 / 32.6 | 17.3 / 22.5 / 6.8 / 9.0 / 12.1 / 32.0 |
| T at 4 us (K) | 2408 (translational) | 2572 | 2720 |

After ignition SPARTA stays about 165 K below the ODE. Total energy including chemical energy is conserved to a few K per
particle; the difference is stored in vibration (1840 K per particle against 1170 K in equilibrium at the translational
temperature), and it does not decay by 4 us. Likely causes, not separated here: with `partial_energy yes` reactions deposit
energy in product vibration but reactant vibration does not promote reaction, and the vibrational relaxation
probabilities are placeholders. So compare a new DSMC code with SPARTA, not with the ODE, once heat is released.

SPARTA printed its P > 1 warning in this run, as expected from the clipping list. It also rejects duplicate reactions
(including swapped reactants or products), which is why Burke's two-term rates are merged.

## Igniting tube

Frozen shock into stoichiometric H2/O2 at 298 K, 1-D, five induction lengths, cells of one mean free path, 50 particles per
cell, dt = 0.2 / collision frequency:

| shock speed (m/s) | post-shock T (K) | induction length / mfp | cells | steps | particle-steps |
|---|---|---|---|---|---|
| 2000 | 1048 | 100,000 | 500,000 | 7.8e6 | 2e14 |
| 2400 | 1366 | 14,500 | 73,000 | 1.2e6 | 4e12 |
| 2800 | 1729 | 3,600 | 18,000 | 3e5 | 3e11 |

These ratios are the same at n2 = 1e23 and 1e24. A shock-ignited tube from room temperature is out of reach of a
laptop and marginal in 1-D on a cluster. Affordable instead: a **preheated** tube at 2000-2500 K (built closed and radical-seeded: `in.tube`).
At 2500 K, 1e24 and 1000 m/s the induction length is about 1.8 mm = 1000 mfp, so five lengths take 5000 cells and
5e4 steps, about 1.3e10 particle-steps in 1-D. Start with the 0-D box at 2500 K.

## JAX against SPARTA

`bash examples/chem/h2o2/job.sh` (laptop: `LOCAL=1`, small: `EXTRA="--outputs 2 --every 20"`).
Both codes use `rboost 100` (above), and SPARTA's collision cap starts from 10,000 K
(`docs/CHEM.md`).  Seeds of one JAX batch run side by side as separate segments of one domain
(`reactor.py`).  Cases:

| case | what | steps, dt |
|---|---|---|
| `box2500`, `box3000` | stoichiometric H2/O2, 1e24 m^-3, 20,000 particles, 64 cells | 20,000 and 10,000 of 0.2 ns |
| `box2000` (optional) | the same at 2000 K | 30,000 of 0.4 ns |
| `tube` | 0.5 mm closed tube, H2/O2/H/Ar, 2500 K left, 2000 K right (`tube.py`) | 5000 of 0.2 ns |

The `box` cells move particles in 1-D only (cell 2.5 um), SPARTA's in 3-D (4 x 4 x 4 cells).
Tvib in these comparisons is the temperature of the block's mean vibrational energy at the
block's composition, computed the same way for both codes (not SPARTA's `tvib/grid`).

In `in.tube`, `create_particles ... n 0` is needed: a count together with a region is cut down
to the region, which gave half the density.

