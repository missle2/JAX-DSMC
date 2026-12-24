# SPARTA reference suite for JAX-DSMC-chem

SPARTA runs that the multispecies and reacting forward is compared with, and their comparison with
theory. Plan and interfaces: `docs/CHEM.md`. Textbook values: `../reference/bird.py`.

| File | Content |
|---|---|
| `decks/in.*` | parameterised inputs; the variables are listed at the top of each |
| `data/` | copies of SPARTA's example data, plus the files below |
| `cases.py` | the cases: variables, seeds, derived quantities, theory |
| `run.py` | runs N seeds, writes `results/<case>.json` (means, standard errors, deck, commit, settings) |
| `theory.py` | what SPARTA's own algorithm should give, by quadrature or an independent simulation |
| `../reference/compare.py` | applies the plan's pass criteria to a JAX result and a stored table |
| `../reference/heatbath_qk.json` | dsmcFoam+ 5-species heat bath (QK model): trend only |

Written here rather than copied: `arhe.*` (Bird's Tables A1, A3, A4), `air_circle.surf` (the shipped
`air.surf` exceeds probability 1), `air.qk`, `n2_maxwell.vss` (n2.vss with omega = 1).

    python run.py --list
    python run.py relax_const --show          # stored result beside theory
    RUN_LOCKED= /path/run_locked.sh cpu python run.py circle_both

```python
from compare import compare, format_report, load_table
ref = load_table("examples/chem/sparta/results/circle_both.json")   # "derived" section
kinds = {"drag": "drag", "heat": "heat_flux"}
print(format_report(compare({"drag": samples}, {"drag": ref["drag"]}, kinds)))
```

## Definitions to match in a JAX run

- Seeds are 12345 + 1000 i. Standard errors are over seeds.
- **Sampling point.** SPARTA samples after the collision step. A bulk flux sampled there misses half a
  step of streaming: `p dt/2` of the viscosity, 6 % at these time steps. Compare like with like, or use
  the wall flux, which is what `viscosity` and `conductivity` are.
- `chem_rates` counts reactions without performing them; k is defined by events = k n_a n_b, for like
  pairs too.
- The theory column of `chem_rates` is the integral of the probability SPARTA samples, clipping
  included. `over_arrhenius:` entries give the ratio to the input rate.
- Circle: drag in N and heat in W per metre of span, over 2000 steps after 1000. In the reaction
  counts `O --> O2` and `O --> NULL` are separate events, two per molecule formed.
- Profiles in `grid` are block means: 5 cells (slab, tube), 10 (diffusion), 10 x 10 blocks (circle).

## Results against theory

SPARTA commit `af66be39`, `spa_serial`. All numbers are in `results/`; `run.py CASE --show` prints them.
The binary first reproduced `examples/chem/log.11Sep23.mpi_1.chem` exactly.

| Case | Seeds | SPARTA | Theory | Measured (Bird) |
|---|---|---|---|---|
| Pair rates, 1 group, 20 or 2 per cell | 16 | 15 pairs, all within 1.7 s.e. of eq. 4.78 | 1 | |
| Pair rates, 5 groups, `remain no` | 16 | NO-NO 0.996 ± 0.008 | 1 | |
| Pair rates, 5 groups, `remain yes` | 16 | NO-NO 0.924 ± 0.004 (start-up loss) | 1 | |
| Viscosity 293 K, Ar (1e-5 Pa s) | 8 | 2.220 ± 0.009 | 2.240 | 2.2275 |
| 19.9 % He | 8 | 2.241 ± 0.024 | 2.257 | 2.2707 |
| 37.1 % He | 8 | 2.288 ± 0.012 | 2.266 | 2.3095 |
| 63.4 % He | 8 | 2.256 ± 0.011 | 2.252 | 2.3161 |
| He | 8 | 1.963 ± 0.010 | 1.956 | 1.9604 |
| Viscosity 273 K, N2 / air / N2+N | 8 | 1.701 / 1.747 / 1.952, ± 0.009 | 1.697 / 1.751 / 1.947 | N2 1.656 |
| Conductivity 273 K, Ar (W/m K) | 8 | 0.01644 ± 0.00004 | 0.01652 | 0.0164 |
| N2 | 8 | 0.02571 ± 0.00005 | none | 0.0240 |
| Diffusion at STP, Ar self (1e-5 m²/s) | 8 | 1.561 ± 0.005 | 1.579 | 1.57 |
| Ar-He | 8 | 6.370 ± 0.021 | 6.369 | 6.41 |
| Rotation, Z x rate, omega 0.74 | 16 | 1.0271 ± 0.0019 | 1.0243 | |
| omega 1 | 16 | 0.9587 ± 0.0014 | 0.9600 | |
| Cold N2 vibration over Landau-Teller, smooth, 3 / 6 / 12 kK | 8 / 16 / 16 | 7.76 ± 0.16 / 3.55 ± 0.03 / 1.96 ± 0.02 | 7.79 / 3.59 / 1.97 | |
| discrete | 8 / 16 / 16 | 12.61 ± 0.29 / 4.35 ± 0.03 / 2.18 ± 0.02 | 12.30 / 4.41 / 2.17 | |
| CO2 at 8705 K over equilibrium: T_tr, T_rot, T_vib | 8 | 0.9989, 0.9987, 1.0011, each ± 0.0008 or less | 1 | |

Reaction rates over Arrhenius (`chem_rates_*`, 8 to 10 seeds; theory is the integral of the clipped P):

| Reaction | T (K) | partial_energy | SPARTA | Theory |
|---|---|---|---|---|
| N2+N2 -> N+N+N2 | 10000 | yes | 0.504 ± 0.006 | 0.509 |
| | 10000 | no | 1.454 ± 0.008 | 1.435 |
| | 20000 | yes | 0.811 ± 0.004 | 0.813 |
| NO+O -> N+O+O | 5000 | yes | 0.165 ± 0.004 | 0.172 |
| | 20000 | yes | 0.0332 ± 0.0001 | 0.0332 |
| O2+N -> O+O+N | 20000 | yes | 0.770 ± 0.001 | 0.773 |

Things to know:

- **`air.tce` does not give its Arrhenius rates in SPARTA.** Two causes: with partial energy the
  rotational energy of two molecules is too narrowly distributed, and P > 1 is clipped (NO + atom
  dissociation loses 97 % at 20000 K). SPARTA warns once: "TCE reaction probability exceeded 1.0".
- **`react qk` samples exchange levels with the inverted test.** Reaction probability per collision at
  20000 K: N2+O 0.1321 ± 0.0006 and NO+O 0.2814 ± 0.0006; the code as written predicts 0.134 and 0.286,
  a correct test 0.057 and 0.162. Both halved because it reacts only when the molecule is drawn first.
- **Collision groups start slowly.** `remain yes` loses about half an attempt per cell and pair at the
  start; `collide vss species` takes its first vremax from the mixture `species` (273 K unless set).
- **N2 conductivity is 7 % above experiment** because `air.vss` has alpha = 1.6 for N2, which speeds up
  the diffusion of rotational energy.
- The shipped `adsorb` decks for pure `ps` only ever fire `C(b) --> C(g)`: a weak test of that model.
