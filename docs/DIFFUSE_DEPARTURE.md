# Testing the outgoing collision source in thin cells

Completed. See the [results and follow-up group](DEPARTURE_RESULTS.md). The original submission command was

```bash
bash examples/mesh/cluster/submit_curc.sh walldepart walldepartfd
```

The two groups use separate GPU slices. The 24 adjoint jobs each run four seeds on 48 GB. The 40 forward jobs each run eight seeds on 24 GB. This is a validation experiment. The production estimator stays unchanged. The [previous decomposition](WALL_TERM_EVIDENCE.md) motivates testing the position source independently of the order jump.

| Gate | Paired adjoints | New FD seeds | Existing ladder seeds |
|---|---:|---:|---:|
| M3 diffuse Kn .2 | 64 | 192 | 128 |
| M10 diffuse Kn .5, 1000 K | 32 | 128 | 64 |

New IDs start at 1024. Each adjoint captures the nominal simulation once, runs one mapped-flight backward and compares four position sources in the same shape replay. The five controls use the same fitted transverse derivative, volume, timing, tally, score, silhouette and order. The comparison report applies direct1 to all four. The console dictionary printed by reference_gate shows the raw fitted order before this offline adjustment.

New FDs cover radius, cosine and nose at ±.05 and ±.025 with full collision volumes. The old side and sine controls test spillover. Pull examples/mesh/results/fitgate/departure and retain the previous matched folder. From the repository root run

```bash
PYTHONPATH=.:scratch/fitgate OPENBLAS_NUM_THREADS=1 python scratch/fitgate/departure_report.py
```

The report checks seed sets, signed FD reconstruction, unchanged components and stuck counts. It writes departure/comparison.csv with separate new and pooled comparisons for targeted controls. It estimates covariance on shared labels. Labels do not guarantee bitwise agreement across forward and capture runs. Read the new comparison first, then the pooled estimates for greater precision. Widths share seeds.

## What changes

The existing along-flight source uses the post-move slot's accumulated increment S. The earlier virtual wall option evaluated the tagged particle at impact but selected its field, partner population and rate from the endpoint cell. When the emission crosses a cell face, that calculation mixes two locations.

Write W for the outgoing virtual increment in the actual impact cell. A partner is chosen from all residents there since the tagged slot has left. The arrival-cell calculation E excludes the tagged slot and uses the ordinary mapped next move for the tagged post-scatter particle. At impact an inward post-scatter particle re-emits immediately. Both calculations use the same scattering keys and mapped partners. They use the existing sampled cell rate and the existing guarded fields. They do not rebuild an alternative cell population or correct for finite-particle changes to its attempt count.

For each selected hit use the following collision increment in the along-flight projection. All increments already include dt.

| Variant | Increment | Role |
|---|---|---|
| wf_weight_along | S | Baseline |
| departure_replace | S + g (W − S) | Primary candidate |
| departure | S + g (W − E) | Retain the staged slot and change only the virtual source contrast |
| departure_full | S + W − E | Test the same contrast on all eligible crossings |

For a cut cell of gas volume V, square spacing dx and extrusion thickness L, estimate mean gas depth d = V/(dx L). Set g = clip(2 σ_wall dt/d − 1, 0, 1) on positive cut volumes. σ_wall is the thermal speed per component. This ramp is a **heuristic** based on the thickness of the gas relative to one flight. It is not an exact weight for the transport equation. It uses neither the angle of the nose nor a symmetry constraint. Require a single fully diffuse hit, a cell change and at least two residents in each cell. Otherwise use S. No membership term is added. This avoids directly counting a cell change twice.

On the actual reference geometry the ramp selects eight tangent cells. It equals one at M3, ranges from .46 to .87 at hot M10 and vanishes everywhere at cold M10 and M25. Other geometries may have different activation, particularly thin corner slivers. The cluster driver restricts the experiment to the two targeted cases. The unguarded contrast is diagnostic only.

## Local checks and limitations

In a strip with reward rate A until the first cell face, outgoing speed b, incoming speed u and uniformly distributed remaining step fraction, differentiating the phase-averaged discrete kick sum gives −A/b. Order contributes A/u. A slot source samples the strip with probability min(1,d/(b dt)). On crossing, replacing that source by A restores the missing part of −(1/u+1/b)A when g=1. Tests exercise both signs, widths above and below the one-flight distance, and the exact partner exclusion rule. This argument assumes an unchanged source inside each cell and uniform phase. In DSMC the conditional phase distribution, interpolation, partner law and finite collision stages can all matter.

On eight older hot M10 captures, reweighting rays that stayed in the strip to represent crossing rays gives a radius shift of +.00370 ±.00279 for the 63% of tip crossings with at least 1/16 probability of staying. The same calculation at cold M10 gives −.00130 ±.00551. Tightening the overlap requirement to 1/4 retains 31% and gives +.00222 ±.00190 at hot M10. These are noisy diagnostics under a uniform phase assumption. They leave the closest rays untested.

One reduced local GPU seed per target (ID 512, fnum scale 32, 40 steps, final 20 tallied) gave the following changes from baseline. These short, dilute numerical samples test implementation and localization only. The physical particle weight changes, not the target molecular density.

| Case and change | Radius | Cosine | Nose | Side |
|---|---:|---:|---:|---:|
| M3 replacement | +.03693 | +.03645 | +.03646 | +.000007 |
| M3 paired contrast | −.01682 | −.01666 | −.01663 | +.000033 |
| Hot M10 replacement | +.00829 | +.00827 | +.00827 | −.000000005 |
| Hot M10 paired contrast | −.01879 | −.01872 | −.01872 | −.00000014 |

The reduced M25 control gave **exactly zero** change in all five controls for both guarded estimators. The all-crossings contrast moved radius by −.15790 and cosine by −.12355. The full M25 particle and collision buffer sizes exceeded local GPU memory. The successful smoke test used 40,000 slots and an initial 256 attempts bound at the reduced density. Neither allocation change applies to the cluster. The local hot M10 FD smoke run checked endpoint storage and restart, with a different nominal objective from the GPU. These tiny ensembles cannot test quantitative FD agreement. Saved records are in [departure_smoke](../scratch/fitgate/departure_smoke/). Run the report with `--root scratch/fitgate/departure_smoke --smoke`.

The two formulas change the expected directions in opposite ways. Their difference g(E−S) isolates a mismatch between the endpoint virtual law and the stored increment. The shift of the M3 replacement exceeds the historical full-size gap. Comparing across these durations and particle counts cannot establish overcorrection or closure. The unguarded contrast changes hot M10 side by −.00698. Preserving the guard is important.

The decision should be based on the primary candidate's signed errors on fresh data at both widths, paired shifts and single-seed dispersion. Check all five controls, especially sine and side, and verify that the baseline still reproduces the original discrepancy. A noisy baseline, contradictory shifts across widths, excess variance, or deterioration away from the nose would leave validation open. The two diagnostic arms should inform a subsequent experiment if the primary candidate fails.

## Reproduction

```bash
export PYTHONPATH=.:scratch/fitgate OPENBLAS_NUM_THREADS=1
JAX_PLATFORMS=cpu python -m pytest -q tests/test_departure.py tests/test_wall_validation_launch.py tests/test_wallfocus.py tests/test_wall_position_toys.py tests/test_wall_reference_consistency.py
python scratch/fitgate/departure_archive.py
export JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
for gate in c10_diff_M3_kn02 c10_hot_m2 c25_diff_m2; do
  python scratch/fitgate/reference_gate.py --gate "$gate" --modes mapped_flight --signed-study --transfer --order-probe --departure --smoke --seeds 512 513 --out /tmp/deptest
done
python scratch/fitgate/departure_report.py --root /tmp/deptest --smoke
```
