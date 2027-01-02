# Diffuse wall return study and paper decision

Review of the January 2, 2027 pull. The current paper will retain the existing adjoint as its primary method. Shelve the successive-return correction. Assess the realized-miss silhouette estimator separately on all available diffuse cases, using one consistent formulation across cases. Keep the unfavorable results in this record.

## What changed

The [paper exporter](../../examples/paper/figures/export_validation.py) assembles the historical estimates. For Mach 3 diffuse and hot Mach 10 it pools three baseline cohorts and estimates an arrival correction on a subset. The two columns in the [live experiment](level_pair_gate.py) have a different interpretation.

* The baseline uses the actual continuation of the particle after a silhouette miss for diffuse walls (`wf_band`). A specular wall has zero silhouette jump in the grazing limit and uses `wf_weight_along`.
* The experimental `wf_surface_pair` uses that same baseline and replaces part of the fitted spatial derivative. For a continuation V and reference U the change before projection is the directly evaluated gradient of U minus the gradient of its local fit. The residual V − U still uses the particle fit. Both columns share one history and backward solve. The driver checks that the other named contributions agree.
* Comparing these two columns isolates the return correction. Comparing either column with the historical paper numbers also changes the sample and, for diffuse walls, potentially the estimator. Resolving the silhouette decision requires a separate comparison.

## How we got here

1. The [spatial response tests](../../docs/DIFFUSE_SPATIAL_RESPONSE.md) and [one-collision example](../../docs/DIFFUSE_RETURN_SLOPE.md) motivated looking at the near-wall position slope. The candidate collision-order change had the wrong spatial sign and was left out.
2. [Successive returns](../../docs/DIFFUSE_SUCCESSIVE_RETURNS.md) and [window transport](../../docs/DIFFUSE_WINDOW_TRANSPORT.md) used saved drag payoffs. Improving the last return alone did not establish accuracy over the full window. An early [nose artifact](../../docs/DIFFUSE_NOSE.md) was traced to a short exponential basis in a fitted source. This diagnosis applies to that earlier model.
3. The [analytical recurrence](../../docs/PAIR_WINDOW.md) propagates both collision partners, including both losses, with separate flight distances. The reference approximates the partner distribution within a cell, truncates the velocity representation and samples the gas near the wall. [Curved flight](../../docs/CURVED_RETURNS.md) led to a [level-set implementation](../../docs/LEVEL_PAIR.md) in 2D and 3D.
4. Conservation, impulse, flight and synthetic collision derivative checks passed. They verify components of the approximate operator. They cannot guarantee that its spatial derivative improves the fit on real histories. No FD target enters the reference at runtime. Resolution, shell sampling and interpolation choices were informed by development runs, so new seeds at a familiar condition are weaker evidence of transfer than a new flow or geometry.

## Evidence from the first five jobs

All 96 adjoint histories completed with zero recorded stuck particles. Relative error is the Euclidean norm of the mean gradient discrepancy divided by the norm of the FD gradient. Disks use five controls, spheres use expansion, stretch and bend. The columns show baseline → pair, in percent.

| Condition | Histories | .05 (.02 sphere) | .025 (.01 sphere) |
|---|---:|---:|---:|
| Hot Mach 10 diffuse | 12 | 5.67 → 2.86 | 6.68 → 3.34 |
| Mach 3 Kn .2 diffuse | 72 | 3.07 → 7.34 | 2.83 → 7.27 |
| Mach 10 Kn 10 diffuse | 4 | 1.90 → 1.45 | 1.30 → 1.21 |
| Specular sphere | 4 | 6.30 → 5.40 | 6.97 → 6.16 |
| Diffuse sphere, unmatched density | 4 | 3.22 → 11.23 | 2.66 → 11.10 |

The [historical table](../../docs/paper/figures/data/fdv_vector.tex) reports 4.1% and 2.3% at .05 for Mach 3 diffuse and hot Mach 10 respectively. For these two conditions the report combines additional departure FDs for radius, cosine mode 2 and nose only. Preserve the control-specific sample counts.

* On hot Mach 10, the measured side change was −.0274 in R/J units versus −.02674 predicted from dumps. The pair result passes all five controls at .025. The baseline radius misses by +3.62 and +3.85 SE at .05 and .025. Retaining the silhouette change alone therefore still needs justification.
* Mach 3 diffuse had no development dump. Radius moved from .8875 to .7850 against .8914 at .05. The paired change was −.1025 ± .00033 SE. The new gaps were −3.69 and −3.08 SE. The side gap improved from +1.99 to −1.03 SE at .05. More seeds would refine a reproducible displacement.
* Neither sphere had a development dump. The specular comparison uses 24 archived FDs without stuck-particle metadata. Expansion improves slightly but remains high. For the diffuse sphere, expansion moved from 4.628 to 4.103 against 4.692 while stretch moved from −2.516 to −2.385 against −2.360. The provisional comparison uses 14 accepted archived FDs at fnum .33 against adjoints at .4. Replace it with the matched .4 results when available. Translation FDs were pending.
* The common warning is excessive negative expansion correction despite improved side or stretch response. The physical cause remains open. Possible explanations include spatial reconstruction, treatment of the collision environment under displacement and reference truncation. The data do not establish which one dominates or prove parameter overfitting.

For the paper, report both widths, directional agreement, absolute discrepancies and sampling uncertainty. A two-SE pass at a noisier width cannot establish absence of bias. Do not select an estimator independently for each flow.

## Queue decision

Mapping inferred from the submitted four-lane plan and the supplied January 2 queue. Confirm the full Slurm job names before cancellation. No queue changes were made in preparing this note.

| Recommendation | IDs | Reason |
|---|---|---|
| Cancel if pending | 64228663, 64228664, 64228666 | Specular Mach 10, 3, 25. Archived mapped-flight cohorts have 16, 8, 8 histories |
| Cancel if pending | 64228667, 64228669, 64228672 | Specular Kn 10, long Mach 10, long Mach .32. Archived cohorts have 16, 16, 32 histories |
| Keep | 64228659, 64228670, 64228674, 64228675 | Diffuse Mach 25, long Mach .32, standard Mach 10 and short Mach .32 supply realized-miss baselines |
| Keep | 64228676, 64228687 | Short Mach .32 specular and its new FD ladder provide a matched control for the short diffuse case |
| Keep | 64228682, 64228684 | Standard Mach 10 and short Mach .32 diffuse FD ladders |
| Keep | 64228678, 64228679, 64228680 | Specular shift and diffuse sphere FD and shift tasks. Two diffuse jobs split FD and shift tasks across lanes |

The cancellation recommendation trades independent specular replication for compute savings. The archived estimates remain the paper's specular comparison. No separate recurrence-only job exists. Retained adjoint plans still compute both columns. The full paper_disk report expects every planned cohort and will flag canceled cases as missing. For individual checks run from the repository root with the project Python environment.

```bash
export PYTHONPATH=.:scratch/fitgate:scratch/flank JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
python - <<'PY'
from level_pair_report import check
check("c10_diff_M3_kn02", 72, paper=True)
check("c10_hot_m2", 12, paper=True)
check("c10_diff_kn10_m2", 4)
check("sphere_spec", 4, shapes_only=True)
PY
```

For the provisional diffuse sphere comparison use the accepted sphere_fd_diffuse rows in level/density_f0.33, excluding any stuck entries. The normal report deliberately requires matching density. Reopen recurrence work if a forward-derived test explains the expansion error without tuning to the failed conditions. Reserve fresh conditions for verification.

## January 2 follow-up with matched sphere FDs

This supersedes the provisional diffuse sphere comparison above. Jobs 64228678, 64228679 and 64228680 completed in 11m09s, 12m51s and 12m51s on 40 GB A100s. All 12 new records have zero stuck counts and all 56 derivatives reproduce from the saved signed endpoints. Peak recorded allocator usage was 16.4 GiB.

Run `python scratch/flank/level_pair_report.py sphere` in the environment above. With four matched diffuse seeds at fnum .4, the three-control relative errors are 2.33% → 10.78% at .02 and 4.65% → 10.96% at .01. At .02 expansion is 4.662 by FD, 4.628 with the realized-miss baseline and 4.103 with the recurrence. Baseline stretch still misses by −2.12 and −2.69 SE respectively. The matching data reinforce the decision to shelve the recurrence. Four seeds give limited precision for estimating uncertainty. The specular translation checks also completed. The older specular shape FD metadata caveat still applies.
