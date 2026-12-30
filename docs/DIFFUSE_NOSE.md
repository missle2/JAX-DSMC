# The induced Kn 10 nose error

The [full-window recurrence](DIFFUSE_WINDOW_TRANSPORT.md) uses a smooth estimate of the two-particle collision increment C. The new nose shift comes from the shortest radial basis function in that estimate. The strongest evidence points to the fit spreading a cell-to-cell jump into the spatial derivative inside a cell.

## Locate the term

The outgoing source used angular and velocity functions multiplied by 1, d, exp(−d/0.1) and exp(−d/0.025), with d the distance to the disk in metres. The derivative of the last factor is −40 times its value per metre. Diffuse re-emissions begin close to d = 0. The transport projection removes the derivative parallel to the flight but leaves part of the radial derivative for oblique velocities. At the upstream nose the wall displacement has a large normal component. A thin artificial layer therefore has a direct route into the shape gradient.

Linear decomposition of the reflection-averaged reference on the same four Kn 10 histories gives the following changes in the nose gradient in R/J units. Each contribution is the restored derivative minus the derivative estimated by the local weighted fit, after projection and contraction with the saved displacement.

| Contribution | Change | Across-history SE |
|---|---:|---:|
| 25 mm exponential | −.01970 | .00347 |
| 100 mm exponential | +.00093 | .00041 |
| Constant and linear | +.00135 | .00008 |
| Strip continuation | +.00076 | .00055 |
| Total | −.01666 | .00331 |

The first three contributions reproduce the measured source correction history by history. The short radial term alone is larger than the net error introduced by the reference. The continuation and partner accounting are unchanged in the correction.

## Compare with particle motion

Select hits with outward normal x component below −.85 during the active drag window. Follow each slot for 1, 4 or 8 moves, retaining endpoints matching the ballistic position and velocity. Split those paths by whether the endpoint lies in the starting 0.5 m cell. Compare the observed change in node_coll to the fitted change over the same displacement at fixed starting time and velocity. The source is divided by the impulse-to-velocity scale. Time evolution, sampling noise and selection for uninterrupted flights remain in the observed changes. This is a diagnostic along a ray, not a direct measurement of the perpendicular derivative.

| Kn 10 flight | Observed mean change | Original fit | Restricted fit |
|---|---:|---:|---:|
| 1 move, same cell | −.0016 ± .0031 | −.0666 | −.0203 |
| 1 move, crossed | −.9127 ± .0582 | −.1464 | −.0444 |
| 4 moves, same cell | −.0022 ± .0054 | −.1524 | −.0599 |
| 4 moves, crossed | −.8334 ± .0544 | −.3362 | −.1360 |
| 8 moves, same cell | −.0103 ± .0015 | −.1823 | −.0889 |
| 8 moves, crossed | −.6971 ± .0420 | −.3945 | −.2007 |

The forward collision sampler uses the particle's cell to choose the partner population and rate. As distance from the curved wall changes, the mixture of cells represented in the regression changes. A fit without cell identity can interpret this as a wall-normal slope. The restricted fit reduces that spurious slope but also underestimates jumps across cells. It is a partial remedy. A model that separates cell-specific levels and smooth within-cell variation could improve both. The replay leaves the solver's separate collision-order term untouched.

[The synthetic check](../scratch/flank/nose_cells.py) assigns each outgoing node its cell's steady mean measured C. The true within-cell derivative is then exactly zero. On Kn 10 nose hit displacements the original radial fit produces −.0945 ± .0058 within one cell, while the restricted fit produces −.0293 ± .0014. Across faces the synthetic mean is −1.2985. This establishes that the geometry and cell means alone can generate the false slope without any microscopic dependence on distance. It does not establish that all real variation has this origin.

## Correction and controls

Refit the entire collision source without exp(−d/.025), retaining the original learned exit value and reflection averaging. The refit allows the other coefficients to change. Simply zeroing the old coefficient would alter the source level. The selection rule compares the RMS mismatch of the three mean same-cell changes at the nose. This uses physical source measurements and no FD magnitudes. It was developed after inspecting the problem cases, so independent runs remain necessary.

- Kn 10 has a nearly flat within-cell source. RMS mismatch drops from .137 to .057.
- The hot disk also favors the restricted fit. The one-move observation is −.0356 and the two fits give −.0810 and −.0661.
- Mach 25 has a positive one-move change of +.1405 ± .0160 within a cell. The original predicts +.0160, the restricted fit −.0117. The original is closer at all three lags. Retain the shorter scale here. Both estimates still miss much of the physical change.

## Two-standard-error screen

Add the mean within-dump change to the existing realised-minus-FD gap and divide by the original combined SE. The projection does not include uncertainty in the correction. Each training fold uses the opposite seed parity. The resolution choice uses the observed lag diagnostics from both folds. Average the two disjoint time samples within each history for the restricted fits. Those samples cover 24 of 300 steps per hot history and 8 per Kn 10 history. The original reflected Mach 25 fit uses four steps per history. Each sampled hit propagates to the terminal or strip continuation. There are four Kn 10 and eight histories for each other case.

| Selected model | FD width | Radius | Mode 2 | Nose | Side |
|---|---:|---:|---:|---:|---:|
| Kn 10 restricted | .05 | .33 | −.23 | −.27 | .51 |
| Kn 10 restricted | .10 | .30 | −.14 | −.18 | .06 |
| Hot restricted | .05 | .85 | −.92 | .25 | 1.76 |
| Hot restricted | .10 | .98 | −1.29 | −.64 | 1.26 |
| Mach 25 original reflected | .05 | −1.08 | −.78 | −.81 | −.68 |
| Mach 25 original reflected | .10 | −1.20 | −1.45 | −.94 | .07 |

With reflection held fixed, the Kn 10 nose moves from −2.69 to −.28 at .05 and from −4.42 to −.20 at .10 on the original steps. The disjoint sample gives −.26 and −.16. The two-phase mean correction is −.00284 ± .00103. The hot side change is −.01301 ± .00435. At .05 the individual phases give 1.82 and 1.70. This leaves little margin given the estimated uncertainty. Forcing the restricted fit on Mach 25 would instead put mode 2 at −2.44 and −2.45 on the two samples at .10. In each gate the same-cell criterion selects the closer fit at each of the three lags.

The [paired changes](DIFFUSE_NOSE_SLOPES.csv) contain each history's position correction, including both phases for the restricted fit. The pilot source labels return and nose denote the original and restricted radial bases respectively. Both are reflected. The experiment clears the projection screen for these four controls on these three disks. This does not establish closure for new full adjoints, the sphere, or other regimes.

## Reproduction and NERSC check

The disk dump replay uses the same assumptions and inputs as the earlier [transport study](DIFFUSE_WINDOW_TRANSPORT.md). It requires the two original coefficient files per case in /tmp. Recreate those with the original return_transport.py --refit commands if needed. Keep the same training histories. The optional calibration probe measures the fit to absolute hit values and does not rescale the correction.

```bash
export PYTHONPATH=.:scratch/fitgate:scratch/flank JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
g++ -O3 -std=c++17 -shared -fPIC -Wall scratch/flank/return_transport.cpp -o /tmp/return_transport_v2.so
python scratch/flank/return_transport.py 25 c10_hot_m2 --mirror
python scratch/flank/return_transport.py 75 c10_diff_kn10_m2 c25_diff_m2 --mirror
python scratch/flank/nose_probe.py c10_diff_kn10_m2 radial 75
gates="c10_diff_kn10_m2 c10_hot_m2 c25_diff_m2"
python scratch/flank/nose_refit.py $gates
python scratch/flank/nose_refit.py $gates --offset
python scratch/flank/nose_flights.py $gates
python scratch/flank/nose_cells.py
python scratch/flank/nose_calibrate.py
python scratch/flank/nose_report.py /tmp/nose_slopes.csv
python scratch/flank/nose_gate.py --pack
python scratch/flank/check_nose_gate.py
bash scratch/flank/submit_nose_pm.sh
```

The last command only prints and checks the plan. The prepared [Perlmutter script](../scratch/flank/submit_nose_pm.sh) uses SUBMIT=1 to submit. It needs the included nose_pilot.json.gz alongside the runner. Three jobs cover the three disks with seeds 2048–2051, matching the existing band study and separate from the pilot. One GPU runs each seed. The new driver uses the existing disk gate and a temporary estimator registration confined to this process. It runs wf_band and wf_return on the same backward pass. Both use the realised miss and trace_arrival. Only the position fit changes. The driver checks all other named contributions for agreement. The pilot uses the average of the two training folds and evaluates the transported reference on the host via a JAX callback. That host transfer has no cluster timing yet.

The CPU compiled test used a level-set frame fit at 226 archived Kn 10 hits. Direct subtraction of the fitted reference gradient and the residual-fit formulation agreed to 2.4e−13 relative error, with unchanged velocity derivatives and zero terminal correction. No full DSMC trajectory was regenerated locally. The initial local check covered the dry run. See the Perlmutter failure and rerun instructions below.

## Grid dependence and nondimensionalization

The three archives all have square collision cells of width h = 0.5 m and disk radius R = 3 m. The nose lies on a grid face. No physical convergence claim follows from one h/R. The ratio of the one-component thermal flight length to the cell width, sqrt(kT_wall/m) Δt/h, is .0119 at Kn 10, .0228 for the hot disk and .00477 at Mach 25. These three cases do not identify a universal cutoff in that ratio.

For ξ = d/h the radial basis is now [1, ξ/2, exp(−5ξ), exp(−20ξ)]. The half factor keeps the original ridge penalty convention at the archived resolution. The candidate e-folding lengths are .20h and .05h. The source fit may omit the shorter term. Its selection metric is the RMS error of the three mean within-cell changes divided by the RMS of the observed means. For zero observed RMS compare the unnormalized errors directly. The same normalization applies to both candidates. The chosen basis wins separately on every seed for the aggregate three-lag loss. This normalization preserves the pilot exactly. The lengths are empirical candidates. A new grid requires new observations and a refit. The disk geometry and strip closure are still specific to these archives.

Run `python scratch/flank/nose_grid.py` after rebuilding the native library. The synthetic field jumps by one across a single vertical face and is constant on either side. Average over the upstream arc within .3 radians of the nose, fit over the first cell width, and evaluate the fitted change over .01h. For noncrossing rays the exact change is zero. With a face tangent to the disk, the four-term fit gives −.0905, −.0186 and −.0338 at h = .5, .25 and .125 m. Moving the face upstream by .5h at h = .5 m gives −.0162. This isolates sensitivity to grid alignment and radial pooling. It holds the jump amplitude fixed, so it cannot predict how a real DSMC field converges under refinement.

To test physical convergence separately, compare grid phases at fixed h and then refine h while controlling occupancy and the dimensionless flight length. Track the within-cell and crossing changes separately. A cell-specific intercept or a separate representation of face jumps would allow the source to retain discontinuities without attributing them to a smooth wall-normal slope.

From the synchronized repository root on Perlmutter, with the usual JAX environment installed and the pilot included, run the dry run and submission as separate commands.

```bash
bash scratch/flank/submit_nose_pm.sh
SUBMIT=1 ACCOUNT=m1266_g bash scratch/flank/submit_nose_pm.sh
squeue -u "$USER"
```

## Perlmutter callback failure and rerun

The December 28 pull contained twelve failed lane logs and no trained result JSONs. The common Slurm launcher sets JAX_PLATFORMS=cuda. The transport callback requires the CPU backend too. The old launcher can print “FAILED” with a misleading zero return code and finish the plan even when all lanes failed. The nose plan now exports JAX_PLATFORMS=cuda,cpu inside each GPU lane and tests a compiled call to the actual pilot before starting DSMC. The shared launcher is unchanged.

After synchronizing scratch/flank/submit_nose_pm.sh and scratch/flank/nose_gate.py, use the submission commands above. The past failures left no JSONs to clear. From the local repository after the rerun, pull both directories and check the results with the project environment active.

```bash
bash examples/mesh/cluster/pull_nersc.sh examples/mesh/results/fitgate/nose_window examples/mesh/cluster/logs
PYTHONPATH=.:scratch/fitgate:scratch/flank python scratch/flank/disk_widths.py --trained
```

The checker requires all three sets of seeds 2048–2051, verifies unchanged non-position terms and reports the two widths separately for both estimators.
