# Signed wall derivative checks

## Archive audit

From the repository root with PYTHONPATH=. run `python scratch/fitgate/diffuse_signed.py`. The wallnextfd logs retain both perturbed objectives. The script checks the seed's baseline and reconstructs every stored central secant before using the signed values. There are 352 seeds across five conditions, two controls and two widths. All are switched shape runs, including collision volume and wall terms. They test the total response over the capture window, without re-equilibrating the warmup to the new geometry.

For each seed use F=(J₊−J₀)/h, B=(J₀−J₋)/h, C=(F+B)/2. Only two are independent. The split F−B measures the even response divided by h. It is O(h) for a smooth deterministic objective with bounded second derivative, while stochastic error can grow as h decreases. Even errors cancel in C. A common offset in the nominal run can also affect both one-sided estimates with opposite signs. Compare changes across h using paired seeds. A lack of significance with widening intervals cannot establish convergence.

| Diffuse gate | Direction | Adjoint | C(.10) | C(.05) | F(.05) | B(.05) |
|---|---|---:|---:|---:|---:|---:|
| M3 Kn .2 | radius | .10268 | .09863 | .09409 | .09196 | .09622 |
| | cosine | −.11401 | −.11371 | −.11221 | −.12117 | −.10325 |
| Hot M10 | radius | .47526 | .48513 | .49342 | .47695 | .50989 |
| | cosine | −.54679 | −.53798 | −.54896 | −.55249 | −.54542 |
| M25 | radius | 3.0662 | 3.0122 | 3.0631 | 3.2655 | 2.8607 |
| | cosine | −3.4375 | −3.4986 | −3.6016 | −3.3315 | −3.8717 |
| M10 Kn 2 | radius | .12749 | .13456 | .13103 | .12835 | .13371 |
| | cosine | −.13470 | −.13592 | −.13760 | −.13714 | −.13807 |
| M0.32 | radius | .003302 | .003051 | .003181 | .003290 | .003072 |
| | cosine | −.002308 | −.002470 | −.002257 | −.002156 | −.002359 |

First three gates use direct1, a diagnostic replay of the diffuse order readout on both sides. The last two use the unmodified mapped-flight variant. See [the completed runs](WALLSCALE_RESULTS.md) for the underlying instability. At M3 the direct1 radius and cosine SEs are .01048 and .00923. The kinetic2 alternative gives .10729 ± .01464 and −.11118 ± .01265. At .05 the M3 cosine split is −.01792 ± .00634, compared to +.00373 ± .00381 at .10. Under leading smooth curvature the .05 split would be half the .10 split. The paired departure is −.01978 ± .00545 for M3 cosine, versus −.00098 ± .00571 for radius. This is an exploratory comparison. It warrants checking the switch, changes in cut-cell support and variation across seeds. The M25 .10 splits are +.58236 ± .0877 and +.65082 ± .0870. M10 Kn 2 radius central changes by −.00353 ± .00149. Two widths are insufficient for a common-limit claim.

The M3 nose bump is especially informative. Its unguarded response is +.01824 ± .0789, direct1 gives −.01703 ± .00928 and kinetic2 gives −.01334 ± .0130. The side bump is .09819 ± .00100, .09777 ± .00101 and .09863 ± .00093 respectively. The sign of the nose derivative is unresolved. The bump replay uses analytic disk weights.

## Local M10 specular position test

Run `JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python scratch/fitgate/position_thinning.py`. Select 256 early nose hits per seed across eight historical long dumps. Approximate the pooled outgoing stencil in the query frame, retaining the hit on thinning. Hold geometry, scale and archived targets fixed. Only the archived near-wall band is available. Use the guarded weight-scaled cubic slope fit and evaluate the spatial derivative perpendicular to flight at fixed rotated velocity. This omits the separate frame chain rule, along-flight replacement and recursive recomputation. A velocity-only test function in these coordinates has zero target spatial slope.

| Median support | RMS unit slope error | RMS squared scaled velocity offset leakage | RMS mixed cubic leakage | Archive slope correlation with full |
|---:|---:|---:|---:|---:|
| 239 | 2.8e−7 | 1.2e−6 | 28.2 | 1 |
| 120 | 3.0e−7 | 5.6e−7 | 36.9 | .344 |
| 61 | 1.8e−7 | 7.75 | 50.7 | .185 |

The mixed field is the transverse displacement times squared scaled velocity offset. Its true slope at the query is zero. These are manufactured field units, unrelated to drag magnitudes. The guarded reduced quadratic fallback activates when the kinetic test fails and the alternate passes both linear and kinetic tests at 1e−4. It changes 2.88% of quarter-support hits, reducing kinetic leakage RMS to 3.3e−7. Mixed leakage increases to 51.3, unit white noise slope RMS rises from 2.26 to 2.28 and archive correlation remains .185. This test demonstrates a failure mechanism. It does not justify promoting the fallback. A useful next check would preserve mixed position and velocity moments under thinning and compare integrated signed effects against known targets.

## New forward-only diagnostics

These are individual driver commands for one shard. They are separate from the previous launcher. Use the same environment as the other fitgate studies.

```bash
export PYTHONPATH=.
python scratch/fitgate/reference_fd.py --gate c10_diff_M3_kn02 --signed-ladder --seeds 0 4
python scratch/fitgate/wallfocus_fd.py --gate c10_spec_M032 --factorial --seeds 0 4
python scratch/fitgate/signed_report.py examples/mesh/results/fitgate/matched/reffd_c10_diff_M3_kn02_shape_ladder_s*.jsonl
python scratch/fitgate/signed_report.py examples/mesh/results/fitgate/focus/focus_c10_spec_M032_factorial_s*.jsonl
```

The first saves signed objectives for radius, cosine, sine, nose and side bumps at .10, .05, .025 and .0125 m. Each seed shares one nominal warmup. Compare all five, including the expected near-zero sine, with the full adjoint terms. The guarded bump replay uses analytic circle weights. Confirm selected guards on independent adjoint seeds before claiming performance. The second uses identical segmentation and absolute keys across nominal, early, late and both perturbations. Test D_both−D_early−D_late on each seed and record particle coverage at switches. This isolates finite-step interaction within the segmented implementation. Cross-executable nominal trajectory matching remains a separate check.

Before confirmation choose an absolute tolerance in drag per metre for each control, including near-zero directions. Require simultaneous intervals for differences across the finest resolved widths, one-sided splits and adjoint gaps to fit inside those tolerances. If noise dominates, increase independent seeds before interpreting a smaller step. Avoid selecting a guard and evaluating its accuracy on the same seeds.

## Optimization evidence

The archived circle_long_kn0.5_M10_S1_adam_tan_sm8_free_g32_w500 history contains 386 consecutive objectives, 1.75348 to .40135. The first 20 steps average −.03804 predicted and −.03541 observed. Over all 385 transitions predictions sum to −4.90194 while actual changes sum to −1.35213. This is an older basis. Updates include postprocessing, finite-step curvature and noisy evaluations. These statistics describe optimizer performance and cannot diagnose a derivative error by themselves.

A held-out check can freeze a saved direction d, using for example the actual coefficient difference after postprocessing. Apply d to the same starting coefficients at several scalar amplitudes, holding d fixed and reusing random seeds across signs. Compare g·d with the central and one-sided slopes. Use the same physical objective, constraints and window convention throughout. If a projection is part of the path, use its tangent in the contraction. Avoid topology changes within a local smoothness test. Do not differentiate the optimizer itself. For 82,641 coefficients (489 × 169), one direction at four widths still needs eight perturbed forwards plus a shared baseline per seed. This verifies only the selected direction.

Both signed reports give a per-variant simultaneous diagnostic. For each direction form all pairwise differences between the adjoint mean and the six FD means, including differences among the FD means. Take the largest absolute difference over pairs and directions. Use the centered 95% bootstrap maximum to bound this spread, preserving seed labels. It has units of objective per metre. The archive uses the two global controls at .10 and .05, the new study all five at .025 and .0125. M3 direct1 has observed spread .01792 and upper .04154. The limiting observed pair consists of the two one-sided FDs. This cannot be resolved by changing only the adjoint. Treat these as screening bounds given eight adjoints, imperfect nominal matching and exploratory selection among guards.

## Reduced verification

The M3 CPU smoke case completed all 40 endpoints and all 20 central differences reconstructed. For M0.32 seed 0 the reduced CPU run (5+8 steps, tally over the last 5) gave .0078492524 uninterrupted and .0090482958 segmented, with the first different tally at zero-based index 8. No nominal particles were covered at either boundary. The segmented nominal replay repeated and all nine signed pairs reconstructed. These are executable checks only.

The mesh forward requests partition sorting. On CPU the order of stayers in a collision cell is carried inside a scan, then discarded at the segment boundary. A 16-slot regression in tests/test_wallfocus.py demonstrates that the same pair indices can select different slots after a restart. This changes the trajectory without implying a change in the distribution of a uniform pair draw. GPU uses full sorting. Keep the segmented baseline in the factorial test and report any difference from the uninterrupted objective separately.

The same reduced M0.32 seed on the local GPU matched every nominal tally across segmentation. Both objectives were .008230881240150686. This is consistent with the CPU sort mechanism. It does not explain the separate cluster capture versus forward-only differences. All four branches completed at each width.

## Seven-case cluster study

From a synced checkout including the new files, submit the signed study and optionally the separate M0.32 interaction study.

```bash
bash examples/mesh/cluster/submit_curc.sh wallsignedfd
bash examples/mesh/cluster/submit_curc.sh wallpulsefd
```

All are 24 GB forward-only jobs. The signed group has 72 shards with 448 seed rows and 40 perturbed objectives per row. The M0.32 group has 16 shards with 128 seed rows. The scheduler was exercised with a fake sbatch. Full-shard runtime on the cluster is unverified. Each driver appends completed seeds and skips them on restart.

| Signed gate | Seeds | Shards |
|---|---:|---:|
| M3 Kn .2 diffuse | 128 | 16 |
| Hot M10 diffuse | 64 | 8 |
| M25 diffuse | 32 | 8 |
| M3 Kn .2 specular | 64 | 8 |
| M10 specular, 300 steps | 64 | 8 |
| M10 specular, 1000 steps | 64 | 16 |
| M25 specular | 32 | 8 |

Signed seed IDs start at 512. All five perturbations and all four widths share a seed, including reruns of the two larger widths on this new ensemble. This supports paired width comparisons and a fresh FD reference for the historical adjoints. Eight archived adjoints per case except 16 at specular M25. Replaying the same eight diffuse adjoints cannot independently confirm the selected guard. The interaction test reuses previous seed labels. The signed cases measure the switched shape response over the capture interval only.

After pulling results run the following. The first command regenerates the archived plots from the old logs and results. The second produces plots and higher-order comparisons per available new case, including partial ensembles. Check counts before making claims.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
python scratch/fitgate/fd_study.py --archive
python scratch/fitgate/fd_study.py
for gate in c10_diff_M3_kn02 c10_hot_m2 c25_diff_m2 c10_spec_M3_kn02 c10_spec c10_spec_h1000 c25_spec_m2
do
    python scratch/fitgate/signed_report.py examples/mesh/results/fitgate/matched/reffd_${gate}_shape_ladder_s*.jsonl
done
python scratch/fitgate/signed_report.py examples/mesh/results/fitgate/focus/focus_c10_spec_M032_factorial_s*.jsonl
```

### Agreement and choice of stencil

The [diffuse plot](../scratch/fitgate/figures/diffuse_steps.pdf) uses two widths per control. Flank is a separate perturbation with half the parameter step for the same peak displacement. Central relative errors use the Euclidean radius and cosine vector in the original control coordinates.

| Gate | Raw → direct1 at .10 | Raw → direct1 at .05 | Single-seed RMS relative to the .05 FD mean, raw → direct1 |
|---|---:|---:|---:|
| M3 Kn .2 | 34.60% → 2.70% | 37.32% → 6.00% | 206.0% → 25.9% |
| Hot M10 | 1.80% → 1.83% | 2.78% → 2.48% | 8.19% → 3.94% |
| M25 | 1.48% → 1.77% | 3.84% → 3.47% | 16.17% → 14.07% |

Leaving out one M3 adjoint at a time, the .05 mean error ranges from 13.76–84.30% raw and 4.77–12.05% guarded. With only eight heavy-tailed observations the bootstrap interval for the change still includes zero. The primary evidence is for variance reduction. Single-seed RMS uses a finite FD reference and includes sampling error. Selecting a guard on these data is exploratory.

For central secant C(h), compute the five-point derivative [4 C(h) − C(2h)] / 3 per seed. For a smooth expectation this cancels the quadratic term in h. The central formula can have a first-order error at a nonsmooth switch. Check separately for one-sided convergence, central changes shrinking by a factor near four when resolvable, and stability of successive extrapolates. Use paired differences. If the reference is noise-limited, report it as unresolved. Across ten archived global diffuse derivatives, extrapolation multiplies SE by 1.30–1.35 relative to C(.05). Keep central as primary.

The [specular plot](../scratch/fitgate/figures/specular_steps.pdf) uses all 32, 128 and 256 radius seeds at .10, .05 and .025, with stratified bootstrap preserving partial overlap. At 1000 steps the two five-point estimates differ by −.00357 ± .01653, compared with −.00458 ± .01144 between the two finest central estimates. Neither difference identifies a convergence rate.

## Companion 48 GB adjoints

After syncing the new code including `scratch/fitgate/signed_order.py`, submit only this additional group if the forward jobs are already running.

```bash
bash examples/mesh/cluster/submit_curc.sh wallsigned
```

These jobs have no dependency on the forward jobs. All 52 shards use 48 GB slices. Each uses the existing mapped-flight reference calculation and seed IDs starting at 512, overlapping the signed FD ensemble. The scheduler test checks every shard against the corresponding FD range. Neither the new output directory nor these seed IDs overlap the earlier adjoint pilot.

| Gate | New adjoints | Jobs |
|---|---:|---:|
| M3 Kn .2 diffuse | 64 | 16 |
| Hot M10 diffuse | 32 | 8 |
| M25 diffuse | 32 | 16 |
| M3 Kn .2 specular | 8 | 2 |
| M10 specular 300 steps | 16 | 4 |
| M10 specular 1000 steps | 16 | 4 |
| M25 specular | 8 | 2 |

M3 gets the largest ensemble to resolve the nose contribution and the large observed guard improvement. Hot M10 and M25 test transfer. M25 ran much more slowly in the pilot, so each shard has only two seeds. The paired M10 horizons measure the early contribution while the M3 and M25 specular groups provide independent checks of the selected estimator. No M0.32 adjoints are included because the uncertainty in the competing FD constructions dominates its delayed-response comparison.

For diffuse walls each seed saves the raw result plus direct1 and kinetic2 shifts obtained from the observed incoming and outgoing order stencils. These are paired readout changes. The recursive backward and the production solver are unchanged. Use direct1 as the primary guarded estimate and kinetic2 as a sensitivity comparison. Only integrated shifts and projection residuals are stored, so these jobs cannot be reused to design arbitrary new guards. On the 24 archived order replays, the compact aggregation reproduced the previous five-direction estimates within 1.4e−12. The analytic disk projection of the unguarded order term agreed with the solver's level-set projection within 1.31e−7. The report flags residuals exceeding 1e−5.

Pull `examples/mesh/results/fitgate/signed_adj/matched_plane` along with the forward outputs. The same fd_study.py and signed_report.py commands above automatically select the fresh cohort when available. Check counts for partial returns. If a gate has no fresh results, the reporter labels the pilot fallback. The --archive command always uses historical data. Nominal matches are reported separately because overlapping random keys do not guarantee identical trajectories. The bootstrap preserves shared key labels. The M10 delayed comparison takes long minus short within each common key before bootstrapping. Use only complete fresh cohorts for confirmation.
