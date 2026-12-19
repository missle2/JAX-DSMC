# Completed wallscale and wallfocus studies

Run the commands in [wallscale](WALLSCALE.md) and [wallfocus](WALLFOCUS.md) to reproduce these comparisons. Use the current mapped-flight wf_weight_along estimator. Uncertainties below are one seed standard error unless explicitly labeled as bounds. The component and guard comparisons are exploratory.

## M10 Kn 0.5 specular

All 72 new adjoint and 352 FD seed rows are present. The four controls have unit peak displacement and are radius, cosine, nose and side. The first two numeric columns compare four-vectors at h=.05 m. The next column is the peak absolute discrepancy in the predicted odd drag change at .05 m divided by the RMS of the two single-forward endpoint SDs. The final column gives the signed cosine derivative gap (adjoint minus FD) at the wider step.

| Case | Cosine similarity | Relative vector error | Peak in SDs | Mode 2 gap at .10 m |
|---|---:|---:|---:|---:|
| s_sparse | .999601 | 2.83% | .143 | −.01588 ± .00777 |
| s_base | .999983 | .75% | .050 | −.00280 ± .00457 |
| s_dense | .999967 | 1.01% | .089 | −.00471 ± .00448 |
| s_grid | .999902 | 2.43% | .259 | −.02199 ± .00544 |
| s_twicedt | .999984 | .79% | .047 | −.00397 ± .00590 |
| s_halfdt | .999934 | 1.29% | .091 | +.00461 ± .00619 |
| l_thin | .997955 | 7.39% | .266 | −.03345 ± .02954 |
| l_sparse | .999213 | 4.02% | .188 | −.02510 ± .01555 |
| l_base | .999881 | 2.35% | .163 | −.02412 ± .00481 |
| l_grid | .997991 | 6.61% | .337 | −.06776 ± .01913 |
| l_halfdt | .999878 | 2.83% | .114 | −.02895 ± .01214 |

Across nine fresh cases × four directions, the 95% simultaneous bootstrap upper bound is .719 SD. For 72 one-sided mean Taylor residuals including curvature, the maximum is .476 SD and the analogous exploratory upper bound is 1.147. Only the central test establishes the proposed tolerance. Both describe ensemble means relative to one forward realization. Averages over B independent forward realizations reduce that tolerance by sqrt(B). The two archived baselines are outside these families.

### What changes with resolution?

* More particles reduce scatter. The observed long vector error falls as nominal particles per cell rise from 31.25 through 62.5 to 125. The long mode 2 gap at .10 m changes by only +.00098 ± .01630 from 62.5 to 125. At 125 the .05 m gap is −.02366 ± .00619 too. Halving dt at 62.5 changes the .10 m gap by −.00385 ± .01825. Neither trend demonstrates a vanishing bias.
* Halving cell width at fixed total N quarters nominal particles per cell. The .10 m mode 2 gap changes by −.01727 ± .00630 short and −.04365 ± .01987 long. At .05 m the refined gaps are −.02600 ± .00699 short and −.05241 ± .02263 long. At fixed occupancy the .10 m gap changes by −.00611 ± .00759 short and −.03431 ± .03204 long. There is insufficient evidence to assign a pure spatial convergence rate.
* At fixed N the mode 2 position term changes by −.01303 ± .00222 short and −.04590 ± .01887 long, versus total adjoint shifts −.01075 and −.04367. Long radius and nose position shifts are −.05118 and −.04419, versus +.00171 for side. At fixed occupancy mode 2 position changes by −.00284 ± .00335 short and −.00491 ± .02556 long. This suggests sensitivity to near-nose sample support. These are changes in the adjoint. Component FDs have yet to resolve their errors. The long baseline already has a gap at high occupancy.
* The sweep holds level-set spacing and physical timing regularization fixed. It does not take the joint limit of mesh, timestep, velocity fit support, particle count and FD width. A useful extension is a long refined run at 125 particles/cell with matched coarse control, followed by a timestep pair there. Save position contributions by incidence angle, support and fit order. Include more independent adjoints where occupancy is low.

## Targeted FD checks

All 672 wallfocus forward rows and 24 order replays are present. Compare with [wallnext](WALLNEXT_RESULTS.md). Nominal objective matches on overlapping seeds are 8/8 M10 specular, 0/8 M0.32 specular, 0/8 M3 diffuse, 4/8 hot M10, 8/8 M10 Kn 2 and 0/8 M25. Use ensemble comparisons and check sensitivity to shared seed IDs. The order replays reproduce their own prior adjoints.

The early pulse switches the shape on for 700 steps then off for the last 300. The lag subtracts two switched responses. Equality requires a linear response with consistent switches. Both use a normal push but the pulse also switches back and the restart code paths differ.

* M0.32 radius, 128 seeds. In units of 1e−6, adjoint +75 ± 29, pulse −116 ± 127 at .05, −168 ± 206 at .025, lag +432 ± 149 at .05. Paired pulse minus lag −548 ± 205. The pulse does not confirm the lag diagnosis. Long total .002808 vs .002869 is encouraging, while short .002733 vs .002438 remains high. Build a common-restart test with neither, early, late and both intervals perturbed, identical segmentation, signed endpoints and a width ladder. Record covered particles and first nominal divergence. Look for a finite-step interaction before changing transport physics.
* M10 cosine, 128 seeds. Adjoint +.06793 ± .00267 vs pulse +.08410 ± .00599 and +.08268 ± .01182, lag +.09244 ± .00787. Both references suggest deficient delayed response. The velocity gap −.01478 ± .02489, position +.00139 ± .02722 and volume +.02484 ± .03101 do not isolate it. The [recursive experiment](M10_TREE.md) reproduces interpolation sensitivity without establishing the sign of the full error.

### Diffuse flank response

Radius minus cosine suppresses the nose. Direct flank FDs avoid subtracting two noisy estimates. Entries are total derivatives.

| Gate | n FD | Raw adjoint | FD .025 | FD .0125 | direct1 replay |
|---|---:|---:|---:|---:|---:|
| M3 Kn .2 | 128 | .21678 ± .00283 | .21362 ± .00292 | .20883 ± .00545 | .21669 |
| Hot M10 | 64 | 1.01740 ± .00741 | 1.00768 ± .01416 | .98814 ± .02908 | 1.02205 |
| M10 Kn 2 | 64 | .26219 ± .00316 | .26724 ± .00237 | .27730 ± .00561 | unavailable |
| M25 | 32 | 6.4313 ± .0900 | 6.5967 ± .1140 | 6.4693 ± .2292 | 6.5037 |

The M10 Kn 2 fine gap is −.01511 ± .00644. Offset FDs (.26749 and .27008) have no matching offset adjoint. Check paired widths and offset adjoints before attributing this to physics. M3 offset FDs are .20554 and .20952. No evidence here establishes a general alignment effect. No new M0.32 diffuse flank measurement was scheduled.

At M3, incoming coefficient norm above 8 occurs on 5.85% of hits and accounts for 94.14% of the sum of squared incoming order contributions. Of those hits, 91.72% have n_x < −.985. These are not independent variance fractions. The same nose error enters radius and cosine with nearly equal sign. Applying direct1 on both sides separately caps coefficient norm at one by blending toward the weighted mean. Radius changes from .13761 ± .07913 to .10268 ± .01048 and cosine from −.07917 ± .07943 to −.11401 ± .00923. Earlier .05 FDs were .09409 and −.11221. Incoming-only direct1 leaves a radius SE of .02238. Mean-only gives flank .19381 ± .00286, missing by .01981 ± .00409. Avoid that fallback globally.

Compare direct1 against kinetic2 on independent seeds. The latter better preserves velocity features in the earlier manufactured test and gives .21847, 1.02086 and 6.52617 on the three flank replays. M25 radius SE only drops from .197 to .164 with direct1. Check a nose-sensitive control as well as the flank before selecting a guard. None of these diagnostics modifies the production solver.
