# Wallnext results

## Population and comparisons

All [requested runs](WALLNEXT.md) are represented. 78 new adjoint rows and 608 forward FD rows, with the two low-Mach long pilots bringing each long group to eight. No stuck particles reported. The 24 long adjoint objectives reproduce their short counterparts, and the 16 joint adjoints reproduce the short objectives. The switched experiments all keep the same final time and final 200-step tally. Duration here means the time since the shape perturbation switched on.

The strict reporter stopped on mismatched nominal objectives. On overlapping seed labels the two joint FD groups each matched 0/8 adjoints. The diffuse transfers matched 0/8 at M0.32, M3 and M25, 4/8 at hot M10 and 8/8 at Kn 2. The same configuration and initial key do not guarantee identical trajectories across execution paths. The saved summaries cannot isolate the first divergence. An internal restart replay check alone cannot certify this pairing. Compare ensemble means pending a cross-build replay check.

All quoted uncertainties are one seed SE. Within each ensemble, pair the same seed across horizons, directions, fits and FD steps. Use independent adjoint and FD variances for the gap throughout, an approximation if some trajectories are correlated. These are descriptive comparisons, with small adjoint samples and multiple related checks. Use wf_weight_along, including wall order for specular and fitted order_alt for diffuse as specified before submission.

## Specular

| Gate and direction | 300 adj / FD | 1000 adj / FD | 1000 gap ± SE | Error in 1000 minus 300 ± SE |
|---|---:|---:|---:|---:|
| M0.32 radius | .002733 / .002438 | .002808 / .002869 | −.000062 ± .000119 | −.000356 ± .000151 |
| M3 Kn .2 radius | .08804 / .08491 | .07700 / .07634 | +.00066 ± .00247 | −.00246 ± .00241 |
| M10 radius | .54171 / .53593 | .51909 / .50669 | +.01240 ± .00728 | +.00662 ± .00930 |
| M10 cos 2θ | −.89572 / −.89657 | −.82778 / −.80413 | −.02366 ± .00632 | −.02451 ± .00831 |

FD h=.05, 128 seeds. M10 long cos 2θ at .10 gives −.80367 and gap −.02412 ± .00474. Both steps show a roughly 3% error. M10 long radius discrepancies are +.00478 ± .00546 at .10 and +.01697 ± .00960 at .025. Monitor the trend. No new M25 specular solve or low-Mach specular mode-2 FD. The previous [M25 tests](WALLPLANE_RESULTS.md) still support the ridge correction at 300. The sine controls give no strong evidence of broken reflection symmetry.

* M3 radius supports the duration hypothesis. The adjoint and FD changes are −.01104 and −.00857. The position, velocity, volume and order contributions change by −.00389, −.00958, +.00339 and −.00095.
* M0.32 radius agrees at 1000 partly by cancellation. The short overshoot of .000295 largely offsets the missing change. The adjoint grows by .000075 ± .000029 compared with FD .000432 ± .000149. Position supplies +.000093 and velocity −.000023. Volume changes just .000001. Changing to cubicv adds only .000030 ± .000055 to the estimated change. A weakly resolved delayed response is plausible. The FD lag itself is only about 2.9 SE from zero.
* M10 cos 2θ acquires +.06793 ± .00267 instead of +.09244. Position contributes +.00889, velocity +.06000, volume −.00141 and order +.00045. Immediate tally and timing cancel between horizons. This localizes the **computed change** to continuation terms. There is no separate long component FD proving which derivative is wrong. At fixed impact projection, changing full cubic to cubicv shifts the lag by +.00996 ± .00156 from position and +.00109 ± .00084 from velocity. Cubicv gives −.87390 short and −.79306 long, overshooting at both horizons. Using it globally would sacrifice short accuracy. The guarded endpoint wall source shifts long mode 2 by only .0011. The M25 ridge fix has little effect here.

For joint rotation use wf_endpoint_weight minus the endpoint constant-fit response. This matches the derivation's projection. Subtraction from the along projection also changes the transport correction. M3 gives −.05954 against −.05628 and −.07835 at .0125 and .00625, gaps −.00327 ± .00637 and +.01881 ± .01138. M0.32 gives −.000466 against −.000452 and −.000920, gaps −.000014 ± .000495 and +.000454 ± .000891. The fine M3 gap for along is +.02700 ± .01143, but is not an isolated rotation comparison. The joint data leave considerable uncertainty.

## Diffuse

| Gate | Radius adj / FD .05 / FD .10 | Cos 2θ adj / FD .05 / FD .10 | Radius minus cos 2θ gap ± SE at .05 |
|---|---:|---:|---:|
| M0.32 | .003302 / .003181 / .003051 | −.002308 / −.002257 / −.002470 | +.000172 ± .000298 |
| M3 Kn .2 | .13761 / .09409 / .09863 | −.07917 / −.11221 / −.11371 | +.01048 ± .00398 |
| M10 hot | .47350 / .49342 / .48513 | −.54390 / −.54896 / −.53798 | −.02497 ± .01230 |
| M10 Kn 2 | .12749 / .13103 / .13456 | −.13470 / −.13760 / −.13592 | −.00645 ± .00364 |
| M25 | 3.0001 / 3.0631 / 3.0122 | −3.4312 / −3.6016 / −3.4986 | −.23334 ± .11487 |

Eight adjoints each. FD counts 128, 64, 64, 64 and 32 respectively. All individual gaps at .05 are within 1.6 SE, partly because the estimates are imprecise. M10 Kn 2 radius misses by −.00708 ± .00215 at .10. Its paired FD change from .05 to .10 is +.00353 ± .00149. A quadratic extrapolation gives .12985 ± .00184, consistent with the adjoint under that smoothness assumption.

The final column is an exploratory contrast selected after seeing the common fluctuations. Its displacement 1−cos 2θ vanishes at the nose and rear and peaks on the sides. It suppresses shared noise and tests the flanks, including the diffuse silhouette. The high-speed cases all run 2–4% low at .05, as does the older cold M10 point estimate (1.01154 vs 1.02876). At .10 the hot, Kn 2 and M25 gaps are −.65, −2.48 and −.83 SE. M3 runs high by 2.63 SE at .05 and 1.43 at .10. These patterns warrant targeted checks. The contrast alone cannot distinguish the silhouette, order and position responses.

The M3 fitted order term spans −.2593 to +.4604 for radius, with SE .079, essentially the total SE. Radius and cosine order correlate .99979. Their difference has SE .00193. Hot M10 and M25 correlations are .986 and .956. This is consistent with localized noise at either tangent cell on the horizontal axis. Cell-level contributions were not saved. The actual score ranges from −.0066 to −.0026 for M3 radius. The [thermal sampling tests](THERMAL_PROBE.md) address a different variance source.

Replacing only fitted order with wall order gives M3 radius .11168 ± .00866 and cosine −.13512 ± .00490. The noise collapses but the cosine misses .05 FD by about four combined SE. At M25 this substitution shifts the flank contrast by +.571, overshooting the observed deficit. With fitted order retained, switching along to the wall source changes the M3 contrast by only +.00030, and M25 by +.112. Switching to impact projection gives M3 .20089, hot M10 .99179 and M25 6.13456. No one substitution consistently explains the data.

## Synthetic checks

1. **Order noise.** In a radius-3 tangent cut cell, pass identity-valued nodes through the actual quadratic_full order interpolant. The Euclidean norm of its intercept weights is the exact SD multiplier for independent unit noise. With 14 valid nodes for 14 coefficients the 99th percentile is 64 for ordinary queries and 107 for a three-thermal-speed offset. The maximum is 403. An adaptive guarded comparison gives 2.48 and 3.26 at the same percentiles. With 32 valid nodes the ordinary 99th percentile drops to 4.47 for the existing fit. Both schemes reproduce constants. This demonstrates a failure mechanism without assuming the actual jobs had these support counts. The order fit is separate from the guarded wall gradient.
2. **Delayed spatial slopes.** On 4 × 2048 archived M10 wall stencils, use V = tanh((x−5+Tv_x)/1.5) with x the streamwise coordinate. Check analytic derivatives against central FD on the recorded tangents, rotate the fitted gradients back, then impose the exact transport component along flight. At T=.0005 the mean mode-2 derivative is .3203 and full cubic gives .3171. At .010 it is .7830 and full cubic gives .8797 (error +.0967 ± .0300), cubicv .7746. The sign here is opposite the cluster gap. This demonstrates sensitivity to delayed structure even with an exact source. Slim support, query-centered pooling and the manufactured target limit attribution.
3. **Recursive loss.** On a uniform velocity ring, rotate by one bin with probability .01 per step. A signed source switches on for the capture and a phase-shifted harmonic is observed over the last 200 steps. The exact transpose matches central FD. With the solver's CELL_BASIS in the virtual post-minus-pre bracket the second harmonic retains the entire lag of 170.758. The fourth harmonic yields zero instead of 252.19 because its projection vanishes. This is a velocity harmonic, distinct from the body's shape harmonic. A weak mode outside the basis can disappear without instability. The test does not identify a particular missing DSMC mode.
4. **Step sensitivity.** The exact area crossing a grid plane tangent to a growing disk has derivative zero at contact. Its centered secants at .10, .05, .025 and .0125 are .5224, .3673, .2590 and .1828, proportional to √h. Quadratic extrapolation of the first two gives .3156. Such contributions require unequal sensitivities across the plane. This limits extrapolation arguments, without establishing a signed bias for the total drag.

## Follow-up

First isolate M10 specular cos 2θ by switching a perturbation on **only** in the early 700 steps and separately probing wall position, reflected velocity and collision rates. Check the central whole-shape lag against those early contributions with common nominal replay. Repeat M0.32 radius. For diffuse, record the largest signed order contributions by cell, support count, incoming/outgoing side, leverage and grazing factor. Replay a guarded sided order estimate alongside the existing two on identical histories. Directly difference the flank perturbation at smaller h and shift the grid origin to separate tangent-cell exposure from flow effects. Keep the current solver until those contrasts identify a transferable correction.

## Reproduction

```sh
export PYTHONPATH=. JAX_PLATFORMS=cpu
for group in matched_plane joint; do
  python scratch/fitgate/reference_report.py --ensemble --out examples/mesh/results/fitgate/$group > /tmp/$group.csv
done
python scratch/fitgate/wallnext_checks.py
python scratch/fitgate/wallnext_toys.py
OPENBLAS_NUM_THREADS=1 python scratch/fitgate/wallnext_lag.py
python -m pytest -q tests/test_wall_validation_launch.py
```

The report's default remains strict. The ensemble option emits mismatch warnings and keeps within-ensemble differences paired. The toy scripts require the local slim archive for the wall stencils.
