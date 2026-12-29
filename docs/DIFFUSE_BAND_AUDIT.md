# Diffuse silhouette and momentum audit, 28 December

See the [spatial response tests](DIFFUSE_SPATIAL_RESPONSE.md) for the perturbation analysis and four manufactured comparisons.

## Update after the bandcheck pull

The eight paired sphere histories (2562–2569) supersede the two-seed comparison below. Both adjoints used the same histories. The FD uses 14 histories at a different particle density and eight for shift. Gap errors below use independent-ensemble standard errors. The combined direction uses the covariance within each history and combines separate directional FDs.

| Direction | Fitted | Realised | FD .02 | Realised gap .02 | Realised gap .01 |
|---|---:|---:|---:|---:|---:|
| Expand | 4.519 | 4.615 | 4.692 | −.077 ± .031 | −.072 ± .056 |
| Stretch | −2.416 | −2.497 | −2.360 | −.137 ± .023 | −.106 ± .026 |
| Expand + 2 stretch | −.313 | −.380 | −.029 | −.351 ± .062 | −.284 ± .095 |
| Bend | .007 | .004 | .006 | −.002 ± .022 | .003 ± .049 |
| Shift x | .043 | .082 | .018 | .064 ± .028 | .151 ± .045 |

The combined direction suppresses the axial beam contribution but has a sizeable realised silhouette (+.842). The actual paired change was −.067 ± .020, larger than predicted by the simple layer model. The discrepancy already existed with the fitted silhouette (−.284 at .02). These runs establish that switching the silhouette alone is insufficient. They cannot exclude residual silhouette bias. Undoing the order guard alone gives 4.696 expansion and −2.518 stretch, also insufficient.

Four paired disk histories per case give realised side gaps at .05 of +.0516 ± .0220 hot, +.0164 ± .0258 M25, +.0017 ± .0154 M3 and +.0177 ± .0249 Kn 10. The paired changes are +.0058, +.0072, −.0098 and +.0340 respectively. The older disk runs have different nominal objectives even on overlapping labels, so the report distinguishes the four-run estimates from adding their changes to the older means.

### Does the conservation defect distinguish the wall laws?

Run `PYTHONPATH=. JAX_PLATFORMS=cpu python scratch/flank/sphere_null.py --seed 0`. This test swaps the ballistic reference law on identical nodes and identical elastic draws inside each saved sphere cloud. The untapered sphere proxy omits the production first-move map. Its exact momentum bracket is zero. In stream-speed units the RMS errors with the specular and diffuse laws were .126 and .240 on the diffuse cloud, .212 and .453 on the specular cloud. The corresponding signed rate-weighted means were +.0049 and −.0022, then −.0408 and −.0585. These are local errors before the shape pullback. Their magnitudes do not predict a signed gradient correction. Repeating the sampling on the same clouds preserved the RMS ordering.

The conservation defect is shared and larger with diffuse reflection. The specular impulse tends to zero at grazing incidence while the diffuse one has a finite jump. Also, the validated disk configuration uses virtual wall order for specular and guarded fitted order for diffuse. Preserve specular controls and test the diffuse continuation and outgoing position source jointly before adopting a global reference change. The manufactured conservation correction below changed the axial volume error by only .003 in its own normalized units.

## Pre-pull investigation

## What changed

Keep the realised silhouette available as `wf_band`. It reads the post-hit value on hits and the actual continuation on misses. The tangent impulse uses both sides. The two continuation estimates each use the one-sided kernel 4 − 6u. That kernel integrates to one and kills a term proportional to depth. Its moment against √u is 4/15, so an effect proportional to the distance along a curved wall to tangency can survive.

The shared geometry used to reject every approach within 0.001 times the level-set search reach of the start of a step. That loses a strip of misses whenever the same straight flight is subdivided. It is 0.5 mm on the disks and 0.8 mm on the sphere. The minimum search already retains zero on a departing ray. Count a miss in (0, move length] and a hit at impact if its undeflected minimum is ahead. This change affects both silhouette variants. No default estimator or collision model changed.

## Reading the earlier results

The 23–26 December chat, the [2-D configuration](ADJOINT_2D.md), [departure experiments](DEPARTURE_RESULTS.md) and the stored runs distinguish three comparisons. Disk gaps below are adjoint minus switched FD, scaled by R/J. Uncertainties are seed standard errors where available.

* The earlier disk study combined several changes. At Kn 10 the side gap went from −0.036 to +0.003 with the realised silhouette and wall collision order. At the hot wall and M25 the same combination gave +0.052 and +0.110. Using a common outgoing source in the slope and order improved the nose. Changing the slope again to `wf_weight_wall` left side gaps +0.032 and +0.081. M3 had +0.058 without a measured silhouette change.
* The direct slip checks gave hot and M25 side responses +0.078 ± 0.004 and +0.207 ± 0.010 with capped weights. Those weights suppress precisely the slow normal velocities where the fitted and virtual wall orders disagree. At full weight the estimates span 0.088 to 0.131 and 0.247 to 0.334. Agreement of the capped test cannot select the uncapped estimator. The manufactured slope errors at the side were 0.000 ± 0.001 and +0.001 ± 0.004. The longer manufactured sweeps added +0.002 ± 0.002 and −0.007 ± 0.011. Those tests supplied a known continuation or transport law. They did not test invariance to changing the representation of that law.
* The newer disk runs use level-set flight, guarded order and `wf_arrival`. At h = 0.05 the fitted side gaps were +0.0336 hot (32 adjoints), +0.0336 M3 (32), +0.0139 M25 (16). At h = 0.1 they are approximately +0.019, +0.013 and +0.033. The M25 outward and inward slopes at 0.05 are 1.002 ± 0.036 and 0.848 ± 0.030. That split also occurs in some specular data. A finite-width split alone does not establish a kink or select the outward derivative.
* Before the pull the local results contained no full paired `disk_band` or `wf_band` sphere rows. Avoid adding the old dump corrections to newer totals as if they were paired.

## The sphere exposes a second direction

Two own-cell adjoints at fnum 0.4 and six switched FD histories at 0.33 give the following in the sphere driver's units. Combine directions **within each history**. Expansion plus twice stretch gives approximately 3 n_x² on a unit sphere. It vanishes at the equator for an axial beam. Thermal and scattered rays still contribute.

| Direction | Fitted | FD at 0.02 | Gap |
|---|---:|---:|---:|
| Expansion | 4.426 ± .042 | 4.685 ± .024 | −.259 |
| Stretch | −2.441 ± .017 | −2.374 ± .043 | −.067 |
| Expansion + 2 stretch | −.456 ± .075 | −.064 ± .087 | −.392 |
| Bend | −.012 ± .026 | .031 ± .019 | −.043 |

The earlier 40-particle synthetic layer test predicted fitted errors −.166 in expansion and +.082 in stretch, almost zero in the combined direction. Thus even a perfect correction of that particular miss contamination would leave the combined discrepancy. The stored combined derivative comprises position −1.828, silhouette +.923, volume +.380, order +.087, tally −.267, score +.257 and timing −.007. The large cancellations make the position and collision terms important. The axial shift is +.097 ± .032 with no local shift FD. The finite box, switched state and fixed collision grid prevent assuming translation invariance. Multiplying all spline coefficients by the same positive factor preserves the zero surface. The stored gradient dotted with the coefficients gives −.00576 and −.00667, a small defect consistent with finite-band or smoothed-volume evaluation.

## Disk dump replay

The disk replay uses the analytic circle, archived post-move values and the conditional mean tangent impulse. It approximates the old geometry, including the reach limit. Each column is paired within seed. The first column uses the old cutoff. The second gives the change from fixing it. The last two perturb only the hit continuation, either rotating the emission density toward the tangent by its first-order score or replacing the linear kernel by 9 − 12√u. The latter cancels the square-root moment at the cost of losing linear exactness.

| Side, seeds | Realised minus archived fit | Restore missed strip | Rotate emission | Square-root kernel |
|---|---:|---:|---:|---:|
| Hot, 8 | +.0133 ± .0025 | +.0027 ± .0006 | +.0004 ± .0004 | +.0007 ± .0015 |
| M25, 8 | +.0105 ± .0057 | +.0021 ± .0008 | +.0002 ± .0006 | +.0020 ± .0017 |
| Kn 10, 4 | +.0329 ± .0019 | +.0036 ± .0009 | −.0002 ± .0001 | −.0007 ± .0003 |
| M0.32, 8 | +.0074 ± .0110 | +.0048 ± .0043 | −.0036 ± .0025 | +.0096 ± .0026 |

M0.32 here has a 300-step capture, unlike the h1000 comparison. M3 has no local diffuse dump. In the manufactured momentum column the terminal velocity and wall impulse should cancel in the tangent limit. The M0.32 radius gives +.363 ± .130, worth checking with more samples. The hot and M25 side tests are noisy and consistent with zero. No change above explains the old positive side residuals.

## Volume checks

The previous hot-side rate experiment used 12 states and six pairs per state. Forward −.048 ± .006 versus adjoint about −.042 left about .006 unexplained, with 21% of the volume change excluded by the cap. It did not settle M25 or M3.

I reconstructed half the sum of the archived slot collision increments in each cell and held it fixed while changing the geometric derivative. The incoming dumps end at 0.6 m from the wall, so some cells are incomplete. The baseline reconstruction was −.04258 versus archived −.04526 hot, and −.06700 versus −.06713 M25. Exact circular arc integration instead of the smoothed derivative moved the side by −.00035 ± .00011 hot and −.00692 ± .00083 M25. Actual forward mesh volumes differenced at ±.05 changed it by +.00017 and +.00314. Their half outward/inward split was −.00047 and +.00850. These are fixed-weight tests. They do not capture how cell populations respond. The forward stratified volume is quantized, so shrinking the step arbitrarily is unreliable.

## A failed conservation identity

For a stationary wall, add b times terminal streamwise momentum and the corresponding b times wall impulse. The two telescope to b times incoming momentum. An elastic collision preserves the sum of the two incoming momenta. Its four-value difference must be unchanged for any b. The check concerns a local continuation, before any open-boundary loss.

In the two-particle example both nodes miss. After elastic scattering one ray hits a flat diffuse wall after its first move. The reference adds the increased future impulse but its smooth residual fit has never seen the matching loss of terminal momentum on that branch. The level-set estimator gives 1 for drag and **2 for the equivalent shifted bracket**, whose exact value is still 1. Subtracting a common linear momentum component estimated on the misses, reducing the impulse coefficient by the same amount, then restoring the analytic momentum gives 1 again. This uses the production field and mapped query.

On two cached hot states, three moves each, I set the post-collision value to streamwise momentum and supplied the matching wall impulse. The mean near-wall standard deviation of the one-step value error divided by stream momentum was 1.89% with circle flight and 0.072% with the hit map alone. Both should give zero. The flight run's mean capped side volume signal was +.0163 in window-equivalent units. This is a stress test with one collision substep and eight virtual partners. It does not measure the bias in physical drag.

The saved sphere state provides an independent check with a manufactured attenuated value, eight symmetry images of one state, own-cell fits and 80.1% area coverage. This proxy uses an untapered reference. In units of the absolute exact expansion volume term, the expansion error changed from −.082 to +.013 after adding one unit of momentum. Estimating a single slope on ballistic misses gave −.2721 and +.7279 respectively. Removing it made both errors −.056. The axial error was +.002 in both projected runs. The nose outgoing increment remained low at .823 of truth. The projection restores an identity but does not close the axial gap. Keep it experimental.

The next discriminating comparison is the physical drag response under this projection with identical sampled pairs, including outgoing increments in the position term. Use the same coefficient for both members and both sides of each collision, the mapped reward and the rest of the flight. A correction confined to one order term breaks that consistency. The existing paired band jobs can test the axial direction without an additional FD control.

## Reproduction

Run from the repository root in the JAX environment. The probes use CPU, local dumps and mesh builds. The momentum probe expects the cached four-step records of `known_value.py`. The incoming dump location defaults to `/mnt/c/fitlab_incoming`.

```bash
export PYTHONPATH=.:scratch/fitgate JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
python scratch/fitgate/band_report.py
python scratch/fitgate/disk_report.py
python scratch/flank/face_ladder.py
python scratch/flank/band_balance.py c10_hot_m2 c25_diff_m2 c10_diff_kn10_m2 c03_diff_m2
python scratch/flank/volume_balance.py --cache /tmp/volume_balance c10_hot_m2 c25_diff_m2 c10_diff_kn10_m2
python scratch/flank/ballistic_null.py
python scratch/flank/momentum_balance.py c10_hot_m2
for shift in 0 1
do
    python scratch/fitgate/volume3d_known.py 8 own 0 "$shift"
    python scratch/fitgate/volume3d_known.py 8 own 0 "$shift" --project
done
python -m pytest -q tests/test_mesh_adjoint.py -k silhouette
```
