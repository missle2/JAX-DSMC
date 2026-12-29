# Where the diffuse gradient fails

See the [outgoing return and slope investigation](DIFFUSE_RETURN_SLOPE.md) for follow-up tests with collision order held fixed.

## Directional evidence

The sign here is adjoint minus switched finite difference. Form combinations within a history before estimating the standard error. The sphere has eight realised adjoints at fnum .4, 14 shape FD histories at .33 and eight shift FD histories. Treat the ensembles as independent. FD steps probe truncation and sampling sensitivity. The combinations of separate FDs are approximations to directional derivatives.

Write μ for the outward normal along the flow. Expansion E and stretch T have approximate speeds 1 and (3μ²−1)/2 on the sphere. Thus P = (E+2T)/3 weights the two poles by μ² and S = 2(E−T)/3 weights the sides by 1−μ². These are broad overlapping weights. X is a shift along the flow, with speed μ.

| Sphere gap | P | S | X |
|---|---:|---:|---:|
| Realised .02 | −.117 ± .021 | +.040 ± .023 | +.064 ± .028 |
| Realised .01 | −.095 ± .032 | +.023 ± .031 | +.151 ± .045 |
| Fitted .02 | −.095 ± .019 | −.079 ± .023 | |
| Realised minus fitted, paired | −.022 ± .007 | +.118 ± .003 | |

At .02 the stretch error is P−S/2 = −.137. The side contributes −.020. An equator-only error would give T = −E/2, opposite in sign to the observed stretch error. A negative error on the upstream face gives positive X, consistent with both steps. X alone cannot localize it, and translation in a finite box with fixed cells need not be a null. Bend is consistent with zero. The narrow spatial interpretation is underdetermined.

For the disks P and S are (radius ± mode2)/2. Nose and side use max(−μ,0)⁴ and (1−μ²)². The additional oblique moment 4(S−side) is too noisy to separate a peak from a shoulder. Each row has four current adjoint histories in R/J units at .05.

| Disk | P | S | Nose | Side |
|---|---:|---:|---:|---:|
| Hot | −.005 ± .018 | +.037 ± .019 | +.005 ± .021 | +.052 ± .022 |
| M25 | +.012 ± .058 | +.026 ± .030 | +.008 ± .048 | +.016 ± .026 |
| M3 | +.120 ± .105 | −.010 ± .014 | +.117 ± .097 | +.002 ± .015 |
| Kn 10 | +.005 ± .006 | +.012 ± .025 | +.001 ± .006 | +.018 ± .025 |

Hot side stays positive at .1 and .025 (+.037 and +.055). M3 side changes sign with step. Older fitted histories support a side excess in some cases but differ in nominal objectives. Keep their paired interventions separate.

## Four tests

The correction required on the sphere at .02 is **(+.117, −.040, −.064)** in P,S,X order. The following changes are measured in a manufactured one-collision problem. They are sensitivity tests, with no calibrated conversion to the real gradient. In particular its guarded order is (.946,1.251,−1.349) versus (.117,.691,−.316) in the history. The disagreement itself limits predictions.

Use one saved sphere cloud, eight symmetry images, 1168 usable impending hits out of 1184 (146 distinct usable hits), 32 emitted draws per hit, eight partners per slot and four draw seeds. The drag from the snapshot is 2.288. Errors across draws omit gas-state uncertainty. The known continuation is B=a+b v_x with a/U=(.25−.45μ) exp(−distance/.25) and b=−.27(1−.6μ) exp(−distance/.25). A future diffuse hit adds a tapered (1−b) times mean impulse. The immediate map uses mean thermal velocity for the fitted residual. The collision kernel, split fit and bounded query use solver code. The spherical ray, taper and source sampling are diagnostic approximations. Time and perpendicular gradients stay fixed.

The baseline uses the direct wall source from fitted values for position and guarded order. Its error is (+.111,+.175,−.169). Percentages measure reduction of the Euclidean norm of that mean error across the three controls. They depend on the chosen controls and apply only to this manufactured baseline.

| Intervention | ΔP | ΔS | ΔX | Synthetic reduction |
|---|---:|---:|---:|---:|
| 1. Exact outgoing position source | −.006 | −.025 | +.010 | 9% |
| 2. Share only outgoing increment | +.097 | +.125 | −.134 | −77% |
| 2. Evaluate both order limits directly | −.094 | −.155 | +.148 | 87% |
| 3. Supply local jump coefficient to flight reference | −.019 | +.053 | −.001 | −12% |
| 4. Project common momentum | −.070 | −.060 | +.084 | 44% |
| 4 and both direct limits | −.143 | −.234 | +.214 | 70% |

### 1. Position source

Production uses the slot increment except where the thin-layer gate mixes in the wall source. Moving the query from the post-hit endpoint to the wall with the partner distribution fixed gives (−.178,−.151,+.230) fitted and (−.148,−.121,+.191) exact. This tests spatial dependence separately from changing cell membership. The transport equation holds at the point of evaluation, so the difference alone does not identify which point is correct for the discrete forward.

In older paired circular histories, swapping only the along-flight source from slot to wall changes the hot, M25 and M3 side bumps by −.0038, −.0028 and −.0027. Reconstructing the normal derivative with the transport equation instead changes them by −.0185, −.0291 and −.0461, with nose changes +.0267, +.1565 and +.1051. The latter could remove roughly a third of the hot discrepancy on that scale while harming the nose. The small source-only effect and large reconstruction effect make the perpendicular or tangential slope worth isolating.

### 2. Order and outgoing transport

With G = v_in·v_out / |v_out|² and C = dt L*V, suppress the common factor 1/(|v_in·n| dt). Position contributes (G−1)C_out and order contributes C_out−C_in. Their sum must reduce to G C_out−C_in when evaluated at a common point. Keep G inside the thermal expectation.

Set a=b=0 so the reference is exact. Guarded order still errs by (+.063 ± .017,+.127 ± .015,−.105 ± .022). Direct evaluation restores the known result to roundoff on identical pairs. With the layer, incoming and outgoing errors partly cancel, (+.208,+.288,−.301) and (−.102,−.139,+.142). Replacing one breaks that cancellation. Even replacing both has the wrong polar sign for the real sphere. Older paired disk runs changing both order and along-flight source increase side by .028, .087 and .100 for hot, M25 and M3. Removing the guard alone leaves sphere gaps (−.104,+.108) in P,S.

### 3. Grazing continuation

The local flight jump correction reverses sign when b reverses. Separately, integrate the realised silhouette over a ring of rays with sin² incidence tilt .12, chosen to put 6% of the tangent weight on P. Include the 3-D impact-plane Jacobian 1±d. The hit normal changes by order √d. Scale to the observed 4.6515 silhouette total. At width .03 the exact-minus-band correction for the layer is (−.007,−.109,+.0005). Halving width leaves −.076 on S. Cancelling the square-root moment on the hit side leaves −.013 at .03. This example is sensitive to the chosen angular gradient in a. Actual hot and M25 dump reweighting moved side only +.0007 and +.0020, respectively.

A separate exact null sets terminal value to v_x. Wall impulse plus terminal momentum must equal incident momentum. Using the tangent reward with the finite-band emitted velocity produces a spurious **−.0282 side** in the same beam normalization. It falls to −.0198 at half width. Subtracting terminal momentum before averaging and restoring its tangent limit cancels it to roundoff. This demonstrates a finite-band error independent of the fit. A physical continuation need not contain a unit momentum component. Specular reflection has zero impulse at exact tangency, so the finite diffuse jump is absent.

### 4. Momentum projection

A constant b=−.27 and a=0 are recovered exactly with projection and both direct limits. The varying layer instead gives global miss regression −.476, influenced by spatial variation in a and the local velocity distribution. Projection alone pushes the polar term the wrong way. The earlier conserved-field test also fails for specular reference fits. This supports keeping the null test and cautions against a global correction.

## Decision

Keep the realised miss for further tests. No tested replacement accounts for all three sphere moments and the disk controls. For the next replay, separate the fitted transverse-to-flight gradient from the collision source at identical post-hit endpoints and record the contribution versus μ and incident normal speed. Use a known spatial continuation and include specular as a control. A uniform multiplier on position, order or silhouette cannot produce opposite P and S changes, since each measured term has the same sign in both moments. Volume has the correct signs but would need changes of approximately 94% on P and 22% on S. The [earlier volume checks](DIFFUSE_BAND_AUDIT.md) constrain geometric weights more strongly than the value field.

## Reproduction

From the repository root with the JAX environment active, using CPU only.

```bash
export PYTHONPATH=.:scratch/fitgate JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
python scratch/flank/spatial_response.py
python scratch/flank/tangent_response.py
for law in layer zero reverse constant
do
    for seed in 0 1 2 3
    do
        bash ../run_locked.sh cpu python scratch/flank/wall_response.py --law "$law" --seed "$seed" >"/tmp/span_${law}_$seed"
    done
    python scratch/flank/response_summary.py /tmp/span_${law}_[0123]
done
```
