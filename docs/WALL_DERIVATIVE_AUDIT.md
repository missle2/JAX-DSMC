# Derivatives of the outgoing wall state

The local Fitgate archive contains the December hitsel bins at h = .2 and all-hit shifts at .2 and .1. The December 16 convergence table reuses these measurements. I found no local auditfine, auditmixed or auditedges outputs or previous binned mapped_flight results. The cluster itself was not queried. The original [bin table](../scratch/fitgate/out/table3_hit_bins.csv) uses M10 specular hm and diffuse wf. Those FD error bars describe finite displacements of post-move positions. The switched body derivative, an artificial normal shift and an exact radius JVP have different meanings.

## Which derivative is being taken?

For incoming velocity a, outgoing b, impact normal n, radius R and remaining flight r, a unit radius change at fixed incoming ray gives

    τ' = 1/(a·n)
    n' = (a τ' − n)/R
    x_end' = (a − b) τ' + r b'
    b'_spec = −2 [(a·n') n + (a·n) n'].

The first term of x_end' is 2 n for specular reflection. The normal in the FD probe is evaluated at the endpoint. For diffuse continuation the solver freezes b, so b' = 0 in this expression. The post-hit law has a separate score and the immediate impulse differentiates the sample. A normal shift alone cannot check that composite.

[wall_geometry.py](../scratch/fitgate/wall_geometry.py) uses the recorded body events and level-set JVPs for eight seeds each. The level-set crossing clips the derivative by min(1, |a·n| / (.01 |a_xy|)). For a disk this multiplies the whole formula, including the turn. Mean of per-seed relative RMS errors against the stored tangents follows.

| M10 | Hits | Fraction clipped | x before clip | x with clip | b with clip |
|---|---:|---:|---:|---:|---:|
| Specular | 468780 | .000051 | .00915 | 1.25e−6 | 3.62e−5 |
| Diffuse | 942557 | .000086 | .462 | 7.45e−8 | both zero |

The stored gradients used to price this difference are older, no-map production gradients. The recorded x contribution minus the unclipped analytic one is −.00000051 ± .00000064 specular and −.00522 ± .00309 diffuse (one seed SE). This high-variance tail does not justify removing the regularization. With the same clip both differences are below 1e−8. This checks regular hit kinematics only. It excludes hit creation, timing rewards, scores and fitted slope accuracy.

## Rotated frame and tangent errors

The curved test in [test_wall_shift.py](../tests/test_wall_shift.py) takes settings from cellwf_split_pool_plane. It uses frame_gradients on a disk with pooling, the plane cutoff, adaptive degree and guard, and applies wall_split. For a Cartesian offset (d,s) from (3.01,0), let u,w be local normal and tangent velocity on the disk. Set

    G(x,v) = d (1/2 − w²) + s u w
    V(x,v,t) = G(x−tv,v).

Recompute the frame at the foot. At the query both offsets vanish, so the exact velocity derivative and frame connection vanish. The Cartesian tangent is u w, normal is 1/2 − w² and timing is −u/2. Central differences check both timing and normal. At (u,w) = (.25,±1) the exact normal is −.5 for both. The guarded cubicv fit gives +.00624 and +.48486, the guarded full cubic gives −.500001 for both. Both give +.5 at normal incidence. Both enforce transport to roundoff. The error in the reconstructed normal is exactly −w/u times the tangent error here. Rotation handles the derivative of the velocity coordinates. A slope that varies with velocity in those coordinates still needs mixed terms. This dense test does not establish that a full cubic is safe on sparse hits.

## Why the point where the increment is sampled matters

Let V_k be the pre-collision continuation and C_k its additive increment relative to streaming. Assume no intervening event along the outgoing ray and a fixed velocity. Write X = x_wall + v Δt. For residual time uniform on [0, Δt] at fixed hit and velocity, the derivative of the mean under an advance along v is a boundary difference. With right traces for positive shifts,

    D_v mean V_k = [V_k(X) − V_k(x_wall)] / Δt
                 = −C_k(x_wall)/Δt − [V_{k+1}(X) − V_k(X)]/Δt.

This follows by translating the limits of the flight integral and applying V_k(x_wall) = C_k(x_wall) + V_{k+1}(X). The spatial and temporal evaluations are at opposite ends. This gives a reason to test the wall source. It does not identify the current timing column with the second term, nor establish uniform phase conditional on the hit. Endpoint-dependent bins, weights or a changing operator require separate treatment.

For a stationary 1D ray with speed u > 0, give reward Δt at each endpoint before a plane at a > 0. The exact value is Δt max(0, ceil((a−x)/(u Δt))). Uniform phase gives mean normal derivative −1/u. Applying the pointwise split with each endpoint's own reward gives −min(1,a/(u Δt))/u. At a quarter flight this loses 75% even with perfect values. A wall reward recovers the exact result. A second test uses smooth unsteady data to check the time index and sign. These are manufactured discrete sources, not measured collision errors.

[wall_phase.py](../scratch/fitgate/wall_phase.py) backtracks the actual archived rays to the analytic circle and uses the 0.5 m grid. Each entry is a mean over eight seeds. The last columns are the probability of changing endpoint cell under a radial shift divided by h, in inverse metres.

| M10 bin | Hit to endpoint changed cell | h=.2 | .1 | .025 | .003125 |
|---|---:|---:|---:|---:|---:|
| Specular nose near-normal | 40.59% | 3.00 | 4.10 | 5.69 | 7.34 |
| Specular 22–45° near-normal | 9.04% | 1.97 | 2.25 | 2.34 | 2.38 |
| Diffuse nose oblique | 10.36% | 4.08 | 5.98 | 10.59 | 19.55 |
| Diffuse 45–90° oblique | 2.29% | 2.85 | 3.22 | 3.82 | 4.98 |

The grid plane at x=2 touches the disk at the nose. The crossing frequency there is still changing substantially even below .025. This measures exposure to discrete interfaces, with no information about signed jump sizes. It cannot be used to rescale drag. Simple two-step extrapolation of the all-hit shift cannot settle the individual bins. A useful control is the 22–45° specular near-normal group, where the geometric rate levels off much earlier.

## A specular rotation invariant after the remaining flight

Write J for a counterclockwise quarter turn, x for the endpoint relative to the center, and b = u n + w Jn with u > 0. At a regular hit without clipping the radius JVP can be written exactly as

    Ω = −2w/(R u)
    b' = Ω Jb
    x' = 2 b/u + Ω Jx.

Indeed x = R n + r b and 2 b/u + Ω R Jn = 2 n. The full continuation response is therefore

    2 (b·g_x)/u + Ω [(Jx)·g_x + (Jb)·g_v].

A transport correction enforces the first scalar. The second is a simultaneous rotation of position and velocity. For a rotationally invariant continuation it must vanish. For general drag it should retain the fitted angular variation at fixed local velocity. At the endpoint the frame chain rule already accounts for the rotation of velocity. A correction parallel to x leaves that angular variation unchanged. A correction parallel to the previous impact normal changes it by the correction magnitude times (Jx)·n = −r w. The distinction vanishes for normal incidence or zero remaining flight.

A test differentiates the exact reflected ray by central differences for H = x cross b. H is independent of the radius. Add a unit radial gradient error at the endpoint while retaining the exact velocity derivative. Both the initial erroneous fit and the true gradient respect joint rotations. Both transport corrections restore b·g_x = 0. For R = 3, u = .25, w = 1 and r = .1, the impact-normal correction induces a spurious radius derivative −.301764. The endpoint correction gives zero. Both give zero without the injected error. This tests a response to fit error, not a failure of exact specular reflection.

[wall_endpoint.py](../scratch/fitgate/wall_endpoint.py) changes only the projection direction to the analytic radial endpoint normal for outgoing disk hits. It keeps the original hit selector, node plane, rotated fit, collision location, mapping, reward, order, frame derivative and extrapolation guard. The diagnostic is restricted to the circle and a single reduced seed per invocation. The proof uses specular reflection. Diffuse continuation does not have the same joint rotation cancellation because the velocity draw is frozen and scored separately.

## Reproduction

From the checkout root with the JAX environment active, use the following commands. The geometry and phase scripts require the local slim dumps.

```bash
export PYTHONPATH=.
export JAX_PLATFORMS=cpu
python -m pytest -q tests/test_wall_shift.py tests/test_wall_frame.py tests/test_wall_reference_consistency.py
python scratch/fitgate/wall_geometry.py
python scratch/fitgate/wall_phase.py
out=scratch/fitgate/local_run/phase
for gate in c10_spec c10_diff
do
  python scratch/fitgate/reference_gate.py --gate "$gate" --seeds 0 1 --smoke --mixed --wall-bins --modes mapped_flight --out "$out"
done
python scratch/fitgate/wall_endpoint.py --gate c10_spec --out "$out"
python scratch/fitgate/wall_bin_checks.py "$out"/matched/*.jsonl "$out"/endpoint/matched/*.jsonl
```

## Current matched Fitgate replay

One M10 seed per wall, reduced density, 190 warmup steps, 40 captured, last 20 tallied. These are paired diagnostics within mapped_flight. They use the rotated cellwf variants, the current wall partner and timing logic and the wall-specific mapping. Mixed changes cubicv to cubic on the own-increment framed slope fit. The basis change affects both x and v. The four fits share a captured forward and backward for each wall. The [bin checks](../scratch/fitgate/wall_bin_checks.py) verify equal counts, sums by both partitions, equal tangent contributions for own and wall, and equal timing plus collision contributions for own and mixed.

| Sum or derivative | Own | Wall | Mixed own |
|---|---:|---:|---:|
| Specular nose oblique, 3 hits | −.33046 | −.33045 | −.00262 |
| Specular normal shift, 575 hits | −.24905 | −.24624 | +.03289 |
| Specular radius total | +.90648 | +.91209 | +.94058 |
| Specular sine 2 total | +1.14319 | +1.14035 | +.17614 |
| Diffuse nose oblique, 121 hits | +.01868 | −.03797 | +.00801 |
| Diffuse normal shift, 681 hits | −.05036 | −.07442 | −.08317 |
| Diffuse radius total | +.43008 | +.41889 | +.37101 |
| Diffuse sine 2 total | −.21418 | −.16104 | −.23719 |

Specular own to mixed changes the radius position term by +.57445 and velocity term by −.54035. This large cancellation is one reason to keep the angular and symmetry tests even when the radius total looks stable. At the oblique nose the shared timing plus collision term is −.001099. The endpoint experiment changes the own nose value to −.32838, radius to +.90975 and sine 2 to +1.14276. The nominal objective and every term outside pathwise_x agree within 1e−10. Correcting the rotation invariant alone barely changes the anomaly in this seed.

For diffuse the largest nose change here is from collision sampling. At 45–90° oblique, mixed moves the own estimate from −.00284 to −.02537 while wall gives −.00206. The older, longer runs have different state distributions. Comparing these numbers directly to historical FD would be misleading.

Keep the submission unchanged. Next compare the joint position and velocity projection per hit, the upper tail of its absolute value, the guard fallback degree and the sine control for the two framed bases on matched full-density seeds. Use the own versus wall contrast separately. Keep the smaller per-bin FD shifts on the same physics and horizon. A single sparse seed cannot decide either basis accuracy or FD convergence.

## Update for the paired slope experiment

### Does full cubic improve the existing FD comparison?

The [local 80-step M25 sweep](../scratch/fitgate/local_run/local.csv) has four old flight adjoints and six switched FD seeds. These numbers use h = .05 and the own increment. The uncertainties on gaps are one standard error including the overlapping seed IDs.

| Model | Radius | Radius gap | cos 2θ | cos 2θ gap |
|---|---:|---:|---:|---:|
| FD | 4.154 | | −7.192 | |
| Flight cubicv | 4.353 | +.199 ± .373 | −6.897 | +.296 ± .357 |
| Flight cubic | 4.269 | +.116 ± .427 | −7.072 | +.120 ± .342 |

The old flight mean is closer with cubic at both h = .05 and .1. The paired change on seeds 0, 1, 2, 4 is −.084 ± .086 on radius and −.176 ± .034 on cos 2θ. Resolving a change in estimator does not resolve the FD gap. On these four seeds the sine control RMS increases from .303 to .529 and the h = .05 radius mean absolute per-seed discrepancy increases from .838 to .862. Per-seed errors include substantial FD noise.

For the [current mapped_flight replay](../scratch/fitgate/local_run/local80/matched/map_comparison.csv), only seed 0 is available at this resolution. Its cubicv and cubic values are 4.165 and 3.900 for radius, −7.191 and −7.441 for cos 2θ. The six-seed FD means at .05 favor cubicv. Comparing to the single overlapping seed's own FD (5.026 and −7.300) also favors cubicv at .05. At .1 the FD seed means are 3.982 and −7.241, so the radius ranking reverses. There are no same-horizon M10 FDs for the short slope experiments. Keep the baseline until the paired cluster results are available.

### Guard on derivative amplification

In scaled local coordinates, write F for the design, W for diagonal tricube weights, M = FᵀWF + ridge = LLᵀ and D for the feature Jacobian at the query. The fitted gradient is Dᵀ M⁻¹ Fᵀ W y. For independent unit-variance node noise, its covariance is bounded above by Dᵀ M⁻¹ D since 0 ≤ W² ≤ W and the ridge is positive semidefinite. Its trace is bounded by

    G = ||L⁻¹ D||²_F.

The optional slope32 test requires G ≤ 32 alongside the original guard32 on value leverage, adapt1.5 on node count and pooled one-sided selection. We reuse the existing triangular whitening matrix. Each leading prefix gives one degree's bound. All components and targets use one degree. A rejected cubic tries a full quadratic, then a plane, then a constant. The constant still receives the subsequent transport correction. The threshold 32 is an initial variance budget in scaled coordinates, chosen independently of the FD gaps. It is not a bound on the final physical derivative. In particular the frame chain rule, division by normal speed, correlated costates and actual target scale can all amplify the result.

On synthetic data a central query near three x planes has a cubic slope of −100 from aliased linear and cubic columns. The slope guard recovers the separately fitted quadratic. If even the linear slope is ill-conditioned the guard returns the cell mean. On the dense curved test it still recovers −.5.

The offline [support probe](../scratch/fitgate/slope_support.py) samples 512 actual hits per gate from seed 0. It uses the archived pools, analytic disk normals and a reference frame per query. The solver uses a reference per queried cell and the level-set normals. This is a check on support, not a replay of the adjoint. All sampled queries selected full cubic under the existing count and value guards.

| Gate | Median G | Max G | Cubic retained | Quadratic fallback |
|---|---:|---:|---:|---:|
| M10 specular | 5.01 | 197.5 | 479 | 33 |
| M10 diffuse | .215 | 30.2 | 512 | 0 |
| M25 specular | 1.54 | 1756.8 | 475 | 37 |

Run `PYTHONPATH=. python scratch/fitgate/slope_support.py` with the slim archives. For the paired cluster replay see [the launch instructions](WALL_REFERENCE_MATCHED.md#cluster-validation). The experiment supersedes the earlier recommendation to leave the matrix unchanged.

### Prior cubic experiments and paired effects

The earlier [volume gate](../scratch/fitgate/volume_gate.py) changed the collision interpolant itself. Running [volf_scan.py](../scratch/fitgate/volf_scan.py) shows the all-cell prediction moved by +.0026 ± .0011 for M10 specular and +.0014 ± .0016 for diffuse on eight paired seeds. The diffuse mean went from .1225 to .1239 against .0828 ± .0020 FD. The [December x-v probe](../scratch/fitgate/props_xv.py) also changed the collision field. Neither isolates the outgoing wall gradient. The current experiment holds the collision fit at each backward mode's original degree and changes the derivative fit on leaving nodes. The older mixed pilot already included the rotating frame. The new ingredients relative to that pilot are the derivative guard, endpoint projection and a separate slope basis that leaves silhouette values untouched.

For each seed form (full cubic − cubicv) on the new backward minus the same difference on the old one, using the framed own increment. This cancels a shared FD and any common additive offset. It tests whether the change moves the two estimates differently. It cannot establish accuracy by itself.

| M25 backward comparison | Seeds | Radius interaction | cos 2θ interaction |
|---|---:|---:|---:|
| 80 steps, flight minus unmapped base | 4 | +.0444 ± .1791 | +.0295 ± .0616 |
| 80 steps, mapped flight minus legacy | 1 | +.5188 | +.1978 |
| 40 steps at lower density, mapped flight minus legacy | 1 | −.2118 | −1.0732 |

On the 80-step mapped seed the cubic radius changes 3.328 → 3.900 and cubicv changes 4.112 → 4.165. On cos 2θ they change −7.656 → −7.441 and −7.208 → −7.191. Cubic recovers much of the gap but cubicv remains closer to both .05 FD means. The 40-step and 80-step rows share seed ID 0 and differ in warmup, horizon and density. Their disagreement is a sensitivity warning. No general advantage for cubic from the recent collision changes is established.

### End-to-end slope checks

[Reduced M10 replay](../scratch/fitgate/local_run/slopes/matched/summary.csv), mapped_flight seed 0, 40 steps and the same window as the earlier smoke experiment. The three original fits reproduced all five controls within 1e−10. The six new estimates matched the original framed own split in every term except pathwise position and velocity to that tolerance. Neither run had stuck particles. The historical mixed diffuse radius had a silhouette change of −.00794 that the new slope-only comparison removes.

| Fit | Spec radius | Spec cos 2θ | Spec sin 2θ | Diff radius | Diff cos 2θ | Diff sin 2θ |
|---|---:|---:|---:|---:|---:|---:|
| Original framed own | .9065 | −1.2734 | 1.1432 | .4301 | −.3451 | −.2142 |
| Endpoint only | .9097 | −1.2696 | 1.1428 | .4223 | −.3526 | −.2175 |
| Full cubic | .9406 | −1.1974 | .1761 | .3789 | −.3362 | −.2547 |
| Guarded cubic | .9181 | −1.1886 | .0683 | .4131 | −.3502 | −.2162 |
| Guarded endpoint | .9180 | −1.1885 | .0683 | .4058 | −.3571 | −.2191 |
| Guarded endpoint wall | .9236 | −1.1787 | .0657 | .3955 | −.4529 | −.1658 |

The sine derivative has zero expectation by symmetry. The substantial reduction on the specular sample does not carry over to diffuse. These are single-seed screens. Reproduce with the following commands.

```bash
export PYTHONPATH=.
out=scratch/fitgate/local_run/slopes
for gate in c10_spec c10_diff
do
  python scratch/fitgate/reference_gate.py --gate "$gate" --seeds 0 1 --smoke --wall-slopes --modes mapped_flight --out "$out"
done
python scratch/fitgate/reference_report.py --out "$out/matched" --smoke
```

## Diffuse attribution

The local seed's guarded sine error is −.21619, of which −.17594 is pathwise position. Common terms sum to −.04025, including timing −.27362, silhouette +.17389 and fitted order +.08249. These are noisy cancellations on one short seed. The 300-step archive predates mapped flight.

On each control's 32 archived diffuse wf seeds, [diffuse_projection.py](../scratch/fitgate/diffuse_projection.py) verifies every non-position term used in the totals agrees across the five fits. Each row changes one setting. Parentheses give the paired change from the preceding estimator ± one seed SE.

| Estimator | Radius | cos 2θ |
|---|---:|---:|
| Switched FD at .05, 128 seeds | .47812 ± .00430 | −.55064 ± .00407 |
| Lab along, own | .44911 | −.56122 |
| Lab along, wall | .47336 (+.02425 ± .00214) | −.56219 (−.00097 ± .00285) |
| Lab split, wall | .38696 (−.08641 ± .00922) | −.52561 (+.03657 ± .00866) |
| Framed split, wall | .44516 (+.05820 ± .00022) | −.47600 (+.04961 ± .00019) |
| Framed split, own | .42073 (−.02443 ± .00392) | −.48631 (−.01031 ± .00396) |

The frame shift compensates part of the radius loss and increases the mode-2 discrepancy. Changing frame also changes the selected nodes. The whole observed shift cannot be assigned to the rotation chain rule alone.

For V = lab v_x at the +x axis, the fixed-local-velocity tangent derivative is −w/r. The velocity rotation contributes +w/r. Their sum must vanish. Omitting the first term creates a normal error −w²/(ru), even in the outgoing tangent speed w. With Rayleigh u and Gaussian w this has finite mean but divergent second moment in the ideal uncapped model. The sign is local to this manufactured field. The test in test_wall_shift.py gives normal slopes −1.226 and −1.350 on two oblique rays instead of zero. The guarded mixed fit reduces them to −.0142 and −.0114. The frame connection is necessary. The problem arises when its counterpart is poorly represented.

As a scale check on eight other diffuse slim dumps, project just the analytic connection computed with the stored lab velocity gradient through the split and contract with the actual radius and cos 2θ displacements. This gives +.07581 and +.04645. The latter is near the observed +.04961. This substitutes a lab gradient and ignores the complementary refit, so it is evidence of plausible magnitude only. The same proxy exists in specular flow, where the pathwise velocity term can cancel a large position term. The diffuse continuation freezes velocity and uses a separate score, so the fitted velocity term cannot provide that cancellation.

For both projections the constraint is v·g = −T. At fixed raw fit g₀ their difference is (T + v·g₀)(v/|v|² − n/u) with in-plane velocity v. In the eight diffuse dumps, u/|v| < .1 accounts for .5% of hits and 67% of squared per-hit changes on cos 2θ. This diagnoses tail sensitivity, not the sign of the bias. The offline calculation uses the raw lab fit and own increment. Run `PYTHONPATH=. python scratch/fitgate/diffuse_projection.py` to reproduce.
