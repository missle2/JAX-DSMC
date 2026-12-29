# Two-particle transport over the drag window

This extends [the short and truncated return tests](DIFFUSE_SUCCESSIVE_RETURNS.md). All changes are offline. The physical tests use measured adjoints from the particle archives. The full-domain test uses a discrete slab with independently differentiated wall impulse.

## Backward update

Let F be the value after the collision stage, including the next move's reward and the transported later value. A collision outcome (i,j) → (a,b) contributes

    D = [F(a) − F(i)] + [F(b) − F(j)]
    C(i) += rate × population(j) × D
    C(j) += rate × population(i) × D
    V = F + C

Here a is evaluated at i's position and b at j's. The discrete example enumerates each incoming pair once per outcome. For virtual samples in the solver, each tagged particle draws its own partners and only receives its own update. The weight includes the stage size, sampling normalization and collision rate. The production implementation already evaluates the four terms in ensemble_device._partner_pass. Both partner gain and partner loss are inside the recorded node_coll. Adding a separate partner term to that array would count it twice.

[return_pairs.py](../scratch/flank/return_pairs.py) implements the recurrence on a finite state space, including streaming and diffuse reflection. The nonlinear forward enumerates the population fluxes. The adjoint runs from zero terminal data through all 300 moves, with left-wall drag active for the final 200. Six centered differences of mass-preserving initial-population perturbations give relative vector error 7.94e−9 with both partners and .382 with only the tagged response. Swapping labels, collision invariants and reconstruction from stored sources pass. This checks the algebra. The fixed-speed slab has a single energy shell and cannot validate the DSMC collision rate or disk shape gradient.

## What can be carried through the archived window

For a free outward ray on the convex disk, F at step s is V at the next point on the ray. V at step 299 is zero after the last move. Follow the ray for up to 299 more moves. Once it leaves the recorded strip the remaining value must be estimated. Use decreasing weights w, initially one, with a cubic smoothstep from one at .40 m to zero at .58 m from the wall. Accumulate

    Σ_s w_s C_s + Σ_s (w_previous − w_s) V_s .

With exact data this telescopes to the starting value. The second sum transfers weight to the measured continuation at the same step, so an exactly uniform solution acquires no spurious spatial derivative. Queries beyond .58 m clamp the radial feature at .58. There is no extra survival factor. This takes one pass along the ray and no partner quadrature per query. The history already contains the effects of later scatters.

The actual dump test uses opposite seed parities for training and evaluation with 10-step bins. The native code matches the original feature convention, including tanh(|vz|/2) in raw velocity units. This feature is close to saturation for most particles. Changing the scaling would require refitting. Native and Python queries agree through 299 remaining moves. A time-varying exact solution checks terminal handling and strip matching. The first-12 comparison now excludes any fitted step-299 source.

The following diagnostics average per-history statistics over every saved hit. The identity check follows the original slot until its velocity or predicted position changes or it disappears. The band fraction uses hypothetical uninterrupted rays. The last two columns score the matched model against actual hit_lam.

| Case | Histories | Followed 12 moves | Relative RMS identity residual | Reach band before terminal | Relative RMS prediction error | Predicted / measured mean |
|---|---:|---:|---:|---:|---:|---:|
| Hot | 8 | 53.0% | 1.05e−9 | 87.4% | .709 | 1.007 |
| Kn 10 | 4 | 93.6% | 8.52e−10 | 76.7% | .961 | .987 |
| Mach 25 | 8 | 48.2% | 1.65e−9 | 47.2% | .953 | .431 |

The hot 12-step model previously scored .696. Extending the horizon preserves the observed identity but does not improve prediction. In particular the Mach 25 mean is poorly recovered. Strip dumps only support a frozen backward replay. They omit exterior states and the separate pair contributions needed for a new coupled backward solve or an isolated partner ablation on the same physical runs.

## Position-gradient screen

The [paired slopes](DIFFUSE_WINDOW_SLOPES.csv) are in R/J units. Each reference is subtracted inside the weighted fit, then its derivative is restored at each hit. Timing and the parallel transport constraint are held fixed. The sampled phases match the earlier tests, 12 steps per hot history and four per history elsewhere. The horizon at each step spans the remaining window. Add the mean paired change to the realised-miss minus FD gap and divide by its original combined standard error. These projections use separate ensembles and omit uncertainty from the learned correction. The folds share training data.

| FD .05 | Radius | Mode 2 | Nose | Side |
|---|---:|---:|---:|---:|
| Hot existing | 1.37 | −1.45 | .22 | 2.35 |
| Hot matched | 1.38 | −1.33 | .21 | 2.22 |
| Hot matched with reflection | 1.09 | −1.13 | .21 | 1.94 |
| Kn 10 existing | .63 | −.32 | .22 | .71 |
| Kn 10 matched | −.28 | −.93 | −3.05 | .55 |
| Kn 10 matched with reflection | −.20 | −.82 | −2.69 | .52 |
| Mach 25 existing | .45 | −.40 | .17 | .63 |
| Mach 25 matched | −1.03 | −1.18 | −.90 | −.32 |

Reflection averages the two learned fields at (y,vy) and (10−y,−vy) by zeroing odd basis products. Drag and these controls are even under this transformation in expectation. The check was run on the two failing cases. The hot side change with reflection is −.0090 ± .0075 across histories, so the apparent crossing of two standard errors is marginal. At FD .1 the reflected hot side is 1.47 and the reflected Kn 10 nose is −4.42. Mach 25 matched mode 2 is −1.89 at .1.

## What drives the change

[transport_split.py](../scratch/flank/transport_split.py) contracts the restored spatial derivative with the saved displacement projected perpendicular to flight. Subtracting the paired change recovers the slope that the fit assigned to the same reference. Each row below uses the unreflected model in R/J units. The first two columns isolate the weighted collision sum. The exit column is the additional change from matching the continuation.

| Control | Direct source slope | Fitted source slope | Difference | Exit change | Total change |
|---|---:|---:|---:|---:|---:|
| Hot side | −.02444 | −.01865 | −.00580 | +.00284 | −.00296 |
| Kn 10 nose | −.02444 | −.00673 | −.01771 | −.00102 | −.01873 |
| Mach 25 radius | −.12313 | +.02385 | −.14698 | +.02136 | −.12562 |

The Kn 10 nose already shifts −.01367 ± .00139 with only the first 12 increments. The full matched shift is −.01873 ± .00142. The discrepancy survives reflection and appears well before the exit closure. The observed slopes establish that the local fit attenuates this reference. They do not establish that the reference derivative is physically correct. In Mach 25 the long source sum even reverses the sign relative to its fit, with poor prediction of the mean.

Keep the production solver and collision order unchanged. The combined screen fails, so there is no NERSC submission script. The most discriminating next measurement is the Kn 10 nose derivative of the first 12 increments at displaced outgoing queries, with fixed virtual partners and common scatter draws. Retain separate tagged and partner contributions in a short full-state capture so the measured derivative can be compared to both slopes above. The existing strips conflate those contributions.

## Reproduction

With the repository JAX environment active and the same mounted dumps and local band results as in the earlier report, run from the repository root. The first two replay commands fit and save the coefficients used by the remaining checks.

```bash
export PYTHONPATH=.:scratch/fitgate:scratch/flank OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu
g++ -O3 -std=c++17 -shared -fPIC -Wall scratch/flank/return_transport.cpp -o /tmp/return_transport_v2.so
python scratch/flank/return_pairs.py
python scratch/flank/check_return_transport.py
python scratch/flank/return_transport.py 25 c10_hot_m2 --refit
python scratch/flank/return_transport.py 75 c10_diff_kn10_m2 c25_diff_m2 --refit
python scratch/flank/return_transport.py 25 c10_hot_m2 --mirror
python scratch/flank/return_transport.py 75 c10_diff_kn10_m2 --mirror
python scratch/flank/transport_holdout.py c10_hot_m2 c10_diff_kn10_m2 c25_diff_m2
python scratch/flank/transport_split.py c10_hot_m2 c10_diff_kn10_m2 c25_diff_m2
python scratch/flank/transport_report.py /tmp/window_slopes.csv --mirror
```

The [nose investigation](DIFFUSE_NOSE.md) isolates the shortest radial mode and tests the correction on the saved disks.
