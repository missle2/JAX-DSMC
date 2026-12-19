# Wallfocus validation

From the synced cluster checkout, run

```bash
bash examples/mesh/cluster/submit_curc.sh wallfocus wallfocusfd
```

The launcher selects 48 GB for the eight adjoint shards and 24 GB for the 76 forward shards. Prioritize the expensive failures with `ONLY='^(order_dense|order_fast|early_spec|flank_dense|flank_fast)_'` before the command if capacity is limited. Outputs are separate from wallnext under examples/mesh/results/fitgate/focus. No production solver change or guarded total is selected by this job.

## What the archive establishes

The [wallnext](WALLNEXT_RESULTS.md) M3 diffuse result suggested an unstable order fit. Of the local diffuse compact archives only c25_diff_m2 retained both incoming nodes and node_coll. No M3 diffuse particle dump was present. The M25 costates predate the current mapped-flight solver. Test against their own metadata, without mixing their increments with the new total.

For 1,196,389 M25 hits on eight seeds, reconstruct the impact point as centre + 3 n using the recorded normal. In each side of that point's cell select up to 32 nearest valid particles. Reproduce the query-centred 14-column fit, distance weights and trace ridge in ensemble_device.field_query. The contribution for radius is (outgoing minus incoming increment) divided by dt times the regularized approach speed. Cosine multiplies it by cos 2θ. The archive only retains nodes within .2 m of the surface. 506,068 hits have complete cells, including both nose cells. The level-set intersection and displacement derivatives are approximated by the circle.

| Across eight seeds | Radius order | Cosine order |
|---|---:|---:|
| Archive SD | .2736 | .3083 |
| Replay SD | .275 | .308 |
| RMS difference replay vs archive | .01225 | .00520 |
| Replay mean | .9708 | −.5661 |
| Incoming cap 1 via linear, mean | .9669 | −.6003 |
| Incoming cap 1 via linear, SD | .2052 | .2223 |

The nose cells are [2,2.5) × [4.5,5.5) split at y=5. Their joint radius order SD is .315, with correlation .978 against the archived full radius order. Outside the pair the replay SD is .076. The incoming nose SD is .402, outgoing .124. Shared-node reuse increases the incoming independent-noise coefficient norm by a factor 1.14 on average. This calculation sums the signed weights for each particle at each step before squaring. It measures overlap under equal independent node noise. Actual increments can correlate and have strongly heterogeneous scales.

Seed 5 contains a single incoming radius contribution before subtraction of −.32645, at n=(−.99994,−.01130). Its cell has 70 incoming nodes and the nearest retained node is 4.90 units away in the scaled metric. Its fit has gain 22.21. The linear fallback alone gives −.01163 and the cap-1 blend gives −.00717. The case disproves a pure neighbour-count criterion.

## Candidate guard

Let a be the signed intercept weights obtained by solving the regularized normal equations with intercept unit vector as RHS and multiplying back by the weighted design. Then G = ||a||₂ is the exact standard deviation multiplier for independent unit noise in the node values. This measures the actual interpolant including the ridge and is distinct from the guard32 threshold used elsewhere.

* G above 8 occurs in 3.20% of incoming queries but accounts for 61.9% of their squared individual contributions. 95.6% of these queries have complete cells and 68.3% have at least 32 incoming nodes. The same threshold flags about .08% of outgoing queries. Maximum incoming G reaches 673. Sign and magnitude of the fitted increment never enter selection.
* Keep each side's local neighbourhood. The weighted mean has G at most one whenever nonempty. First blend the linear intercept toward this mean, then the quadratic intercept toward the safe linear one. At each stage retain the greatest fraction satisfying G ≤ C, solving the quadratic inequality analytically. Keep the existing zero for empty support and honor constants otherwise. C=1 leaves about half the incoming fits unchanged. Test the incoming change separately to preserve the usually better supported outgoing fit.
* A second candidate shrinks directly from quadratic to mean. The nose-pair SD falls to .132 for this direct cap versus .236 via linear, applying each to both sides. But the direct cap also changes the nose mean from .166 to .042. Dropping the thin streamwise position coordinate and retaining the transverse and velocity polynomial with a direct cap gives SD .112 and mean .055. These are diagnostics of spatial extrapolation, not evidence to drop a Cartesian coordinate on arbitrary shapes.
* On 65,411 held-out incoming targets from complete cells, pick the node nearest a wall query, remove it and predict its own increment from the remaining stencil at its location. Repeated targets are possible. This measures noisy node prediction and cannot establish wall-trace bias. The outgoing check withholds the hit slot if present and predicts the end-of-move value.

| Interpolant | Incoming RMS × 10⁶ | Outgoing RMS × 10⁶ | Full radius SD, both sides changed |
|---|---:|---:|---:|
| Original | 7.608 | .466 | .275 |
| Linear | 2.694 | .343 | .259 |
| Weighted mean | 2.615 | .322 | .077 |
| Via linear, C=8 | 5.150 | .460 | .261 |
| Via linear, C=4 | 3.893 | .451 | .242 |
| Via linear, C=2 | 2.991 | .432 | .221 |
| Via linear, C=1 | 2.509 | .396 | .210 |
| Direct, C=1 | 2.520 | — | — |

On the 4,920 incoming holdouts with original G above 8, RMS falls from 24.05 to 4.67 × 10⁻⁶ via linear at C=1. The mean-only fit alters the order contribution to radius minus cosine from 1.537 to 1.145. A stable total can still have the wrong angular dependence. Keep both the unguarded and wall-integral controls.

### Keeping velocity curvature

I would screen **incoming kinetic1 and kinetic2** alongside the via-linear caps. Between the linear and full quadratic fits, insert the five slopes plus a single isotropic quadratic in the scaled velocity offset. Divide this extra column by the larger of one and its maximum on the stencil to limit its effect on the ridge. Apply the same gain cap at each blend. The saved velocity scales agree in all three directions. This preserves the existing stencil, sides, and original fit wherever its gain is safe. It neither enforces exact collision invariants nor guarantees a bounded prediction error under correlated noise.

| Incoming fit | Held-out RMS × 10⁶ | High-gain holdout RMS × 10⁶ | Nose radius mean | Nose radius SD |
|---|---:|---:|---:|---:|
| Original | 7.608 | 24.050 | .1664 | .3147 |
| Via linear, C=1 | 2.509 | 4.673 | .1218 | .2278 |
| Kinetic, C=1 | 2.498 | 4.662 | .1176 | .2205 |
| Kinetic, C=2 | 3.026 | 5.924 | .1243 | .2586 |

These nose estimates keep the original outgoing fit. The small difference in holdout RMS between the cap-1 variants gives little reason to prefer either on its own. For a second test, use the exact scaled squared velocity offset as the node field, which has true value zero at each wall query. On seed 5's nonempty incoming nose stencils, the median absolute residual goes from 13.84 via linear at C=1 to .00120 via kinetic at C=1, versus .000018 unguarded. The 90th percentile still reaches 88.42 for kinetic1. Kinetic2 lowers it to .0135 and lowers the 90th percentile norm of the three affine velocity errors from 3.85 to .0078. The looser cap trades away some noise reduction to retain velocity dependence. Check the means and flank response across conditions before choosing. The observed change in nose mean is a reason to keep these diagnostic.

## Cluster design

* **wallfocus** replays diffuse M3 Kn .2, M25 and hot M10, eight seeds each, with the same mapped-flight transfer configuration. During one existing gradient batch the probe collects selected coordinates and collision increments from the full forward population. It returns the original device estimate. Host processing verifies that the dual reproduces the device intercept, then writes per-hit gains, support, weighted increments and alternative estimates. Only compact diagnostics are pulled. The analysis adds paired differences using circle kinematics to the actual level-set adjoint total. Check analytic vs level-set order first. Report both-sided and incoming-only variants. A change in the reported total is diagnostic until confirmed through the actual level-set pullback.
* **early_spec and early_slow** each use 128 seeds. Switch M10 cosine or M0.32 radius on for only the first 700 of 1000 steps. Return to nominal for the final 300 with a final 200-step tally. Compare with paired 1000 minus 300 responses from wallnext. Whole-shape steps ±.05 and ±.025 include the forward volume change. Hold geometry fixed for the bulk and sliver collision-rate directions of the existing volume adjoint at ±.05 and ±.01. Position-only and velocity-only probes use ±.0125 and ±.00625 and leave the immediate impulse fixed. Changes to collision order, switched initial states and finite-step interactions can remain in the residual. Zero-pulse replay is checked internally.
  If a position perturbation would put a particle inside the disk, both signs receive the same outward lift. This preserves pair separation, though the common location can change at finite h. The velocity perturbation preserves speed by rotation. Across 58,579 M10 cosine and 27,311 M0.32 radius hits the relative norm errors against archived endpoint derivatives are 1.65 × 10⁻⁶ and 6.55 × 10⁻⁷ for position at both steps. For velocity they are .94% and .75% at .00625, rising to 3.67% and 2.96% at .0125.
* **flank** uses the direct 1−cos 2θ displacement at ±.025 and ±.0125, on M3 (128), hot M10 (64), M10 Kn 2 (64) and M25 (32). The maximum displacement is twice h. This shares a nominal warmup within seed. **offset** repeats M3 and M10 Kn 2 on 64 seeds with the disk translated (+.125,+.125), a quarter cell in each coordinate. It shifts grid alignment but also changes distances to the outer boundaries. Interpret the offset as a sensitivity check. Compare the original adjoint only to the original centre.
* **Recursive test** runs locally. On 64 archived outgoing cell clouds per case, repeatedly apply the actual guarded CELL_BASIS post-minus-pre difference to a manufactured random rotation in the velocity tangent plane at fixed cell normal. Exact evolution follows from the complex monomials' known eigenvalues. At 1000 steps the median relative errors in the response change for orders one and two are below .021% for M10, M3 and M0.32. For fourth order they are 57%, 75% and 98% respectively. This demonstrates underresolution of a specific velocity dependence on real clouds. It does not identify a fourth harmonic in the physical costate or simulate VSS, advection or remeshing.

The comparison report gives an independent SE and a sensitivity estimate pairing overlapping seed IDs. Check the count of matching nominal objectives before interpreting the latter. It checks the probe against the previous unmodified total and objective and flags mismatches. Always difference a guarded estimate against the unguarded value from its own run. Gaps use one standard error.

## Reproduction

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1
python scratch/fitgate/diffuse_order_replay.py
python scratch/fitgate/diffuse_order_replay.py --holdout
python scratch/fitgate/order_evidence.py /tmp/diffuse_order
python scratch/fitgate/order_nose.py
python scratch/fitgate/recursive_cloud.py
python scratch/fitgate/wallfocus_verify.py
python -m pytest -q tests/test_wallfocus.py tests/test_wall_validation_launch.py
# After the normal cluster pull
python scratch/fitgate/wallfocus_report.py
for path in examples/mesh/results/fitgate/focus/matched_plane/*_transfer_order; do
  python scratch/fitgate/order_evidence.py "$path"
done
```

## First pull, 18 December

All eight order jobs (37982827–37982834) stopped in the first gradient callback before recording any seed. The cluster environment pins CUDA alone. The probe now adds CPU before JAX import, keeping CUDA first. The GPU callback regression passed starting from that environment. Sync scratch/fitgate/reference_gate.py and submit only `bash examples/mesh/cluster/submit_curc.sh wallfocus`. No diffuse forward rows were present yet.

The early M10 cosine pulse across 128 seeds gives .08410 ± .00599 at .05 and .08268 ± .01182 at .025. Adjoint lag .06793 ± .00267 is low by .01617 ± .00656 at .05. Pulse minus the previous switched lag on shared IDs is −.00834 ± .00948. The two FD constructions are consistent at this precision. Velocity at .0125 gives .07477 ± .02474 vs .06000 adjoint, position .00751 ± .02714 vs .00889. Sliver-rate SE .02979 dominates the volume uncertainty. None isolates the missing response. Prioritize a lower-variance paired velocity test before altering the fit.

M0.32 radius has 42/128 rows. Pulse −.000300 ± .000232 at .05 vs adjoint +.000075 ± .000029 and earlier switched lag +.000260 ± .000234 on those IDs. Wait for the full set. All 42 nominal objectives reproduce the prior joint FD run but zero of eight match the adjoint. Treat the ensembles separately until capture and forward-only replay agree. Uncertainties are one seed SE.
