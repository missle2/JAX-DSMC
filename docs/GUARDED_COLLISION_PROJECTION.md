# Diffuse FD limits and a guarded collision reconstruction

## Which diffuse error survives extrapolation?

The earlier extrapolation used the one-sided displacement of **all exiting particles**. Its estimate of −0.0506 ± 0.0079 is compatible with the own-c split (−0.0533). The displacement is artificial. Changing the wall also changes its normal, reflection, impulse, collision ordering, and available volume. Individual oblique bins still have only one shift size in the archived jobs.

For the actual body derivatives, I recomputed the switched, 300-step central differences with 32 seeds at h = 0.1 and 128 at h = 0.05, and compared to the 32-seed adjoints. The fitted order term is used for every estimator as in the accounting table. With FD(h) = D + a h^p the extrapolation is FD(.05) + [FD(.05) − FD(.1)]/(2^p − 1). Smooth central differences motivate p = 2. The p = 1 column tests sensitivity to less regular behavior. Two sizes cannot identify p.

| Diffuse M10 Kn0.5 | h = .1 | h = .05 | p = 1 limit | p = 2 limit | Production | Split own c | Split wall c |
|---|---:|---:|---:|---:|---:|---:|---:|
| Radius | .47938 | .47812 | .47686 ± .00954 | .47770 ± .00594 | .44911 | .42073 | .44516 |
| cos 2θ | −.54593 | −.55064 | −.55535 ± .00884 | −.55221 ± .00546 | −.56122 | −.48631 | −.47600 |

The production radius shortfall remains about 6% (2.0–2.5 standard errors). For cos 2θ, production is compatible with the FD under both models, while the two split residuals remain 5.0–5.7 standard errors from zero. Standard errors are for seed means, with contrasts evaluated jointly within groups of overlapping seed IDs. They exclude uncertainty about the truncation model. See [diffuse_limits.py](../scratch/fitgate/diffuse_limits.py).

## Proposed correction

Let F denote the existing split, guarded polynomial evaluator, linear in the node values for fixed geometry, velocities and query. In thermal-speed units set φ(v) = (v₁,v₂,v₃,|v|²). Keep the existing intercept. In each snapshot pool the velocity coefficients across the selected near-wall cells. Let M subtract the mean separately within each (cell, incoming/outgoing side) group. Use the cell normal of the production split.

    β = argmin_b || M λ − M Φ b ||²
    r = λ − Φ β
    F_new(q) = F(r)(q) + φ(v_q) β

M is used only to estimate β. The residual sent to F retains each side's level. The intercept, direction split, empty-side fallback, occupancy cap, ridge, guard32, and all query-dependent order decisions stay in F. Only four coefficients are shared. No node from another cell enters the cell polynomial.

* For an equal-mass elastic pair, the four analytic additions cancel identically. Evaluate the bracket on r directly. For a single-particle velocity change restore [φ(v_new) − φ(v_old)] β. A mapped wall query must restore the invariant at the **reflected** velocity before adding the wall reward. The offline probe uses no hit map.
* For a full-rank accepted pool, adding a common invariant Φb shifts β by b and leaves r unchanged. Cell-side constant offsets give Mλ = 0 and retain exactly the original fitted response. The latter includes any empty-side fallback error. This protects a velocity jump, not every possible velocity-dependent boundary feature.
* This enforces one shared invariant across a pool. It does not annihilate arbitrary independent cell-wise invariants. There is a fundamental conflict in sparse cells. When the sampled invariant matrix including the intercept has full row rank, any node data are samples of some invariant. A linear bracket annihilating all of them must vanish on the entire cell. Fitting a separate invariant in each cell also gave extreme single-particle extrapolations in the dumps.
* For an actual staged backward, estimate β from the current fields at each fit, including the refit after the virtual increment. Keep the original values on the carried slots. This offline calculation changes only the local operator, with no recursive feedback.

### Conditioning

The residual projection can amplify noise when side membership predicts the velocity almost perfectly. For mean-free X = Φ − mean(Φ) and A = MΦ, with thin SVD A = UΣVᵀ, the norm of the oblique projection on centered data is ||X V Σ⁻¹||₂. The complementary residual projection has the same norm for these nontrivial projections. This follows from A⁺M = VΣ⁻¹Uᵀ and the idempotence of X A⁺M. A plain orthogonal pooled projection has norm one but changes the response to a side step.

The prototype reverts to baseline for numerical rank loss (relative threshold 1e−11) or gain above 5. This is an exploratory extra limit, chosen after inspecting the data, separate from the per-query leverage cutoff. The bound concerns the centered node residual, not the value of the analytic polynomial at an arbitrary distant velocity. The fallback gives up the invariant correction. A narrower velocity support cannot reliably distinguish a velocity invariant from a physical jump.

A stress test used two opposing beams centered at ±12 thermal units. At spread 3 the gain was 4.17 and adding momentum and energy to arbitrary cell-side levels changed the computed bracket by at most 1.8e−13. At spreads 1, .01 and .0001, gains were 12.2, 1215 and 121508. All reverted to baseline, as did exactly cold beams. The largest gain on the full archived snapshots was 4.23. No claim of stability across a full recursive backward follows from these tests.

## Frozen-field results

Eight seeds per case, 15 of 300 steps per seed with a seed-dependent phase, eight random non-self partners per node and the repository's Ar VSS scatter. Each comparison uses identical partners and angles. Cells are 0.5 m Cartesian cut cells entirely within the saved outer radius (3.3 m specular, 3.6 m diffuse). This excludes part of the nose. I used radial normals and the actual JAX split fit and evaluator. The specular archives contain both directions. The diffuse archive has only outgoing nodes, so I retained only pairs with both scattered queries outgoing in their respective radial frames. They probe one-sided interpolation only.

The comparisons below are means of per-seed ratios to the baseline. Held-out error predicts the saved λ on a random 20% holdout, keeping at least one training point per cell and skipping cells with fewer than two training points. The held-out values do not enter β. This is a prediction check on a noisy, previously fitted adjoint. The bracket change is RMS(new − base) divided by RMS(base), not an error relative to truth. Move is the reconstructed single-particle value difference at a virtual scatter.

| Case | Pairs | Held-out RMSE | Bracket change | Absolute bracket p99.9 | Absolute move p99.9 | Max gain |
|---|---:|---:|---:|---:|---:|---:|
| Specular M0.32 | 372,336 | .970 | 23.6% | .928 | .993 | 1.41 |
| Specular M3 Kn0.2 | 418,968 | .972 | 18.8% | .981 | 1.000 | 1.82 |
| Specular M10 | 378,448 | .965 | 18.3% | .977 | .998 | 3.03 |
| Specular M25 | 367,784 | .889 | 24.2% | .973 | .990 | 4.23 |
| Diffuse M10, outgoing only | 5,507,592 | 1.001 | 11.5% | 1.004 | 1.000 | 1.27 |

Across the 40 seed/case comparisons, the largest ratio of maximum absolute move to baseline was 1.010 for the protected method and 45.1 for the per-cell alternative. For M10 specular the per-cell alternative increased held-out RMSE by 68% on average. The largest RMS change to the unit-step bracket across M10 specular seeds was .145 for the per-cell method, .093 for plain pooling, and zero for the protected method.

### What changes in the adjoint?

I approximated the direct contribution of the collision source to the production normal shift. Each sampled bracket is weighted by the VSS rate and (N−1) Fnum / V, using analytic circle volumes and expected NTC intensity. At a hit I multiply by −(v_xy · n_end)/|v_xy|² and sum, weighting the sampled times by 20. This is the collision part of the along-flight replacement only, on the retained cells. It omits staged velocity changes, the timing response, fitted transverse slope, mapped queries, and subsequent propagation of the new values. Changes below are paired means ± one seed standard error.

| Specular case | Baseline | Protected | Change |
|---|---:|---:|---:|
| M0.32 | .000144 | .000127 | −.0000164 ± .0000044 |
| M3 Kn0.2 | .00446 | .00529 | +.000827 ± .000202 |
| M10 | .02068 | .02038 | −.000302 ± .000196 |
| M25 | .09510 | .08748 | −.00762 ± .00090 |

For M10 near-normal nose hits the change is −.000424 ± .000080. It points in the direction needed but is small relative to the previously observed bin discrepancy. There is no universal attenuation factor. M3 moves in the opposite direction. Since the diffuse data omit incoming partners, no corresponding diffuse source or full shape gradient can be inferred. A paired recursive backward with fresh full-state captures is the decisive next test. Keep the current production defaults until that test includes wall, volume, symmetry and long-horizon checks.

## Reproduction

From the checkout in the JAX environment, using the existing local slim dumps and cluster JSONL files, run

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu
python scratch/fitgate/diffuse_limits.py
python scratch/volfit/projection_data.py /tmp/wall_projection
python scratch/volfit/projection_checks.py /tmp/wall_projection
python scratch/volfit/projection.py /tmp/wall_projection --draws 8 > /tmp/projection.jsonl
python scratch/volfit/projection_report.py /tmp/projection.jsonl
```

The [per-seed results](../scratch/volfit/projection_results.jsonl) use column order baseline, cell-local, ordinary pooled, protected pooled. C is the estimated integrated half-sum of the collision increments on retained cells. The nose and shoulder columns use near-normal bins from 0–22.5° and 22.5–45°. Mode2 weights the same direct normal source by cos 2θ.
