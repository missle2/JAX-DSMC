# Wall derivative mechanisms, December 17

[Cluster comparisons](WALLREF_RESULTS.md) use the pre-fix spatial plane. All numerical changes discussed below come from deterministic toys or offline probes unless explicitly identified as a full shape result. No new cluster runs have been submitted.

## Submit on Alpine

Sync the solver, cluster scripts and scratch/fitgate Python changes. Run from the repository root.

```sh
bash examples/mesh/cluster/submit_curc.sh wallplane wallprobe
```

* wallplane uses 16 jobs on 48 GB slices. The five standard captures use four seeds per job, with 16 seeds each for M25 and M10 diffuse and eight each for M10 specular, M3 Kn 0.2 and M0.32. Two additional single-seed jobs pilot the 1000-step captures at M3 and M0.32.
* wallprobe uses 32 jobs on 24 GB slices. M25 frozen-volume comparisons use eight seeds per job. M3 velocity-only and M0.32 composite checks use 16 seeds per job. Each probe covers IDs 0 through 127.
* Keep the previous matched FD and loo files for reporting. The individual pilot commands below are alternatives to the grouped launch. Do not run overlapping ranges separately.

## One quantity, several ways to get it wrong

For incident velocity a, reflected b, normal n, remaining time s, and outgoing continuation V, a specular radius change contributes

    2 n·V_x + b'·(V_v + s V_x)

in addition to the impulse, timing, collision order, and volume terms. In particular the velocity-only FD must hold the endpoint fixed to test V_v alone. In the diffuse estimator the draw is frozen and the distribution is differentiated separately. V_x remains important but a velocity term cannot cancel errors in it. The frame uses V_v to reconstruct V_x through its coordinate change even on the diffuse wall.

The projection enforces b·V_x = −T. A tangent error e produces a normal error −(b_t·e)/b_n even for exact T. A source error produces −δT/b_n even for exact tangents. At fixed backward the polynomial can affect both position and velocity contributions. No single correction has been shown to account for all the residuals.

## A coordinate bug

The spatial halfspace uses lab positions. In the rotating fit it was compared to a velocity-frame direction. The reference itself came from a scatter-set with repeated indices. Reversing the two same-cell queries in the regression in tests/test_wall_frame.py moved one x slope from 1.44387 to .44374. The new implementation selects positions with the lab direction and velocities with the rotated direction. It averages the query normals to form the cell reference. The separate active and ordinary paths both have tests. This changes framed runs, including the previous best specular estimator. The unframed production fit is unchanged.

In a proxy using the last hit of each cell as reference, the mask changed for about 64% of sampled M25 hits. The guarded cubic signed shifts averaged +.00099 ± .00102 on radius and +.00040 ± .00122 on cos 2θ over eight M25 dumps. Old GPU scatter winners cannot be reconstructed from the archive. This is a genuine invariance error with no evidence it explains most of the mean discrepancy.

## The ridge can suppress well-supported gradients

Let D be the dimensionless polynomial design, W the weights, M = DᵀWD and p the number of active columns. The old fit adds 1e−8 tr(M)/p to each nonconstant diagonal. In a cubic with a broad centered velocity distribution that trace includes sixth moments. A uniform velocity **offset** alone cancels on centering. It is the spread within a stencil that matters. The same ridge also applies to all nested lower orders. A damped fit can have low measured leverage and low derivative gain while being severely biased.

The new guarded option `weight_ridge` instead adds 1e−8 sum(W). It regularizes the coefficients of the already nondimensional basis at a fixed strength per unit weight. It retains the count, value and slope guards, pooling, side selection and frame pullback. The default ridge is unchanged. Less regularization may increase noise. The guard may fall back more often because the inverse normal matrix grows. No accuracy claim follows from the guard alone.

On a linear x target with independent Gaussian velocities, widening one velocity component from 1 to 25 thermal units makes the old cubic slope fall below .8. The weight-scaled fit returns 1 within 1e−5. This regression uses the actual pooled polynomial query.

### Real M25 clouds with an exact answer

Use V = b_x in lab coordinates. The impulse a_x − b_x plus this continuation is a_x, so every specular ray must have zero total derivative. No FD, timing or scattering estimates are required. Also test angular momentum x cross b. The offline probe uses analytic disk frames, archived hit Jacobians and the solver's guarded polynomial fits. Node support is restricted to the slim dumps. The reported momentum error is the sum of absolute residuals divided by the sum of absolute impulse derivatives on the same sampled hits.

Eight seeds, 4096 randomly selected hits per seed. Values after ± are standard errors across seeds, including hit subsampling noise.

| M25 control | Momentum error, guarded cubic | Weight-scaled cubic | Shift in x + v using archived λ | Shift with trace coefficient 1e−12 |
|---|---:|---:|---:|---:|
| Radius | 13.60% | 1.10% | −.13005 ± .00823 | −.12973 ± .00851 |
| cos 2θ | 9.54% | .48% | −.30424 ± .01083 | −.30388 ± .01104 |

The weight-scaled fit retained full cubic on 83.45% of the sampled points. The remaining queries mostly fell back to quadratic. Angular momentum error relative to radius times the absolute impulse-derivative scale fell from 6.26% to .56% on radius and 3.55% to .29% on cos 2θ.

The old cluster gaps on mapped flight were +.08740 and +.19707. The measured shifts are large enough to reverse both signs. All eight M25 dump objectives match wallref to roundoff, as do the M3 and M10 specular objectives. The diffuse slim objectives differ. The dumps predate the mapped-flight backward. Adding these shifts to the new absolute gradients would give an unreliable prediction. This probe changes wall slopes only. The recursive collision fit still uses its original ridge.

A separate 1024-hit sample on each of eight seeds isolates the signed M25 changes by component. Radius moved −.220 in position and +.083 in velocity. Mode 2 moved −.128 in position and −.200 in velocity. Hits within 45° of the nose accounted for −.324 of the −.329 mode-2 shift. The position and velocity changes cancel for one direction and reinforce each other for the other. On M3 Kn .2 the corresponding total radius shift was only +.000043 ± .000039. On M10 the shifts were +.00207 ± .00073 on radius and +.00155 ± .00084 on cos 2θ. These are alternative subsamples of the same archives.

In a separate 1024-hit diffuse sample the spurious absolute momentum slope from cubicv was .729 versus .013 for guarded cubic, normalized by mean |dx| times thermal speed / radius since dv is zero. The M0.32 slim proxy has a different time step from wallref. Do not transfer its absolute gradients to the radius gate.

## M3 and polynomial order

On the eight full M3 mapped-flight seeds, cubic changes the previous radius estimate .08559 to .07818 against .08491 FD. Every paired change is negative. Position accounts for −.00346 and velocity for −.00395. The previous collision-order change also moved the result by −.00381 relative to legacy. A cubic regression can coexist with a correctly implemented frame and a good collision-rate fit.

A product-grid test isolates this. For wall distance d uniform on [0,1], tangential velocity w and V = w f(d), the derivative at the wall is f(0). Cubicv gives the mean of f. Full cubic gives the boundary value of its quadratic projection. For f=d the exact answer is zero, cubicv gives .5 and cubic gives zero. For f=d(d−.5)(d−1), both f(0) and the mean vanish. The quadratic projection gives .05 at the boundary (.050684 on the test grid). These effects persist on dense noise-free data. Polynomial order and extrapolation guards alone cannot identify which projected slope is right. The M3 velocity-only test below distinguishes this issue from errors in the residual flight.

## Thin cells, timing and the distinction between pointwise and averaged transport

The following examples in scratch/fitgate/wall_toys.py use unit steps. They deliberately remove interpolation and particle noise.

* For a cell of width L, independent uniform endpoints shifted by a and b and an inverse-volume rate displaced by d, the expected pair contribution is (L−a)(L−b)/(L−d). The derivative along (1,1,1) is −2 from particles and +1 from rate, hence −1. Sampling the source at the endpoint prices each shift at −L. For L=.25 this predicts **+.5** in total despite an exact volume term. The source at the wall gives −1 per shift. This models a first-flight layer with a spatial discontinuity.
* A ray of normal speed u with uniform residual time s collects one unit per endpoint u(s+j) in a layer of thickness A. The phase integral is A/u and its derivative is −A/u². Ordinary differentiation away from crossings gives zero velocity slope. With u=1 and A=1.25, even using the wall transport slope times s gives only −.5. Differentiating the smooth continuation (A−x)/u + .5 jointly in x and u gives −1.25. A correct mean shift does not guarantee a correct turn.
* A ray reverses at each opportunity with probability .65 inside a quarter flight and .2 farther away, then returns at speed 1.37. Score one return before H. V_H(x) is evaluated by summing geometric probabilities. For uniform phase x in [0,1], the shift derivative is V_H(1+)−V_H(0+). Writing C_H(x)=V_H(x)−V_{H−1}(x+1), this equals −C_H(0+)−[V_{H−1}(1+)−V_H(1+)]. The timing difference belongs at the **far** trace. The table compares an independent displacement of the exact phase integral against sampling the source and timing at different places.

| H | FD | Mean source and mean timing | Wall source and mean timing | Wall source and far timing |
|---:|---:|---:|---:|---:|
| 1 | −.4500 | 0 | −.3375 | −.4500 |
| 2 | −.5200 | −.2385 | −.4833 | −.5200 |
| 3 | −.3600 | −.1492 | −.4192 | −.3600 |
| 10 | −.14746 | −.06832 | −.17891 | −.14746 |
| 30 | −.01464 | −.00424 | −.01162 | −.01464 |

The last column assumes uniform residual phase at fixed velocity, no intervening boundary and unit shift weight. Applying this identity pointwise to a DSMC cloud or multiplying it by s is unjustified. The toy explains why switching the source may help one estimator and damage another. It does not establish that the real timing column has this exact bias.

## M25 volume geometry

The disk on the actual grid has eight thin cells carrying nonzero directional derivative which disappear on at least one branch at both .1 and .05. At .025 and .0125 they survive in both directions. The smoothed volume JVP integrates to −18.84827 versus −6π for radius and to zero for cos 2θ. The sum of absolute cell errors relative to analytic arc quadrature divided by the sum of absolute exact derivatives is **9.53%** and **14.97%** respectively. Near a tangent grid line smoothing transfers derivative between neighboring cells. The continuous circle benchmark is distinct from the sampled forward volume table.

Holding archived mapped per-cell collision weights fixed and replacing only the radius JVP with the analytic arc benchmark moves M3 by about −.0030 and M10 by −.00375 across four seeds. This would worsen the M3 guarded deficit. Neither the weights nor the FD construction are those of the new backward. In the actual 128-seed M25 sliver rate experiment every seed had a nonzero response at both steps. The large error bars are not due to one or two active seeds. The reduced frozen-volume experiment below measures the two parts with shared geometry and draws. Its variance reduction must be measured.

### A lower-variance count check

For a noninteger stochastic-rounding mean m, hold the state fixed and put n=floor(m). The conditional derivative for multiplicative rate perturbations is m [J(n+1)−J(n)]. Use the same subsequent random draws for the two full continuations. The regression uses the repository's rounded_weak_derivative on a single cell with m=.4, acceptance .6 and a unit loss per accepted event. The exact mean is −.24. Averaging out just the rounding uniform reduces variance relative to common-random FD by 311× at h=.01 and 624× at .005 (rounded). This is a proof of mechanism with one possible trial. A complete DSMC implementation would have to sample cells and times and replay downstream states, account for selection probabilities and check count-law boundaries. The current frozen-volume driver does not implement that estimator.

## Low Mach and equilibrium

The two-sided specular disk beam integral gives 8R/3 per unit net stream. At R=3, h=.05, the true derivative is 2.66667 and the fixed-hit outward derivative is 2.60145. Their difference halves with h. This pure first-hit omission has the opposite sign to the archived M0.32 composite excess. For an isotropic monoenergetic gas the incident flux and normal-turn pieces of a disk translation are −.5 and +.5 in normalized units. The regression also checks flux reversal per sampled direction. These are collisionless checks. They do not establish equilibrium preservation in the full stochastic backward.

The M0.32 archived true-minus-composite gap is −.000487 ± .000253, one-sided at .05. A single h cannot separate omitted mechanisms from truncation. The 1000-minus-300-step switched FD shifts are +.000432 ± .000149 at M0.32 and −.0086 ± .0023 at M3. Only compare each with its own capture horizon. Historical and wallref nominal objectives differed on all eight IDs for each case. The older hm and slim M3 archives themselves have different nominal objectives. The slim objectives agree with wallref. The cause of the hm mismatch remains open.

## Reproduction and next discriminating runs

Use the project JAX environment from the repository root. Each full-size example below is a single pilot shard. A pilot measures execution, memory and paired variance. It cannot establish statistical agreement.

```sh
export PYTHONPATH=.
python scratch/fitgate/wall_toys.py
python scratch/fitgate/wall_cell_balance.py
python scratch/fitgate/velocity_route.py
PYTHONPATH=.:scratch/fitgate python -c "import wall_invariants as w; w.repeat('c25_spec_m2',8,4096)"
PYTHONPATH=.:scratch/fitgate python -c "import wall_invariants as w; [w.repeat(g,8,1024) for g in ('c25_spec_m2','c10_spec_M3_kn02','c10_spec')]"
python -m pytest -q tests/test_wall_mechanisms.py tests/test_wall_frame.py tests/test_wall_validation_launch.py
```

For an adjoint slice (48 GB), the paired audit replays the same forward, same collision backward and same wall quadrature. The three extra estimators are wf_weight (guarded full cubic), wf_weight_v (cubicv) and wf_weight_along (guarded full cubic with the framed along-flight projection). Only their framed fits receive the new ridge option. Check ridge_effect, ridge_v_effect and projection_effect as paired contrasts. The wallplane group requests all three extra estimators.

```sh
python scratch/fitgate/reference_gate.py --gate c25_spec_m2 --modes mapped_flight --audit-slopes --seeds 0 4
python scratch/fitgate/reference_gate.py --gate c10_diff --modes mapped_flight --audit-slopes --seeds 0 4
python scratch/fitgate/reference_gate.py --gate c10_spec --modes mapped_flight --audit-slopes --seeds 0 4
for g in c10_spec_M3_kn02 c10_spec_M032; do
    python scratch/fitgate/reference_gate.py --gate "$g" --modes mapped_flight --audit-slopes --seeds 0 1
    python scratch/fitgate/reference_gate.py --gate "$g" --modes mapped_flight --audit-slopes --long --seeds 0 1
done
```

Long runs move 700 warmup steps into capture. The tally window and end time stay fixed. The memory fit for the longer low-Mach captures has not been verified. Start with one seed per gate. Compare paired changes against the 300-to-1000 differences of the corresponding archived FD seeds. Check objective agreement before interpreting within-path comparisons.

For forward-only slices (24 GB), the following probes use separate files and do not overwrite previous runs.

```sh
python scratch/fitgate/reference_fd.py --gate c25_spec_m2 --frozen --seeds 0 8
python scratch/fitgate/shift_fd.py --gate c10_spec_M3_kn02 --route vonly --seeds 0 8
python scratch/fitgate/shift_fd.py --gate c10_spec_M032 --route loo25 --seeds 0 8
python scratch/fitgate/shift_fd.py --gate c10_spec_M3_kn02 --route vonly --report
python scratch/fitgate/shift_fd.py --gate c10_spec_M032 --route loo25 --report
python scratch/fitgate/reference_report.py --out examples/mesh/results/fitgate/matched_plane > /tmp/plane.csv
```

* The frozen probe displaces the real geometry with nominal collision volumes and repeats with rebuilt volumes at ±.025 and ±.0125. It rejects changes in positive-volume support and split cells. The report compares shape minus volume to the frozen FD. The paired_rate row uses whole minus frozen FD **per seed**, compared to the volume contribution. It includes finite-step interactions. The existing fixed-wall rate tests use different perturbations.
* The velocity probe rotates only post-flight velocity with position and immediate impulse fixed. It uses the actual velocity jump to reconstruct the normal and the gate's grazing floor. Across 403,905 archived M3 hits, the per-seed mean relative RMS difference from the saved radius velocity JVP was .0029% at h=1e−6, 1.17% at .00625, 4.58% at .0125 and 46.65% at .05. Use the smaller two practical steps, inspect convergence and compare directly with pathwise_v. This measures a downstream gas response. A large angle perturbation near grazing can cause a new hit on the next step. The measured kinematic discrepancy alone does not bound the gradient bias.
* The low-Mach composite runs the existing one-sided leave-one-out experiment at +.025. Compare true minus composite with +.05 on the same seed IDs. A negative composite position shift could move endpoints into the solid, so this route remains one-sided.
* New adjoints write to matched_plane. The report imports the old matched FD targets and skips incompatible historical adjoints. Do not resume a partial pre-fix adjoint file with the corrected solver. The previous matrix can still be analyzed with the old matched path.

## Local integration check

The [CPU seed-0 replay](../scratch/fitgate/local_run/wall_mechanisms/summary.csv) used M25 with fnum_scale 32, 40 capture steps and 20 tally steps. All twelve estimators ran on mapped flight. Nominal adjoint and FD objectives both equal 13.809039155831494. Weight-scaled minus original guarded cubic gave +.00514 radius and +.02089 cos 2θ, opposite to the full-density offline shifts. The much sparser stencils, shorter horizon and different backward all changed at once. The single-seed cos 2θ FD even changes sign relative to full density. Three of four whole-minus-frozen differences were zero. This exercises data flow only and provides no confirmation of the full-run effect. The [4096-hit replay output](../scratch/fitgate/local_run/wall_mechanisms/ridge8.log) and [1024-hit component output](../scratch/fitgate/local_run/wall_mechanisms/components.log) are separate.
