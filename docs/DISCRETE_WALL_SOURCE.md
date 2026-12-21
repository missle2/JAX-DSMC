# Which collision increment enters the wall derivative?

## The exponential is specific to an eigenfunction

For free advection between discrete kicks, let D be the derivative along the time-space characteristic. Let h denote the timestep and V the continuation immediately before a kick. Define the *finite* source by

    h C = V(t,x,v) − V(t+h,x+h v,v).

Here both evaluations are at the same velocity. In a smooth region Taylor expansion gives

    D V = −C + (h/2) D C − (h²/12) D² C + O(h⁴).

This formal expansion requires enough smoothness and resolution along the characteristic. It does not recover substep oscillations from sampled endpoints. For C proportional to exp(−k x), this gives the factor z/(1−exp(−z)) with z = k v h in the [earlier toy](WALL_POSITION_TOYS.md). The damping is in space. The same formula applied to the collision frequency has no general justification. Discontinuous cell changes and nonstationary tally windows require their own treatment.

An independent continuous-time check uses absorption at constant hazard a, with a reward R(x) paid at the first jump. For R = exp(−k x), speed v and an infinite horizon,

    V_ct = a R / (a + kv),       v V_ct' = −a(R − V_ct).

No multiplier appears. For discrete kicks with exact absorption probability p = 1−exp(−a h) paid at grid locations, V = p R + (1−p)V(x+h v). The spatial eigenvalue still determines the derivative multiplier. The code independently sums over possible first absorption steps and takes a central FD.

| Reward, a=2, v=1, h=.1 | Discrete FD | −C | Using hazard factor | −C + half the forward difference of C |
|---|---:|---:|---:|---:|
| exp(−x) | −.69939 | −.66556 | −.73433 | −.69723 |
| exp(−4x) | −1.60704 | −1.32452 | −1.46139 | −1.54285 |
| First minus .25 times second | −.29763 | −.33443 | −.36898 | −.31151 |

For the mixture the hazard factor makes the error twice as large. Even the finite-source expansion requires access to C at the same velocity one step later. Reusing the slot after a real collision would violate that condition.

## A second issue with using the same increment for both roles

In ensemble_device._step_pullback_virtual's collision scan (search for staged_velocities), _substep computes delta on v_nodes, then _boundary_move remaps the updated costate to v_prev on moved slots. The diagnostic collision array sums delta by slot over stages without this remapping. This matters even with exact fields and no regression errors.

In a homogeneous finite-state example, take n equal stages with transition P and continuation f. At stage j from 1 to n the post velocity has distribution given by the starting row of P^j. Evaluating the stage increment there and summing in expectation gives

    sum_j P^j (P−I) P^(n−j) f = n(P−I)P^n f.

This is exactly the Euler generator times the full step on the pre-step value when P = I + h G/n. At a *fixed* starting velocity, summing the same increments gives (P^n−I)f. These quantities differ at second order in h, hence first order after division by h. Using pre-stage random states instead gives n(P−I)P^(n−1)f, a third quantity.

For four stages and a velocity flip probability .05 per stage with opposite rewards ±1, enumerating all 16 histories gives −.26244 for the post-slot sum and −.34390 for the full change. This does not imply the stored diagnostic is wrong for every use. It gives a reason to distinguish an instantaneous generator in transport from a finite collision jump in an order switch. DSMC uses collision pairs, staged real velocities, different partner populations, and remaps on noisy fields. The homogeneous calculation does not quantify their net error.

### An exact order-switch FD

To isolate the jump, consider incoming and outgoing velocities with identical continuation 1 before any collision loss. They absorb at rates 1 and 3 with four Euler stages. A moving wall changes the fraction of trajectories receiving the outgoing collision law by 1/(2h) per unit displacement. Direct FD of survival averaged over the arrival strip gives the following derivatives.

| h | FD and exact finite jump | Post-slot sum | Generator on unattenuated reward |
|---:|---:|---:|---:|
| .2 | −.73125 | −.37576 | −1 |
| .1 | −.85797 | −.64630 | −1 |
| .05 | −.92701 | −.81188 | −1 |
| .025 | −.96301 | −.90301 | −1 |

The two generator evaluations bracket the FD in this example. A weighted endpoint approximation to the stage average is included as a consistency check. Its weights are specific to identical Euler stages. Neither the hazard multiplier nor these weights have been added to the solver.

## Previous matched timestep pairs

The wallscale comparison reuses seed labels across timestep arms within each estimator. The forward and adjoint ensembles are independent. Each contrast below uses 8 adjoints per arm and 32 switched FDs at h_shape=.10. Changes run from coarse to fine and uncertainties are one paired SE. The long pair must compare l_sparse against l_halfdt to hold density fixed.

| M10 specular | Control | Change in position term | Change in order term | Change in adjoint minus FD |
|---|---|---:|---:|---:|
| 300-step duration, 2dt → dt/2 | radius | +.00289 ± .00192 | +.00003 ± .00028 | −.00884 ± .01089 |
| same | cosine | −.00054 ± .00160 | +.00094 ± .00020 | +.00858 ± .00802 |
| 1000-step duration, dt → dt/2 | radius | −.01913 ± .01614 | −.00125 ± .00052 | −.02037 ± .02113 |
| same | cosine | −.01328 ± .01451 | −.00100 ± .00054 | −.00385 ± .01904 |

The short cosine order contribution changes measurably, but its shift is small. Neither pair resolves convergence of the total discrepancy. The sign of the long position change is uncertain.

## Local mapped-flight trials

These are reduced diagnostics on the current reference configuration. Each arm has two adjoints with four virtual stages and eight partners. Use fnum_scale 8, an 80-step capture with a 40-step objective window, and double all step counts including the timing band when halving dt. Warmup at the base step is 400 steps at M10 and 1100 at M3. The gate name c10_spec_h1000 identifies the parent configuration only. Specular used two steps per shape batch. Diffuse used one step per batch and smaller query chunks after the larger run exceeded 4 GB GPU memory. The independent CPU switched FDs start from each CPU seed's own nominal warm state and use the standard push-out rule at offsets ±.10. Nominal restart is verified. Equal seed labels across CPU and GPU do not reproduce the same nominal objectives. Compare ensemble means only. The two-seed means cannot resolve the cluster-scale errors.

### Directional guard

Two fresh M10 specular seeds give the following signed shifts. The guard selects one polynomial order for the entire gradient. Recombining just the position term isolates the proposed diagnostic.

| Seed | Radius position | Radius velocity | Cosine position | Cosine velocity |
|---|---:|---:|---:|---:|
| 0 | −.00365 | +.00393 | −.00239 | −.00096 |
| 1 | +.00447 | +.00550 | +.00308 | +.00773 |

Position alone moves the cosine mean by +.00034. The complete substitution moves it by +.00373, mostly from the velocity slope that was no longer guarded directly. Neither observation supports changing the default. The [corrected archive replay](WALL_POSITION_TOYS.md) uses the solver's query-centered weights. It gives +.00483 ± .00478 for the 1000-step cosine position shift. The live and archive experiments differ in duration, density and costates.

### Diffuse source placement

The reference uses the slot source and direct1 order estimate. The position change substitutes the virtual wall outgoing source. The order change substitutes the complete virtual wall jump. A per-hit reconstruction independently checks the position change and the wall jump against the mesh VJP. The crossing column counts only the position change from hits whose endpoint is in a different collision cell than the impact. All entries are means.

| Case | Control | Reference | Switched FD | Position change | Crossing part | Order change | Combined change |
|---|---|---:|---:|---:|---:|---:|---:|
| Hot M10 dt | radius | .54788 | .51173 | −.00901 | +.00052 | +.04791 | +.03889 |
| Hot M10 dt/2 | radius | .54422 | .59456 | −.00251 | +.00439 | +.07600 | +.07349 |
| Hot M10 dt | cosine | −.39517 | −.66069 | +.00964 | +.00024 | −.03022 | −.02058 |
| Hot M10 dt/2 | cosine | −.46949 | −.53037 | −.00022 | −.00491 | +.00310 | +.00287 |
| M3 dt | radius | .10360 | .09818 | −.03018 | −.00511 | +.00704 | −.02314 |
| M3 dt/2 | radius | .14075 | .08285 | +.01004 | +.00039 | −.04974 | −.03970 |
| M3 dt | cosine | −.13864 | −.11533 | −.02461 | −.00768 | −.00847 | −.03308 |
| M3 dt/2 | cosine | −.07053 | −.07575 | +.01103 | −.00020 | −.03310 | −.02207 |

Each FD entry uses two seeds except the hot M10 base timestep, which uses three. Their spread is large, e.g. hot M10 radius at half dt gives .72566 and .46346. The position substitution is small at half dt in the mean for hot M10 but the combined radius change grows. M3 changes sign in position with refinement. The fraction of impacts crossing a cell face falls from 8.7% to 6.0% for hot M10 and 13.0% to 8.9% for M3. They cannot account for the bulk of the mean changes. None of these measurements supports a universal first-order multiplier.

The M3 runs additionally retained separate order changes. Incoming means minus the change in incoming increment weighted by the slip coefficient. Outgoing has positive sign. Their sum reproduces the order change above. The last column instead substitutes direct1's outgoing wall increment into the along-flight projection, keeping order fixed.

| Radius | Seed | Incoming | Outgoing | direct1 position change |
|---|---:|---:|---:|---:|
| M3 dt | 0 | +.04409 | +.00760 | −.02039 |
| M3 dt | 1 | −.04317 | +.00556 | −.01986 |
| M3 dt/2 | 0 | −.11919 | +.00831 | −.01259 |
| M3 dt/2 | 1 | +.00581 | +.00559 | +.01255 |

The incoming term drives the large variability in this contrast. This does not isolate the cause of the full-size bias. A useful next diagnostic is a frozen-state expected finite collision jump for incident and outgoing velocities separately, retaining the original partner population and pre-collision velocity labels. Compare it to the post-slot sum and the virtual generator evaluation on the same states. Test at the nose and sides separately with current costates. Include a zero-collision check and an exact finite-state transition check before modifying the recursion.

## An independent check of the apparent hot M10 improvement

The archived direct flank FD is particularly useful because the radius and cosine FD secants need not subtract to its value at finite width. In the linear limit the adjoint prediction is radius minus cosine. Combine the 64, 32, 12 fresh mapped-flight adjoints respectively with the independent wallfocus flank ensemble. Each entry is a gap with one SE. The order replacement removes direct1 and uses the virtual wall jump.

| Case, flank step | Guarded | Position only | Order only | Both |
|---|---:|---:|---:|---:|
| M3 .025 | −.0030 ± .0032 | −.0014 ± .0032 | +.0265 ± .0033 | +.0281 ± .0033 |
| M3 .0125 | +.0018 ± .0056 | +.0034 ± .0056 | +.0313 ± .0057 | +.0329 ± .0056 |
| Hot M10 .025 | +.0048 ± .0155 | +.0021 ± .0154 | +.0457 ± .0155 | +.0431 ± .0155 |
| Hot M10 .0125 | +.0243 ± .0297 | +.0217 ± .0297 | +.0653 ± .0298 | +.0626 ± .0298 |
| M25 .025 | −.0325 ± .1442 | +.0243 ± .1399 | +.5235 ± .1475 | +.5804 ± .1455 |
| M25 .0125 | +.0949 ± .2456 | +.1518 ± .2431 | +.6510 ± .2476 | +.7078 ± .2464 |

The position substitution preserves this particular check at both widths. The virtual order substitution introduces a consistent positive discrepancy. The two FD widths share seeds. The narrow-width estimates are noisy and do not establish convergence as h_shape goes to zero.

Independent spatial controls of the same adjoints explain the cancellation. The following values are changes, with no FD subtraction.

| Flow | Nose position | Nose order | Side position | Side order |
|---|---:|---:|---:|---:|
| M3 | +.01390 | −.00230 | −.00030 | +.01143 |
| Hot M10 | +.01317 | −.00263 | −.00196 | +.01649 |
| M25 | +.23592 | −.41618 | −.01155 | +.29610 |

The cosine weights nose and side with opposite signs. At hot M10, switching the position source shifts cosine by +.01513 while switching order shifts it by −.01911. Their near cancellation occurs across different regions. The larger shift in the radius direction looks beneficial against the archived radius FD, but fails the flank check. It would be premature to select either estimator by matching one or two controls. Prioritize testing the virtual wall jump on the sides independently of the along-flight evaluation at the nose.

## Reproduction

Saved [seed records](../scratch/fitgate/transport_pilot/) contain 10 adjoints and 11 central FD trials. Run from the repository root with the JAX environment active. The scale and covariance reports also read existing cluster archives.

```bash
export PYTHONPATH=.:scratch/fitgate OPENBLAS_NUM_THREADS=1
python scratch/fitgate/discrete_source.py
python scratch/fitgate/local_transport_report.py scratch/fitgate/transport_pilot
python scratch/fitgate/transport_scale.py
python scratch/fitgate/source_covariance.py
JAX_PLATFORMS=cpu python -m pytest -q tests/test_wall_position_toys.py tests/test_wallfocus.py
```

To repeat the pilot, run the following in a fresh output directory (both scripts default to /tmp/flight_local and resume by seed). The current driver uses smaller work batches throughout and includes the side breakdown on every diffuse gate. This changes the rounding and the diagnostics available relative to the first runs. The local hot and specular runs predate the additional incoming/outgoing output. Use separate processes to isolate the temporary JAX instrumentation.

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
for gate in c10_spec_h1000 c10_hot_m2 c10_diff_M3_kn02; do
  for factor in 1 0.5; do
    if [[ $gate == c10_spec_h1000 && $factor == 0.5 ]]; then continue; fi
    JAX_PLATFORMS=cuda,cpu python scratch/fitgate/local_transport.py "$gate" "$factor" 2
    count=2
    if [[ $gate == c10_hot_m2 && $factor == 1 ]]; then count=3; fi
    JAX_PLATFORMS=cpu python scratch/fitgate/local_transport_fd.py "$gate" "$factor" "$count"
  done
done
```
