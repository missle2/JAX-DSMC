# Matched wall reconstruction and collision-rate checks

This follows the [four-hour pilot](WALL_REFERENCE_STATUS.md). Keep its rows separate. The pre-fix adjoints and all forward FD probes use `matched/`. After the [spatial plane correction](WALL_MECHANISMS.md) the adjoint gate writes to `matched_plane/` within the selected output directory, after any `local80/` prefix. The report for that directory also reads FD probes in its sibling `matched/`. Use the old report path to reproduce the archived December matrix.

## What changed

1. The optional reference passed to `examples.ensemble_mesh.shape_terms` now reaches both the device backward and the scalar wall-order fit. Subtract it on that fit's training nodes, fit the residual, and restore at each query, including the collision partner. The explicitly reflected particle gets its impulse once and the continuation uses its outgoing velocity. The fits can still differ through their nodes, positions and collision quadrature.
2. A virtual hit just after collision k belongs to move k+1. Shift only the virtual weight, end with zero and retain k for actual hits. The optional hit map also gets the signed timing reward of that move with the replay's fractional cutoff. The legacy map used a zero timing column. The expanded experiment below distinguishes both map and order conventions. The disk flight model still requires whole-step timing bands.
3. At a fixed wall and captured initial state, perturb the NTC rate by replacing V with V/(1+h w), where w = −(dV/dp)/V in positive-volume cells. Use the adjoint's smoothed level-set quadrature. The prediction is the time-summed cell collision increment dotted with w. Check its sum against the geometry VJP on each run. For |w| > 12 per metre use a separate FD with a fifth of the step. Reject rate changes above 70%. Sum the two derivatives. At finite step this omits cross terms and differs from moving the body.
4. Keep the production adaptive fit, pooling, side split, extrapolation guard and projection rank/gain checks. The circle reference is opt-in. The default fitted order with no hit map is unchanged. Explicit wall order and the optional hit map now use the corrected timing conventions.

## Local M25 results

Six switched fixed-wall seeds, 360 warmup steps, 80 captured, last 50 tallied. Values are means ± one seed standard error. The adjoint columns below use the four archived overlapping seeds 0, 1, 2, 4. Wall reconstruction after the backward cannot change this volume term.

| Volume contribution | Base | Flight | FD .025 / .005 | FD .05 / .01 |
|---|---:|---:|---:|---:|
| Radius | −.133 | −.371 | −1.265 ± .755 | −1.258 ± .684 |
| Cos 2θ | −.059 | −.219 | −.549 ± .427 | −1.143 ± .578 |
| Radius minus cos 2θ | −.075 | −.152 | −.717 ± .709 | −.115 ± .209 |

Flight moves both means toward the FD point estimates. The data cannot resolve the size of that improvement. At the smaller step, seed 1 contributes −2.504 to both sliver derivatives while four seeds contribute zero or less than .001 in magnitude. At the larger step seeds 1 and 2 dominate. The paired control difference cancels almost all of this sliver noise, but the smaller-step bulk difference is −4.207 on seed 2 alone. Retain all seeds. Avoid fitting a multiplier to these estimates.

### Paired wall replay

The first four-seed process was killed before writing a row. The retry finished [seed 0](../scratch/fitgate/local_run/local80/matched/m25_changes.txt) with both virtual weight conventions. All columns below use the same flight recursion. Forward objective 12.155671445366027, collision rate, volume, tail diagnostics and unaffected shape terms matched the archive. The summed rate groups agreed with the geometry VJP for both controls.

| M25 seed 0 | Old wall fit | Shared fit, k | Shared fit, k+1 |
|---|---:|---:|---:|
| Radius wall total | 3.97764 | 4.16322 | 4.16491 |
| Radius wall minus own | −.20073 | +.01081 | +.00485 |
| Cos 2θ wall total | −7.30568 | −7.18785 | −7.18376 |
| Cos 2θ wall minus own | −.11422 | +.01846 | +.01352 |

Wall minus own isolates the position contribution since both specular splits take the same wall order term. The own position term is unchanged. The common order contribution moves by −.01830 for radius and −.00582 for cos 2θ overall. Production totals stay 4.24135 and −7.16952. The six-seed whole-shape FDs at .05 were 4.154 ± .361 and −7.192 ± .383. Agreement on one adjoint seed is insufficient to establish accuracy.

Seed 0 sliver predictions are −.0280 and −.0281. The noisy sliver FDs warrant separate follow-up. Check how often changes in attempted collisions lead to a tallied difference and whether the two FD step sizes converge before altering the fit again. All 71 focused CPU tests passed across test_wall_reference_consistency, test_collision_reference, test_wall_frame, test_cell_fit and test_ensemble_device.

## Relation to the older wall error

The [archived hit bins](../scratch/fitgate/out/table3_hit_bins.csv) also fail with the own-particle collision term, which never queries the rebuilt wall field. In the M10 specular nose near-normal bin the shift FD was .0079 ± .0028 against .0254 own and .0239 wall. In the 22–45° oblique bin the corresponding values were .0043 ± .0026, −.0064 and −.0063. Diffuse nose oblique gave −.0295 ± .0021, +.0319 and +.0422. These are different runs from local80.

In the collision-free transport test the exact normal derivative is −.5 on two oblique rays. The guarded cubicv split returns +.431 and +.569 despite satisfying the along-flight constraint. The full cubic recovers −.5 on this well-sampled manufactured polynomial. The tangential slope enters the inferred normal derivative multiplied by −v_t/v_n. This gives an independent failure mechanism and no guarantee that an unrestricted cubic is stable on sparse real clouds. Near normal incidence that amplification vanishes. The archived nose excess is concentrated in the combined timing and collision contribution (.0248 of .0254 for own). Its cause remains open. Compare timing and collision separately before changing that slope.

## Reproduce

From the checkout with the JAX environment active, run the CPU jobs sequentially on a small host.

```bash
export PYTHONPATH=.
D=scratch/fitgate/local_run
python scratch/fitgate/reference_fd.py --local --out "$D" --weighted --seeds 0 6
python scratch/fitgate/reference_gate.py --local --out "$D" --gate c25_spec_m2 --mixed --modes flight --seeds 0 5 --only-seeds 0 --compare-edges
python scratch/fitgate/reference_changes.py
python scratch/fitgate/reference_report.py --out "$D/local80/matched_plane"
python scratch/fitgate/audit_transport.py
python3 -m examples.mesh.cluster.study --group wallref --list
python3 -m examples.mesh.cluster.study --group wallrate --list
```

## Screening specular and diffuse walls

Both gates set `backward_normals=True`. For the level-set body, the collision fit selects the sign of velocity along the mean surface normal in both runs. The `:both` option in `CELL_BASIS` selects the unsplit fallback in complex cells. Empty sides and queries away from the surface also use the unsplit fit. The special diffuse-only face list in `shape.local_normals` concerns outer box boundaries. The residual follows the same routing and guards. The older diffuse dump retained only outgoing nodes, so the specular holdout improvement cannot be extrapolated to the incoming diffuse cloud.

* The first-hit reference uses 2(v·n)nₓ for reflection and vₓ − sqrt(π kT/(2m)) nₓ for fully diffuse re-emission. This is the expected immediate transfer per unit mass. Continuation values still depend on the outgoing velocity. The physical wall, normal score and explicit virtual wall evaluation retain their draws.
* At a tangent to the top of the disk with vₓ = 3100 m/s, the one-sided drag jump per unit mass is zero for reflection and 3100 m/s for diffuse re-emission. The sampler test compares the reference to 32768 draws per incoming direction and verifies the outgoing branch. Across 65536 evenly spaced points of the nominal circle, max |φ| was 6.40e−9 m and max unit-normal difference 2.18e−7. Geometric agreement does not remove the grazing discontinuity.
* The reference approximates free flight to a first hit, with no intervening collisions. A thermal speed near 238 m/s takes about 84 M10 steps to cover 0.5 m along the normal, compared with about 6.5 steps at stream speed. Long, slow incoming paths are a potential source of residual error. The sampled outgoing thermal population also makes the tangential slope amplification important.
* Diffuse totals select fitted order (order_alt). At fixed backward the corrected wall integral can directly affect the wall split position term, while production and own should be unchanged. The flight recursion itself can change all three. The original base and flight comparisons leave the separate hit map off. The expanded experiment below enables it separately.
* The archived 32-seed M10 diffuse production silhouette contributions were +.41923 ± .00239 on radius and −.30745 ± .00196 on mode 2. Normal scores were −.01086 ± .00034 and +.02706 ± .00036. Both terms vanish on M25 specular. The report includes paired base-to-flight changes in these terms, position and fitted order. The silhouette's virtual miss uses a leaving-side continuation. Adding another incoming hit reward there would change the event being estimated.

### Reduced diffuse replay

[CPU smoke test, seed 0](../scratch/fitgate/local_run/smoke/matched/diffuse.csv) used fnum_scale 32, 190 warmup, 40 steps and a 20-step window. On the same flight backward, changing the wall reconstruction and virtual weight reduced wall minus own from −1.25343 to +.02701 on radius and −.49513 to −.05628 on mode 2. Production and own totals were unchanged as expected. The nominal objective was 1.9793518796788405 for both modes. No stuck particles.

Changing the backward itself from base to flight moved production radius by +.04231. The position (+1.20033), volume (−.97293), silhouette (−.47904) and fitted order (+.29780) shifts largely cancel. The small run tests consistency and code paths only. Do not compare its absolute values with the full-density 300-step FD archive.

## Combining the hit map and the flight fit

The old 80-step paired experiment used the unmapped collision recursion and evaluated production, wall-frame own and wall-frame wall estimators. The first 40-step M25 smoke sweep also included the old mapped backward. The earlier mode named `combined` was damped flight plus invariant projection. It never included a hit map.

| Mode | Backward | Wall integral |
|---|---|---|
| legacy | Historical specular tangent-plane map with zero timing column | Historical plain partner fit and current-step weight |
| base | Unmapped guarded fit | Next-step weight |
| flight | Unmapped fit of λ minus first-hit reference R | Same residual fit, next-step weight |
| edges | Next-move map with timing, no R | Exclude next-move hits from fit and map partner queries, next-step weight |
| mapped_flight | Next-move map with timing plus residual fit | Same exclusions and mapped partners as edges, same residual as backward |

All modes retain the frame rotation and joint wall order estimator in the two specular split totals. Production and diffuse totals use the fitted order. The membership diagnostic from the historical hm group is excluded from those totals. The optional `map` mode retains old backward timing with the new virtual weight for diagnostics.

For a mapped state, query the outgoing residual at x_wall − τ v_out, then add one explicit transfer and its window reward. For other states restore R at the query after fitting λ − R. An outgoing ray from the convex disk cannot hit it again in free flight. Do not restore a hypothetical crossing from the equivalent start behind the wall. This matters for a nearly tangential thermal draw whose extrapolated start lies outside the disk. Remove mapped nodes from training only, retaining the original collision rates, partner population and mean normals. The hit particle in the wall integral already uses wall_value. Its partner uses the next-move map before and after scattering.

The specular map retains the previous local planar crossing test for direct comparison. For fully diffuse nominal circle_long drag the experiment uses an analytic disk crossing and impact normal, fresh thermal draws, and the unchanged silhouette estimator with its own outgoing query. A tangent plane can register a miss as a hit near grazing. The map is an interpolation model for this circle, not an exact level-set tracker. The two controls use the nominal geometry. This option is unsuitable for a deformed body. The old diffuse baseline is the unmapped wf configuration.

### Small paired checks

[Reduced results](../scratch/fitgate/local_run/smoke/matched/map_comparison.csv) are 40 steps, 20 tallied, one seed and fnum_scale 32. The old-map M25 replay reproduced the archived objective, peak, p99.99 and every saved component of all five controls exactly. These are sensitivity checks only. Even the one-seed M25 switched mode-2 FD has the wrong sign at both step sizes relative to the larger run.

| M25 | Legacy map | Corrected map | Flight | Mapped flight |
|---|---:|---:|---:|---:|
| Radius, wall split | 5.15990 | 5.41197 | 5.30285 | 5.29135 |
| Radius, own split | 5.02667 | 5.10783 | 5.28590 | 5.27450 |
| Mode 2, wall split | −8.96818 | −8.83435 | −8.29874 | −8.29934 |
| Mode 2, own split | −9.21743 | −9.13457 | −8.40427 | −8.40029 |
| Radius volume | −.09265 | −.09265 | −.29465 | −.28238 |
| Mode 2 volume | −.02828 | −.02828 | −.15056 | −.13660 |

Correcting the map alone widened the wall versus own gap on this seed. Adding the map to flight changed both volume terms but had little effect on the two wall-split totals. Check the individual terms as well as cancellation in the total.

| M10 diffuse | Base | Disk map | Flight | Mapped flight |
|---|---:|---:|---:|---:|
| Radius, production | .39562 | 1.08420 | .43793 | .46113 |
| Radius, wall split | 1.24487 | .99287 | .29733 | .41889 |
| Radius, own split | .15476 | .79782 | .27032 | .43008 |
| Mode 2, production | −.91756 | −.85610 | −.39622 | −.34971 |
| Mode 2, wall split | −.67539 | −1.05700 | −.49112 | −.44233 |
| Mode 2, own split | −1.04516 | −1.18890 | −.43485 | −.34513 |

Adding the map to flight reduced the absolute diffuse radius gap from .0270 to .0112 but increased the mode-2 gap from .0563 to .0972. Production mode 2 moved by +.0465, including +.0533 from the position term and −.0012 from the silhouette. The map alone gave a large production radius change. The 40-step runs have no matched diffuse FD. All four configurations had the same nominal objective, and none had stuck particles.

### Denser M25 comparison

[80-step results](../scratch/fitgate/local_run/local80/matched/map_comparison.csv) on seed 0. The objective was 12.155671445366027 in all three runs. No particles stuck. The three peak magnitudes were .01532, .01569 and .01569. The one-standard-error FD estimates at h = .05 were +4.154 ± .361 and −7.192 ± .383 over six seeds.

| M25 | Legacy map | Flight | Mapped flight |
|---|---:|---:|---:|
| Radius wall split | 4.13948 | 4.16491 | 4.17252 |
| Radius wall minus own | .02796 | .00485 | .00783 |
| Radius volume | −.18719 | −.34093 | −.33719 |
| Mode 2 wall split | −7.19627 | −7.18376 | −7.17621 |
| Mode 2 wall minus own | .01177 | .01352 | .01449 |
| Mode 2 volume | −.09574 | −.18899 | −.18481 |

The old map was already internally consistent on mode 2. The earlier dramatic reduction in disagreement was relative to flight paired with a plain wall field. Relative to the legacy map, mapped flight changes the radius position term by +.17723 and volume by −.14999, with net total +.03304 after velocity and order. For mode 2 those changes are +.11877, −.08907 and +.02006. Direct rate validation matters because these offsets can mask error. Adding the map to the corrected flight fit changes each wall split by less than .008. This seed cannot establish a winner.

To reproduce these comparisons after the earlier flight checks, run

```bash
export PYTHONPATH=.
D=scratch/fitgate/local_run
python scratch/fitgate/reference_gate.py --gate c25_spec_m2 --smoke --out "$D/smoke" --seeds 0 1 --modes mapped_flight legacy edges flight --mixed
python scratch/fitgate/reference_gate.py --gate c10_diff --smoke --out "$D/smoke" --seeds 0 1 --modes mapped_flight edges
python scratch/fitgate/reference_gate.py --gate c25_spec_m2 --local --out "$D" --seeds 0 1 --modes mapped_flight legacy --mixed
python scratch/fitgate/reference_report.py --smoke --out "$D/smoke/matched_plane"
python scratch/fitgate/reference_report.py --out "$D/local80/matched_plane"
```

## Cluster validation

Run from the synced checkout on Alpine. Include the new scratch Python files. No jobs were submitted from the local checkout.

```bash
bash examples/mesh/cluster/submit_curc.sh wallref wallrate
```

The submission script pins both groups to artxpro6000 and selects the slice automatically. To check throughput first, prefix the command with `ONLY='^(adj_fast|adj_diff|fd_fast)_s0$'`. To submit the remainder after those finish, use `ONLY='^(adj_(spec|slow|dense|long|halfdt)_s[0-9]+|(adj_fast|adj_diff|fd_fast)_s[1-9][0-9]*)$'`. Jobs resume completed seed rows after a timeout.

| Group | Slice | Jobs | Scope |
|---|---|---:|---|
| wallref | 2g.48gb | 4 × 4 seeds | M25 specular. All five modes plus old wall reconstruction on flight. |
| wallref | 2g.48gb | 4 × 4 seeds | M10 diffuse. Base, flight, edges and mapped_flight plus old wall reconstruction on flight. |
| wallref | 2g.48gb | 6 × 4 seeds | M10 specular, M3 Kn .2, M.32. Eight seeds each, legacy, edges, flight, mapped_flight. |
| wallref | 2g.48gb | 2 × 4 seeds | M10 specular 1000 steps and half dt. Four seeds each, same four modes. |
| wallrate | 1g.24gb | 16 × 8 seeds | M25 specular. One warmup per seed, no trajectory capture. Switched shape and weighted fixed-wall rate FDs at both step sizes for radius and cos 2θ. |

The long case uses archived L1000 switched FDs. The half-dt screen has archived adjoints only. Do not compare it to standard-dt FDs. M10 radius, mode 2, nose, side and symmetry share one forward per seed. These transfer cases reuse existing data and are screens for regressions. No extra FD jobs were added.

For each diffuse control the archive supplies 128 switched FD seeds at .05 and 32 at .1 with the 300-step horizon. The first 16 seed IDs overlap both directions at both steps. Pair by seed ID without assuming identical paths across perturbed geometries. No new diffuse FDs are scheduled.

For M25 the first 16 FD IDs overlap the adjoints. The extra FD seeds address the rare sliver responses in local80. The initial 128 seeds do not guarantee resolution. Retain both step sizes to detect finite-step sensitivity. The forward jobs omit the uniform rate sweep. The cluster adjoints omit the invariant collision projection experiment.

All wallref commands include `--wall-slopes`. Mapped flight adds two batches of three shape estimators. The first three rows below also run on legacy for specular, base for diffuse, and edges for both. Each batch shares its mode’s original forward, collision backward, wall quadrature keys and reward window. The original three fits stay available. The new filename tag `_slopes` prevents completed old runs from skipping these replays. The new variants use the same original silhouette fit even in diffuse cases. The historical `--mixed` switch also changed that value fit. The [derivation and local support checks](WALL_DERIVATIVE_AUDIT.md#update-for-the-paired-slope-experiment) describe the guard.

| Fit | Framed slope | Transport direction | Collision source |
|---|---|---|---|
| wf_endpoint | cubicv | Endpoint | Own |
| wf_cubic | Full cubic | Impact | Own |
| wf_guarded | Full cubic with slope32 | Impact | Own |
| wf_endpoint_cubic | Full cubic | Endpoint | Own |
| wf_endpoint_guarded | Full cubic with slope32 | Endpoint | Own |
| wf_endpoint_guarded_wall | Full cubic with slope32 | Endpoint | Wall |

Every fit retains the existing value and node-count guards. Endpoint variants use the same level-set frame as the fit. Missing or opposite frames and non-leaving velocities retain the previous direction. The direction change leaves the hit-based fit selection intact.

```bash
python3 scratch/fitgate/reference_report.py --out examples/mesh/results/fitgate/matched_plane > /tmp/wallref.csv
```

Compare the total rows with FD at both steps. The `.minus_own` rows give paired differences against the original framed own split. Inspect `guard_effect` and `endpoint_guard_effect` for guarded minus full cubic, `guarded_endpoint_effect` for endpoint minus impact, and `guarded_wall_effect` for wall minus own. Their gap_se is a paired standard error against zero. Check the position and velocity rows together and require a stable sine control.

Read `legacy_delta`, `edges_delta`, `flight_delta` and `archive_delta` as the row minus the corresponding comparison on overlapping IDs, with counts and standard errors. The archive uses the December hm specular runs where available, hw for M25 and half dt, and wf for diffuse. An objective mismatch excludes the archived seed and emits a warning. The primary `delta` is against base, so it is blank or NaN for transfer cases without that run.

Read `absolute_gap_change` in the flight rows as the within-seed change in |wall − own| from the old reconstruction. Negative values indicate better agreement. Its `gap_se` is the paired standard error. Check the signed gaps and `wall_change` too. That test addresses consistency only. For accuracy inspect `gap` and `gap_se` on both volume directions, bulk and sliver contributions, and full wall slopes integrated into the shape totals at each h. The report pairs overlapping seed IDs and includes the independent FD remainder. Inspect tails, stuck counts and sine symmetry. A wide interval containing zero leaves the bias unresolved.


### Does the improved collision backward specifically help full cubic?

In the mapped_flight `wf_cubic.minus_own` row, read `legacy_delta` for specular, `delta` for diffuse, and `edges_delta` for both. These are paired differences of differences, (cubic − cubicv) on mapped flight minus (cubic − cubicv) on the reference backward. The edges comparison isolates adding the flight reference to the corrected map. Use the corresponding SE column. Repeat with wf_guarded. The sign measures movement, so check the total rows against the same FD and inspect sine RMS before concluding that it helped.
