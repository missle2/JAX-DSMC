# Shape adjoint audit, 16 December 2026

The strongest leads are the loss of collision invariants in the reconstructed value field and the velocity dependence of the wall-tangential derivative. Both fail in isolation. There is also a missing window reward specific to the hit map. The relative contributions to the full shape gradient remain unmeasured. These probes leave the forward and backward solvers unchanged.

## What the cluster data support

I used the output of `_hitsel_jobs` in `examples/mesh/cluster/study.py`, the December fitgate tables and the older slim fitlab dumps. The specular comparison uses `c10_spec_hm` (map on), the diffuse one `c10_diff_wf` (map off). “Production” in a bin table identifies the slope estimator, which can run on different backwards. The archived dumps below use **no map** and eight seeds per case. The reported errors here are standard errors of seed means.

`hitbins_adj._record` zeroes the entire scalar supplied to the identity. Its “T part” therefore combines the window adjoint and the collision increment. Separating them with the recorded last-hit normal and projecting onto the end-point radial normal gives the following contributions to the split normal shift. The sum excludes the fitted tangent. The final column comes from the independent 128-seed one-sided shift test at h = 0.2 and includes every contribution.

| M10 bin | Timing | Collision | Sum | Shift FD |
|---|---:|---:|---:|---:|
| Specular nose, near-normal | −0.00779 ± 0.00034 | +0.03166 ± 0.00036 | +0.02387 | +0.0079 ± 0.0028 |
| Specular 22–45°, near-normal | 0.00000 ± 0.00016 | +0.03174 ± 0.00021 | +0.03174 | +0.0165 ± 0.0026 |
| Diffuse nose, oblique | −0.07642 ± 0.01335 | +0.05367 ± 0.00914 | −0.02275 | −0.0295 ± 0.0021 |
| Diffuse 45–90°, oblique | +0.01419 ± 0.00318 | −0.04633 ± 0.00233 | −0.03214 | +0.0176 ± 0.0022 |

The specular nose excess already appears without the map. The large positive component is collision-driven. In the last row the collision component reverses the timing sign before the fitted tangent enters. This motivates testing the collision field separately from the wall fit. It does not establish that either component alone should equal the FD.

### The shift benchmark has a measurable step-size effect

Using seed-by-seed differences of the two all-hit shifts in `sel_*.jsonl` accounts for their common baseline. The additivity check subtracts the all-hit result from the sum of eight disjoint bins on each seed.

| Wall | h = 0.2 | h = 0.1 | Paired change | Additivity error at 0.2 |
|---|---:|---:|---:|---:|
| Specular | +0.03019 | +0.02629 | −0.00390 ± 0.00474 | +0.01459 ± 0.01298 |
| Diffuse | −0.02907 | −0.03985 | −0.01078 ± 0.00366 | −0.02978 ± 0.01128 |

At the diffuse wall the 0.2 displacement exceeds ten normal flights for over 99% of archived hits in each of the six front bins. The two-point linear extrapolation is −0.05063 ± 0.00791, close to the own-c split (−0.0533). Two steps cannot establish the asymptotic regime. The apparent agreement of wall-c (−0.0292) at 0.2 is fragile. Single-bin FDs exist only at 0.2 in these jobs. This caveat applies to the artificial shift route, independently of the switched body-radius FD.

The nominal objectives match within 1e−12 on 16/16 overlapping specular seeds and 0/16 diffuse seeds. `pulse_fd.segment` pushes the restart state and runs uncaptured, while the adjoint records a capture. The precise source of divergence is unresolved. Check the state after warmup, after the push, and after the first diffuse draw before treating the runs as trajectory-paired. Different trajectories alone do not imply different expectations.

## Collision invariants fail after interpolation

The conservation identities in the 2009.01363, 2207.11579 and 2401.08361 sources and the ensemble operator in `../papers_reference/arXiv-2603.20946v2/main.tex` (ensemble_collision_adjoint_inflow) give an exact test. For equal masses and any scattering angle the four-term bracket

    B(F) = F(x_i,u_i) + F(x_j,u_j) − F(x_i,v_i) − F(x_j,v_j)

is unchanged by adding a common a + b·v + c|v|². The positions stay fixed. This applies locally to the collision operation before any wall reward. It is not a symmetry of arbitrarily changing the terminal objective in an open domain.

The weight in `ensemble_device._step_pullback_virtual` matches the attempt-count formula in `docs/math/ensemble_adjoint.tex`, including the half factor for the cell sum. The claim there that all four values share one fit needs qualification. `cell_fit.fit_split` can give the two sides different polynomials. Adaptation drops to a constant below nine nodes per side in 2D, and to linear below 21. Even in dense clouds `_guard_level` chooses a separate degree for each query. Scattering off a narrow beam reaches velocities where the guard removes precisely the quadratic needed for energy. A single common linear fit cancels momentum, while two distinct planes need not. The guard can also assign different levels to the two particles. Merely adding more virtual partners will average this systematic error.

`audit_invariants.py` tests the actual split fit and evaluator with artificial elastic pairs, no map, no collision-rate weighting. Exact pre-fit brackets pass at 1e−11 absolute tolerance. Entries are RMS bracket divided by RMS single-particle value, **not percentages of drag error**.

| Cloud | Constant | x momentum | Energy |
|---|---:|---:|---:|
| Two beams ±12 thermal units, 32 nodes | 0 | 0.245 | 1.332 |
| Same distribution, 128 nodes | 2.7e−15 | 2.7e−8 | 1.560 |
| Same 128 nodes, guard disabled | 1.5e−13 | 8.2e−6 | 2.7e−5 |
| Archived specular cloud | 8.3e−15 | 0.160 | 0.304 |

The archive probe uses seed 0, first 32 captured steps, radial normals and only whole Cartesian cells inside the retained outer radius 3.3 with at least two nodes. This selects sparse cut cells and excludes the aligned nose. On 12,613 sampled pairs, subtracting **one global least-squares collision invariant** from the archived lambda changed the mean bracket from 7.336e−7 to 7.830e−7 (+6.7%), with RMS change 2.53% of RMS original. The exact change is zero. This is a direct sensitivity of a local computation on real values. These are post-move clouds and synthetic scatters, not replayed staged NTC pairs.

A correction worth testing is to fit a shared invariant component before splitting, guard only the residual and evaluate the invariant analytically. Its bracket cancels, but `_boundary_move` must retain its exact velocity difference. For a mapped hit the incoming and reflected invariants can differ, so restore it at the actual evaluation velocity before adding reward. Sparse rank-deficient cells need a pooled or constrained estimate. Disabling the guard globally risks uncontrolled extrapolation.

## Why a correct transport identity can give the wrong sign

In a flat wall frame let d,s denote normal and tangent position, u,w the corresponding velocities. The manufactured value

    F = (s u − d w) w + (d − t u)/2

is constant under free flight. Its exact derivatives are F_d = 1/2 − w², F_s = u w and T = −u/2. For a fixed fit neighborhood `cubicv` has no x-v interactions. Reconstructing F_d from (−T − w F_s)/u multiplies the tangent error by −w/u. The mixed term is odd in w in the tangential slope and even after this multiplication. A reflection test or accurate unweighted tangential sum can miss the bias.

On 4,096 outgoing nodes and queries (u,w) = (0.25,±1), FD is −0.5 for both. The wall split gives +0.431 and +0.569, while along-flight gives −0.422 and −0.414. Both satisfy the exact transport constraint to 1e−13 and both recover +0.5 at normal incidence. `quadfull` still misses x-v-v products and makes this example worse. Full cubic recovers both normal slopes to 1e−6 with the split. This is a mechanism for the observed oblique pattern. Real cubic fits may have larger variance or fall back under the guard.

### Limits of the transport derivation

In `docs/math/shape_derivation_body.tex` the identification of a time derivative with delayed rewards needs stationarity of the background operator. Differentiating the backward equation also generates (∂t L*)λ in the time-derivative equation. Edge rewards alone omit that source in transient flows. A warmed steady mean can justify an approximation, but a frozen realization need not satisfy it.

Even in steady conditions DSMC collisions occur at step boundaries. In a region with no intervening wall event, write the backward update at fixed velocity as V_k(x) = C_k(x) + V_{k+1}(x+vΔt). Then

    V_k(x+vΔt) − V_k(x) = (V_k − V_{k+1})(x+vΔt) − C_k(x).

This controls a flight-averaged difference. Replacing it by a point derivative across cell jumps requires smoothing or phase averaging. Also `_step_pullback_virtual` reports the sum of increments at staged velocities, whereas the wall projection divides by the original outgoing normal velocity. For a slot whose velocity changed, this sum need not equal the increment at fixed outgoing velocity. Check changed and unchanged slots separately before attributing the remaining nose bias to this approximation. Adding a second membership term without accounting for jumps already included in a smoothed difference risks double counting.

## Missing timing reward in mapped queries

`examples/ensemble_mesh._hit_map` shifts momentum weights by one step correctly and explicitly sets the timing column to zero. `mapped_query` excludes the mapped nodes from the fit and reconstructs their immediate reward from that matrix. Real hits instead receive `shape.timing_cotangent` in replay. A unit-mass reflection with impulse 2, Δt = 0.25 and two-step bands gets timing +4 at entry and −4 at exit, versus zero for both virtual events. This affects the interpolated collision and velocity-remapping queries. Replay itself still contains the real timing rewards.

The optional edges experiment inserts the next-step signed band weight times the body cotangent, including a zero after the last step. It passes the deterministic reward check. It covers the whole-step bands used here. A fractional band would require the virtual impact time. The discrepancy cannot explain the diffuse no-map results.

## Reproduction and discriminating runs

From the repository root in the JAX environment, the three CPU probes are

```bash
PYTHONPATH=. JAX_PLATFORMS=cpu python scratch/fitgate/audit_bins.py
PYTHONPATH=. JAX_PLATFORMS=cpu python scratch/fitgate/audit_transport.py
PYTHONPATH=. JAX_PLATFORMS=cpu python scratch/volfit/audit_invariants.py --archive
```

The first needs local fitlab and fitgate archives. Omit --archive for synthetic beams alone. The following optional runs use the existing hitsel harness and distinct output names. They were prepared but not submitted. The seed ranges are pilots.

```bash
PYTHONPATH=. python scratch/fitgate/audit_ablation.py fine --gate c10_diff --seeds 0 8
PYTHONPATH=. python scratch/fitgate/audit_ablation.py mixed --gate c10_diff_wf --seeds 0 8
PYTHONPATH=. python scratch/fitgate/audit_ablation.py edges --gate c10_spec_hm --seeds 0 8
```

First establish the step trend for each disputed bin. Compare mixed and edges against their original adjoint jobs seed by seed, checking nominal objectives, the split normal sum, its timing-plus-collision component and the tangential sum. Mixed changes the two framed slope fits only. Edges changes only virtual timing rewards, so the momentum value and volume should be unchanged up to numerical error. Retain the symmetry and independent volume gates before promoting any estimator.
