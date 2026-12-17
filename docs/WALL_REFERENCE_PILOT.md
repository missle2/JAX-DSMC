# Circle drag pilot

See [matched wall reconstruction and rate checks](WALL_REFERENCE_MATCHED.md) for subsequent changes and results.

## What the M25 evidence says

The [frozen-field comparison](GUARDED_COLLISION_PROJECTION.md) on M25 changed one direct contribution to the normal shift from .09510 to .08748. The particles already carried the old backward's values and the selected cells omit part of the nose. The direction of this change cannot diagnose gradient bias. The [archived comparison](../scratch/fitgate/out/table1_adjoint_vs_fd.csv) for cos 2θ uses an unswitched FD and no hit map. Production / FD was 1.034 ± .010 and split with own collision increment was .999 ± .010. Neither ran the new projection. The pilot measures both radius and cos 2θ with the state at the start of capture held fixed.

Adding a common velocity invariant leaves the elastic pair bracket unchanged. Protecting that property still leaves a narrow-beam problem. A scattered velocity can point at a wall even when no nearby training particle does, and a change in direction can also move a hit across a window edge. The wall reward depends on the ray, the local normal and time to impact. A common momentum and energy polynomial cannot represent those transitions.

## Candidate and safeguards

The primary candidate is `flight`. For a query with position x, velocity v and time index k, intersect the projected ray with the nominal disk. Use the first hit's momentum transfer, scaled by the tally weight, in the objective window. For specular reflection the transfer per unit mass is 2(v·n)nₓ. For fully diffuse reflection it is vₓ − sqrt(π k_B T_wall / (2m)) nₓ in expectation. The move follows the collision, so the hit step is k + max(1, ceil(τ/dt)). The timing column uses positive weight before window entry and negative weight at exit, divided by the band duration, including hits just outside the objective window. This is the sign after applying timing_cotangent to the jump.

Let R denote those two columns. The reconstruction is R(q) + fit(λ − R)(q), evaluated for both velocities of each particle and for the boundary velocity move. The carried rewards and forward are unchanged. Each q uses its own position. The old side split, adaptive basis, leverage guard and complex-cell fallback apply to the residual. No unguarded high-order extrapolation is introduced. The specular reference is bounded by twice the in-plane speed times the reward scale before timing normalization. Residuals can still grow during recursion. The disk approximates the level set and ignores intervening collisions. The cutoff is one through 0.5 m from the wall and falls linearly to zero at 1 m.

* `base` and `project` isolate the guarded invariant correction. The shared fit removes cell-side means. It declines the correction if the residual gain would exceed five or the Gram matrix is too nearly singular. Its normal-equation rank test is more conservative than the offline SVD.
* `damped` attenuates R beyond the next move using an approximate collision frequency sqrt(|v|² + U∞²) / (6 Kn). This is a sensitivity test. Local shocked gas need not follow this frequency.
* `combined` applies the protected invariant correction to the damped residual. Neither flight variant alone guarantees collision invariance of the guarded residual.
* `map` and `edges` compare the existing one-step hit map with the same map carrying the missing timing column. This describes the initial pilot. The expanded experiment also maps wall partners in edges. The map uses a different random-key split from the unmapped implementation.
* In the mixed pilot every backward supplies production, two wall-frame splits and a full cubic wall-frame fit for the own-increment split. Compare within a fixed estimator. In particular the M10 specular hit-map baseline differs from the unmapped baseline. Production and diffuse use the fitted order term. Specular splits use wall order. The membership term is excluded.

## Saved-data checks

Eight seeds per case and 15 phases per seed, with a common random 20% holdout in complete cut cells within radius 3.3. The first node is kept and cells require two training nodes. Entries are means of per-seed ratios to base. Incoming and off-speed columns use flight only. Off-speed means the speed differs from the stream speed by over three thermal units. Tail is the 99.9th percentile of absolute VSS pair brackets with one random partner per node.

| Specular | Held out | Project RMSE | Flight RMSE | Damped RMSE | Combined RMSE | Incoming | Off-speed | Tail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M25 | 8718 | .912 | .604 | .604 | .610 | .494 | .659 | .949 |
| M10 | 9118 | .968 | .810 | .811 | .814 | .757 | .875 | .981 |
| M3 Kn .2 | 10087 | .975 | .899 | .900 | .909 | .850 | .877 | .968 |
| M.32 | 8686 | .967 | .596 | .595 | .596 | .483 | .721 | 1.023 |

Flight improved total held-out error on all 32 seed/case pairs. For M25 the protected projection alone gave 1.015 on the off-speed subset. This is evidence about interpolation of old adjoint values. It cannot establish accuracy on unobserved scatter directions. The saved M.32 case uses dt .0001, the cluster gate .00025. Diffuse dumps lack the incoming population.

The [raw rows](../scratch/fitgate/reference_dump_results.jsonl) use base, project, flight, damped, combined order. The manufactured ballistic column uses the flight formula itself as truth. A separate test uses the forward analytic circle intersection, explicit reflection and a centered FD of the expected reward in the scatter probability for 512 pairs. This checks the collision-free limiting case.

Randomly thinning the archived M25 data to 1, 1/2, 1/4, 1/8 and 1/16 density gave 120, 118, 99, 37 and 1 eligible projections out of 120 snapshots. The corresponding M10 counts were 120, 120, 120, 103 and 29. This does not model changes to the actual flow at reduced density. Use smoke runs only for plumbing.

## Cluster comparison

The original multi-case pilot now includes paired comparisons of flight with the archived wall map and the two together. See the [current job matrix and launch command](WALL_REFERENCE_MATCHED.md#cluster-validation). The other model variants remain available for diagnostics.

## Local reproduction

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu
python scratch/volfit/projection_data.py /tmp/wall_projection
python scratch/fitgate/reference_dumps.py /tmp/wall_projection > /tmp/wallref_dumps.jsonl
python scratch/fitgate/reference_support.py /tmp/wall_projection
python -m pytest -q tests/test_collision_reference.py tests/test_wall_frame.py tests/test_cell_fit.py
python scratch/fitgate/reference_activity.py --smoke
python scratch/fitgate/reference_gate.py --gate c25_spec_m2 --seeds 0 1 --smoke --mixed --out /tmp/wallref
python scratch/fitgate/reference_fd.py --seeds 0 1 --smoke --out /tmp/wallref
python scratch/fitgate/reference_report.py --smoke --out /tmp/wallref/matched
```
