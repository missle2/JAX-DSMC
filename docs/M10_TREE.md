# M10 specular collision recursion on saved particles

## Question and scope

Does re-fitting the collision continuation at each reverse step explain the low M10 cosine response in [wallfocus](WALLFOCUS.md)? The early pulse gap is −.01617 ± .00656 in drag-derivative units. The velocity-only gap is −.01478 ± .02489. The latter has not been localized statistically.

The eight c10_spec_h1000 dumps keep both incoming and outgoing particles within .3 m of the wall. For each hit in steps 0–699 I require the farthest corner of the half-metre collision cell to lie inside radius 3.3 and at least two nodes in the cell. This retains 456,594 of 1,093,161 hits. Their archived cosine velocity contribution averages .02659 of .05853, using the older dump's own gradient. The coverage is geometrically selective. These dumps lack the full trajectories, attempt counts, staged velocity history, and remote velocity distributions for a 700-step replay.

## Paired experiment

The data supply the real positions, velocities, partner populations, reflected velocity tangents and scale. At an archived hit, rotate the outgoing velocity at fixed speed with angular derivative (v_x dv_y − v_y dv_x) / |v_xy|², using the recorded cosine tangent. Use identical hits, partners and angles across signs and both branches. F is the analytic drag impulse of the next ballistic circle crossing, zero for a miss, with no time window. Define

    B f = average over partners of q (f_i' + f_j' − f_i − f_j)
    G = move one step, then evaluate B F
    D = B G               H = B (fit G)

Here G includes specular mapping for states which would hit on the next move. Both branches use the same local planar one-step map and radial normals. H uses the solver's sided CELL_BASIS, the usual exclusion of immediately returning nodes, and the same four queries as D. D expands every child directly without interpolating G. All branch evaluations use the repository's argon VSS scattering law. The outer partners exclude the hit. The inner partner ensemble is sampled with replacement from the complete empirical cloud, shared across queries so the sampled continuation is a single function. It may include the original node. The three-stage check adds another move and bracket, independently switching on the fit of the deeper continuation.

These are individual terms in a collision expansion. Velocities for the impulse and the collision rate are normalized by 3000 m/s and q(3000 m/s) respectively. There are no NTC rate multipliers, survival factors, remeshing or changing background along a trajectory. The direct tree is exact for the same finite draws. The signed errors **cannot be added to the cluster gradient**. The FD of H also samples discrete fit-order changes. The wall-slope check below measures a different readout.

## Results

All uncertainties below are paired differences, one SE over eight seed means. The two-bracket experiment uses 2,048 hits per seed and 16 outer × 32 inner draws. The three-bracket experiment uses 512 hits per seed and 8 × 6 × 6 draws.

| Coefficient at unperturbed hits | Direct | Only outermost fit | All fits | All fits minus direct |
|---|---:|---:|---:|---:|
| Two brackets | .18510 | .14023 | .14023 | −.04487 ± .00050 |
| Three brackets | −.11316 | −.07972 | −.07895 | +.03421 ± .00325 |

With three brackets, the final fit alone contributes +.03344 ± .00304 and the additional deeper fit changes the result by +.00077 ± .00120. The magnitude of each coefficient decreases but the signs alternate. Neither a serial 24% loss per fit nor a geometric correction to the adjoint follows from this result.

The two-bracket value error mostly enters through the two scattered velocities (−.04234 of −.04487). Nose hits with −n_x > .9 account for −.03735. Cells with fewer than 20 nodes account for −.02323 on 12.3% of sampled hits. These two cuts overlap.

| Cosine velocity secant, h=.0125 | Direct | Fitted | Paired error | Error at .00625 |
|---|---:|---:|---:|---:|
| One move, partner at own position | −.02848 | −.02768 | +.00079 ± .00247 | +.00095 ± .00314 |
| Three brackets, two successive fits | −.00152 | +.01035 | +.01187 ± .00767 | +.01186 ± .01699 |
| 40 moves, local partner bath | −.04104 | −.02754 | +.01350 ± .00203 | +.00998 ± .00337 |
| 100 moves, local partner bath | −.02338 | +.00555 | +.02892 ± .00599 | +.02984 ± .00896 |

In the one-move test the scattered terms contribute +.01302 and the pre-collision subtraction contributes −.01223. Preserving both sides matters. At h=.0125 the paired per-hit RMS error is .219 even though its mean is nearly zero. The three-bracket response shift due to the extra deeper fit is +.00268 ± .00668.

Positive delays use a homogeneous bath with the saved cell's velocity distribution at the transported particle's location. The particle can reflect off the disk en route. This intentionally omits the outer box and any change in the bath. Do not interpret the flight lengths as real residence times. With this same local bath at one step, the smaller 1,024-hit screen gives −.00672 ± .00193 error, versus +.00887 ± .00338 at 40 and +.01042 ± .00389 at 100. The magnitude varies with the finite draws. At 100 moves in the larger test the nose contributes +.04207, partially canceled by −.01326 from .5 < −n_x ≤ .9. The direction of the delayed error is opposite the observed total cluster gap.

## Common wall readout

A fitted secant includes discrete order changes that the actual wall gradient need not sample. As a second readout, evaluate the two-bracket terms at the outgoing nodes, fit the same wall-frame polynomial to the two sets of values, and contract each velocity slope with the actual hit tangent. The guarded full cubic with slope limit and weighted ridge uses only the complete hit cell. Neighbouring cells for production pooling are unavailable. This uses 512 hits per seed, 8 outer and 12 inner draws. Within each cell every node uses the hit's partner list to keep the target smooth, including zero-rate self pairs where applicable.

| Between collisions | Direct tree through wall fit | Fitted tree through wall fit | Paired change |
|---|---:|---:|---:|
| One move, separate positions | −.05368 | −.04897 | +.00472 ± .00044 |
| 40 moves, local bath | −.00866 | −.00054 | +.00812 ± .00100 |
| 100 moves, local bath | −.01257 | −.00047 | +.01209 ± .00223 |

Restoring just the inner query's collision loss analytically shifts the one-move fitted result to −.05290 but barely changes the delayed estimates. The response to scattering into a later wall encounter is important. The direction of the complete flow error remains unresolved. A useful next test would keep the actual background along virtual flights, measure signed errors separately by hit angle, and compare direct and fitted child evaluations with the same downstream costate and final wall fit. Avoid changing guards or scaling the whole derivative based on this experiment.

## Reproduction

From the repo root in the JAX environment:

```bash
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python scratch/fitgate/m10_tree.py
for d in 40 100; do
  python scratch/fitgate/m10_tree.py --delay "$d" --out "/tmp/checkdel$d.npy"
done
for d in 0 1 40 100; do
  python scratch/fitgate/m10_tree.py --delay "$d" --count 1024 --out "/tmp/del$d.npy"
done
python scratch/fitgate/m10_depth.py
python scratch/fitgate/m10_wall.py
python scratch/fitgate/m10_bins.py /tmp/m10tree.npy /tmp/checkdel40.npy /tmp/checkdel100.npy
python -m pytest -q tests/test_m10_tree.py
```

The controls check the reflection geometry, the drag sign, momentum and kinetic energy cancellation in each scattering bracket, zero tangent and agreement between the common two-bracket paths in both implementations.
