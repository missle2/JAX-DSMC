# Local diffuse sampling checks

The submitted [wallnext](WALLNEXT.md) solver and launchers are unchanged. These probes test sampling variance conditional on the field. They do not test FD agreement or remove a systematic field error.

Run from the repository root with the JAX environment active and fitlab slim dumps present for the last two scripts.

```sh
export PYTHONPATH=. JAX_PLATFORMS=cpu
python scratch/fitgate/thermal_toy.py
python scratch/fitgate/thermal_probe.py
python scratch/fitgate/thermal_score.py
```

## Mapped virtual collisions

For a stationary fully accommodating planar problem write the outgoing velocity as
\(b=\sigma(Rn+Z_1t+Z_2e_z)\), with a unit Rayleigh draw and two independent standard normals, and \(t=(-n_y,n_x,0)\). In ensemble_device.mapped_query the random part of a crossing drag value is

\[
H_i(U)=V(x_{w,i}-\tau_i b_i,b_i)-a b_{i,x}.
\]

The incoming impulse is fixed. Each crossing keeps its own time, normal, ghost position, continuation and guard selection. For the tagged side of _partner_pass the thermal contribution is
\(\sum_{p=1}^8 q_p [I_p H_p(U_p)-I_0 H_0(U_0)]/8\).
The pre value is already reused. Conditional on the field, states, partners and scattering angles, replacing each post draw by the pre draw when both cross preserves every marginal and hence this linear expectation. The difference can become much quieter when the two functions agree. No extra interpolation is required. Use fresh randomness independent of the field at every substep, including a separate draw for the later boundary move, which fits to the updated values. Keep forward hits independent of these virtual draws. This test only couples the tagged side. Sharing marks across repeated partner indices would introduce additional correlations.

The toy uses the repository sampler, 131072 draws, unit thermal speed and \(H=b_x^2-b_x\). Its mean is \(1+n_x^2-\sqrt{\pi/2}\,n_x\). With incoming tangents reversed, identical normals give SD 1.773 independently, 1.083 sharing only a key, and zero sharing the draw in the wall frame. The incident tangent in sampling._tangent_frame changes sign. Rotating the second normal by .04 rad gives SD 1.785, 1.038 and .105 respectively. The last mean differs from truth by .000216 ± .000289 (one SE). Evaluating H at the mean velocity misses .883 at angle 1.1. If the pre state misses, sharing two identical positive post terms gives twice the independent variance (observed 1.974). Keep those draws independent.

### Frozen outgoing fits

Two archives per case (seeds 0 and 1), 128 tally-window hits per seed, 256 draws per query. Choose 32–512 retained outgoing nodes in the hit's end cell, excluding the hit. Refit the guarded adaptive CELL_BASIS on these nodes. This approximates the leaving field only. The old dumps lack complete incoming populations, current residual fields and current adjoints. Construct a pre crossing halfway through a step on the disk, scatter against retained outgoing partners or a synthetic beam at the sampled mean incident velocity, and recompute time and normal for each crossing. The local fit stays fixed even at cell edges. Compare variance of the shared sum with the sum of independent variances, summed over hits before taking the ratio. Cyclic offsets of each column check identical empirical means. The toy separately tests the underlying law.

| Case | Shared / independent, outgoing partners | Same, beam | Mean impulse / sampled impulse at wall | Antithetic pair / one draw at wall |
|---|---:|---:|---:|---:|
| M0.32 Kn .5 | .356–.360 | .155–.170 | .229–.242 | .123–.131 |
| M10 Kn .5 | .229–.248 | .048–.056 | .801–.830 | .150–.165 |
| M10 Kn .5 hot | .250–.273 | .037–.041 | .470–.515 | .134–.204 |
| M25 Kn .5 | .173–.187 | .059–.095 | 1.030–1.058 | .025–.145 |
| M10 Kn 10 | .214–.235 | .006–.011 | .037–.054 | .029–.038 |

Ranges span two seed estimates. The last two columns concern a single wall query at zero flight time. Replacing only the impulse by its expectation preserves the mean but can break cancellation with the continuation. Antithetic pairs reflect the uniform generating R and negate both normals, evaluating the full response twice. Two independent draws would give .5. No evidence here justifies extra field evaluations on real hits.

## Wall order diagnostic

In shape.order_jump_wall all inward tagged queries at one hit have the same wall point, cell, normal, momentum coefficient and zero flight time. Pool only the random H across the independent inward draws, retaining every deterministic incoming impulse. With signed coefficients w (including the summed pre coefficient once) the conditional variance changes from \(\mathrm{Var}(H)\sum w_i^2\) to \(\mathrm{Var}(H)(\sum w_i)^2/m\) for m draws, bounded above by the original via Cauchy–Schwarz. This also applies to any fixed linear combination of the two increments when both use the pooled mean. The estimated ratio for the tagged thermal part of the jump was .0047–.0185 with outgoing partners and .0071–.0527 with beam partners. This identity does not extend to distinct mapped crossing points or realized particle continuations. The primary diffuse total uses fitted order_alt and the particle transport source, so this particular improvement would affect diagnostics.

## Real hit normal score

The circle replay uses the recorded normal, velocities and post-hit costate. With outward displacement g, tangent t and regularized incoming speed u, the angular perturbation is \((-g v_{in,t}/u-g')/3\). Multiply by the outgoing tangential speed divided by the clipped normal speed. Across radius and cos 2θ the RMS discrepancy with archived score sums is at most 2.2e-7. The replay uses the circle derivative in place of the level set derivative.

The score is odd under tangential reflection even with the speed floor. Subtracting a fixed baseline from its continuation weight thus preserves the expectation for this stationary wall. Train means in 10 time and 12 angular bins on the first half of seeds and evaluate on the remaining four (two for Kn 10). Per-hit second moment ratios span .875–1.118. Hot M10 mode 2 worsens to 1.118. Seed-total SD estimates are noisy and mixed. Leave the score unchanged.

## Decision

Prioritize an isolated paired replay of the tagged crossing coupling if thermal noise matters. Freeze a full forward history, vary only virtual thermal keys, compare conditional means and variance of the complete gradient including partner and boundary correlations, then check independent histories. A fixed-field identity cannot establish the size of the benefit after recursive fitting. The archived Kn 10 test does not cover Kn 2 or M3 Kn .2 in wallnext.
