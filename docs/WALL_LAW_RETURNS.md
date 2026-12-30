# A return reference derived from the forward wall map

## Which recurrence is physical?

For a convex outgoing flight with no intervening wall, the discrete backward update gives V_s(x,v) = C_s(x,v) + V_{s+1}(x + Δt v,v). The recorded C includes both gains and both losses. That identity and the two-particle update follow from the forward solver. The radial regressor, extrapolation at the edge of an archive and choice between regressors in [the earlier pilot](DIFFUSE_NOSE.md) are numerical closure choices. The pilot used measured same-cell changes to select a basis.

This experiment instead subtracts a known local return model R from the actual nodal adjoint, fits V − R with the unchanged wall-frame fit, and adds back ∂x R before projecting along the flight. The full physical backward including partner responses stays in V. The correction is ∂x R − fit_x(R) projected perpendicular to v. There is no learned exit value, fitted collision increment or case selection. The partner's changed continuation and trajectories with additional scatters remain in the fitted residual. Accuracy of that residual remains an assumption.

## Reference

Let u be the velocity just before the next wall crossing, n the outward normal, a the accommodation and c the diffuse mean outgoing normal speed. The expected impulse per mass in the drag direction is

    J_x = (1 − a) 2 (u · n) n_x + a (u_x − c n_x).

This is the stationary Maxwell wall rule. The specular part goes to zero at grazing, vanishes identically on a plane with n_x = 0 and is independent of wall temperature. Setting c = 0 in the diffuse formula would still transfer tangential momentum and gives the wrong specular limit.

The reference freezes a tangent plane and a local gas distribution. For j free steps before the first scatter and k subsequent steps to the return, integrate J_x over the VSS directions returning by k, subtract the cap through k − 1 and include only j+k in the reward window. Use the local scattering probability and survival on both legs. This is a tagged first-scatter reference with survival, separate from the full two-particle C recurrence which already includes losses. A single time sum uses the same polynomial and suffix sums as the [previous diffuse calculation](DIFFUSE_SUCCESSIVE_RETURNS.md).

The model uses current forward positions and velocities to approximate the local partner density and velocities. The original 32 overlapping sectors on the 3 m disk have arc pitch 1.18 cell widths. The sampled shell is 0.6 cell widths deep. Each sector uses eight velocity groups. The gas is frozen over the modeled trajectory, and the incoming survival rate uses the outgoing rate. These are approximations, not fitted parameters. The Ar VSS kernel uses three angular moments, with no adjoint training or FD inputs. Identical settings apply across the five specular cases. A memoryless mixture is exact for the expected impulse of a single modeled hit. It does not imply linear interpolation of the whole multiple-hit solution in a.

## Checks

Independent polar and azimuthal quadrature verifies the three-moment single-scatter value and normal derivative. For 256 synthetic states, relative L2 discrepancies against the full angular law were 0.38% in value and 2.13% in derivative. Tests also cover wall-temperature independence in the specular limit, affine dependence on accommodation, zero collisions, direct versus accelerated summation and disjoint reward windows. The existing diffuse test still passes.

## Specular disk results

The [paired data](WALL_LAW_SLOPES.csv) use the same steps and baseline as the [strip comparison](SPECULAR_RETURNS.md). Stride 10 samples 30 of 300 steps per seed, with 8 seeds except 4 for Kn 10. Stride 25 samples 12 steps and also covers the Mach .32 case. Values are normalized by R/J. The projection adds each mean correction to the signed mapped-flight baseline gap and retains the original paired FD uncertainty. The replay uses archived adjoints and an analytic disk frame. These are sensitivity estimates with the backward held fixed.

| Nose at FD .05 | Baseline | Fitted strip exit model | Wall law | Wall-law correction ± SE |
|---|---:|---:|---:|---:|
| Mach 3 Kn .2 | −2.52σ | −3.64σ | −2.23σ | +.00680 ± .00110 |
| Mach 10 Kn .5 | −1.06σ | −2.28σ | −1.03σ | +.00042 ± .00020 |
| Mach 25 Kn .5 | −1.21σ | −2.58σ | −1.19σ | +.00024 ± .00012 |
| Mach 10 Kn 10 | −3.10σ | −2.89σ | −3.09σ | +.00002 ± .00001 |

At .05 the largest absolute projected gap among the four controls is 1.03σ at Mach 10 Kn .5 and 1.59σ at Mach 25. The largest absolute change relative to the corresponding FD is 0.43% and 0.34% respectively. At Mach .32 the nose shift is −.0151 ± .0040 with no matching FD ladder here. It needs separate validation.

FD width matters. At .1 the Mach 3 radius worsens from +1.74σ to +2.90σ, and the Mach 10 Kn .5 radius from +3.32σ to +3.85σ. At .025 the Kn 10 radius remains +2.56σ. At .0125 all four controls for all four matched cases are within two SE both before and after correction. The finer widths have different sampling errors. The screen does not establish universal closure.

With 16, 32 and 64 sectors at stride 25, the nose changes were +.00775, +.00747 and +.00705 at Mach 3 and +.00066, +.00050 and +.00060 at Mach 10 Kn .5. Sector refinement does not explain the remaining Mach 3 gap.

The analytic reference recovers much of the previously lost specular behavior. The fully diffuse endpoint is the earlier analytic model, which missed the hot disk. The NERSC diffuse pilot still uses its original learned fields. A general extension would need to resolve the spatial variation of the partner distribution and later collisions, especially at low Kn. No production estimator or cluster job was changed.

## Reproduction

Use the same baseline caches as the specular strip comparison. The wall-law calculation itself reads only the slim archives. The report uses the previous paired outputs for comparison.

```bash
export PYTHONPATH=.:scratch/fitgate:scratch/flank OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu
export RETURN_LIB=/tmp/return_wall.so
g++ -O3 -std=c++17 -shared -fPIC -Wall scratch/flank/return_chain.cpp -o "$RETURN_LIB"
python scratch/flank/check_return_chain.py
python scratch/flank/check_wall_law.py
cases="c10_spec c25_spec_m2 c10_spec_M3_kn02 c10_spec_kn10"
python scratch/flank/wall_screen.py 25 $cases c03_spec_m2
python scratch/flank/wall_screen.py 10 $cases
RETURN_SECTORS=16 python scratch/flank/wall_screen.py 25 c10_spec_M3_kn02 c10_spec
RETURN_SECTORS=64 python scratch/flank/wall_screen.py 25 c10_spec_M3_kn02 c10_spec
python scratch/flank/wall_report.py /tmp/wall_law.csv --dense
```
