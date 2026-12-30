# Two-particle wall returns from forward samples

This CPU experiment extends the [one-scatter wall law](WALL_LAW_RETURNS.md) across the window. It uses the same algorithm and parameters for specular and diffuse disks. Neither FD nor adjoint data enter the reference. Archived adjoints enter the residual fit and the accuracy checks.

## Equation and implementation

Suppose a particle of velocity v at x collides with a partner w at y, yielding v′ and w′. For a continuation F after collisions, linearizing the expected pair flux with respect to the incoming population gives two contributions per tagged particle. With K including dt, local partner density and the VSS collision rate,

    A F = ∫ K [F(x,v′) − F(x,v)]
    B F = ∫ K [F(y,w′) − F(y,w)].

Both terms include a loss. The odd angular moment changes sign on the second gain. In particular A alone generally changes momentum, while A+B annihilates constant mass, both represented components of momentum and total kinetic energy for spatially constant fields. Production already has both terms in the virtual collision pass. No increment is added to saved node_coll.

For move indices s = 298 down to 0, start from V_299 = 0 after the final move and form

    F_s = S V_(s+1) + 1_(s+1 ≥ 100) J
    V_s = [I + (A_s+B_s)/4]^4 F_s.

S streams one step, including any reflection and the remaining flight time. J is the expected drag impulse at a crossing, zero on a miss. With outward normal n, accommodation a and thermal wall speed σ, it is

    (1−a) 2 (v·n) n_x + a (v_x − √(π/2) σ n_x).

Specular reflection reverses normal speed. Diffuse emission integrates the flux-weighted Rayleigh normal speed by 12-point Laguerre quadrature, with zero mean tangential velocity and expected transverse squared speed 2σ². Wall mixing acts at every crossing. The collision losses already account for survival.

[The kernel](../scratch/flank/pair_kernel.cpp) builds A and B once per angle and time block. It integrates the VSS angular law truncated at Legendre degree two with α = 1.4, ω = .81. Azimuth is integrated analytically, including the correlated transverse and energy moments. Three-point Gauss quadrature between normal-speed knots integrates the resulting polynomial exactly up to roundoff. This exactness applies to the truncated, interpolated operator. The velocity basis is piecewise linear in normal speed at fixed tangential velocity and total energy, affine in the latter two variables. Each sign has its own grazing trace. Interpolation weights can be negative. There is no independent odd out-of-plane momentum mode.

[The solver](../scratch/flank/pair_window.py) uses 16 tangent planes, 48 graded distances through six cell widths and nine normal speeds per sign up to bulk speed plus five times the larger thermal speed. Both grids use exponent 1.7. Each ten-move block uses eight gas components per sector from the archived 0.6-cell shell, smoothed over three adjacent sectors and mirrored about the drag axis. These disk and argon parameters are modeling choices. Gas is frozen across distance and the four collision substeps. The model omits angular drift and curvature during flight. Exterior continuation is zero for the reference. Actual archived continuation remains in the residual.

Three columns isolate the tagged branch, the full pair at y=x, and the full pair with partner distance averaged over nodes in the same normal cell. For the last column let P average those nodes. This weights grid points equally on a graded grid and approximates the physical Cartesian cell. Since P²=P and P commutes with the frozen velocity matrices, the four substeps with A+PB reduce to the tagged power on (I−P)F and the pair power on PF. No per-hit angular integration is required.

## Verification

[The reduced test](../scratch/flank/check_pair_window.py) independently deposits the two outgoing populations using polar and azimuth quadrature. It checks conservation, the collision matrix, collisionless outward values, terminal and reward indexing, and the slab shortcut against four explicit substeps. A six-move nonlinear forward updates the population at every substep. Five centered directional differences give relative vector errors of 1.23e−12 specular and 1.36e−12 diffuse. The forward shares the streaming matrix with the pullback. This checks the projected collision algebra, not disk geometry or the physical shape derivative.

## Archived disk replay

[Slopes by history](PAIR_WINDOW_SLOPES.csv) are in R/J units. Each step fits the actual saved value and the three reference columns on identical particles. Subtract the fitted reference slope, restore its centered spatial derivative, then enforce the same along-flight constraint. The sampled phases cover 12 moves per history for specular and hot diffuse, four for the remaining diffuse cases. Each query uses the entire remaining horizon. Hit values are averages of sampled step means in velocity units.

The screen adds the paired mean slope change to the existing adjoint minus FD gap and divides by the original combined SE. Diffuse uses the realised-miss band baseline and specular uses signed mapped flight. The projections hold the backward history fixed and omit uncertainty of the correction. They are not new end-to-end gradients.

| Disk | Histories | Measured | Tagged | Pair | Slab | Largest absolute gap at .05 in σ, baseline → pair → slab |
|---|---:|---:|---:|---:|---:|---:|
| Hot diffuse | 8 | −179.50 | 565.31 | −44.59 | −46.42 | 2.35 → 2.16 → 2.20 |
| Diffuse Kn 10 | 4 | −13.30 | 38.65 | −12.35 | −12.37 | .71 → .71 → .71 |
| Diffuse Mach 25 | 8 | 66.79 | 971.03 | 91.98 | 80.04 | .63 → 1.23 → .71 |
| Specular Mach 10 | 8 | −402.61 | 218.47 | −336.81 | −337.15 | 1.06 → .91 → .91 |
| Specular Mach 3 Kn .2 | 8 | −234.03 | 451.22 | −23.40 | −24.36 | 2.52 → 2.33 → 2.36 |
| Specular Mach 25 | 8 | −667.90 | 268.98 | −586.51 | −586.84 | 1.35 → 1.42 → 1.41 |
| Specular Kn 10 | 4 | −23.57 | 7.39 | −24.76 | −24.77 | 3.10 → 3.10 → 3.10 |
| Specular Mach .32 | 8 | −13.70 | 17.47 | −10.01 | −10.05 | No matched ladder |

For hot diffuse the pair changes radius, mode 2, nose and side by −.00757, +.00352, −.00069 and −.00421. The respective SEs across histories are .00204, .00161, .00084 and .00165. At FD .05 the projected gaps are +1.05, −1.33, +.19 and +2.16σ. At .1 the side goes from 1.94 to 1.72σ. Doubling the depth to twelve cell widths with 72 nodes moves the pair mean to −63.82 but the side shift is still −.00419 ± .00165. On seed zero the [mesh check](../scratch/flank/pair_refine.py) gives hot pair means of −47.1 by default, −48.3 with 96 distances, −56.4 with 13 speed nodes and −46.2 with 32 sectors, against −189.0. These checks point away from simple distance under-resolution.

The specular Mach 3 nose changes by +.00447 ± .00373. At .1 its radius goes from +1.74 to +2.71σ and mode 2 remains at −2.96σ. For specular Kn 10 the .05 nose change is only +.00001 ± .00002. At .0125 all four matched specular cases were already inside two SE and stay there. The low-speed nose changes by −.02050 ± .00824 and needs a matched comparison.

## A local failure that the gradient alone hides

[The source check](../scratch/flank/pair_source.py) evaluates V_s − F_s at every recorded outgoing hit and compares with hit_coll divided by the impulse scale. The [data](PAIR_WINDOW_SOURCES.csv) include all eight histories per disk. Entries below are equal-weight means of history means. The side uses |n_x| < .5 and the nose uses n_x < −.85.

| Region | Moves left | Measured | Tagged | Pair at same distance | Slab |
|---|---:|---:|---:|---:|---:|
| Hot side | 1–10 | +1.161 | +3.172 | −1.879 | +.686 |
| Hot side | 11–100 | −1.140 | +3.749 | −1.571 | −1.238 |
| Hot side | 101–299 | −1.130 | +2.301 | −.384 | −.496 |
| Hot nose | 1–10 | +1.847 | +9.065 | +1.928 | +2.432 |
| Specular Mach 10 nose | 1–10 | −12.994 | +5.779 | −16.893 | −12.696 |
| Specular Mach 10 side | 1–10 | −.218 | +.694 | −1.545 | −.643 |
| Specular Mach 10 side | 101–299 | −.308 | +.624 | −.385 | −.421 |

The approximation y=x makes the partner as close to the wall as the freshly reflected particle. Near terminal time this changes whether it can reach the wall before rewards stop. Averaging partner distance reduces the absolute error of the hot side mean in every history in each of the three bins. It improves both short-horizon specular regions in every history. It also worsens the short hot nose and the long specular side on average. The long hot side retains only 44% of the observed negative increment. This isolates an error in the planar reference. Production samples separate partner positions already.

A more accurate mean need not give a more accurate spatial derivative. The residual correction depends on the difference between the restored derivative and the fitted derivative of that reference. Further testing should retain the real Cartesian partner positions and gas variation across the cell, then test tangential transport on the curved wall. The dumps cover only the first .3 m and cannot supply the exterior gas for that entire calculation. No general two-SE closure or production change follows from this screen.

## Reproduction

Use the slim specular and diffuse strip archives with the existing reference and FD files. Set PAIR_REFRESH=1 to rebuild cached slopes.

```bash
export PYTHONPATH=.:scratch/fitgate:scratch/flank OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu
g++ -O3 -std=c++17 -fPIC -shared -Wall scratch/flank/pair_kernel.cpp -o /tmp/pair_kernel.so
python scratch/flank/check_pair_window.py
python scratch/flank/pair_window.py 25 8 c10_spec c10_spec_M3_kn02 c25_spec_m2 c10_spec_kn10 c03_spec_m2 c10_hot_m2
python scratch/flank/pair_window.py 75 8 c10_diff_kn10_m2 c25_diff_m2
PAIR_TAG=wide PAIR_OPTIONS='{"depth":12,"points":72}' python scratch/flank/pair_window.py 25 8 c10_hot_m2
python scratch/flank/pair_report.py docs/PAIR_WINDOW_SLOPES.csv
python scratch/flank/pair_refine.py c10_spec c10_hot_m2
python scratch/flank/pair_source.py 8 c10_hot_m2 c10_spec > docs/PAIR_WINDOW_SOURCES.csv
```
