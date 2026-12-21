# Direct derivative checks for the wall position term

These probes separate errors in the retained transverse derivative, the imposed along-flight derivative and the collision jump. The target is the derivative of an ensemble objective. See the [interim comparisons](SIGNED_WALL_INTERIM.md) for the available FD data. No production defaults changed.

## A mixed derivative that the guard can suppress

Use planar velocities for transport. For a flat wall translating into the gas by s, an incoming velocity (−2,0) and outgoing velocity (1,1) give an endpoint shift per unit s of (1.5,.5). Let d = (−1,1)/√2 and set the local continuation to

    V(x,v) = d · (x − q) v_z².

At q with v_z = 2 the velocity derivative vanishes, the spatial derivative lies entirely across the flight and the exact directional derivative is −√8. The along-flight projection has nothing to correct. This is a local derivative test at a selected query. It does not assume this polynomial solves transport at other velocities.

The synthetic pools include the query, uniform positions on a one-sided rectangle, outgoing half-normal normal speed and Gaussian tangential velocities. The results average 128 pools. The last column deliberately disables the derivative guard to isolate its effect. All columns retain the value guard, ridge and adaptive support floor.

| Nodes | Guarded cubic | even_shear | Guard only the transverse contraction | No slope guard |
|---:|---:|---:|---:|---:|
| 40 | −.706 | −.798 | −1.050 | −1.159 |
| 80 | −1.013 | −2.231 | −1.030 | −1.030 |
| 100 | −.988 | −2.779 | −.988 | −2.828 |
| 320 | −1.004 | −2.828 | −2.828 | −2.828 |

There are two distinct thresholds. The 56-column cubic needs at least 84 nodes under adapt1.5. Even with enough nodes, cell_fit._guard_level sums leverage across all scaled derivatives. A poorly identified normal derivative can demote the entire fit even when the final contraction only needs a different component. The diagnostic uses the same threshold 32 on the single retained derivative in units of one cell, including the rotation pullback. This changes the variance budget. It is an experiment, with no guarantee on the other derivatives. The even_shear fit requires out-of-plane reflection symmetry and drops higher spatial powers. Its favorable result on this polynomial is expected.

### Replay on real particle distributions

The local probe now uses the same tricube center as ensemble_device._polynomial_query, the query position. Earlier runs used an own-cell centroid. All entries below have been recomputed.

For each region and gate, sample 128 hits from each of four archived seeds before step 700. Nose means normal x below −.9, side means absolute normal x below .5. Use the available outgoing pools, rotate velocities to the radial frame at the query and include the derivative of that rotation. For each hit use its own unit transverse d, and scale v_z by the archive velocity scale. Gain is the regression slope of the estimated derivative on the exact derivative across hits, with an intercept. A gain of one alone cannot rule out scatter or offset.

| Archive | Median nodes | Cubic gain | Half-density gain | Cubic angular momentum RMS error |
|---|---:|---:|---:|---:|
| M10 specular nose | 238 | .676 | .188 | .0098 |
| M10 specular side | 174 | .179 | .125 | .0165 |
| Hot M10 diffuse nose | 2898 | 1.000 | 1.000 | .0055 |
| Hot M10 diffuse side | 1324 | .998 | .995 | .0198 |
| M25 diffuse nose | 9078 | 1.000 | 1.000 | .0066 |
| M25 diffuse side | 3361 | 1.000 | 1.000 | .0203 |

The independent angular momentum control uses (x−center) × v divided by the fixed query planar speed. Its exact transverse derivative is −1 and it is constant along free flight. It tests the frame chain rule. At M25 side, even_shear increases its RMS error from .0203 to .0923. High density also leaves room for approximation error in nonpolynomial continuations.

On M10 specular the directional guard raises gain to .895 at the nose and .361 at the side. The radius-weighted RMS response to independent unit node noise rises from 3.16 to 3.96 and 11.55 to 11.94 respectively. Dropping the slope guard raises side noise to 18.10. These are measurements of sensitivity, not standard errors of an adjoint.

Substituting the saved costates for the manufactured fields and sampling 8192 hits per seed over the full M10 specular capture gives the following paired changes to the transverse position contribution. These use the actual archived endpoint displacement for each shape control. One SE over eight seeds includes hit subsampling noise.

| Change | Radius | Cosine |
|---|---:|---:|
| even_shear | −.00803 ± .00696 | −.01248 ± .00430 |
| Directional guard | +.00601 ± .00537 | +.00483 ± .00478 |
| Disable slope guard | +.00028 ± .01109 | −.00207 ± .01077 |

The slim dumps predate the current mapped-flight solve. They give partial pools and approximate plane masks and frames. The probes use the current guarded cell fit and do not rerun the backward recursion. There is no comparable M3 diffuse slim dump here.

## A discrete along-flight derivative

Write u = −v_in · n, v = v_out, C = collision increment / dt. Hold outgoing velocity fixed and translate a flat wall. For unit motion the hit comes earlier by 1/u, so the endpoint displacement is b = (v − v_in)/u. With exact transverse slope g_perp the continuous projection and order jump together give

    b · g_perp − (b · v / |v|²)(T + C_pos) + (C_out − C_in)/u.

A common outgoing source cancels only the part associated with v/u. In general its remaining coefficient is v_in · v / (u |v|²). In the solver the backward collision scan adds the current increment before _move_pullback returns lam. The position projection in shape._gradient_step uses this slot's increment by default, while the jump represents a crossing at the end of the step.

Take a steady outgoing rate C(x) = A exp(−k x) in fixed lab coordinates and a constant incoming rate. The first outgoing sample lies at y = s + ρ dt v_n, where ρ is the fraction of a step left after hitting. With z = k v_n dt the endpoint sum and its exact derivative are

    V_dt(y) = dt C(y)/(1 − exp(−z))
    v · grad V_dt = −C(y) z/(1 − exp(−z)).

The code differentiates the phase-averaged objective by central FD with phase wrapping and independently computes the gradient plus jump. The default has u=2, v=(1,.5), A=k=1, zero incoming rate, uniform phase. T is zero. The exact transverse slope and order jump are supplied in every column.

| dt | FD | Slot projection | First correction using 1 + z/2 | Wall projection |
|---:|---:|---:|---:|---:|
| .4 | −1 | −.771460 | −.985752 | −1 |
| .2 | −1 | −.878250 | −.996075 | −1 |
| .1 | −1 | −.937114 | −.998969 | −1 |
| .05 | −1 | −.968035 | −.999736 | −1 |

This gives first-order bias even with perfect interpolation. Its sign changes with A. With uniform phase averaging, the exact projected source integrates to C at the wall by telescoping. With phase density 1 + .8 sin(2πρ) the crossing density remains one, but at dt=.4 FD gives −1.076086, wall −1.010145, slot −.835953. The exact discrete derivative closes both examples. A general DSMC correction would need to account for changing partners, time, cell crossings and conditional phase density. The exponential factor is specific to the toy.

### How big is the effect in saved hits?

Recover ρ from the endpoint, normal, radius and outgoing velocity. Regress the position contribution −(b · v / |v|²) C_slot on ρ and extrapolate its sum from mean phase to zero. This tests for a phase trend without adding a second collision fit. Values below are shifts with one seed SE over eight old seeds. The half-bin check uses twice the difference of sums from the two phase halves, appropriate for uniform density and a linear trend.

| Archive | Radius | Cosine | Half-bin cosine |
|---|---:|---:|---:|
| Hot M10 diffuse | +.01170 ± .00559 | +.00858 ± .00527 | +.00971 ± .00683 |
| M10 specular | +.00194 ± .00092 | +.00176 ± .00075 | +.00167 ± .00085 |
| M25 diffuse | +.02597 ± .07844 | −.00116 ± .05666 | −.08016 ± .06296 |
| M3 specular Kn .2 | +.00025 ± .00043 | +.00018 ± .00039 | −.00009 ± .00025 |

Phase can correlate with the incident population, wall location and collision cell. The hot M10 trend is comparable to the fresh wall-source shift. The specular M10 cosine trend is small compared with the historical .024 discrepancy. The large M25 wall-source shift lacks a counterpart of comparable size here. These comparisons span different captures and estimators.

## Joint check on the current mapped-flight results

Use the fresh adjoint ensembles and independent archived central FDs at h=.05. Entries are adjoint minus FD for radius and cosine. The baseline uses the slot source and direct1 guarded order term. The position change substitutes the virtual wall source. The order change replaces the entire guarded jump with the virtual wall jump, including its incoming component. Both are available on the same backward realization. Their effects add because the projection and order contributions enter linearly.

| Diffuse gate | Baseline | Position only | Order only | Both, with one SE |
|---|---|---|---|---|
| M3 Kn .2 | −.0043, −.0086 | +.0116, +.0056 | +.0115, −.0223 | +.0273 ± .0034, −.0081 ± .0030 |
| Hot M10 | −.0329, −.0029 | −.0204, +.0122 | −.0110, −.0221 | +.0015 ± .0090, −.0069 ± .0078 |
| M25 | −.0887, +.0118 | +.2156, +.2593 | −.2447, −.7003 | +.0596 ± .1599, −.4528 ± .1483 |

Hot M10 closes on these two archival checks through two different effects. The cosine changes partly cancel. The same substitution produces clear failures elsewhere. Keep direct1 as the comparison baseline. The next useful measurement is a paired breakdown by residual phase, incident speed, angular sector and cell crossing in current mapped-flight hits. Save slot, virtual wall and guarded incoming/outgoing increments separately along with the displacement coefficients. Compare the phase-zero intercept of the slot estimate to the virtual wall estimate within matched populations. A timestep study at fixed physical duration can then check the predicted first-order shift. For specular hits also record the selected polynomial order and the transverse leverage. Require a replicated signed improvement on real costates before changing the guard.

## Reproduction from the repository root

The pytest cases are self-contained. The scripts use local slim archives and signed adjoint results.

```bash
export JAX_PLATFORMS=cpu PYTHONPATH=.:scratch/fitgate OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_wall_position_toys.py tests/test_wallfocus.py
python scratch/fitgate/position_fields.py
python -c 'from position_fields import archive_shifts; archive_shifts()'
python scratch/fitgate/flight_phase.py
```

The position report prints thinning index (full, half, quarter), first column index (3 cubic, 9 even_shear, 15 directional, 21 no slope guard), median count, RMS errors for linear, pure velocity, mixed, angular momentum and white noise, mixed gain and the same RMS errors weighted by the radius displacement. The archive shifts print radius then cosine in table order. Phase rows 0, 1 and 2 are the original slot contribution, extrapolated change and half-bin check.
