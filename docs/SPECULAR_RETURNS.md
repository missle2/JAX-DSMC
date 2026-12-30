# Specular disk control for the diffuse return correction

The prepared NERSC job selects three fully diffuse disks only. All five specular archives have zero silhouette band. The following counterfactual changes only the spatial fit in the specular path. The paired change cancels the common along-flight source. The replay holds the backward fixed and uses the analytic disk frame and saved strip, as in the [diffuse replay](DIFFUSE_WINDOW_TRANSPORT.md).

I trained each specular case on its own node_coll and node_lam, cross-fitting by seed parity. The velocity normalization uses the archive gas thermal speed since these configurations have zero wall temperature. The [within-cell criterion](DIFFUSE_NOSE.md) selected the longer radial scale alone for all five sources. The learned exit value retains both scales. Eight histories per case were available except for four at Kn 10. The initial stride of 25 samples 12 of 300 steps. Stride 10 samples 30, with the phase varying by history. Both span the remaining horizon at each sampled step. Use the denser result where available.

[Paired position slopes](SPECULAR_RETURN_SLOPES.csv) are in R/J units. Subtract baseline within each row. Column 1 uses both radial scales in the source, column 2 uses only the longer scale, and column 3 removes the fitted exit from column 2. The difference between columns 2 and 3 isolates the contribution of the exit fit. It includes its effect on the local residual fit.

At the nose (normal x below −.85), 89% of Mach 10 and 94% of Mach 25 outgoing ballistic rays with at least 13 moves left pass the outer strip boundary within 12 moves. The matched exit accounts for −.0154 of the −.0164 Mach 10 nose change and −.0174 of the −.0179 Mach 25 change. The isolated collision source is small there. Faster specular flights make the exterior continuation important. This remains a diagnostic of the estimator, not a direct derivative measurement outside the archive.

The projection uses the archived mapped-flight wf_weight_along baseline from signed_adj/matched_plane and switched FD ladders at the same gate. The original SE accounts for common baseline and FD seed identifiers. Adding the mean paired change leaves this denominator fixed and omits the correction uncertainty. The cases differ in which controls already fall outside two SE. The estimates cannot establish closure on independent adjoints.

| Disk | Nose change ± SE | Magnitude relative to .05 FD | Nose gap in SE, before → projected |
|---|---:|---:|---:|
| Mach 3, Kn .2 | −.0265 ± .0047 | 9.18% | −2.52 → −3.64 |
| Mach 10, Kn .5 | −.0164 ± .0014 | 3.53% | −1.06 → −2.28 |
| Mach 25, Kn .5 | −.0179 ± .0017 | 3.30% | −1.21 → −2.58 |
| Mach 10, Kn 10 | +.0006 ± .0007 | .09% | −3.10 → −2.89 |
| Mach .32, Kn .5 | +.0097 ± .0329 | unavailable | unavailable |

The Mach .32 case has only the initial sampling and no matching shape ladder here. The Mach 10 Kn 10 lag-eight check had just 80 same-cell flights in total. At Mach 3 the short source scale would have made the nose change −.1062. Retain the specular estimator unchanged. Extending the recurrence beyond convex disk drag would require the appropriate wall map, reward, geometry and symmetries, including additional ballistic hits on concave bodies.

## Reproduction

Run from the root with the saved slim archives and matched results. The scripts cache the fits and per-seed replays under /tmp.

```bash
export PYTHONPATH=.:scratch/fitgate:scratch/flank OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu
export TRANSPORT_LIB=/tmp/spec_transport.so
g++ -O3 -std=c++17 -Wall -fPIC -shared scratch/flank/return_transport.cpp -o "$TRANSPORT_LIB"
cases="c10_spec c25_spec_m2 c10_spec_M3_kn02 c10_spec_kn10"
python scratch/flank/spec_return.py 25 $cases c03_spec_m2
python scratch/flank/spec_return.py 10 $cases
python scratch/flank/spec_check.py $cases c03_spec_m2
python scratch/flank/spec_projection.py /tmp/spec_slopes.csv $cases c03_spec_m2
```

See the [forward wall-law experiment](WALL_LAW_RETURNS.md) for an alternative without a learned strip exit.
