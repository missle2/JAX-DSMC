# Adjoint review (2026-12-01)

Figures: `examples/mesh/figures/fitgate/review_terms.png`, `review_error.png`.

## Checks run on the specular radius error

| Check | Perturbation (what the FD changed) | Isolates | Result | Verdict |
|---|---|---|---|---|
| Switched total FD | Body moved by +-h from the state held fixed at the capture's start (the adjoint's horizon); h 0.1 / 0.05 / 0.025 | The derivative the adjoint should equal | 0.534 / 0.536 / 0.532: flat in h; = unswitched FD at L1000 (0.507-0.511) | Truth: solid |
| Tally geometry (tally_geom) | Deterministic: each dumped hit re-reflected off the forward's own level-set wall at R +- 1e-4, no DSMC | Direct impulse dv_out / dR | 0.6269 / 0.6311 vs adjoint 0.6267 / 0.6308; 2e-9 per hit | Closed |
| Shift route (shift, shift4, shiftx) | Every reflected particle moved eps n further out at the step's end; wall, volumes, everything else nominal; one-sided eps 0.4 / 0.2 / 0.1 | pathwise_x's 2 delta n shift (grad_x lambda along n) | 0.028 per delta, flat in eps; production prices 0.039, tuned kNN 0.024-0.027 | Production over-priced -> kNN tuned; eps 0.05 never measured (shiftf pending) |
| Velocity route (velfd) | Each hit's v_out reflected about the moved wall's normal, impulse difference tallied; eps 0.2 / 0.1 / 0.05 | tally + pathwise_v + flight | 0.500 / 0.543 / 0.574 (sqrt-eps grazing curvature) vs 0.576 | Closed (+-0.02) |
| Velocity gas response (vgas) | v_out turned by eps * omega (circle rate, |omega|<=5), speed kept, NO tally impulse; central eps 0.1 / 0.05, 448 seeds | pathwise_v alone (the gas's response) | -0.0697 / -0.0571 -> -0.053 +- 0.004 (eps->0) vs -0.050 | Closed |
| Hit-slip route (slipt) | Hits within eps/|v_n| of a step boundary collide with their other-side velocity; their wall impulse moved accordingly; central eps 0.1 / 0.05 | order (collision ordering around a hit) | +0.004 +- 0.0014 vs +0.003 at M 10 (tiny there) | Closed at M 10; suspect at Kn 0.2 (orderkn pending) |
| Silhouette (specsil) | Adjoint with the silhouette band term on at band 0.03 / 0.06, same forwards | Grazing-hit silhouette term | +0.0076 / +0.0135 (~band^0.8 -> 0) | Closed: vanishes, keep off |
| Timing edges | Adjoint's window-edge terms at both horizons | Hits crossing the window boundary | +-0.145 per edge, net -0.0005 +- 0.0014 | Closed |
| Majorant / validity | require_valid in every forward (2051 logs) | NTC attempt bound violations | zero violations | Closed |
| Volume route (volo) | Body nominal, collision volumes set to the forward's V(R +- h), switched start; h 0.05 / 0.025, 256 seeds | Volume term alone (NTC 1/V) | -0.087 vs -0.077; the adjoint's own 1/V finite-h prediction -0.088 / -0.079 | Closed: FD curvature, term correct |
| Uniform volume gates | All / near-wall / cut cells' volumes scaled by (1+eps) | Collision weights C_c of the virtual pull-back | 0.97 / 1.10+-0.09 / 1.03+-0.05 | Closed (production occupancy) |
| Tangent audit (local) | One step from the real state at R +- 1e-3 / 1e-4, collisions off then on, every particle compared with the route composite | Completeness of the route decomposition | dv to 2e-5, shift 2 delta exact; only slips / covered change, no other particle | Routes complete per step |
| Offset radii (roff) | Adjoint at R0 + {+-0.01, +-0.025, +-0.05} | Point vs smoothed derivative (sliver configuration) | 0.572-0.585, smooth, mean = R0 | Ruled out |
| Collision-fit toys (scratch/volfit) | Per-cell fit of the real field vs dense pooled cubic and kNN references; synthetic sparse cells | Collision increment's fit error | Production = reference at c10 occupancy; 0 below ~21 (2-D) / 24 (3-D) nodes per fit | Not the c10 cause; sparse-cell error path found |
| Mach / Kn sweep | Adjoint vs switched FD at M 0.32-20 (Kn 0.5) and M 3 Kn 0.2 | Which term tracks the error | excess = 0.57 pathwise_x + 0.97 order (chi2 3.6 / 5) | Suspects: order term, near-wall grad_x lambda |

## Every gate: production adjoint (`cell_along_pool_plane`) / own FD

Unswitched FD at h 0.05 (captured-horizon truncation included). Heat objectives left out.

| Gate | Wall | Control | Note | Seeds | Adjoint | FD | Ratio |
|---|---|---|---|---|---|---|---|
| c10_spec | specular | radius | M 10 Kn 0.5 circle (the open case) | 32 | 0.5778 | 0.5106 | 1.132 +- 0.027 ** |
| c10_spec_m2 | specular | cos 2 theta | h300 truncation: closes at h1000 (0.989): CLOSED | 16 | -0.8772 | -0.822 | 1.067 +- 0.011 ** |
| c10_spec_h1000 | specular | radius | captured 1000 steps | 8 | 0.5646 | 0.5482 | 1.030 +- 0.043 |
| c10_spec_kn2 | specular | radius | Kn 2 | 16 | 0.1737 | 0.1709 | 1.016 +- 0.016 |
| c10_spec_kn10 | specular | radius | Kn 10 (near collisionless) | 16 | 0.0371 | 0.03673 | 1.010 +- 0.006 |
| c10_spec_dt2 | specular | radius | dt / 2 | 16 | 0.5865 | 0.528 | 1.111 +- 0.051 |
| c10_spec_2dt | specular | radius | 2 dt | 16 | 0.5561 | 0.514 | 1.082 +- 0.021 ** |
| c10_spec_g2n | specular | radius | grid x2, same N | 16 | 0.5526 | 0.5217 | 1.059 +- 0.031 |
| c10_spec_g4n | specular | radius | grid x4, same N | 16 | 0.5643 | 0.5178 | 1.090 +- 0.039 |
| sq_spec | specular | squash | M 0.32 ellipse squash | 32 | 0.01523 | 0.01515 | 1.005 +- 0.016 |
| c10_diff | diffuse | radius | M 10 Kn 0.5 circle | 8 | 0.4415 | 0.4788 | 0.922 +- 0.067 |
| c10_diff_h600 | diffuse | radius | captured 600 steps | 8 | 0.4703 | 0.4788 | 0.982 +- 0.086 |
| c10_diff_m2 | diffuse | cos 2 theta | shape mode | 8 | -0.3508 | -0.4432 | 0.791 +- 0.055 ** |
| c10_diff_kn2 | diffuse | radius | Kn 2 | 16 | 0.1261 | 0.1268 | 0.994 +- 0.039 |
| c10_diff_kn10 | diffuse | radius | Kn 10 | 16 | 0.02784 | 0.02862 | 0.973 +- 0.015 |
| c10_diff_dt2 | diffuse | radius | dt / 2 | 16 | 0.3973 | 0.4549 | 0.873 +- 0.057 |
| c10_diff_lift_m2s | diffuse | sin 2 theta (lift) | drag + lift objective | 8 | 0.2058 | 0.3648 | 0.564 +- 0.052 ** |
| sq_diff | diffuse | squash | M 0.32 ellipse squash | 32 | 0.01274 | 0.01271 | 1.002 +- 0.026 |

## Diffuse lab cases: tuned kNN (`k3_C0.25_0.5_0.033_0.3_o0_k128`) vs production, adjoint / unswitched FD (h300 captures; scratch/fitlab/tune.py)

| Case | radius tuned | radius prod | cos 2 theta tuned | cos 2 theta prod | direction cosine |
|---|---|---|---|---|---|
| drag | 0.979 | 0.888 | 1.034 | 1.238 | 0.9995 |
| m03_diff | 0.825 | 0.762 | 0.819 | 0.895 | 1.0000 |
| kn10 | 1.012 | 1.006 | 1.008 | 1.039 | 1.0000 |
| hot | 1.166 | 1.254 | 1.063 | 1.102 | 0.9989 |
| drag_g2 | 0.967 | 0.931 | 1.085 | 1.214 | 0.9983 |
| m25_diff | 0.868 | 0.884 | 0.938 | 1.186 | 0.9993 |

## Specular lab cases: tuned kNN vs production, adjoint / unswitched FD (spec_tune.py --holdout)

| Case | radius prod | radius tuned | +- | cos 2 theta prod | cos 2 theta tuned | +- |
|---|---|---|---|---|---|---|
| spec | 1.131 | 1.084 | 0.025 | 1.079 | 1.096 | 0.021 |
| spec_h1000 | 1.099 | 1.042 | 0.026 | 0.994 | 1.008 | 0.022 |
| m25_spec | 1.049 | 1.051 | - | 1.034 | 1.055 | 0.012 |
| m25_spec_h600 | 1.028 | 1.007 | - | 0.984 | 1.012 | 0.014 |
| m03_spec | 1.064 | 0.999 | - | 1.093 | 1.055 | 0.073 |
| spec_kn2 | 1.011 | 1.008 | 0.014 | 1.038 | 1.041 | 0.007 |
| spec_kn10 | 1.007 | 1.009 | 0.005 | 1.013 | 1.012 | 0.003 |
| spec_dt2 | 1.132 | 1.124 | 0.031 | 1.129 | 1.133 | 0.032 |
| spec_2dt | 1.081 | 1.016 | 0.016 | 1.017 | 1.036 | 0.010 |

## wallframe (2026-12-04): wall-frame slope + wall order form + hit map

Excess = mean(adjoint − FD) / mean(FD), seed-paired with the parent's own unswitched central FD (h 0.1; the captured horizon's truncation included). Switched = adjoint mean / switched FD (no truncation). ✗: outside 2σ of exact.

Switched FDs: c10_spec 0.5346 ± 0.0046, c10_spec_h1000 0.5051 ± 0.0054, c10_spec_m2 -0.8909 ± 0.0092, c10_spec_M3_kn02 0.0849 ± 0.0015

### Adjoint / switched FD

| Gate | Control | Backward | production | order wall | lab split | frame split | frame split, own c |
|---|---|---|---|---|---|---|---|
| c10_spec (M 10 Kn 0.5) | radius | as before | 1.081 ± 0.010 ✗ | 1.084 ± 0.010 ✗ | 1.002 ± 0.009 | 1.020 ± 0.009 ✗ | 1.020 ± 0.009 ✗ |
| c10_spec (M 10 Kn 0.5) | radius | + hit map | 1.077 ± 0.010 ✗ | 1.065 ± 0.009 ✗ | 0.976 ± 0.009 ✗ | 0.994 ± 0.009 | 1.009 ± 0.009 |
| c10_spec_m2 (M 10 Kn 0.5) | cos 2θ | as before | 0.985 ± 0.011 | 0.984 ± 0.010 | 0.998 ± 0.011 | 0.969 ± 0.010 ✗ | 0.972 ± 0.010 ✗ |
| c10_spec_m2 (M 10 Kn 0.5) | cos 2θ | + hit map | 0.989 ± 0.011 | 0.995 ± 0.011 | 1.015 ± 0.011 | 0.985 ± 0.011 | 0.977 ± 0.010 ✗ |
| c10_spec_h1000 (M 10, 1000 steps) | radius | as before | 1.118 ± 0.013 ✗ | 1.118 ± 0.013 ✗ | 1.021 ± 0.012 | 1.043 ± 0.013 ✗ | 1.040 ± 0.013 ✗ |
| c10_spec_h1000 (M 10, 1000 steps) | radius | + hit map | 1.112 ± 0.013 ✗ | 1.097 ± 0.012 ✗ | 0.994 ± 0.012 | 1.015 ± 0.012 | 1.029 ± 0.012 ✗ |
| c10_spec_M3_kn02 (M 3 Kn 0.2) | radius | as before | 1.328 ± 0.025 ✗ | 1.223 ± 0.023 ✗ | 0.747 ± 0.017 ✗ | 1.023 ± 0.022 | 1.002 ± 0.023 |
| c10_spec_M3_kn02 (M 3 Kn 0.2) | radius | + hit map | 1.216 ± 0.024 ✗ | 1.206 ± 0.023 ✗ | 0.629 ± 0.020 ✗ | 0.903 ± 0.023 ✗ | 1.055 ± 0.024 ✗ |

### Excess over own unswitched FD

| Gate | Control | Backward | production | order wall | lab split | frame split | frame split, own c |
|---|---|---|---|---|---|---|---|
| c10_spec (M 10 Kn 0.5) | radius | as before | +0.141 ± 0.012 ✗ | +0.144 ± 0.013 ✗ | +0.058 ± 0.012 ✗ | +0.076 ± 0.013 ✗ | +0.077 ± 0.014 ✗ |
| c10_spec (M 10 Kn 0.5) | radius | + hit map | +0.137 ± 0.013 ✗ | +0.124 ± 0.013 ✗ | +0.030 ± 0.012 ✗ | +0.049 ± 0.013 ✗ | +0.065 ± 0.014 ✗ |
| c10_spec_m2 (M 10 Kn 0.5) | cos 2θ | as before | +0.074 ± 0.013 ✗ | +0.073 ± 0.013 ✗ | +0.088 ± 0.014 ✗ | +0.056 ± 0.014 ✗ | +0.060 ± 0.014 ✗ |
| c10_spec_m2 (M 10 Kn 0.5) | cos 2θ | + hit map | +0.078 ± 0.014 ✗ | +0.085 ± 0.013 ✗ | +0.107 ± 0.013 ✗ | +0.075 ± 0.013 ✗ | +0.066 ± 0.013 ✗ |
| c10_spec_h1000 (M 10, 1000 steps) | radius | as before | +0.099 ± 0.022 ✗ | +0.099 ± 0.022 ✗ | +0.004 ± 0.022 | +0.026 ± 0.022 | +0.023 ± 0.022 |
| c10_spec_h1000 (M 10, 1000 steps) | radius | + hit map | +0.094 ± 0.024 ✗ | +0.079 ± 0.022 ✗ | -0.023 ± 0.022 | -0.002 ± 0.021 | +0.012 ± 0.021 |
| c10_spec_kn2 (M 10 Kn 2) | radius | as before | +0.021 ± 0.008 ✗ | +0.019 ± 0.009 ✗ | +0.007 ± 0.009 | +0.006 ± 0.009 | +0.007 ± 0.009 |
| c10_spec_kn2 (M 10 Kn 2) | radius | + hit map | +0.016 ± 0.009 | +0.012 ± 0.009 | +0.004 ± 0.009 | +0.003 ± 0.009 | -0.001 ± 0.009 |
| c10_spec_dt2 (M 10, dt / 2) | radius | as before | +0.143 ± 0.028 ✗ | +0.147 ± 0.029 ✗ | +0.093 ± 0.028 ✗ | +0.102 ± 0.028 ✗ | +0.089 ± 0.028 ✗ |
| c10_spec_dt2 (M 10, dt / 2) | radius | + hit map | +0.149 ± 0.029 ✗ | +0.139 ± 0.028 ✗ | +0.057 ± 0.028 ✗ | +0.066 ± 0.027 ✗ | +0.095 ± 0.026 ✗ |
| c10_spec_2dt (M 10, 2 dt) | radius | as before | +0.078 ± 0.012 ✗ | +0.086 ± 0.012 ✗ | -0.017 ± 0.013 | +0.004 ± 0.013 | +0.016 ± 0.013 |
| c03_spec_m2 (M 0.32) | cos 2θ | as before | +0.093 ± 0.075 | +0.140 ± 0.079 | +0.175 ± 0.080 ✗ | +0.119 ± 0.081 | +0.141 ± 0.084 |
| c03_spec_m2 (M 0.32) | cos 2θ | + hit map | +0.128 ± 0.077 | +0.150 ± 0.078 | +0.209 ± 0.079 ✗ | +0.155 ± 0.080 | +0.117 ± 0.081 |
| c25_spec_m2 (M 25) | cos 2θ | as before | +0.034 ± 0.010 ✗ | +0.033 ± 0.010 ✗ | +0.037 ± 0.010 ✗ | -0.001 ± 0.010 | -0.001 ± 0.010 |
| c25_spec_m2 (M 25) | cos 2θ | + hit map | +0.034 ± 0.008 ✗ | +0.041 ± 0.009 ✗ | +0.047 ± 0.010 ✗ | +0.009 ± 0.010 | +0.008 ± 0.010 |
| c10_diff (diffuse M 10) | radius | as before | -0.018 ± 0.035 | +0.143 ± 0.034 ✗ | +0.063 ± 0.054 | +0.187 ± 0.054 ✗ | +0.142 ± 0.048 ✗ |
| c10_diff_m2 (diffuse M 10) | cos 2θ | as before | +0.210 ± 0.049 ✗ | +0.340 ± 0.042 ✗ | +0.282 ± 0.063 ✗ | +0.174 ± 0.063 ✗ | +0.181 ± 0.063 ✗ |

### Hit map: paired hw − wf, frame split (own c), over |FD|

| Gate | n | Δ pathwise_x | Δ volume | Δ total |
|---|---|---|---|---|
| c10_spec | 32 | +0.017 ± 0.002 | -0.028 ± 0.001 | -0.011 ± 0.002 |
| c10_spec_m2 | 16 | +0.012 ± 0.002 | -0.018 ± 0.001 | -0.005 ± 0.002 |
| c10_spec_h1000 | 8 | +0.018 ± 0.005 | -0.029 ± 0.001 | -0.011 ± 0.006 |
| c10_spec_M3_kn02 | 16 | +0.167 ± 0.012 | -0.116 ± 0.004 | +0.052 ± 0.011 |
| c10_spec_kn2 | 16 | -0.005 ± 0.001 | -0.003 ± 0.000 | -0.008 ± 0.001 |
| c10_spec_dt2 | 16 | +0.042 ± 0.005 | -0.035 ± 0.002 | +0.007 ± 0.004 |
| c03_spec_m2 | 8 | +0.063 ± 0.018 | -0.039 ± 0.005 | +0.025 ± 0.017 |
| c25_spec_m2 | 8 | +0.000 ± 0.001 | -0.008 ± 0.001 | -0.008 ± 0.002 |

