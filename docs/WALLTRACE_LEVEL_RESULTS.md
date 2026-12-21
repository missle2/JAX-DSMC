# Walltrace and 3D validation

[Signed values and validation figures](../scratch/fitgate/figures/signed_values.pdf) · [Point estimates](../scratch/fitgate/figures/signed_values.csv) · [Earlier 2D derivative curves](../scratch/fitgate/figures/signed_study.pdf)

The first seven pages show all 35 signed disk sweeps. The physical radius is 3 m + h. The earlier 1 m nominal label was incorrect. Only the displayed abscissa and the parameter column have changed. For normalized radius use R/R₀ = 1 + h/(3 m). The four other parameters are signed amplitudes about zero. Each series includes its own nominal mean and uses fixed seed membership across its entire range. Pointwise intervals do not reflect covariance between points. The second cohort at M3 and hot M10 covers only radius, cosine and nose. The radius and cosine values are close to linear at M3. The much smaller nose signal and nominally null sine expose the noise that division by a small h amplifies. Page 8 shows the 3D objective values. A constant level offset on an optimized body has no unique radius. The lift-to-drag files contain −L/D at the endpoints. Drag alone cannot be recovered from that ratio. Pages 9–10 show 3D derivatives and the new diffuse comparisons.

## Diffuse sensitivity

All 64 M3 and 32 hot M10 adjoint histories completed. The report checks that the only changed component is pathwise position. The estimator uses the common direct1 adjustment. The primary candidate trace_local still misses M3 cosine by about three SE and moves the side in the wrong direction. The stayer-only nose shift is +.00214 ± .00125 at full size, much smaller than the smoke result. Changing the source population from impact to arrival adds +.00661 ± .00117 to cosine, +.00372 ± .00117 to nose and −.00290 ± .00009 to side. This identifies cell selection as consequential. It does not establish that the estimator is unbiased.

[Trace comparisons](../scratch/fitgate/figures/walltrace.png) · [Pooled baseline estimates](../scratch/fitgate/figures/trace_balanced.csv)

Trace_arrival prices the outgoing wall source using partners from the arrival cell. It keeps the thermal gate based on the impact cell. The fresh estimates are within 1.96 SE of all five central FD means at both widths. M3 radius is just inside at 1.95 SE. This was an exploratory alternative selected after comparison.

A second estimate uses the common slot baseline across the original, departure and trace cohorts plus the paired arrival-minus-slot shift from trace. This gives 192 and 96 baseline histories respectively. The standard error sums the variances of the weighted seed contributions within overlap strata, preserving covariance between the FD, baseline and correction. This sensitivity check is correlated with the fresh estimate. In particular, the hot M10 trace cohort has an unusually high baseline.

| Radius | Fresh arrival | Pooled baseline + shift | FD .05 | Gap in SE | FD .025 | Gap in SE |
|---|---:|---:|---:|---:|---:|---:|
| M3 | .09373 | .09412 | .09967 | −2.53 | .09891 | −1.81 |
| Hot M10 | .4813 | .47169 | .48505 | −2.78 | .47235 | −.08 |

The SE columns use the pooled baseline. All other directions are within two SE with this estimate. Do not claim equivalence. Freeze trace_arrival for the confirmation comparison at both widths with no further tuning. Keep the slot estimator as the reproducible baseline. If the radius gap persists, prioritize the M3 source formulation and a more precise hot M10 width comparison.

## 3D transfer

[Directional derivatives](../scratch/fitgate/figures/level_derivatives.png) · [Completed histories](../scratch/fitgate/figures/level_partial.csv) · [Adam comparisons](../scratch/fitgate/figures/level_steps.csv) · [Translation probes](../scratch/fitgate/figures/level_shifts.csv)

All 36 adjoints passed the recorded stuck and finite-gradient checks. The three modes reproduce the same nominal objectives per label. The full 24 sphere FDs are available. Five drag and six lift-to-drag jobs aborted on a stuck trajectory during a perturbed capture, leaving 13 and 6 complete histories. This selects for trajectories that finished and also drops later seeds in a failed batch. Those comparisons are provisional. The lift-to-drag nominal has six split Cartesian cells, changing to 2–17 under perturbations. The drag and sphere runs have zero split cells throughout. Split changes cannot account for the sphere result.

| Shape and control | Plane | Surface | Flight | FD .02 | FD .01 |
|---|---:|---:|---:|---:|---:|
| Sphere expansion | 4.937 | 4.941 | 4.985 | 4.568 | 4.566 |
| Sphere stretch | −4.412 | −4.412 | −4.344 | −4.306 | −4.224 |
| Drag expansion | 2.710 | 2.715 | 2.692 | 2.009 | 2.058 |
| Drag stretch | 2.450 | 2.458 | 2.425 | 1.226 | 1.353 |
| −L/D expansion | 1.487 | 1.456 | 1.557 | .330 | .251 |
| −L/D bend | .847 | .810 | .913 | −.082 | −.033 |

Sphere expansion is about 9% high with flight. The .02 gap is +.417 ± .032 (one estimated SE, four adjoint seeds). The smaller FD step reinforces it. Geometry alone changes the plane result by .004. Flight improves sphere stretch but increases the expansion discrepancy. This is a shared failure across the tested fits. On the optimized drag shape even the two one-sided stretch estimates differ markedly, 1.732 vs .720 at .02, narrowing to 1.573 vs 1.132 at .01. The gap to the adjoint exceeds that width trend. The previous term files omit explicit tally and timing decomposition. The follow-up saves these separately. There is no basis yet to assign the discrepancy to the interpolant alone.

| Body | Plane / surface / flight seconds | Flight vs plane gradient cosine | Relative gradient change | Fresh Adam change | Saved Adam change |
|---|---|---:|---:|---:|---:|
| Sphere | 414 / 473 / 623 | .99630 | 8.71% | .27% | — |
| Drag | 404 / 470 / 651 | .99950 | 3.15% | 1.76% | .21% |
| Lift-to-drag | 445 / 564 / 786 | .99548 | 9.63% | 7.06% | 1.12% |

Timings sum median second-seed backward and shape times on 48 GB slices, two warm samples per entry. Peak recorded allocator usage was about 10.5–10.6 GiB for flight and 11.8–12 GiB for plane. These are half-density frozen captures. They exclude warmup, compilation and other optimization work.

The proposals apply the original band Gaussian, volume tangent or floor and ox_adam to the four-seed mean. Relative changes are Euclidean norms of the difference divided by the plane norm before nonlinear volume restoration, keepout and recentering. The saved moments reduce differences. Individual lift-to-drag seeds with fresh moments show 3.8–15.2% changes. The plane arm already has the newer fit. Direct comparison to the historical along_pool_plane estimator requires the legacy arm. Keep the existing optimizer default.

Scaling all level coefficients gives near-zero directional derivatives. A knot-interpolated translation in x gives −.275 ± .024 on the sphere and −.334 ± .016 on drag with flight. Translation in y gives +.747 ± .160 on lift-to-drag. These are tests to check, not exact symmetry constraints for the switched problem. Finite box, frozen grid and nominal initial gas break translation invariance. The new FDs perturb exactly the same coefficient directions.

## Follow-up

From the checkout root after syncing code and level_bodies.npz, run

```bash
bash examples/mesh/cluster/submit_curc.sh wallconfirm wallretryfd walllevelcheck wallshiftfd
```

* wallconfirm uses 24 adjoint tasks on 48 GB. Fresh adjoint labels overlap existing FDs. The comparison was selected using earlier results and does not have a new independent FD ensemble.
* wallretryfd uses 11 tasks on 24 GB for the missing 29 seeds. The lane bounce cap increases from 32 to 256. It saves per-endpoint stuck counts and quarantines failures under rejected, continuing subsequent seeds. A larger cap can help with repeated reflections but does not cure a pathological trajectory. Inspect any failures before interpreting the ensemble.
* walllevelcheck uses 12 tasks on 48 GB for the original along_pool_plane configuration and flight with the implicit grazing derivative floor lowered from .01 to .001. Same frozen bodies, labels, substeps, partners and density. Compare with flight at .01 and check nominal equality.
* wallshiftfd uses 12 tasks on 24 GB for signed axial and transverse translations, two widths, 16 histories per body.

Pull fitgate/confirm and fitgate/level including arrays. Reproduce from the repository root with the following commands. Omit --checks and use --partial for the current incomplete 3D pull. The trace balance and value plots retain the original exploratory cohort.

```bash
export PYTHONPATH=.:scratch/fitgate OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python scratch/fitgate/departure_report.py --trace-source
python scratch/fitgate/trace_balance.py
python scratch/fitgate/value_figures.py
python scratch/fitgate/departure_report.py --confirm
python scratch/fitgate/level_report.py --checks
python scratch/fitgate/level_shifts.py
JAX_PLATFORMS=cpu python scratch/fitgate/level_steps.py
```
