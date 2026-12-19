# Wallscale — M10 specular resolution and practical accuracy

## Submission

From a synced checkout, including examples/mesh/cluster/scale_cases.py and the modified fitgate scripts, run

```bash
bash examples/mesh/cluster/submit_curc.sh wallscale wallscalefd
```

36 adjoint shards on 48 GB (72 seeds), 44 forward-only shards on 24 GB (352 seeds). Each FD seed shares a warmup across controls. The 24-hour shard limit is unchanged. For an initial resource check on the largest refined-grid and longest timestep-count cases, the optional filter is `ONLY='^(s_grid|l_grid|l_halfdt)_s0$'`. Running the full command afterwards skips queued jobs and existing per-seed rows on restart.

Pull the usual fitgate results, including the scale subdirectory. Run

```bash
PYTHONPATH=. python scratch/fitgate/wallscale_report.py
```

The reporter also reads the archived matched_plane and splitsw data. It prints partial results where possible. No change to the production solver.

## What would justify a claim?

Use a specified operating point and a specified step. For the M10 Kn .5 specular circle, consider a displacement of peak amplitude s=.05 m in one of four specified directions. The optimization driver defaults to a .05 step and prior circle_long studies use this scale. An optimizer step in coefficient space does not guarantee the same surface motion on a general shape. The .05 m is a physical benchmark here, 1/60 of the disk radius and 1/10 of a baseline gas cell.

For each direction i use the matched switched central secant F_i(h) with h=.05 m. Write A_i for the mean adjoint response. Compare

    r_i = s (A_i − mean F_i(h)) / sigma_i
    sigma_i² = [Var J_i(+h) + Var J_i(−h)] / 2

This measures the discrepancy in the **odd part of the objective change**, in units of one forward realization at that resolution. Estimate the two endpoint variances separately across seeds. Mixing the endpoints into a single sample would count signal as noise. The paired FD derivative SE is a different quantity. Report the raw gaps, the SD and the normalized discrepancies together so that a noisier forward cannot masquerade as convergence. For B independent forward repeats the normalized error increases by sqrt(B). For a one-seed adjoint the report also gives the plug-in RMS including the between-seed adjoint variance. The latter has the finite-sample uncertainty of the estimated bias and variance.

The primary test on fresh data uses the maximum absolute ratio over the nine new cases and four directions. Require an approximate simultaneous 95% upper bound below 1. Use 5,000 whole-seed bootstrap replicates, preserving all same-key pairings across directions, signs, step sizes and resolutions. The bound adds the 95th percentile of the largest absolute centered bootstrap deviation to the observed maximum. The report also shows bounds per case. With eight adjoint seeds this is a screening criterion. Check tail sensitivity and repeat marginal results before relying on nominal coverage. A significant nonzero bias can coexist with practical equivalence. The observations at the two baseline horizons informed the design and are excluded from the fresh-case family.

For new FD rows, check the two signed Taylor errors separately against the same nominal warmup, including any curvature and switch effects. A one-sided prediction claim needs these results as well. Compare .05 and .10 m secants for radius and cosine, with paired uncertainty. Neither validates the h→0 limit by itself. Direction cosine, norm ratio and relative vector error are in the stated unit-peak control coordinates. The four functions are not orthogonal, and the result is not a cosine in the full level-set design space. The two bumps probe the nose and both flanks. On the circle, cosine is the area-preserving first-order global direction.

## Archived evidence

The old adjm10 translation test compared a 1 m move against an infinitesimal response. Doubling and quadrupling particles per cell left the old circle adjoint near −1.14% of J per metre, with forward changes −.76% and −.56%. On the Adam iteration-100 body both old adjoints were more than 10% negative while the forward changes were near zero. These data diagnose an older estimator and a different perturbation. The fitlab3 fine-grid diffuse study simultaneously changed particle count and grid. The fitlab tuning table already showed why angle alone is insufficient. Its leading entry has minimum cosine .99833 across cases while one component misses by 17%. The earlier fixed-time speclab2 comparison kept the timing band at ten steps. This study fixes the band's physical duration too.

Current archived mapped-flight wf_weight_along results from the [wallnext](WALLNEXT_RESULTS.md) and [wallplane](WALLPLANE_RESULTS.md) populations use eight adjoint seeds and 128 FD seeds per global control at .05 m.

| Capture | Cosine similarity | Norm ratio | Relative vector error | Radius ratio magnitude | Mode 2 ratio magnitude | Upper bound, two directions |
|---|---:|---:|---:|---:|---:|---:|
| 300 | .999987 | 1.0022 | .56% | .042 | .006 | .136 |
| 1000 | .999998 | 1.0280 | 2.81% | .088 | .163 | .270 |

At 1000 steps, mode 2 differs by −.02366 ± .00619 per metre, or −.00118 drag at .05 m against .00725 single-run SD. The .10 m four-control checks including bumps give cosine similarities .999985 and .999921 and norm ratios 1.0070 and 1.0210. No evidence of universal unbiasedness follows. The primary four-control baseline comparison awaits the new .05 m bump runs.

## Resolution matrix

PPC denotes nominal free-stream particles per full cell. N is the particle budget relative to the baseline. The short and long captures are 7.5 and 25 ms. All cases end at 77.5 ms with a 5 ms tally and .25 ms timing band. The level-set spacing stays .0625 m. Each FD perturbs the geometry at the beginning of the capture with the nominal gas state fixed, using the existing rule for newly covered particles.

| Case | Cell width (m) | PPC | N | dt (µs) | Captured steps |
|---|---:|---:|---:|---:|---:|
| s_sparse | .5 | 62.5 | .5 | 25 | 300 |
| s_base | .5 | 125 | 1 | 25 | 300 |
| s_dense | .5 | 250 | 2 | 25 | 300 |
| s_grid | .25 | 62.5 | 2 | 25 | 300 |
| s_halfdt | .5 | 125 | 1 | 12.5 | 600 |
| s_twicedt | .5 | 125 | 1 | 50 | 150 |
| l_thin | .5 | 31.25 | .25 | 25 | 1000 |
| l_sparse | .5 | 62.5 | .5 | 25 | 1000 |
| l_base | .5 | 125 | 1 | 25 | 1000 |
| l_grid | .25 | 31.25 | 1 | 25 | 1000 |
| l_halfdt | .5 | 62.5 | .5 | 12.5 | 2000 |

* Compare s_grid with s_sparse at fixed PPC and s_dense at fixed N. Compare l_grid with l_thin and l_base respectively. The solver also changes wall stencil width in metres when cells shrink. This tests combined numerical resolution.
* Compare s_halfdt and s_twicedt with s_base. Compare l_halfdt with l_sparse. The long rows stay within the existing 1000-step capture budget in particle-steps. This is a proxy for memory, not a peak-memory guarantee. Long particle convergence is tested from below the baseline.
* Use 8 adjoint and 32 FD seeds per new case. New seed keys are disjoint across adjoint and FD ensembles. Reuse both baseline adjoints and existing global FDs. Add only missing .05 m bump FDs on the baselines. The three wallnext weight-scaled variants share one backward and one slope batch. The decision uses wf_weight_along only. The reference impulse uses the actual weight scaling proportional to fnum_scale / grid_scale², verified against the solver.
* A smaller raw gap on refinement supports a convergence interpretation only if the difference exceeds its uncertainty and is robust to FD width. An unresolved change needs more seeds. This study does not establish a general rate of convergence or validate diffuse walls or optimized shapes. For a wider paper claim repeat on held-out optimization steps with actual surface displacements and separate forward seeds.
