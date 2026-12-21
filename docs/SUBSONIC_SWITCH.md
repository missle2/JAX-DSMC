# M0.32 specular disk, switched radius

## What fails

Keep the nominal warm state at step 2100. Write J(a,b) for expected drag over the last 200 steps with radius offsets a for 700 steps and b for 300. Let E, L and B be central differences at zero along (1,0), (0,1) and (1,1). The first derivative of a differentiable J satisfies B = E + L. A finite step need not satisfy this identity.

The [term audit](WALL_TERM_EVIDENCE.md) gives an immediate impulse derivative of about 2934 in units of 10⁻⁶, unchanged between the two captures. Extending the capture adds 75 ± 29, mostly position (+93) and velocity (−23). An impulse scale error should also move the full response. A history effect confined to the early interval should move the full response relative to the late one.

The 128 common-segment histories and eight archived adjoint labels instead give the following results in 10⁻⁶, with one standard error. The old early adjoint is long minus short by seed. Matching seed labels across the FD and adjoint files did not reproduce identical nominal objectives. Gap uncertainties in the [table](../scratch/fitgate/figures/switch_prior.csv) use independent ensembles as an approximation.

| Quantity | h = .05 | .025 | .0125 | Width summary | Adjoint |
|---|---:|---:|---:|---:|---:|
| E | −116 ±126 | −168 ±206 | 194 ±421 | −111 ±108 | 75 ±29 |
| L | 2438 ±100 | 2300 ±203 | 2116 ±479 | 2396 ±81 | 2733 ±77 |
| B | 2869 ±103 | 2534 ±204 | 3112 ±451 | 2817 ±93 | 2808 ±58 |
| L−E | 2554 ±151 | 2467 ±303 | 1922 ±615 | 2507 ±123 | 2657 ±101 |
| I = B−E−L | 548 ±205 | 401 ±358 | 803 ±809 | 532 ±177 | 0 by linearity |

The descriptive summary weights widths 16:4:1 by h² inside each seed to limit noise. It estimates a finite-width average. The two halves of the seed list give I of 402 and 662. Leaving out any one seed gives 503 to 574. A 20,000-replicate seed bootstrap gives a 95% percentile interval of [187, 872] before any allowance for selecting the case. The individual widths do not establish a small-step limit. I is entirely forward. Its two signed summaries are +507 ±368 and +557 ±345. A smooth ab term alone would give opposite signs and cancel centrally. Cubic mixed terms, nonsmooth switching and noise remain possible. The strongest discrepancy is in the common part of the two pulse deficits. Allocating half of I to each pulse gives L = 2662 ±74 and E = 155 ±79. This illustrates the size and direction of the effect, but imposes additivity and cannot validate the adjoint.

![Subsonic residuals and synthetic mechanisms](../scratch/fitgate/figures/switch_prior.png)

## Three checks on the mechanism

1. A jump error F(b−a) gives exactly opposite central responses and zero I for every h, even across a discontinuity. An independent startup error G(a) also cancels in I. For a unit density half-space observed through exp(−distance/ℓ), moving a plane by δ gives a change ℓ expm1(δ/ℓ) on contraction. On expansion the covered strip adds δ if clamped or ℓ(1−exp(−δ/ℓ)) if mirrored. At h=.05, ℓ=.025, the two late slopes are .716 and .432. Twice clamp minus mirror gives the exact derivative 1 here. More generally mirror moves the same O(h) mass twice as far as clamp, so this combination cancels the leading projection displacement under smooth continuation. It cannot correct arbitrary collision or hit discontinuities.
2. A remembered distribution and a new observation can move together. The first moment of the product of two Gaussian layers of width ℓ centered at a,b, divided by their nominal overlap, is (a+b) exp(−(a−b)²/(4ℓ²))/2. At the same widths the true partials are .5 each, both pulse FDs are .184, B is 1 and I is +.632 on both sides. The independent opposite direction O along (1,−1) gives corner estimates (B+O)/2 and (B−O)/2 of .5 each. This reproduces the pattern without a derivative error. The length is illustrative.
3. Retaining a Poisson population of mean d−a in a cell of new depth d−b gives an expected negative ordered pair statistic −(d−a)²/(d−b). Then I=h²/(d²−h²) for h<d. Corner estimates can amplify this error. The flight test transports a planar thermal gas through one step with exact specular reflection. For starting distance z and thermal travel s=.059625 m, integrate P(|z+sZ|<y) for standard normal Z to obtain cell means. Sum minus mean squared over gas length in open cells. At h=.05, moving the first face from .014 to .25 m changes I from −.135 to +.041. Mirroring shifts these by +.011 and −.00035. Both recover (2,−1,1) as h shrinks. This is a collision opportunity statistic, without speed weighting, later transport or conversion to drag. Its sign cannot be transferred to disk drag.

## Independent experiment

From the repository root on the cluster run

```bash
bash examples/mesh/cluster/submit_curc.sh wallswitch wallswitchfd
```

The 16 adjoint tasks use 48 GB slices for 32 mapped flight histories with wf_weight_along. Four cumulative geometry contractions and a time-resolved volume contraction must reconstruct all eight standard terms. One backward solve gives contributions from steps [2100,2800), [2800,2900), [2900,3000), [3000,3100). This tests the temporal partition directly. It does not rerun an independently initialized short backward.

The 48 forward tasks use 24 GB slices for 384 histories. Both groups start at label 2048 with key offset 32. The FD uses h=.05 and .025 on common warmed states and keys. It checks every nominal tally against uninterrupted replay and rejects particle loss. It records counts and three 100-step reward blocks for each branch. Only the last two blocks combined compare to the adjoint. The blocks index reward time while the adjoint intervals index perturbation time. Mirroring changes only the middle expansion, leaving velocity and the initial switch alone. There is no production behavior change.

After pulling examples/mesh/results/fitgate/slow, run

```bash
export PYTHONPATH=.:scratch/fitgate
python scratch/fitgate/switch_report.py
# Reproduce the previous data and toys
python scratch/fitgate/switch_report.py --old
python scratch/fitgate/switch_layer.py
python scratch/fitgate/switch_plot.py
```

Use slow/switch.csv. Check .05 first for replication, then .025 for stability. The overlap SE accounts for the first 32 shared labels. Quadratic extrapolation assumes smooth centered differences and is exploratory.

* If I fails to replicate, revisit sampling before interpreting the original discrepancy.
* Compare mirror_shift_interaction and mirror_shift_late with I and the late gap. A large paired response implicates restart treatment. Check the extended estimates against the width trend before relying on them.
* Compare opposite with the directly binned early minus late adjoint. The corner formulas average central slopes at both signs of the other offset. Check contrast_check = L−E+O. Opposite changes the middle radius by 2h, so equal_jump also compares the .05 axis contrast to .025 opposite. Neither test imposes agreement with the adjoint.
* Persistent B or opposite discrepancies with stable widths and remap insensitivity would justify revisiting the term breakdown. Check the direct late bins against the archived short response before attributing a difference to position transport. Agreement only after choosing a favorable FD combination is insufficient.

## Local verification

Both CPU smoke paths ran with seed label 2048, 400 warm steps and a 15+15 step capture. The FD matched its uninterrupted forward-only nominal tallies and all eight cumulative adjoint terms matched the existing total contractions. The forward-only nominal objective was .01243306 and the captured objective .00991337. As in the archive, a common label does not guarantee a common trajectory between executables. The report checks the paired nominal mean difference separately. Investigate any systematic offset before attributing gaps to sensitivities. This one coarse seed only exercises the implementation.

```bash
export PYTHONPATH=.:scratch/fitgate JAX_PLATFORMS=cpu
for kind in fd adj; do
    python scratch/fitgate/slow_switch.py "$kind" --smoke --seeds 2048 2049 --out /tmp/subtest
done
python scratch/fitgate/switch_report.py --root /tmp/subtest --smoke
```
