# Successive returns on the physical drag adjoint

## Decision

Keep collision order and the production estimator unchanged. The terminal test supports correcting the outgoing spatial fit. Extending that correction to the whole drag window fails the two-standard-error screen. No NERSC job was prepared.

## What was replayed

* Two four-move hot-disk captures retain the full collision records. The first stored state supplies the incoming velocities for the remaining three moves. The replay uses actual wall impulses from the recorded velocity changes, zero terminal value, the mapped virtual collision pullback with four stages and eight partners, and the physical timing reward. Circle intersections and recorded body hits agreed on all six recoverable moves. The short objective is drag over those three moves.
* The 300-step disk dumps retain only a strip, including recorded physical adjoints, collision increments, timing values, hit Jacobians and velocities. The long replay fits the archived continuation and each reference together through the solver's weighted cubic query, restores the reference gradient, applies transport and contracts with the saved displacements. It uses analytic disk frames, slot sources, and only the available nodes. The thin-cell source blend is omitted. The slope change is independent of the common transport source by linearity. This tests the position contribution with the physical backward held fixed. A new full backward sweep cannot be recovered from these strips.
* Each analytic replay sampled every 25th step with the phase offset varied by seed. The measured recurrence used the same steps for hot and every 75th step for M25 and Kn 10. Thus 12 or 4 of 300 steps represent each history. Counts are 8 hot, 8 M25 and 4 Kn 10. There is no matching time history for the sphere or M3 here. In particular a single sphere gas snapshot cannot validate the strong polar error.

## What worked near the end

One collision opportunity before the last drag tally, compare the spatial gradient perpendicular to flight against an independent calculation over all recorded same-cell partners. That calculation differentiates the VSS angular integral at the return boundary with frozen membership and local plane, retaining the recorded attempt rate. Only the tagged particle moves in this partial derivative. This is a one-scatter diagnostic. The virtual backward also includes changes in the partner's value and substep evolution.

| Mean of two captures | Frozen derivative | Raw fit | With angular reference |
|---|---:|---:|---:|
| Radius | −.03964 | −.00266 | −.03330 |
| Mode 2 | −.01960 | −.00124 | −.01617 |
| Nose | −.02516 | −.00163 | −.02092 |
| Side | −.00556 | −.00039 | −.00475 |

The reference removed about 83% of the missing radius response for this component. These are short-window drag derivatives, separate from the R/J units below.

## Two ways to propagate the return

**Analytic model.** Estimate a local mixture of eight partner populations using 32 overlapping angular patches. Freeze the planar geometry and gas for an outgoing flight. For a first scatter after j free moves and a return k moves later, use the difference of the angular caps through k and k−1, weighted by survival on both legs. Include only j+k inside the reward window. This sums mutually exclusive first-return times. It does not model every possible intervening scatter or the partner's subsequent trajectory.

For fixed outgoing velocity the three-moment VSS approximation integrates to a quartic in inverse return time on its support. Summation by parts and five suffix sums of survival divided by powers of k reduce the double sum from quadratic to linear in window length. Each suffix table is shared across the partner classes. No integral is evaluated per collision attempt. The projected fit still needs the reference at the fit nodes and the reference derivative at the hits.

On 512 actual outgoing states, the 150-move direct and accelerated sums cost 567 and 13 microseconds per node respectively in one local CPU timing. Their relative difference was 2.3e−15. For 260 moves it was 6e−15. Exact here describes the time sum for the specified local model. The broader run also tested grouping adjacent time intervals for speed.

**Measured recurrence.** On a free outgoing path, transport the recorded collision contribution forward along the characteristic when evaluating a backward value,

    V_t(x,v) = sum from j=0 to K−1 of C_(t+j)(x+j dt v,v)
               + V_(t+K)(x+K dt v,v).

C is already a per-step increment of the full value, including the partner terms. Multiplying by a separate survival probability would count part of the loss twice. Fit C and V on one seed parity and evaluate on the other, swapping folds. The fits pool 10-step bins, use wall-relative velocity, normal distance and angular harmonics and taper at the strip edge. An observed slot that scatters or leaves the strip ends the direct identity check. Across the hot dumps 53% of hit slots could be followed for 12 uninterrupted moves. On the observed segments the RMS identity residual relative to hit value RMS was 8.4e−10.

At all hot hits, the relative RMS prediction errors for direct V, four-step and twelve-step reconstructions were .699, .693 and .696. The mean values were within 2% in each case. Good mean agreement does not verify a spatial derivative. The measured field needs a history or a separately fitted pilot and is currently an offline diagnostic.

## Screening against the pulled results

These are projections. Add the mean within-dump slope change to the existing realised-minus-FD gap and divide by the original combined standard error. The dump and band ensembles differ. The numbers are not new paired FD results. Keeping the original denominator avoids rewarding a noisy correction. The screen also checks the .1 step and separately reports sensitivity to including the correction's sampling error.

| Case, FD .05 | Radius | Mode 2 | Nose | Side |
|---|---:|---:|---:|---:|
| Hot, existing | 1.37 | −1.45 | .22 | 2.35 |
| Hot, grouped analytic | −1.18 | −2.99 | −1.99 | 2.28 |
| Hot, measured K=4 | 1.83 | −.60 | 1.29 | 2.23 |
| Hot, measured K=12 | 3.23 | .55 | 2.45 | 1.86 |
| M25, measured K=12 | −.46 | .06 | −.21 | −.73 |
| Kn 10, measured K=12 | −.44 | −.72 | −2.98 | .36 |

The analytic model over the long hot window predicts a positive mean hit continuation of about +86 in impulse-per-mass units. The saved hit mean is about −180. Before tallying starts, the saved continuation is already strongly negative. A positive wall impulse on the tagged particle alone cannot account for that signal. The measured model at K=12 predicts −172 on the sampled steps. Its hot side change is −.0109 ± .0029, accompanied by +.0437 ± .0074 radius and +.0468 ± .0054 nose. The radius remains above 3 standard errors when the correction's sampling error is included in quadrature. The mean alone would have selected the wrong fix.

## Separating the collision increments from the continuation

On the eight hot histories, the exact linear-time sum gave a radius change of −.0588 versus −.0599 with grouping. The exact projected mode 2 and side gaps remain −2.97 and +2.28 standard errors. The time discretization of the sum cannot explain the failure.

The more useful ablation holds every query and fit weight fixed on each history. Remove only the learned value at the end of the measured 12-step characteristic from the reference. The physical adjoint values still enter the residual fit. The following changes are in R/J units, with standard errors across paired histories.

| Contribution to the change | Radius | Mode 2 | Nose | Side |
|---|---:|---:|---:|---:|
| First 12 measured increments | +.0007 ± .0028 | +.0087 ± .0018 | +.0044 ± .0016 | −.0041 ± .0013 |
| Added fitted continuation | +.0430 ± .0077 | +.0492 ± .0050 | +.0423 ± .0051 | −.0068 ± .0023 |

The isolated increments leave the side at 2.17 standard errors. The fitted continuation supplies most of the adverse radius and nose change. That attribution is exact for this replay by linearity. It does not prove that the production error originates in the continuation. The regression, the taper at the strip edge, and the assumption of ballistic transport for interrupted trajectories can all affect this part. A discriminating follow-up would measure the derivative of the continuation at the end of the flight against independent, displaced outgoing queries, especially those leaving the recorded strip.

[Per-history position contributions](DIFFUSE_RETURN_SLOPES.csv) include the baseline and three variants. For retwin and retexact they are immediate return, return after a current collision, and the full time sum. For retmark they are K = 0, 4 and 12 with learned continuation. For retsource they are the first 1, 4 and 12 increments alone. Subtract the baseline within each row before combining histories.

## Reproduction

Run from the repository root with the JAX environment active. The short tests use the saved records under /tmp/own/states. The long replay reads /mnt/c/fitlab_incoming. Rebuild the native library before running the exact sum.

```bash
export PYTHONPATH=.:scratch/fitgate:scratch/flank JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
export RETURN_LIB=/tmp/return_chain_verified.so
g++ -O3 -std=c++17 -Wall -fPIC -shared scratch/flank/return_chain.cpp -o "$RETURN_LIB"
python scratch/flank/check_return_chain.py
python scratch/flank/drag_capture.py c10_hot_m2
python scratch/flank/return_replay.py
python scratch/flank/return_terminal.py
python scratch/flank/return_cost.py
python scratch/flank/return_window.py 25 c10_hot_m2 c25_diff_m2 c10_diff_kn10_m2
python scratch/flank/return_window.py 25 c10_hot_m2 --exact
python scratch/flank/return_markov.py 25 c10_hot_m2
python scratch/flank/return_markov.py 75 c25_diff_m2 c10_diff_kn10_m2
python scratch/flank/return_markov.py 25 c10_hot_m2 --sources-only
python scratch/flank/return_holdout.py
python scratch/flank/return_gate.py --csv /tmp/return_slopes.csv
```

The [full-window partner replay](DIFFUSE_WINDOW_TRANSPORT.md) extends these checks to the end of the recorded history.
