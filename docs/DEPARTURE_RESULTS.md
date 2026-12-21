# Diffuse position source results

See the [latest results and follow-up](WALLTRACE_LEVEL_RESULTS.md) and [signed objective plots](../scratch/fitgate/figures/signed_values.pdf).

[Four-page update](../scratch/fitgate/figures/departure.pdf) · [All signed figures](../scratch/fitgate/figures/signed_study.pdf) · [Comparison data](../scratch/fitgate/figures/departure_comparison.csv) · [Original design](DIFFUSE_DEPARTURE.md)

Keep the slot source in the [comparison profile](ADJOINT_PROFILE.md). Reject both endpoint differences. Retain gated replacement as a candidate for hot M10. There is no single validated diffuse change yet.

All 96 new adjoints and 320 new double-sided FD histories are present. No stuck events were reported by the adjoints. The following values compare the same new backward histories, with direct1 applied to all estimates, against all available central FDs at h = .05 m. Uncertainties are one standard error of the difference including overlap by seed. Nominal objectives matched on 0/64 M3 and 21/32 hot M10 shared labels, so a shared label does not imply identical trajectories. Sine and side have only the earlier FDs.

| Condition and direction | FD | Slot | Gated replacement | Replacement minus FD |
|---|---:|---:|---:|---:|
| M3 radius | .09967 | .08453 | .08809 | −.01158 ± .00286 |
| M3 cosine | −.11194 | −.12509 | −.12724 | −.01530 ± .00238 |
| M3 nose | −.01934 | −.03097 | −.03027 | −.01093 ± .00240 |
| M3 side | .09284 | .09493 | .09777 | +.00493 ± .00160 |
| Hot M10 radius | .48505 | .46798 | .47470 | −.01035 ± .00648 |

At M3 the independent new FD cohort alone gives replacement gaps of −.01122, −.01492 and −.00985 on radius, cosine and nose. At .025 m they are −.00964, −.01620 and −.01363. The pooled FD means move by at most .00101 on halving the step, each change with about .002 SE. Narrower steps are a low priority. The replacement shifts nose by only +.00070 and side by +.00285. Cosine moves the wrong way. This is evidence against a correction restricted to cell crossings.

All five hot M10 replacement gaps are within 1.6 SE at .05. Radius gives +.00235 ± .00935 at .025. The FD itself moves by −.01270 ± .00930. The pooled baseline still misses .05 radius by −.02079 ± .00526. The new result is encouraging but cannot establish equivalence or show that the two conditions share one cause.

## What failed and what to test

Let S denote the identity slot increment, W the virtual wall source in the impact cell, E the virtual endpoint source and g the thermal gate on crossings. At M3, adding g(W−E) changes radius by −.09698 ± .00129, while adding g(W−S) gives +.00356 ± .00121. Subtracting the shifts isolates +.10054 from g(E−S). Thus E is a poor proxy for S even under the same gate. The ungated difference moves radius by −.11201. Neither contrast is usable. The older unconditional wall source overcorrected M25, so its favorable nose shift alone cannot justify adopting it.

Run the next test from the repository root.

```bash
bash examples/mesh/cluster/submit_curc.sh walltrace
```

This uses 24 jobs on 48 GB, four fresh adjoint labels per job within the existing FD ensemble. Pull examples/mesh/results/fitgate/trace_source and retain departure and matched. Reproduce the analyses with

```bash
export PYTHONPATH=.:scratch/fitgate OPENBLAS_NUM_THREADS=1
python scratch/fitgate/departure_report.py
python scratch/fitgate/departure_figures.py
python scratch/fitgate/departure_report.py --trace-source
```

The primary test, trace_local, uses the same gated replacement on single hits including particles staying in the impact cell. Trace_stay restricts it to stayers. Their difference estimates the earlier crossing correction on these fresh histories. Trace_arrival changes only which cell supplies the wall source on crossings. The tests retain the fit, thermal gate, order and other terms. Require improved radius, nose and cosine at both widths without a new side or sine discrepancy. Check both cases before selecting a change. These probes assume square 2D cells. Generalization to other geometries remains open.

A reduced M3 GPU smoke run on label 1088 completed the full four-way replay and passed the comparison reader. The stayer-only shift was +.01787 on radius, +.01705 on cosine, +.01705 on nose and +.000008 on side. This illustrates that the missing subset can generate a nose-localized correction. The reduced flow has very different nominal sensitivities. One smoke history cannot predict the production shift or establish that the correction is unbiased.
