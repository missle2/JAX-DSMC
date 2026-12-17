# Wallref and wallrate, 17 December 2026

The local snapshot contains 128/128 M25 FD seeds and 255/272 planned adjoint seed–mode rows. All 16 wallrate logs and 14/16 wallref logs end in done. The long case has only seed 0 and half dt has seeds 0–1 plus legacy, edges and flight for seed 2. Check for newer files before resuming. No stuck counts in the 255 rows. The reporter checked shared nominal objectives on M25. Historical hm objectives disagree for every overlapping M3 and M0.32 ID, so exclude those historical adjoint contrasts. Their switched FD comparisons remain provisional. There is no matched half-dt FD.

Run from the repository root with NumPy installed.

```sh
python scratch/fitgate/reference_report.py --out examples/mesh/results/fitgate/matched > /tmp/wallref.csv
python scratch/fitgate/wallref_checks.py
```

## Whole shape

All rows use mapped_flight and 300 steps. Guarded means wf_guarded with the impact direction and own increment. The comparator cubicv is cellwf_split_pool_plane on the same backward. Specular splits use joint wall order. Diffuse uses fitted order. Gaps are guarded minus switched FD with one seed standard error, pairing common IDs and including the independent remainder. The last two diffuse comparisons in the next section explore alternatives. None of these intervals account for estimator selection or finite-step bias.

| Case | Direction | Adj/FD seeds | h | FD | cubicv | Guarded | Gap ± SE |
|---|---|---:|---:|---:|---:|---:|---:|
| M10 spec | radius | 8/128 | .05 | .53593 | .53927 | .53766 | +.00172 ± .00573 |
| M10 spec | cos 2θ | 8/128 | .05 | −.89657 | −.87388 | −.89532 | +.00124 ± .00580 |
| M10 spec | nose | 8/32 | .10 | −.27982 | −.25995 | −.28009 | −.00027 ± .00605 |
| M10 spec | side | 8/32 | .10 | .61001 | .61390 | .61520 | +.00519 ± .00568 |
| M25 spec | radius | 16/128 | .05 | 3.76894 | 3.81898 | 3.85634 | +.08740 ± .02550 |
| M25 spec | cos 2θ | 16/128 | .05 | −6.57213 | −6.25154 | −6.37506 | +.19707 ± .03349 |
| M10 diffuse | radius | 16/128 | .05 | .47812 | .44415 | .42904 | −.04908 ± .02331 |
| M10 diffuse | cos 2θ | 16/128 | .05 | −.55064 | −.51245 | −.53743 | +.01321 ± .01848 |
| M3 Kn .2 | radius | 8/128 | .05 | .08491 | .08559 | .07818 | −.00673 ± .00235 |
| M0.32 | radius | 8/128 | .05 | .002438 | .00292 | .002785 | +.000347 ± .000121 |

M10 specular also agrees at .1 and at .025 where available. At M25 the .1 gaps are +.07573 ± .01977 and +.17696 ± .02251. Extrapolating each paired FD seed assuming leading quadratic dependence gives gaps +.0913 ± .0330 and +.2038 ± .0426. Leading linear dependence gives +.0991 ± .0500 and +.2172 ± .0628. Two steps cannot establish an asymptotic law. Neither model moves the central estimates toward the adjoint. Every recorded M25 cos 2θ total at .05 is at least 3.4 SE too positive.

## Which changes matter?

* At M25 the guarded cos 2θ change is −.12352 ± .00555, from position −.06711 and velocity −.05641. The corresponding radius shift is +.03735 ± .00341, worsening agreement. Changing the guarded backward from legacy to mapped flight shifts cos 2θ by just +.00170 ± .00784. The change in the cubic benefit between those backwards is −.00204 ± .00363. At M10 specular that interaction is −.00019 ± .00088. The main improvement comes from the wall polynomial. The additional slope guard changes M25 cos 2θ by −.00245 and switching to endpoint direction by −.00032.
* At M10 diffuse the lab along-flight estimator on mapped flight gives .47479 and −.56447, with gaps −.00332 ± .01547 and −.01383 ± .01329. Both agree at .1 too. Sine RMS is .0282 versus .0536 for guarded. The only differing term here is pathwise position. At fixed guarded endpoint slopes, changing from own to wall collision source shifts radius and cos 2θ by +.04688 ± .00847 and +.04417 ± .00757. The resulting .47704 and −.49250 fix radius while leaving cos 2θ 2.9 SE high. A post hoc substitution of wall order for fitted order on that same wall-source fit gives .49902 and −.55717. Validate on independent seeds before choosing among these combinations. The along-flight result already agrees within 2 SE on base, so this does not demonstrate a unique benefit from flight.
* The sine mean remains consistent with zero on the three main guarded cases. Guarded sine RMS versus cubicv is .0134 versus .0110 at M10 specular and .0780 versus .0885 at M25. Accuracy on the mean does not imply universally reduced variance.

## M25 volume and collision checks

Fixed wall, bulk step .05 and thin-cell step .01. Gaps include uncertainty from both sides.

| Direction | Part | Mapped flight | FD | Gap ± SE |
|---|---|---:|---:|---:|
| radius | bulk | −.3063 | −.2868 | −.0195 ± .0287 |
| radius | sliver | −.0686 | −.2723 | +.2037 ± .1315 |
| radius | total | −.3749 | −.5591 | +.1842 ± .1374 |
| cos 2θ | bulk | −.1518 | −.1162 | −.0356 ± .0261 |
| cos 2θ | sliver | −.0670 | −.1579 | +.0909 ± .1337 |
| cos 2θ | total | −.2188 | −.2741 | +.0553 ± .1387 |

Halving both steps gives total gaps +.1205 ± .2491 and +.3292 ± .2622. Subtracting each seed's coarse rate FD from its .1 shape FD leaves non-volume gaps −.1085 ± .1381 and +.1217 ± .1396. The data cannot allocate the whole-shape discrepancy between the volume term and the remaining terms. The fixed-wall rate experiment also cannot isolate every effect of the collision backward on wall sensitivities.

Mapped flight moves the M25 cos 2θ volume contribution by −.01664 ± .00055 versus legacy while the guarded total moves by +.00170. Other terms offset the change. Reconstructing the flight wall source consistently decreases mean absolute wall–own disagreement by .02476 ± .00126 on radius and .02638 ± .00134 on cos 2θ. Improved internal consistency coexists with substantial FD error.

Prioritize a direct matched M25 wall sensitivity check that holds collision volumes fixed wherever geometrically valid, or a lower variance thin-cell rate check. Retain the M10 specular nose and cos 2θ tests as regression controls. Keep the diffuse along-flight comparison and the M3 cubicv comparison when testing alternatives.
