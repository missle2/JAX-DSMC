"""Compare gradient errors in drag units to the noise of one forward evaluation."""

import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from examples.mesh.cluster.scale_cases import CASES, N_ADJ, N_FD, STEPS
from reference_report import rows, totals

ROOT = Path("examples/mesh/results/fitgate")
FIT = "wf_weight_along"
CONTROLS = tuple(STEPS)
SUFFIX = ("", "_m2", "_bn", "_bs")


def read_case(root, name, position=None):
    case = CASES[name]
    path = root / "scale" / name
    if case.archived:
        g = "c10_spec" + ("_h1000" if case.horizon == 1000 else "")
        src = rows(
            root / "matched_plane", f"reference_{g}_slopes_audit_mapped_flight_s*.jsonl", False
        )
    else:
        src = rows(path / "matched_plane", "reference_c10_spec_mapped_flight_s*.jsonl", False)
    a = {}
    f = defaultdict(dict)

    def validate(r, fd):
        assert r["scale_case"] == name and r["settings"] == case.overrides()
        assert r["seed_start"] == (10032 if fd else 1032)

    for r in src:
        if not case.archived:
            validate(r, False)
        assert r["stuck"] == 0 and r["mode"] == "mapped_flight" and not r["diffuse"]
        key = r["seed"] + (32 if case.archived else 1032)
        assert key not in a
        if position is not None:
            position[key] = [r["controls"][c]["terms"][FIT]["pathwise_x"] for c in CONTROLS]
        a[key] = [totals(r, c)[FIT] for c in CONTROLS]
    if case.archived:
        for c, suffix in zip(CONTROLS, SUFFIX, strict=True):
            for h in (0.05, 0.1) if not suffix.startswith("_b") else (0.1,):
                tag = suffix + ("_h0.05" if h == 0.05 else "")
                for r in rows(root, f"splitsw_c10_spec{tag}_s[0-9]*.jsonl", False):
                    assert r["parameter"] == c and r["h"] == h
                    key = r["seed"] + 32
                    assert key not in f[c, h]
                    pair = r[f"j_L{case.horizon}"]
                    np.testing.assert_allclose(
                        (pair[0] - pair[1]) / (2 * h), r[f"fd_L{case.horizon}"]
                    )
                    f[c, h][key] = pair
    for r in rows(path / "matched", "reffd_c10_spec_shape_s*.jsonl", False):
        validate(r, True)
        key = r["seed"] + 10032
        for c, widths in case.fd_steps.items():
            for h in widths:
                assert key not in f[c, h]
                pair = r["endpoints"][f"{c}_{h}"]
                np.testing.assert_allclose((pair[0] - pair[1]) / (2 * h), r["fd"][f"{c}_{h}"])
                f[c, h][key] = [*pair, r["objective"]]
    return a, f


def bootstrap(groups, reps):
    # Preserve every same-key pairing, including partial overlap between archive
    # arms. Draw separately within each stratum of identical data availability.
    strata = defaultdict(list)
    for key in sorted(set().union(*groups)):
        strata[tuple(i for i, g in enumerate(groups) if key in g)].append(key)
    order = [[] for g in groups]
    for membership, keys in sorted(strata.items()):
        rng = np.random.default_rng([7392, *keys])
        draw = rng.choice(keys, (reps, len(keys)))
        for i in membership:
            order[i].append(np.vstack([keys, draw]))
    for g, chunks in zip(groups, order, strict=True):
        ids = np.concatenate(chunks, axis=1)
        k = sorted(g)
        yield np.array([g[i] for i in k])[np.searchsorted(k, ids)]


def direction(a, f):
    mag = np.linalg.norm(f, axis=-1)
    scale = np.linalg.norm(a, axis=-1) / mag
    cosine = (a * f).sum(-1) / (scale * mag**2)
    relative = np.linalg.norm(a - f, axis=-1) / mag
    return cosine, scale, relative


def metrics(adj, endpoints, h, step):
    fd = (endpoints[:, :, 0] - endpoints[:, :, 1]) / (2 * h)
    sigma = np.sqrt(endpoints[:, :, :2].var(1, ddof=1).mean(-1))
    if np.any(sigma[0] <= 0):
        raise ValueError("zero endpoint variance")
    bias = adj.mean(1) - fd.mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = step * bias / sigma
        single = step * np.sqrt(bias**2 + adj.var(1, ddof=1)) / sigma
    return fd.mean(1), sigma, bias, ratio, single


def bound(r):
    peak = np.abs(r[0]).max()
    return peak, peak + np.quantile(np.max(abs(r[1:] - r[0]), axis=1), 0.95)


def report(name, a, f, reps=5000, step=0.05, family=None, signed=None):
    print(f"\n{name} adj {len(a)}/{N_ADJ}", end=" ")
    if len(a) < 2:
        print("waiting")
        return {}
    keys = [(c, h) for h in (0.05, 0.1) for c in CONTROLS if len(f.get((c, h), {})) >= 2]
    if not keys:
        print("waiting for FD")
        return {}
    boot = bootstrap([a] + [f[k] for k in keys], reps)
    aa = next(boot)
    estimates = {}
    gaps = {}
    residuals = []
    ratios = {}
    print("adj, FD, gap ± bootstrap SE, endpoint SD, |step*gap|/SD, one-seed RMS/SD")
    for (c, h), pairs in zip(keys, boot, strict=True):
        values = aa[:, :, CONTROLS.index(c)]
        fd, sd, gap, ratio, rms = metrics(values, pairs, h, step)
        estimates[c, h] = fd
        gaps[c, h] = gap
        ratios[c, h] = ratio
        print(
            f"  {c:10} {h:.2f} n={pairs.shape[1]:3} {values[0].mean():+.5f} {fd[0]:+.5f} {gap[0]:+.5f} ± {gap[1:].std():.5f} {sd[0]:.5f} {abs(ratio[0]):.3f} {rms[0]:.3f}"
        )
        if pairs.shape[-1] == 3 and h == step:
            error = values.mean(1)[:, None] * np.array([h, -h]) - (
                pairs[:, :, :2] - pairs[:, :, 2:]
            ).mean(1)
            residuals.append(error / sd[:, None])
            print(
                "    signed Taylor errors (+,-) / SD",
                np.round(error[0] / sd[0], 3),
                "±",
                np.round(error[1:].std(0) / sd[0], 3),
            )
    for h in (0.05, 0.1):
        controls = [c for c in CONTROLS if (c, h) in estimates]
        if len(controls) < 2:
            continue
        ref = np.stack([estimates[c, h] for c in controls], 1)
        g = aa.mean(1)[:, [CONTROLS.index(c) for c in controls]]
        cos, scale, rel = direction(g, ref)
        print(
            f"  h={h} {len(controls)} controls: cos={cos[0]:.7f} norm ratio={scale[0]:.5f} relative error={rel[0]:.3%}"
        )
        print(
            f"    bootstrap p05 cosine {np.quantile(cos[1:], 0.05):.6f}, p95 relative error {np.quantile(rel[1:], 0.95):.3%}"
        )
        if h == 0.05:
            r = np.stack([ratios[c, h] for c in controls], 1)
            peak, upper = bound(r)
            complete = (
                len(a) == N_ADJ
                and len(controls) == 4
                and all(len(f[c, h]) >= N_FD for c in controls)
            )
            if family is not None and complete and not CASES[name].archived:
                family.append(r)
                if signed is not None and len(residuals) == len(CONTROLS):
                    signed.append(np.column_stack(residuals))
            status = "partial" if not complete else ("below noise" if upper < 1 else "unresolved")
            print(f"  max ratio {peak:.3f}, simultaneous bootstrap upper {upper:.3f} ({status})")
    for c in CONTROLS:
        if (c, 0.05) in estimates and (c, 0.1) in estimates:
            delta = estimates[c, 0.05] - estimates[c, 0.1]
            print(f"  {c} FD(.05)-FD(.1) {delta[0]:+.5f} ± {delta[1:].std():.5f}")
    return gaps


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--step", type=float, default=0.05)
    args = p.parse_args()
    if args.step <= 0:
        p.error("step must be positive")
    family = []
    signed = []
    cases, components = {}, {}
    for name in CASES:
        position = {}
        a, f = read_case(args.root, name, position)
        cases[name] = report(name, a, f, step=args.step, family=family, signed=signed)
        if len(a) == N_ADJ:
            components[name] = {k: np.column_stack((position[k], a[k])) for k in a}
    if len(family) == sum(not case.archived for case in CASES.values()):
        peak, upper = bound(np.column_stack(family))
        print(f"All new cases, max ratio {peak:.3f}, simultaneous upper {upper:.3f}")
        if len(signed) == len(family):
            peak, upper = bound(np.column_stack(signed))
            print(f"All new cases, one-sided max {peak:.3f}, simultaneous upper {upper:.3f}")
    for low, high in [
        ("s_sparse", "s_base"),
        ("s_base", "s_dense"),
        ("s_sparse", "s_grid"),
        ("s_dense", "s_grid"),
        ("s_twicedt", "s_base"),
        ("s_base", "s_halfdt"),
        ("l_thin", "l_sparse"),
        ("l_sparse", "l_base"),
        ("l_thin", "l_grid"),
        ("l_base", "l_grid"),
        ("l_sparse", "l_halfdt"),
    ]:
        for c in CONTROLS:
            k = (c, 0.05)
            if k in cases[low] and k in cases[high]:
                delta = cases[high][k] - cases[low][k]
                print(
                    f"{high} minus {low} {c} change in signed gap {delta[0]:+.5f} ± {delta[1:].std():.5f}"
                )

        if ("mode2", 0.1) in cases[high] and ("mode2", 0.1) in cases[low]:
            delta = cases[high]["mode2", 0.1] - cases[low]["mode2", 0.1]
            print(
                f"{high} minus {low} mode2 h=.10 gap change {delta[0]:+.5f} ± {delta[1:].std():.5f}"
            )
        if high.endswith("_grid") and high in components and low in components:
            x, y = bootstrap([components[high], components[low]], 5000)
            change = (x - y).mean(1)
            for i, c in enumerate(CONTROLS):
                pos, total = change[:, i].T
                print(
                    f"{high} minus {low} {c} pathwise_x {pos[0]:+.5f} ± {pos[1:].std():.5f}, total adjoint {total[0]:+.5f} ± {total[1:].std():.5f}"
                )
