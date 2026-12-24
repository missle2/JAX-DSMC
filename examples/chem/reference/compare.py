"""Pass criteria of the chemistry plan: compare a result with a reference table.

    from compare import compare, format_report
    rows = compare(jax_results, reference, kinds={"drag": "drag"})

``jax_results`` and ``reference`` map a quantity to ``{"mean": ..., "sem": ...}`` or to an array
of samples with one row per seed.  Both may be scalars or profiles.

Forward vs SPARTA: means agree within 2 combined standard errors, and each standard error is at
most 1 % (rates, drag) or 2 % (heat flux); a larger one is ``inconclusive``, not a pass.
Forward vs Bird: pass the quoted relative error as ``rel_error``; it is added in quadrature.
"""

from __future__ import annotations

import json

import numpy as np

SEM_LIMIT = {"rate": 0.01, "drag": 0.01, "heat_flux": 0.02}
N_SIGMA = 2.0
# With few seeds and many entries some fall outside 2 standard errors by chance (8 seeds: 8 %).
PROFILE_FRACTION = 0.90


def summarise(value):
    """(mean, sem) as arrays from a ``{"mean", "sem"}`` dict or an array of per-seed samples."""
    if isinstance(value, dict):
        sem = value.get("sem", 0.0)
        return np.asarray(value["mean"], dtype=float), np.asarray(sem, dtype=float)
    x = np.asarray(value, dtype=float)
    if x.ndim == 0 or x.shape[0] < 2:
        raise ValueError("samples need at least two seeds along the first axis")
    return x.mean(axis=0), x.std(axis=0, ddof=1) / np.sqrt(x.shape[0])


def compare_one(result, reference, kind="rate", rel_error=0.0):
    """Verdict for one quantity: ``pass``, ``fail`` or ``inconclusive``, with the numbers used.

    A scalar passes within 2 combined standard errors.  A profile passes when at least 90 % of
    its entries do.  A profile's standard error is judged against the largest reference value,
    since a relative error means nothing where the profile crosses zero.
    """
    mean, sem = summarise(result)
    ref, ref_sem = summarise(reference)
    if mean.shape != ref.shape:
        raise ValueError(f"shapes differ: {mean.shape} and {ref.shape}")
    scale = float(np.max(np.abs(ref)))
    combined = np.sqrt(sem**2 + ref_sem**2 + (rel_error * ref) ** 2)
    diff = mean - ref
    within = np.abs(diff) <= N_SIGMA * combined
    fraction = float(np.mean(within))
    worst_sem = float(np.max([np.sqrt(np.mean(sem**2)), np.sqrt(np.mean(ref_sem**2))]))
    rel_sem = worst_sem / scale if scale > 0.0 else np.inf
    agrees = bool(np.all(within)) if ref.ndim == 0 else fraction >= PROFILE_FRACTION
    if not agrees:
        verdict = "fail"
    elif rel_sem > SEM_LIMIT[kind]:
        verdict = "inconclusive"
    else:
        verdict = "pass"
    if ref.ndim == 0:
        sigmas = float(diff / combined) if combined > 0 else 0.0 if diff == 0 else np.inf
    else:
        ok = combined > 0
        sigmas = float(np.sqrt(np.mean((diff[ok] / combined[ok]) ** 2))) if ok.any() else 0.0
    return {
        "verdict": verdict,
        "kind": kind,
        "relative_difference": float(np.max(np.abs(diff))) / scale if scale > 0.0 else 0.0,
        "sigmas": sigmas,
        "relative_sem": rel_sem,
        "fraction_within": fraction,
    }


def compare(results, reference, kinds=None, rel_errors=None):
    """Apply ``compare_one`` to every quantity of ``reference``; a missing result is ``missing``."""
    kinds = kinds or {}
    rel_errors = rel_errors or {}
    out = {}
    for name, ref in reference.items():
        if name not in results:
            out[name] = {"verdict": "missing"}
            continue
        out[name] = compare_one(
            results[name], ref, kinds.get(name, "rate"), rel_errors.get(name, 0.0)
        )
    return out


def load_table(path, section="derived"):
    """One section (``derived``, ``stats``, ``grid``, ``surf``, ``gas_tally``) of a results file."""
    with open(path) as fh:
        return json.load(fh)[section]


def format_report(rows):
    """Text table of the output of ``compare``."""
    lines = [f"{'quantity':<40}{'verdict':<14}{'rel diff':>10}{'sigmas':>9}{'rel sem':>10}"]
    for name, r in rows.items():
        if r["verdict"] == "missing":
            lines.append(f"{name:<40}missing")
            continue
        lines.append(
            f"{name:<40}{r['verdict']:<14}{r['relative_difference']:>10.4f}"
            f"{r['sigmas']:>9.2f}{r['relative_sem']:>10.4f}"
        )
    return "\n".join(lines)
