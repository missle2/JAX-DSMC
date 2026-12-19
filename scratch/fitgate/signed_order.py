"""Reduce an order replay to five integrated shifts, with a raw projection check."""

import numpy as np

CONTROLS = ("radius", "mode2", "mode2s", "bump_nose", "bump_side")


def summarize(n, part, truth):
    x, t = n[:, :2].T
    basis = np.stack([np.ones(len(n)), x * x - t * t, 2 * x * t, np.maximum(-x, 0) ** 4, t**4])
    # Columns are raw, direct1 and kinetic2. Both sides use the same rule.
    values = basis @ (part[:, 1] - part[:, 0])
    residual = values[:, 0] - truth
    return dict(
        hits=len(n),
        projection_error=dict(zip(CONTROLS, residual.tolist(), strict=True)),
        shifts={
            name: dict(zip(CONTROLS, (values[:, i] - values[:, 0]).tolist(), strict=True))
            for i, name in enumerate(("direct1", "kinetic2"), 1)
        },
    )


def estimates(records):
    from reference_report import totals  # noqa: PLC0415
    from wallnext_checks import fit  # noqa: PLC0415

    raw = np.array([[totals(r, c)[fit] for c in CONTROLS] for r in records])
    values = {"raw": raw}
    if records[0]["diffuse"]:
        for k in ("direct1", "kinetic2"):
            values[k] = raw + np.array(
                [[r["order_summary"]["shifts"][k][c] for c in CONTROLS] for r in records]
            )
    return values


def study_replay(g, fd):
    """Prefer a separate fresh ensemble. Keep true seed labels for paired resampling."""
    from diffuse_signed import replay  # noqa: PLC0415
    from reference_report import rows  # noqa: PLC0415
    from wallnext_checks import root  # noqa: PLC0415

    folder = root / "signed_adj" / "matched_plane"
    records = sorted(
        rows(folder, f"reference_{g}_slopes_*_mapped_flight_s*.jsonl", False),
        key=lambda r: r["seed"],
    )
    if not records:
        print(g, "using pilot adjoints, no signed study adjoints present")
        hist = replay(g)
        return list(range(len(hist["raw"]))), hist
    if len(records) < 2:
        raise ValueError(f"{g} needs at least two fresh adjoints")
    ids = [r["seed"] for r in records]
    assert len(set(ids)) == len(ids)
    by_id = {r["seed"]: r for r in fd}
    matches = []
    for r in records:
        assert r["gate"] == g and r["mode"] == "mapped_flight" and r["stuck"] == 0
        if r["seed"] in by_id:
            b = by_id[r["seed"]]
            assert (r["steps"], r["seed_start"]) == (b["steps"], b["seed_start"])
            matches.append(np.isclose(r["objective"], b["objective"], rtol=1e-10, atol=1e-12))
    print(
        g, len(ids), "fresh adjoints, matching nominal objectives", sum(matches), "of", len(matches)
    )
    if records[0]["diffuse"]:
        residual = max(
            abs(v) for r in records for v in r["order_summary"]["projection_error"].values()
        )
        print("max absolute disk projection residual", residual)
        if residual > 1e-5:
            raise ValueError("check disk projection before interpreting guard shifts")
    return ids, estimates(records)
