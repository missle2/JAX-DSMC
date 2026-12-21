"""Test the along-flight projection against discrete flight and saved wall hits."""

import json
import numpy as np
from diffuse_order_replay import ROOT
from wallnext_checks import stat


def flight(
    dt, incoming=2.0, velocity=(1.0, 0.5), rate=1.0, amplitude=1.0, incoming_rate=0.0, skew=0.0
):
    """Periodic arrival density 1 + skew sin(2 pi phase), outward wall translation, fixed outgoing velocity.
    A constant incoming cost rate applies until crossing. Its s-independent
    baseline drops out. Outgoing cost rate at each endpoint is A exp(-rate*x).
    """
    from jax_dsmc.shape import along_flight

    v = np.array(velocity)
    dx = (v + np.array([incoming, 0])) / incoming
    z = dt * v[0] * rate
    phase, w = np.polynomial.legendre.leggauss(32)
    phase, w = (phase + 1) / 2, w / 2

    # Sum the endpoint series including k=0, then average over phase.
    def value(s):
        return amplitude * dt * np.exp(-rate * s - phase * z) / -np.expm1(-z)

    quad = w

    def weights(s):
        return quad * (1 + skew * np.sin(2 * np.pi * (phase - s / (incoming * dt))))

    def objective(s):
        # Remap the wrapped endpoint phase. Each wrap removes one incoming sample.
        delta = s / (incoming * dt)
        wraps = delta + skew * (np.cos(2 * np.pi * delta) - 1) / (2 * np.pi)
        return weights(s) @ value(s) - incoming_rate * dt * wraps

    w = weights(0)

    h = 1e-5
    grad = np.column_stack([-rate * value(0), np.zeros(len(w))])
    jump = (amplitude - incoming_rate) / incoming
    slot = amplitude * np.exp(-phase * z)
    sources = dict(
        slot=slot,
        wall=np.full_like(slot, amplitude),
        corrected=slot * z / -np.expm1(-z),
        first=slot * (1 + z / 2),
    )
    estimates = dict(fd=(objective(h) - objective(-h)) / (2 * h), exact=w @ grad @ dx + jump)
    for key, source in sources.items():
        projected = along_flight(grad, np.broadcast_to(v, grad.shape), source)
        estimates[key] = w @ np.asarray(projected) @ dx + jump
    return estimates


def archived(case, seed):
    stem = ROOT / f"{case}_s{seed}"
    dt = json.loads(stem.with_suffix(".json").read_text())["config"]["dt"]
    with np.load(stem.with_suffix(".npz")) as a:
        x, n, v, dx, coll = [a["hit_" + k] for k in ("x", "normal", "v", "dx", "coll")]
    n, v = n[:, :2], v[:, :2]
    phase = (((x - 5 - 3 * n) * v).sum(1) / (v * v).sum(1)) / dt
    assert np.all((phase > -0.001) & (phase < 1.001))
    pos = -(dx[:2] * v).sum(2) / (v * v).sum(1) * coll / dt
    # Linear extrapolation to zero residual time. Includes conditional
    # population drift with phase, hence diagnostic only.
    slope = pos @ (phase - phase.mean()) / phase.var()
    return np.stack([pos.sum(1), -phase.mean() * slope, pos @ np.sign(0.5 - phase) * 2])


def fresh():
    from diffuse_signed import CASES, recover
    from reference_report import rows
    from signed_order import estimates
    from wallnext_checks import root, fit, dirs

    for name, (gate, _) in CASES.items():
        records = sorted(
            rows(
                root / "signed_adj" / "matched_plane",
                f"reference_{gate}_slopes_*_mapped_flight_s*.jsonl",
                False,
            ),
            key=lambda r: r["seed"],
        )
        if not records:
            continue
        a = estimates(records)
        fd = recover(name)[:, :, 1, 0]

        def terms(key, term):
            return np.array([[r["controls"][c]["terms"][key][term] for c in dirs] for r in records])

        source = terms(fit + "_wall", "pathwise_x") - terms(fit, "pathwise_x")
        order = (
            terms(fit, "order") - terms(fit, "order_alt") + a["raw"][:, :2] - a["direct1"][:, :2]
        )
        print(gate, len(records))
        for label, shift in [
            ("slot", 0),
            ("position only", source),
            ("order only", order),
            ("both", order + source),
        ]:
            x = a["direct1"][:, :2] + shift
            gap = x.mean(0) - fd.mean(0)
            se = np.sqrt(x.var(0, ddof=1) / len(x) + fd.var(0, ddof=1) / len(fd))
            print(label, gap, se)
        print("paired source + order shifts", *map(stat, (source + order).T))


if __name__ == "__main__":
    for dt in (0.4, 0.2, 0.1, 0.05):
        print(dt, {k: round(v, 7) for k, v in flight(dt).items()})
    fresh()
    for case in ("c10_hot_m2_h600", "c10_spec_h1000", "c25_diff_m2_h600", "c10_spec_M3_kn02"):
        print(case, flush=True)
        a = np.array([archived(case, i) for i in range(8)])
        for k in range(3):
            print(k, *map(stat, a[:, k].T))
