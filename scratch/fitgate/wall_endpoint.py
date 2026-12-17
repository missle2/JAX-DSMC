"""Ablate only the split direction on the M10 disk, retaining hit-based node selection."""

import argparse
from pathlib import Path
from unittest.mock import patch

import hitbins_adj as bins
import jax.numpy as jnp
import reference_gate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate", choices=("c10_spec", "c10_diff"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    original = bins.wall_split

    def endpoint(gx, v, normal, lam_timing):
        # The existing diagnostic wrapper stashes exactly this fit's end positions.
        _, x, _, _, _ = bins.STATE["stash"]
        p = x - jnp.asarray(bins.HB.CENTRE)
        n = p / jnp.maximum(jnp.linalg.norm(p, axis=1, keepdims=True), 1e-30)
        use = (
            jnp.any(normal != 0, axis=1)
            & (jnp.sum(v * normal, axis=1) > 0)
            & (jnp.sum(v[:, :2] * n, axis=1) > 0)
        )
        direction = jnp.where(use[:, None], jnp.pad(n, ((0, 0), (0, 1))), normal)
        return original(gx, v, direction, lam_timing)

    argv = [
        "reference_gate.py",
        "--gate",
        args.gate,
        "--seeds",
        "0",
        "1",
        "--smoke",
        "--mixed",
        "--wall-bins",
        "--modes",
        "mapped_flight",
        "--out",
        str(args.out / "endpoint"),
    ]
    with patch.object(bins, "wall_split", endpoint), patch("sys.argv", argv):
        reference_gate.main()


if __name__ == "__main__":
    main()
