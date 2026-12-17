"""Audit Fitgate's binned mixed replay. Pass reference_gate --mixed --wall-bins JSONL files."""

import json
from pathlib import Path
import sys
import numpy as np

from reference_report import FITS, MIXED, totals


def check(row):
    print(row["gate"], row["mode"], "seed", row["seed"])
    record = row["diagnostics"]["matched"]
    names = (*FITS, MIXED)
    prod, own, wall, mixed = [np.asarray(record["bins"][name]) for name in names]
    for table in (prod, own, wall, mixed):
        np.testing.assert_array_equal(table[:, 0], own[:, 0])
        np.testing.assert_allclose(table[:8].sum(0), table[-1], atol=1e-10)
        np.testing.assert_allclose(table[8:10].sum(0), table[-1], atol=1e-10)
    # The two ways of sampling c share the same fitted slope. Changing the
    # basis alone leaves the timing + collision contribution invariant.
    np.testing.assert_allclose(own[:, 3], wall[:, 3], atol=1e-10)
    np.testing.assert_allclose(own[:, 1] - own[:, 2], wall[:, 1] - wall[:, 2], atol=1e-10)
    np.testing.assert_allclose(own[:, 2], mixed[:, 2], atol=1e-10)
    print("bin count prod own wall mixed shared_T mixed-own wall-own")
    for i, b in enumerate(record["rows"]):
        print(
            b,
            int(own[i, 0]),
            *(
                f"{q:+.6f}"
                for q in (
                    prod[i, 1],
                    own[i, 1],
                    wall[i, 1],
                    mixed[i, 1],
                    own[i, 2],
                    mixed[i, 1] - own[i, 1],
                    wall[i, 1] - own[i, 1],
                )
            ),
        )
    for control in ("radius", "mode2", "mode2s"):
        t = totals(row, control)
        print(control, *(f"{t[name]:+.6f}" for name in names))


if __name__ == "__main__":
    for path in sys.argv[1:]:
        for line in Path(path).read_text().splitlines():
            check(json.loads(line))
