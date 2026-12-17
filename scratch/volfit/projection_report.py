"""Summarize paired changes by seed from projection.py JSONL."""

import json
import sys
from collections import defaultdict
import numpy as np


def report(filename):
    cases = defaultdict(list)
    with open(filename) as f:
        for line in f:
            row = json.loads(line)
            cases[row["case"]].append(row)
    for case, rows in cases.items():

        def get(key):
            return np.array([r[key] for r in rows])

        def se(a):
            return a.std(axis=0, ddof=1) / np.sqrt(len(a))

        print(case, len(rows), get("n").sum(), "pairs")
        for key in ["test_rmse", "test_p99", "p999", "maximum", "move_p999", "move_max"]:
            x = get(key)
            ratio = x[:, 1:] / x[:, :1]
            print(key, ratio.mean(0), "SE", se(ratio), "worst", ratio.max(0))
        print("four relative RMS change", (get("change") / get("rms")[:, :1]).mean(0))
        print("jump absolute RMS change", get("jump_change").max(0))
        for key in ["C", "normal", "nose", "shoulder", "mode2"]:
            if key not in rows[0]:
                continue
            x = get(key)
            delta = x[:, 3] - x[:, 0]
            print(key, x.mean(0), "protected-base %.7g ± %.7g" % (delta.mean(), se(delta)))


if __name__ == "__main__":
    np.set_printoptions(precision=5)
    report(sys.argv[1])
