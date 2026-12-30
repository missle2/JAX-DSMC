"""Score only observed same-cell changes. Some fast flights leave within eight steps."""

from spec_return import ROOT
from nose_flights import check
import sys
import numpy as np

for gate in sys.argv[1:]:
    data = np.array(
        [
            check(p, gate, i, specular=True)
            for i, p in enumerate(sorted(ROOT.glob(gate + "_s*.npz")))
        ]
    )
    np.save(f"/tmp/flight_spec_{gate}.npy", data)
    same = data[:, ::2]
    print(gate, "same cell counts", same[:, :, 0].sum(0))
    print(np.mean(same[:, :, 4:], 0), flush=True)
