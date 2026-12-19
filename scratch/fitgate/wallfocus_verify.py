"""Measure the early component JVPs against archived disk derivatives."""

import json
import jax.numpy as jnp
import numpy as np
from wallfocus_fd import shifted, turned
from diffuse_order_replay import ROOT


for g, c in [("c10_spec", "mode2"), ("c03_spec_m2", "radius")]:
    p = ROOT / f"{g}_s0"
    m = json.loads(p.with_suffix(".json").read_text())
    with np.load(p.with_suffix(".npz")) as z:
        i = m["controls"].index(c)
        x, v, b = [jnp.asarray(z[k]) for k in ("hit_x", "hit_v_pre", "hit_v")]
        dx, dv = z["hit_dx"][i], z["hit_dv"][i]
    hit = jnp.ones(len(x), bool)
    print(g, c, len(x))
    for h in (1.0e-7, 0.00625, 0.0125):
        for trial, true in [
            (lambda e: shifted(x, v, b, hit, m["dt"], e, c), dx),
            (lambda e: turned(v, b, hit, e, c), dv),
        ]:
            delta = np.asarray((trial(h) - trial(-h)) / (2 * h))
            print(h, true.shape[1], np.linalg.norm(delta - true) / np.linalg.norm(true))
