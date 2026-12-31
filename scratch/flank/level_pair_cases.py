"""Perlmutter comparison matrix. Keep seed ranges identical in plans and reports."""

DISKS = (
    "c10_hot_m2",
    "c10_diff_M3_kn02",
    "c25_diff_m2",
    "c10_diff_kn10_m2",
    "c10_spec",
    "c10_spec_M3_kn02",
    "c25_spec_m2",
    "c10_spec_kn10",
    "c10_spec_h1000",
    "c10_diff_M032_h1000",
    "c10_spec_M032_h1000",
    "c10_diff",
    "c03_diff_m2",
    "c03_spec_m2",
)
NEW_FD = ("c10_diff", "c03_diff_m2", "c03_spec_m2")
SPHERES = ("sphere_spec", "sphere_diffuse")
OUTPUT = "examples/mesh/results/fitgate/level_pair"


def paper_seeds(gate):
    # Pointwise 95% half-width 0.05 in R/J units, 12-history floor.
    # New paired ladders lack a variance estimate. Start with 32.
    targets = {
        "c10_diff_M3_kn02": 72,
        "c25_diff_m2": 48,
        "c10_diff_M032_h1000": 28,
    }
    return targets.get(gate, 32 if gate in NEW_FD else 12)


def cases(group):
    if group == "paper_disk":
        return tuple(g for g in DISKS if "kn10" not in g)
    if group == "subsonic":
        return tuple(g for g in DISKS if "M032" in g or g.startswith("c03_"))
    if group == "sphere":
        return SPHERES
    if group == "disk":
        return DISKS
    if group == "all":
        return SPHERES + DISKS
    if group not in SPHERES + DISKS:
        raise ValueError(group)
    return (group,)


def plan(group, n, skip=0):
    def histories(gate):
        total = paper_seeds(gate) if group == "paper_disk" else n
        if skip < 0 or skip % 4 or skip >= total:
            raise ValueError("SKIP_SEEDS must be a nonnegative multiple of four below the target")
        return range(2048 + skip, 2048 + total)

    for gate in cases(group):
        for seed in histories(gate):
            yield f"pair_{gate}_s{seed}", f"scratch/flank/level_pair_gate.py {gate} {seed}"
    for gate in cases(group):
        for seed in histories(gate):
            if gate in NEW_FD:
                yield (
                    f"pair_fd_{gate}_s{seed}",
                    f"scratch/fitgate/reference_fd.py --gate {gate} --signed-ladder --out {OUTPUT} --seeds {seed} {seed + 1}",
                )
            if gate in SPHERES:
                # Existing specular f2 shape FDs cover expand, stretch and bend.
                for mode in ("fd", "shift") if gate == "sphere_diffuse" else ("shift",):
                    flags = "--diffuse --fnum 0.4" if gate == "sphere_diffuse" else "--fnum 2"
                    yield (
                        f"pair_{mode}_{gate}_s{seed}",
                        f"scratch/fitgate/level_gate.py sphere {mode} {flags} --bounces 256 --out {OUTPUT} --seeds {seed} {seed + 1}",
                    )


if __name__ == "__main__":
    import sys

    n = int(sys.argv[2])
    if n < 4 or n % 4:
        raise ValueError("Use a positive multiple of four histories")
    for row in plan(sys.argv[1], n, int(sys.argv[3]) if len(sys.argv) > 3 else 0):
        print(*row, sep="\t")
