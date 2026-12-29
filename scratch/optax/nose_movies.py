"""Movies of the 2-D minimum-drag runs of the cluster group ``nosecheck`` (step scaled at the
surface, tip angle 20 deg, MMA without step decay): one per run, and the runs before and after
the changes side by side.  Body over the steady density of every iterate, drag history below.

    bash ../run_locked.sh cpu env PYTHONPATH=.:examples/mesh python3 scratch/optax/nose_movies.py cache
    python3 scratch/optax/nose_movies.py NAME [--frame K]     (NAME: a key of MOVIES)
"""

import argparse
import dataclasses
import json
import pickle
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("examples/mesh/results/optimize")
OUT = Path("examples/mesh/figures/movie/nosecheck")
CACHE = Path("scratch/optax/cache_nose.pkl")
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#d9601a", "#1f1f1e", "#75746f", "#e4e3df"
RUNS = {  # name -> (tag, panel title, colour, line style of the drag history)
    "adam_a": ("paper2d_nose_r32", "Adam, seed A", BLUE, "-"),
    "adam_b": ("paper2d_nose_r132", "Adam, seed B", BLUE, "-"),
    "adam_b_published": ("paper2d_nose_step_r132", "Adam, seed B, published penalty", BLUE, "-"),
    "mma": ("paper2d_nose_mma", "MMA", ORANGE, "-"),
    "old_adam_b": ("paper2d_spec_S1_r132", "Adam, seed B, before", BLUE, "--"),
    "old_mma": ("paper2d_w3_spec_hz_mma", "MMA, before", ORANGE, "--"),
}
MOVIES = {
    **{k: (k,) for k in ("adam_a", "adam_b", "adam_b_published", "mma")},
    "before_after": ("old_adam_b", "adam_b", "old_mma", "mma"),
}
FPS, HOLD, HALF = 12, 24, 4  # frames / s, extra frames on the last iterate, half mean window


def cache():
    import contourpy  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415
    import optimize  # noqa: PLC0415

    from jax_dsmc.mesh import levelset  # noqa: PLC0415

    data, ls = {}, None
    for name, (tag, *_) in RUNS.items():
        run = ROOT / tag
        history = json.loads((run / "history.json").read_text())
        if ls is None:
            grid, ls = optimize.initial_levelset({**optimize.default_config(), **history["config"]})
            knots = levelset.knots(ls)
            x = np.asarray(knots).reshape((*ls.coef.shape, 2))
        n = len(history["rows"])
        lines, fields = [], []
        for k in range(n):
            body = dataclasses.replace(ls, coef=jnp.asarray(np.load(run / f"coef_{k}.npy")))
            phi = np.asarray(levelset.value(body, knots)).reshape(ls.coef.shape)
            lines.append(contourpy.contour_generator(x[..., 0], x[..., 1], phi).lines(0.0))
            field = np.load(run / f"frames_{k}.npz")["nrho"][-1]
            fields.append(field[: int(np.prod(grid.n))].reshape(grid.n).astype(np.float32))
        data[name] = dict(lines=lines, fields=np.array(fields),
                          j=np.array([r["objective"] for r in history["rows"]]))  # fmt: skip
        print(name, n, flush=True)
    data["box"] = (np.asarray(grid.lo), np.asarray(grid.hi))
    CACHE.write_bytes(pickle.dumps(data))


def running(j):
    return np.array([j[max(0, i - HALF) : i + HALF + 1].mean() for i in range(len(j))])


def body_panel(ax, data, name, k):
    run, (lo, hi) = data[name], data["box"]
    k = min(k, len(run["j"]) - 1)
    inflow = np.median(run["fields"][0][0])
    ax.imshow(run["fields"][k].T / inflow, origin="lower", extent=(lo[0], hi[0], lo[1], hi[1]),
              cmap="Greys", vmin=0, vmax=3, interpolation="bilinear")  # fmt: skip
    for line in data["adam_a"]["lines"][0]:
        ax.plot(*line.T, color=INK, lw=1, ls="--", alpha=0.55, zorder=4)
    for line in run["lines"][k]:
        ax.fill(*line.T, color=RUNS[name][2], lw=0, zorder=2)
        ax.plot(*line.T, color=INK, lw=0.8, zorder=3)
    ax.set(xlim=(-3, 13), ylim=(1, 9), xticks=[], yticks=[], aspect="equal")
    ax.set_title(f"{RUNS[name][1]}:  $J/J_0$ = {running(run['j'] / run['j'][0])[k]:.2f}",
                 loc="left", fontsize=12, color=INK)  # fmt: skip


def draw(data, names, k, path):
    many = len(names) > 1
    fig = plt.figure(figsize=(12, 10) if many else (8, 7.2))
    grid = fig.add_gridspec(3 if many else 2, 2 if many else 1, left=0.08, right=0.98, top=0.92,
                            bottom=0.075, hspace=0.2, wspace=0.04,
                            height_ratios=(1, 1, 0.75) if many else (1.35, 0.75))  # fmt: skip
    for i, name in enumerate(names):
        body_panel(fig.add_subplot(grid[i // 2, i % 2] if many else grid[0]), data, name, k)
    ax = fig.add_subplot(grid[-1, :])
    for name in names:
        _, label, colour, style = RUNS[name]
        j = running(data[name]["j"] / data[name]["j"][0])
        ax.plot(j, color=colour, lw=1, alpha=0.3, ls=style)
        ax.plot(j[: k + 1], color=colour, lw=2.2, ls=style, label=label)
        ax.plot([min(k, len(j) - 1)], [j[: k + 1][-1]], "o", color=colour, ms=7, mec="white")
    ax.set(yscale="log", xlim=(0, 150), ylim=(0.09, 1.05), xlabel="iterate",
           ylabel="drag $J/J_0$", yticks=(0.1, 0.2, 0.3, 0.5, 1))  # fmt: skip
    ax.set_yticklabels(("0.1", "0.2", "0.3", "0.5", "1"))
    ax.minorticks_off()
    ax.grid(True, color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    if many:
        ax.legend(frameon=False, fontsize=10, ncol=2, loc="upper right", handlelength=2.8)
    fig.suptitle(f"Minimum drag at fixed area, Mach 10, Kn 0.5, specular     iterate {k}",
                 x=0.08, ha="left", fontsize=13, color=INK)  # fmt: skip
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=("cache", *MOVIES))
    ap.add_argument("--frame", type=int)
    args = ap.parse_args()
    if args.name == "cache":
        return cache()
    data = pickle.loads(CACHE.read_bytes())
    names = MOVIES[args.name]
    if args.frame is not None:
        return draw(data, names, args.frame, f"/tmp/own/movie_{args.name}.png")
    frames = OUT / f"frames_{args.name}"
    frames.mkdir(parents=True, exist_ok=True)
    n = len(data[names[0]]["j"])
    for k in range(n):
        draw(data, names, k, frames / f"f_{k:04d}.png")
    for i in range(HOLD):
        shutil.copy(frames / f"f_{n - 1:04d}.png", frames / f"f_{n + i:04d}.png")
    movie = OUT / f"{args.name}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
                    str(frames / "f_%04d.png"), "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(movie)],
                   check=True)  # fmt: skip
    shutil.rmtree(frames)
    print("wrote", movie, f"{movie.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
