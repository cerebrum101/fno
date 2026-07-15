"""
visualize.py -- Render saved simulation runs to mp4 for the eyeball check.

Three panels per frame: smoke density, speed |v|, and the static source/sink
layout (red = source, blue = sink). Run this on a few random runs BEFORE any
training. If the videos look wrong, fix data generation first.

Usage:
    python visualize.py data/run_0000.npz            # one run
    python visualize.py data/*.npz --max 4           # first 4 matching runs
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np


def render(path, outdir="videos"):
    os.makedirs(outdir, exist_ok=True)
    d = np.load(path)
    fields, layout = d["fields"], d["layout"]          # (T,R,R,3), (R,R,1)
    T = fields.shape[0]
    smoke = fields[..., 2]
    speed = np.linalg.norm(fields[..., :2], axis=-1)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    smax = max(smoke.max(), 1e-6)
    vmax = max(speed.max(), 1e-6)
    lmax = max(np.abs(layout).max(), 1e-6)

    im0 = axes[0].imshow(smoke[0], origin="lower", cmap="inferno",
                         vmin=0, vmax=smax)
    im1 = axes[1].imshow(speed[0], origin="lower", cmap="viridis",
                         vmin=0, vmax=vmax)
    im2 = axes[2].imshow(layout[..., 0], origin="lower", cmap="coolwarm",
                         vmin=-lmax, vmax=lmax)
    for ax, title in zip(axes, ["smoke", "speed |v|", "layout (+src / -sink)"]):
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(os.path.basename(path))
    fig.tight_layout()

    def update(t):
        im0.set_data(smoke[t])
        im1.set_data(speed[t])
        return [im0, im1]

    ani = animation.FuncAnimation(fig, update, frames=T, interval=120,
                                  blit=True)
    out = os.path.join(outdir,
                       os.path.basename(path).replace(".npz", ".mp4"))
    ani.save(out, writer="ffmpeg", fps=8)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--max", type=int, default=10)
    args = ap.parse_args()
    paths = []
    for p in args.paths:
        paths += glob.glob(p)
    for p in sorted(paths)[: args.max]:
        render(p)
