"""
evaluate_rollout.py -- Load the trained model, roll it out autoregressively on
a held-out run, render predicted vs. ground truth side by side.

Usage (after training):
    python evaluate_rollout.py --data "data/*.npz" --ckpt checkpoints/best.pt
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import torch

from model import FluidDataset, FNO2d, split_by_run
from train import rollout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/*.npz")
    ap.add_argument("--ckpt", type=str, default="checkpoints/best.pt")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--modes", type=int, default=12)
    ap.add_argument("--n_runs", type=int, default=3)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_files, test_files = split_by_run(args.data)
    train_ds = FluidDataset(train_files)          # for normalization stats
    model = FNO2d(width=args.width, modes=args.modes).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))

    os.makedirs("videos", exist_ok=True)
    for f in test_files[: args.n_runs]:
        d = np.load(f)
        fields, layout = d["fields"], d["layout"]
        T = fields.shape[0]
        pred = rollout(model, train_ds, fields, layout, T, device)

        true_s, pred_s = fields[..., 2], pred[..., 2]
        smax = max(true_s.max(), 1e-6)
        err = np.abs(pred_s - true_s)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
        ims = [
            axes[0].imshow(true_s[0], origin="lower", cmap="inferno",
                           vmin=0, vmax=smax),
            axes[1].imshow(pred_s[0], origin="lower", cmap="inferno",
                           vmin=0, vmax=smax),
            axes[2].imshow(err[0], origin="lower", cmap="magma",
                           vmin=0, vmax=smax),
        ]
        for ax, t in zip(axes, ["ground truth", "FNO rollout", "|error|"]):
            ax.set_title(t)
            ax.axis("off")
        name = os.path.basename(f)
        fig.suptitle(f"{name} - smoke field")
        fig.tight_layout()

        def update(t):
            for im, arr in zip(ims, (true_s, pred_s, err)):
                im.set_data(arr[t])
            return ims

        ani = animation.FuncAnimation(fig, update, frames=T, interval=120,
                                      blit=True)
        out = os.path.join("videos", name.replace(".npz", "_rollout.mp4"))
        ani.save(out, writer="ffmpeg", fps=8)
        plt.close(fig)

        rel = (np.linalg.norm(pred - fields) /
               (np.linalg.norm(fields) + 1e-8))
        print(f"{name}: full-rollout relative error {rel:.3f} -> {out}")


if __name__ == "__main__":
    main()
