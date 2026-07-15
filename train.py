"""
train.py -- Training loop for the source/sink FNO. Written today, run tomorrow.

Usage:
    python train.py --data "data/*.npz" --epochs 200 --batch 32
    python train.py --data "data/*.npz" --epochs 2 --batch 8   # smoke test

Saves best model to checkpoints/best.pt and rollout videos each eval.
"""

import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from model import FluidDataset, FNO2d, relative_l2, split_by_run


def rollout(model, dataset, run_fields, layout, steps, device):
    """Autoregressive rollout from the first frame of one run."""
    model.eval()
    R = run_fields.shape[1]
    coords = torch.from_numpy(dataset.coords).permute(2, 0, 1)      # (2,R,R)
    lay = torch.from_numpy(layout).permute(2, 0, 1)                  # (1,R,R)
    state = torch.from_numpy(dataset.norm(run_fields[0])).permute(2, 0, 1)
    preds = [state.clone()]
    with torch.no_grad():
        for _ in range(steps - 1):
            inp = torch.cat([state, lay, coords], dim=0)[None].to(device)
            state = model(inp)[0].cpu()
            preds.append(state.clone())
    preds = torch.stack(preds).permute(0, 2, 3, 1).numpy()           # (T,R,R,3)
    return dataset.denorm(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/*.npz")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--modes", type=int, default=12)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    train_files, test_files = split_by_run(args.data)
    print(f"runs: {len(train_files)} train / {len(test_files)} test")
    train_ds = FluidDataset(train_files)
    test_ds = FluidDataset(test_files, stats=(train_ds.mean, train_ds.std))
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=2)
    test_dl = DataLoader(test_ds, batch_size=args.batch)

    model = FNO2d(width=args.width, modes=args.modes).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"params: {n_par/1e6:.2f}M")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=50, gamma=0.5)

    os.makedirs("checkpoints", exist_ok=True)
    best = float("inf")

    for ep in range(args.epochs):
        model.train()
        tr_loss = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = relative_l2(model(x), y)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * x.size(0)
        tr_loss /= len(train_ds)
        sched.step()

        model.eval()
        te_loss = 0.0
        with torch.no_grad():
            for x, y in test_dl:
                x, y = x.to(device), y.to(device)
                te_loss += relative_l2(model(x), y).item() * x.size(0)
        te_loss /= len(test_ds)

        marker = ""
        if te_loss < best:
            best = te_loss
            torch.save(model.state_dict(), "checkpoints/best.pt")
            marker = "  <- saved"
        print(f"epoch {ep+1:3d}  train {tr_loss:.4f}  test {te_loss:.4f}{marker}")

    print(f"best test relative-L2: {best:.4f}")
    print("Next: python evaluate_rollout.py to render prediction videos.")


if __name__ == "__main__":
    main()
