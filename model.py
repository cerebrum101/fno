"""
model.py -- FNO2d + dataset for the source/sink fluid project.

The model maps the current state + static layout to the next state:
    input  (B, 6, R, R) : vx, vy, smoke, layout, grid_x, grid_y
    output (B, 3, R, R) : vx, vy, smoke at the next step

Architecture follows Li et al. 2020 (fourier_2d_time), simplified and
commented. Nothing exotic: lift -> 4 Fourier layers -> project.
"""

import glob
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


# ----------------------------------------------------------------------------
# Dataset: one sample = (state_t + layout + coords) -> state_{t+1}
# ----------------------------------------------------------------------------
class FluidDataset(Dataset):
    def __init__(self, files, stats=None):
        self.samples = []           # (file_idx, t)
        self.fields = []            # list of (T,R,R,3) arrays
        self.layouts = []           # list of (R,R,1)
        for f in files:
            d = np.load(f)
            self.fields.append(d["fields"].astype(np.float32))
            self.layouts.append(d["layout"].astype(np.float32))
            T = d["fields"].shape[0]
            for t in range(T - 1):
                self.samples.append((len(self.fields) - 1, t))

        R = self.fields[0].shape[1]
        xs = np.linspace(0, 1, R, dtype=np.float32)
        gx, gy = np.meshgrid(xs, xs, indexing="xy")
        self.coords = np.stack([gx, gy], axis=-1)          # (R,R,2)

        if stats is None:
            all_f = np.concatenate([f.reshape(-1, 3) for f in self.fields])
            self.mean = all_f.mean(0)                       # (3,)
            self.std = all_f.std(0) + 1e-6
        else:
            self.mean, self.std = stats

    def norm(self, x):   return (x - self.mean) / self.std
    def denorm(self, x): return x * self.std + self.mean

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        fi, t = self.samples[i]
        state = self.norm(self.fields[fi][t])               # (R,R,3)
        target = self.norm(self.fields[fi][t + 1])          # (R,R,3)
        layout = self.layouts[fi]                           # (R,R,1)
        inp = np.concatenate([state, layout, self.coords], axis=-1)  # (R,R,6)
        # channels-first for conv/FFT
        return (torch.from_numpy(inp).permute(2, 0, 1),
                torch.from_numpy(target).permute(2, 0, 1))


def split_by_run(data_glob, train_frac=0.8, seed=0):
    """Split entire runs, never frames, to avoid leakage."""
    files = sorted(glob.glob(data_glob))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(files))
    k = int(len(files) * train_frac)
    train = [files[i] for i in perm[:k]]
    test = [files[i] for i in perm[k:]]
    return train, test


# ----------------------------------------------------------------------------
# FNO2d
# ----------------------------------------------------------------------------
class SpectralConv2d(nn.Module):
    """The Fourier layer's global path: rfft2 -> truncate -> R multiply -> irfft2."""

    def __init__(self, ch, modes):
        super().__init__()
        self.modes = modes
        scale = 1 / (ch * ch)
        self.w1 = nn.Parameter(scale * torch.rand(ch, ch, modes, modes,
                                                  dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.rand(ch, ch, modes, modes,
                                                  dtype=torch.cfloat))

    @staticmethod
    def mul(x, w):
        # x: (B, in, kx, ky) complex; w: (in, out, kx, ky) complex
        return torch.einsum("bixy,ioxy->boxy", x, w)

    def forward(self, x):
        B, C, H, W = x.shape
        m = self.modes
        x_ft = torch.fft.rfft2(x)                            # (B,C,H,W//2+1)
        out = torch.zeros(B, C, H, W // 2 + 1,
                          dtype=torch.cfloat, device=x.device)
        # low-frequency corners: top-left (positive kx) and bottom-left
        # (negative kx); ky is one-sided because of rfft.
        out[:, :, :m, :m] = self.mul(x_ft[:, :, :m, :m], self.w1)
        out[:, :, -m:, :m] = self.mul(x_ft[:, :, -m:, :m], self.w2)
        return torch.fft.irfft2(out, s=(H, W))


class FNO2d(nn.Module):
    def __init__(self, in_ch=6, out_ch=3, width=32, modes=12, layers=4):
        super().__init__()
        self.lift = nn.Conv2d(in_ch, width, 1)
        self.spectral = nn.ModuleList(
            [SpectralConv2d(width, modes) for _ in range(layers)])
        self.local = nn.ModuleList(
            [nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.proj1 = nn.Conv2d(width, 128, 1)
        self.proj2 = nn.Conv2d(128, out_ch, 1)

    def forward(self, x):
        x = self.lift(x)
        for i, (spec, loc) in enumerate(zip(self.spectral, self.local)):
            y = spec(x) + loc(x)
            x = F.gelu(y) if i < len(self.spectral) - 1 else y
        return self.proj2(F.gelu(self.proj1(x)))


def relative_l2(pred, true):
    """Per-sample relative L2, averaged over the batch."""
    diff = (pred - true).flatten(1).norm(dim=1)
    base = true.flatten(1).norm(dim=1) + 1e-8
    return (diff / base).mean()
