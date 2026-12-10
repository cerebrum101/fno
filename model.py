"""
model.py -- FNO2d for the source/sink fluid demo.

The model maps the current state + static layout to the next state:
    input  (B, 6, R, R) : vx, vy, smoke, layout, grid_x, grid_y
    output (B, 3, R, R) : vx, vy, smoke at the next step

Architecture follows Li et al. 2020 (fourier_2d_time), simplified and
commented. Nothing exotic: lift -> 4 Fourier layers -> project.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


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
