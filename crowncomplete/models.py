"""A point-cloud completion network, written out rather than imported.

The encoder is PointNet's: a shared per-point MLP followed by a symmetric pool, which
is what makes the representation invariant to the order of the points. The decoder
folds a 2-D grid onto each coarse point, so the output is a surface-like sheet rather
than an unstructured blob, and the parameter count does not grow with the output size.

Both are implemented here because an employer asking for 3D deep learning wants to see
that the mechanism is understood, not that a package was installed. There is no
dependency on any point-cloud library.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- losses

def chamfer(a: torch.Tensor, b: torch.Tensor, squared: bool = True,
            chunk: int = 512) -> torch.Tensor:
    """Symmetric Chamfer distance between (B, N, 3) and (B, M, 3).

    Returned per batch element. `squared` gives the mean of squared nearest-neighbour
    distances (the loss used by PCN and most completion papers); `squared=False` gives
    the mean of the distances themselves, which is the variant usually quoted in metres.

    The pairwise block is computed in chunks over N so peak memory stays near
    B * chunk * M floats rather than B * N * M.
    """
    B, N, _ = a.shape
    M = b.shape[1]
    a2 = (a * a).sum(-1)                              # (B, N)
    b2 = (b * b).sum(-1)                              # (B, M)

    min_ab = a.new_empty(B, N)
    min_ba = a.new_full((B, M), float("inf"))
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        # (B, e-s, M) squared distances, clamped because the expansion can go slightly
        # negative in float32 when two points coincide
        d = (a2[:, s:e, None] + b2[:, None, :]
             - 2.0 * torch.bmm(a[:, s:e], b.transpose(1, 2))).clamp_min(0.0)
        min_ab[:, s:e] = d.min(dim=2).values
        min_ba = torch.minimum(min_ba, d.min(dim=1).values)

    if squared:
        return min_ab.mean(1) + min_ba.mean(1)
    return min_ab.clamp_min(1e-12).sqrt().mean(1) + min_ba.clamp_min(1e-12).sqrt().mean(1)


# -------------------------------------------------------------------------- encoder

class PointNetEncoder(nn.Module):
    """Two-stage PointNet with a global feature folded back in, as in PCN.

    The first pool gives a global descriptor; concatenating it onto every point lets
    the second stage reason about each point in the context of the whole cloud, which
    a single pass cannot do.
    """

    def __init__(self, latent: int = 256, width: int = 128):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Conv1d(3, width // 2, 1), nn.BatchNorm1d(width // 2), nn.ReLU(inplace=True),
            nn.Conv1d(width // 2, width, 1),
        )
        self.mlp2 = nn.Sequential(
            nn.Conv1d(2 * width, width, 1), nn.BatchNorm1d(width), nn.ReLU(inplace=True),
            nn.Conv1d(width, latent, 1),
        )
        self.latent = latent

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, N, 3) -> (B, latent)
        x = x.transpose(1, 2)                            # (B, 3, N)
        f = self.mlp1(x)                                 # (B, width, N)
        g = f.max(dim=2, keepdim=True).values            # (B, width, 1)
        f = torch.cat([f, g.expand(-1, -1, f.shape[2])], dim=1)   # (B, 2*width, N)
        f = self.mlp2(f)                                 # (B, latent, N)
        return f.max(dim=2).values                       # (B, latent)


# -------------------------------------------------------------------------- decoder

class FoldingDecoder(nn.Module):
    """Coarse point set, then a folded grid around each coarse point.

    grid_size k gives k*k fine points per coarse point, so n_fine = n_coarse * k * k.
    The fine stage predicts an offset from its parent coarse point, which keeps the
    output local and makes the residual easy to learn.
    """

    def __init__(self, latent: int = 256, n_coarse: int = 128, grid_size: int = 4,
                 grid_scale: float = 0.05, width: int = 128):
        super().__init__()
        self.n_coarse = n_coarse
        self.grid_size = grid_size
        self.n_fine = n_coarse * grid_size * grid_size

        self.coarse = nn.Sequential(
            nn.Linear(latent, 512), nn.ReLU(inplace=True),
            nn.Linear(512, 512), nn.ReLU(inplace=True),
            nn.Linear(512, n_coarse * 3),
        )
        self.fine = nn.Sequential(
            nn.Conv1d(latent + 3 + 2, width, 1), nn.BatchNorm1d(width), nn.ReLU(inplace=True),
            nn.Conv1d(width, width, 1), nn.BatchNorm1d(width), nn.ReLU(inplace=True),
            nn.Conv1d(width, 3, 1),
        )
        lin = torch.linspace(-grid_scale, grid_scale, grid_size)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("grid", torch.stack([gx.reshape(-1), gy.reshape(-1)], 0))

    def forward(self, z: torch.Tensor):
        B = z.shape[0]
        k2 = self.grid_size ** 2
        coarse = self.coarse(z).view(B, self.n_coarse, 3)

        # each coarse point repeated k*k times, with its grid offsets alongside
        parent = coarse.unsqueeze(2).expand(-1, -1, k2, -1).reshape(B, self.n_fine, 3)
        grid = self.grid.unsqueeze(0).unsqueeze(2)                      # (1, 2, 1, k2)
        grid = grid.expand(B, -1, self.n_coarse, -1).reshape(B, 2, self.n_fine)
        feat = z.unsqueeze(2).expand(-1, -1, self.n_fine)               # (B, latent, n_fine)

        inp = torch.cat([feat, parent.transpose(1, 2), grid], dim=1)
        offset = self.fine(inp).transpose(1, 2)                         # (B, n_fine, 3)
        return coarse, parent + offset


class CrownNet(nn.Module):
    """Encoder plus decoder. Returns the coarse and the fine prediction."""

    def __init__(self, latent: int = 256, n_coarse: int = 128, grid_size: int = 4,
                 grid_scale: float = 0.05, width: int = 128):
        super().__init__()
        self.encoder = PointNetEncoder(latent, width)
        self.decoder = FoldingDecoder(latent, n_coarse, grid_size, grid_scale, width)
        self.n_fine = self.decoder.n_fine

    def forward(self, partial: torch.Tensor):
        return self.decoder(self.encoder(partial))

    def loss(self, partial: torch.Tensor, complete: torch.Tensor,
             alpha: float = 1.0, coarse_target: int | None = None):
        """PCN's two-term objective: the coarse set against a subsample of the target,
        the fine set against the whole target."""
        coarse, fine = self(partial)
        n = coarse_target or coarse.shape[1]
        idx = torch.randperm(complete.shape[1], device=complete.device)[:n]
        l_coarse = chamfer(coarse, complete[:, idx]).mean()
        l_fine = chamfer(fine, complete).mean()
        total = l_coarse + alpha * l_fine
        return total, {"coarse": l_coarse.detach().item(), "fine": l_fine.detach().item()}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
