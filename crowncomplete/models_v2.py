"""The completion network, second design.

The first design regenerated the whole cloud from a 256-number global descriptor and
was conditioned on nothing. It collapsed to an average crown: its Chamfer distance was
0.282 m on a 1%-complete input and 0.283 m on a 92%-complete one, which is a model
ignoring its input. Two things caused it, and both are fixed here.

1. It threw the input away. A completion network should never have to re-derive the
   half of the tree it was handed. Here the observed points are carried through to the
   output unchanged and the decoder predicts only the part that is missing, so the
   network starts from the real geometry instead of competing with it.

2. It was trained on a mixture in which completion was mostly pointless. Four of the
   five acquisition regimes lose under 2% of crown volume to occlusion, so four fifths
   of the training signal said "change nothing", and with no way to tell the regimes
   apart the safest policy was to output an average tree. The encoder is now
   conditioned on how much of the cloud was actually observed.

The loss gains a shape term as well. Chamfer distance is a sum over nearest-neighbour
distances and says nothing directly about whether the crown ends up the right shape, so
a differentiable occupancy histogram over height and radius is matched between the
prediction and the target. Convex hull volume is not differentiable; this is.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .chamfer_c import chamfer_fast
from .models import PointNetEncoder


# ------------------------------------------------------------------- shape term

def shape_histogram(xyz: torch.Tensor, z_bins: int = 16, r_bins: int = 8,
                    z_range: tuple[float, float] = (-1.0, 1.0),
                    r_max: float = 1.4, sharpness: float = 1.5) -> torch.Tensor:
    """Soft occupancy of a cloud over (height, distance from the trunk axis).

    Each point is spread over the bins with a Gaussian weight rather than assigned to
    one, so the result is differentiable. Normalised to sum to one per cloud, which
    makes it a shape descriptor and not a point count.

    Returns (B, z_bins * r_bins).
    """
    B = xyz.shape[0]
    z = xyz[..., 2]
    r = torch.sqrt(xyz[..., 0] ** 2 + xyz[..., 1] ** 2 + 1e-12)

    z_c = torch.linspace(z_range[0], z_range[1], z_bins, device=xyz.device)
    r_c = torch.linspace(0.0, r_max, r_bins, device=xyz.device)
    z_w = sharpness * (z_range[1] - z_range[0]) / max(z_bins - 1, 1)
    r_w = sharpness * r_max / max(r_bins - 1, 1)

    dz = (z.unsqueeze(-1) - z_c) / z_w                       # (B, N, z_bins)
    dr = (r.unsqueeze(-1) - r_c) / r_w                       # (B, N, r_bins)
    wz = torch.exp(-0.5 * dz * dz)
    wr = torch.exp(-0.5 * dr * dr)

    hist = torch.einsum("bnz,bnr->bzr", wz, wr).reshape(B, -1)
    return hist / hist.sum(dim=1, keepdim=True).clamp_min(1e-8)


def shape_loss(pred: torch.Tensor, target: torch.Tensor, **kw) -> torch.Tensor:
    """L1 between the two occupancy histograms, per batch element."""
    return (shape_histogram(pred, **kw) - shape_histogram(target, **kw)).abs().sum(1)


# ------------------------------------------------------------------- the network

class CrownNetV2(nn.Module):
    """Keeps its input, predicts the rest.

    n_keep      observed points carried straight through to the output
    n_add       points the decoder predicts for the occluded region
    The output has n_keep + n_add points.
    """

    def __init__(self, latent: int = 256, width: int = 128, n_keep: int = 1024,
                 n_add: int = 1024, grid_size: int = 4, grid_scale: float = 0.08):
        super().__init__()
        self.n_keep, self.n_add = n_keep, n_add
        self.grid_size = grid_size
        if n_add % (grid_size * grid_size):
            raise ValueError("n_add must be a multiple of grid_size squared")
        self.n_coarse = n_add // (grid_size * grid_size)

        self.encoder = PointNetEncoder(latent, width)
        # how much of the tree was seen, as a conditioning signal
        self.cond = nn.Sequential(
            nn.Linear(2, 64), nn.ReLU(inplace=True), nn.Linear(64, 64))
        z_dim = latent + 64

        self.coarse = nn.Sequential(
            nn.Linear(z_dim, 512), nn.ReLU(inplace=True),
            nn.Linear(512, 512), nn.ReLU(inplace=True),
            nn.Linear(512, self.n_coarse * 3),
        )
        self.fine = nn.Sequential(
            nn.Conv1d(z_dim + 3 + 2, width, 1), nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
            nn.Conv1d(width, width, 1), nn.BatchNorm1d(width), nn.ReLU(inplace=True),
            nn.Conv1d(width, 3, 1),
        )
        lin = torch.linspace(-grid_scale, grid_scale, grid_size)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("grid", torch.stack([gx.reshape(-1), gy.reshape(-1)], 0))

    def forward(self, partial: torch.Tensor, visible: torch.Tensor):
        """partial (B, N, 3); visible (B,) the fraction of the full cloud observed.

        Returns (kept, added, whole) where whole is the concatenation.
        """
        B, N, _ = partial.shape
        k2 = self.grid_size ** 2

        z = self.encoder(partial)
        v = visible.reshape(B, 1).clamp(1e-5, 1.0)
        z = torch.cat([z, self.cond(torch.cat([v, torch.log(v)], dim=1))], dim=1)

        coarse = self.coarse(z).view(B, self.n_coarse, 3)
        parent = coarse.unsqueeze(2).expand(-1, -1, k2, -1).reshape(B, self.n_add, 3)
        grid = self.grid.unsqueeze(0).unsqueeze(2)
        grid = grid.expand(B, -1, self.n_coarse, -1).reshape(B, 2, self.n_add)
        feat = z.unsqueeze(2).expand(-1, -1, self.n_add)
        added = parent + self.fine(torch.cat([feat, parent.transpose(1, 2), grid],
                                             dim=1)).transpose(1, 2)

        # the observed points, carried through untouched
        if N >= self.n_keep:
            idx = torch.randperm(N, device=partial.device)[:self.n_keep]
        else:
            idx = torch.randint(0, N, (self.n_keep,), device=partial.device)
        kept = partial[:, idx]
        return kept, added, torch.cat([kept, added], dim=1)

    def loss(self, partial: torch.Tensor, complete: torch.Tensor,
             visible: torch.Tensor, beta: float = 0.5, gamma: float = 0.5):
        """Chamfer on the whole output, plus a shape term, plus a Chamfer term on the
        predicted points alone so they are pushed toward real geometry rather than
        hiding behind the points that were carried through."""
        kept, added, whole = self(partial, visible)
        l_cd = chamfer_fast(whole, complete).mean()
        l_add = chamfer_fast(added, complete).mean()
        l_shape = shape_loss(whole, complete).mean()
        total = l_cd + gamma * l_add + beta * l_shape
        return total, {"cd": l_cd.detach().item(), "add": l_add.detach().item(),
                       "shape": l_shape.detach().item()}
