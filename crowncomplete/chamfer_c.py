"""PyTorch autograd wrapper around the C nearest-neighbour kernel.

The forward pass hands the search to `_chamfer.so`, which returns the squared distance
and the index of the nearest neighbour for every point in both directions. The backward
pass needs nothing else: the derivative of a nearest-neighbour squared distance is
2 (a - b_nearest), so once the indices are known the gradient is a gather and a scatter.

If the shared object has not been built the module raises on import, and callers fall
back to the pure-torch `chamfer` in `models`. The two are checked against each other in
`tests/test_chamfer.py` on both value and gradient.
"""
from __future__ import annotations

import ctypes
import os
import subprocess

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.join(_HERE, "_chamfer.so")
_SRC = os.path.join(_HERE, "_chamfer.c")


def _build() -> None:
    for extra in (["-fopenmp"], []):
        cmd = ["gcc", "-O3", "-march=native", "-ffast-math", *extra,
               "-shared", "-fPIC", "-o", _SO, _SRC]
        if subprocess.run(cmd, capture_output=True).returncode == 0:
            return
    raise RuntimeError(f"could not build {_SO}; compile it by hand with:\n  "
                       f"gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC "
                       f"-o {_SO} {_SRC}")


if not os.path.exists(_SO) or os.path.getmtime(_SO) < os.path.getmtime(_SRC):
    _build()

_LIB = ctypes.CDLL(_SO)
_LIB.chamfer_nn.restype = None
_LIB.chamfer_nn.argtypes = [
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
]


def _ptr(t: torch.Tensor, kind):
    return ctypes.cast(t.data_ptr(), ctypes.POINTER(kind))


def nearest(a: torch.Tensor, b: torch.Tensor):
    """Squared distances and indices to the nearest neighbour, both directions.

    Returns (d_ab, idx_ab, d_ba, idx_ba) with shapes (B, N), (B, N), (B, M), (B, M).
    """
    if a.dim() != 3 or b.dim() != 3 or a.shape[0] != b.shape[0] or a.shape[2] != 3:
        raise ValueError(f"expected (B, N, 3) and (B, M, 3), got {tuple(a.shape)} "
                         f"and {tuple(b.shape)}")
    ac = a.detach().to(torch.float32).contiguous()
    bc = b.detach().to(torch.float32).contiguous()
    B, N, _ = ac.shape
    M = bc.shape[1]
    idx_ab = torch.empty(B, N, dtype=torch.int32)
    idx_ba = torch.empty(B, M, dtype=torch.int32)
    d_ab = torch.empty(B, N, dtype=torch.float32)
    d_ba = torch.empty(B, M, dtype=torch.float32)
    _LIB.chamfer_nn(_ptr(ac, ctypes.c_float), _ptr(bc, ctypes.c_float),
                    B, N, M,
                    _ptr(idx_ab, ctypes.c_int), _ptr(idx_ba, ctypes.c_int),
                    _ptr(d_ab, ctypes.c_float), _ptr(d_ba, ctypes.c_float))
    return d_ab, idx_ab.long(), d_ba, idx_ba.long()


class _ChamferFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        d_ab, i_ab, d_ba, i_ba = nearest(a, b)
        ctx.save_for_backward(a, b, i_ab, i_ba)
        return d_ab, d_ba

    @staticmethod
    def backward(ctx, g_ab, g_ba):
        a, b, i_ab, i_ba = ctx.saved_tensors
        B, N, _ = a.shape
        M = b.shape[1]

        # a-side: every a_i pulled toward its nearest b
        b_near = torch.gather(b, 1, i_ab.unsqueeze(-1).expand(-1, -1, 3))   # (B, N, 3)
        diff_a = 2.0 * (a - b_near) * g_ab.unsqueeze(-1)
        # b-side: every b_j pulled toward its nearest a
        a_near = torch.gather(a, 1, i_ba.unsqueeze(-1).expand(-1, -1, 3))   # (B, M, 3)
        diff_b = 2.0 * (b - a_near) * g_ba.unsqueeze(-1)

        grad_a = diff_a.clone()
        grad_a.scatter_add_(1, i_ba.unsqueeze(-1).expand(-1, -1, 3), -diff_b)
        grad_b = diff_b.clone()
        grad_b.scatter_add_(1, i_ab.unsqueeze(-1).expand(-1, -1, 3), -diff_a)

        return (grad_a if ctx.needs_input_grad[0] else None,
                grad_b if ctx.needs_input_grad[1] else None)


def chamfer_fast(a: torch.Tensor, b: torch.Tensor, squared: bool = True) -> torch.Tensor:
    """Symmetric Chamfer distance per batch element, same convention as
    `crowncomplete.models.chamfer`."""
    d_ab, d_ba = _ChamferFn.apply(a, b)
    if squared:
        return d_ab.mean(1) + d_ba.mean(1)
    return d_ab.clamp_min(1e-12).sqrt().mean(1) + d_ba.clamp_min(1e-12).sqrt().mean(1)
