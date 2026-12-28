"""The Chamfer distance and its gradient.

The C kernel is checked against the pure-torch implementation, and the pure-torch
implementation is checked against finite differences in double precision. gradcheck is
not run on the C kernel directly: it is single precision, so float64 finite differences
cannot agree with it to better than about 1e-3, and a failure there would say nothing.
The two-step chain is the stronger test, because the implementations share no code.
"""
import numpy as np
import pytest
import torch

from crowncomplete.chamfer_c import chamfer_fast, nearest
from crowncomplete.models import chamfer


def test_self_distance_is_zero():
    x = torch.randn(3, 400, 3)
    assert float(chamfer(x, x).abs().max()) < 1e-6
    assert float(chamfer_fast(x, x).abs().max()) < 1e-6


def test_symmetric_in_its_arguments():
    a, b = torch.randn(2, 300, 3), torch.randn(2, 250, 3)
    assert torch.allclose(chamfer(a, b), chamfer(b, a), atol=1e-6)
    assert torch.allclose(chamfer_fast(a, b), chamfer_fast(b, a), atol=1e-6)


def test_two_point_analytic_case():
    a = torch.zeros(1, 1, 3)
    b = torch.zeros(1, 1, 3)
    b[0, 0, 0] = 0.3
    assert float(chamfer(a, b)) == pytest.approx(2 * 0.3 ** 2, abs=1e-6)
    assert float(chamfer_fast(a, b)) == pytest.approx(2 * 0.3 ** 2, abs=1e-6)
    assert float(chamfer_fast(a, b, squared=False)) == pytest.approx(0.6, abs=1e-6)


def test_pure_translation_is_bounded_by_the_shift():
    """Each point has its own translated copy at exactly the shift, so the one-way mean
    distance can only be smaller, never larger: a neighbouring point may be closer. The
    bound is exact; equality holds only when nothing cross-matches."""
    shift = 0.05
    for seed in range(4):
        torch.manual_seed(seed)
        x = torch.randn(1, 500, 3)
        y = x + torch.tensor([0.0, 0.0, shift])
        v = float(chamfer_fast(x, y, squared=False))
        assert v <= 2 * shift + 1e-6
        assert v > 1.9 * shift          # with this density almost nothing cross-matches


def test_chunking_does_not_change_the_answer():
    a, b = torch.randn(2, 777, 3), torch.randn(2, 513, 3)
    assert torch.allclose(chamfer(a, b, chunk=31), chamfer(a, b, chunk=10_000), atol=1e-6)


def test_c_kernel_matches_the_torch_reference():
    for shape in [(3, 500, 400), (2, 2048, 2048), (1, 7, 5), (4, 128, 2048)]:
        B, N, M = shape
        a, b = torch.randn(B, N, 3), torch.randn(B, M, 3)
        for squared in (True, False):
            v1 = chamfer(a, b, squared=squared)
            v2 = chamfer_fast(a, b, squared=squared)
            assert torch.allclose(v1, v2, rtol=1e-5, atol=1e-7), shape


def test_c_kernel_gradient_matches_the_torch_reference():
    """The decisive test: two independent implementations of the same derivative."""
    for B, N, M in [(8, 1024, 2048), (4, 2048, 2048), (2, 256, 1024)]:
        a0, b0 = torch.randn(B, N, 3), torch.randn(B, M, 3)
        a1, b1 = a0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
        a2, b2 = a0.clone().requires_grad_(True), b0.clone().requires_grad_(True)
        chamfer(a1, b1).sum().backward()
        chamfer_fast(a2, b2).sum().backward()
        assert torch.allclose(a1.grad, a2.grad, atol=1e-7)
        assert torch.allclose(b1.grad, b2.grad, atol=1e-7)


def test_torch_reference_passes_gradcheck_in_double_precision():
    a = torch.randn(1, 40, 3, dtype=torch.float64).requires_grad_(True)
    b = torch.randn(1, 30, 3, dtype=torch.float64).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda x, y: chamfer(x, y).sum(), (a, b),
                                    eps=1e-6, atol=1e-7)


def test_nearest_returns_the_actual_nearest_neighbour():
    a, b = torch.randn(2, 60, 3), torch.randn(2, 50, 3)
    d_ab, i_ab, d_ba, i_ba = nearest(a, b)
    brute = torch.cdist(a, b) ** 2
    assert torch.allclose(d_ab, brute.min(dim=2).values, atol=1e-5)
    assert torch.equal(i_ab, brute.argmin(dim=2))
    assert torch.allclose(d_ba, brute.min(dim=1).values, atol=1e-5)
    assert torch.equal(i_ba, brute.argmin(dim=1))


def test_nearest_rejects_wrong_shapes():
    with pytest.raises(ValueError):
        nearest(torch.randn(2, 10, 2), torch.randn(2, 10, 3))
    with pytest.raises(ValueError):
        nearest(torch.randn(2, 10, 3), torch.randn(3, 10, 3))


def test_gradient_agrees_with_finite_differences_away_from_kinks():
    """Chamfer is only piecewise smooth. Where no nearest-neighbour assignment changes
    under the perturbation, a central difference must agree to single precision."""
    torch.manual_seed(1)
    a = torch.randn(1, 40, 3).requires_grad_(True)
    b = torch.randn(1, 35, 3)
    chamfer_fast(a, b).sum().backward()
    g = a.grad.clone()
    eps = 1e-2
    _, i_ab0, _, i_ba0 = nearest(a.detach(), b)
    checked = 0
    with torch.no_grad():
        for i in range(0, 40, 4):
            for k in range(3):
                ap, am = a.detach().clone(), a.detach().clone()
                ap[0, i, k] += eps
                am[0, i, k] -= eps
                _, ip, _, jp = nearest(ap, b)
                _, im, _, jm = nearest(am, b)
                if not (torch.equal(ip, im) and torch.equal(ip, i_ab0)
                        and torch.equal(jp, jm) and torch.equal(jp, i_ba0)):
                    continue                      # a kink, the difference is meaningless
                num = float((chamfer_fast(ap, b).sum() - chamfer_fast(am, b).sum()) / (2 * eps))
                assert num == pytest.approx(float(g[0, i, k]), rel=0.05, abs=1e-5)
                checked += 1
    assert checked >= 10, f"only {checked} kink-free points, test is not meaningful"
