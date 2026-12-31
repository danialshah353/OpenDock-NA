"""Regression tests for rotations at and near minus one radian."""

import unittest

import torch

from opendock.core import utils


def expected_matrix(angles):
    """Compose the three axis rotations independently of the implementation."""
    a, b, c = angles.unbind(1)
    one, zero = torch.ones_like(a), torch.zeros_like(a)

    def matrix(*entries):
        return torch.stack(entries, dim=1).reshape(-1, 3, 3)

    rx = matrix(one, zero, zero, zero, a.cos(), -a.sin(), zero, a.sin(), a.cos())
    ry = matrix(b.cos(), zero, -b.sin(), zero, one, zero, b.sin(), zero, b.cos())
    rz = matrix(c.cos(), -c.sin(), zero, c.sin(), c.cos(), zero, zero, zero, one)
    return rx @ ry @ rz


def rotation(angles):
    return utils.rotation_matrix(*angles.unbind(1))


class RotationTests(unittest.TestCase):
    angles = [
        [-1.0, -0.9522972702980042, 3.169405698776245],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [-1.0, -1.0, -1.0],
        [0.0, 0.0, 0.0],
        [-1.000001, 0.01, 0.25],
        [-0.999999, -0.75, 1.0],
        [3.14159, 1.570796, -2.0],
    ]

    def test_minus_one_radian(self):
        x = torch.tensor(self.angles[:1], dtype=torch.float32, requires_grad=True)
        result = rotation(x)
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(torch.isfinite(torch.autograd.grad(result.sum(), x)[0]).all())
        torch.testing.assert_close(result, expected_matrix(x), atol=2e-6, rtol=0)

    def test_mixed_batch_determinant_and_gradient(self):
        for dtype, tol in ((torch.float32, 1e-5), (torch.float64, 1e-11)):
            with self.subTest(dtype=dtype):
                x = torch.tensor(self.angles, dtype=dtype, requires_grad=True)
                result = rotation(x)
                identity = torch.eye(3, dtype=dtype).expand_as(result)
                torch.testing.assert_close(
                    result.transpose(-1, -2) @ result, identity, atol=tol, rtol=0
                )
                torch.testing.assert_close(
                    torch.det(result), torch.ones(len(x), dtype=dtype), atol=tol, rtol=0
                )
                expected = expected_matrix(x)
                torch.testing.assert_close(result, expected, atol=tol, rtol=0)
                weights = torch.arange(1, 10, dtype=dtype).reshape(1, 3, 3)
                gradient = torch.autograd.grad((result * weights).sum(), x)[0]
                reference = torch.autograd.grad((expected * weights).sum(), x)[0]
                self.assertTrue(torch.isfinite(gradient).all())
                torch.testing.assert_close(gradient, reference, atol=tol, rtol=0)

    def test_finite_difference(self):
        x = torch.tensor(self.angles, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(rotation, (x,), eps=1e-6, atol=1e-5, rtol=1e-4))
