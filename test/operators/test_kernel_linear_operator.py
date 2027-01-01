#!/usr/bin/env python3

import unittest
from itertools import product

import torch

from linear_operator.operators import (
    KernelLinearOperator,
    KroneckerProductLinearOperator,
    MatmulLinearOperator,
    RootLinearOperator,
)
from linear_operator.test.linear_operator_test_case import LinearOperatorTestCase, RectangularLinearOperatorTestCase


def _covar_func(x1, x2, lengthscale, outputscale):
    # RBF kernel function
    # x1: ... x N x D
    # x2: ... x M x D
    # lengthscale: ... x 1 x D
    # outputscale: ...
    lengthscale = lengthscale.mean(dim=-3)  # Remove extraneous dimension added for testing
    x1 = x1.div(lengthscale)
    x2 = x2.div(lengthscale)
    sq_dist = (x1.unsqueeze(-2) - x2.unsqueeze(-3)).square().sum(dim=-1)
    kern = sq_dist.div(-2.0).exp().mul(outputscale[..., None, None].square())
    return kern


def _nystrom_covar_func(x1, x2, lengthscale, outputscale, inducing_points):
    # RBF kernel function w/ Nystrom approximation
    # x1: ... x N x D
    # x2: ... x M x D
    # lengthscale: ... x 1 x D
    # outputscale: ...
    ones = torch.ones_like(outputscale)
    K_zz_chol = _covar_func(inducing_points, inducing_points, lengthscale, ones)
    K_zx1 = _covar_func(inducing_points, x1, lengthscale, ones)
    K_zx2 = _covar_func(inducing_points, x2, lengthscale, ones)
    kern = MatmulLinearOperator(
        outputscale[..., None, None] * torch.linalg.solve_triangular(K_zz_chol, K_zx1, upper=False).mT,
        outputscale[..., None, None] * torch.linalg.solve_triangular(K_zz_chol, K_zx2, upper=False),
    )
    return kern


def _multitask_covar_func(x1, x2, lengthscale, outputscale, lmc_coeffs):
    # RBF kernel function w/ Nystrom approximation
    # x1: ... x N x D
    # x2: ... x M x D
    # lengthscale: ... x 1 x D
    # outputscale: ...
    K_xx = _covar_func(x1, x2, lengthscale=lengthscale, outputscale=outputscale)
    return KroneckerProductLinearOperator(K_xx, RootLinearOperator(lmc_coeffs))


class TestKernelLinearOperatorRectangular(RectangularLinearOperatorTestCase, unittest.TestCase):
    seed = 0

    def create_linear_op(self):
        x1 = torch.randn(3, 1, 5, 6)
        x2 = torch.randn(2, 4, 6)
        lengthscale = torch.nn.Parameter(torch.ones(4, 1, 6))
        # Adding an extraneous -3 dimension to test functionality
        outputscale = torch.nn.Parameter(torch.ones(3, 2))
        return KernelLinearOperator(
            x1,
            x2,
            lengthscale=lengthscale,
            outputscale=outputscale,
            covar_func=_covar_func,
            num_nonbatch_dimensions={"lengthscale": 3, "outputscale": 0},
        )

    def evaluate_linear_op(self, linop):
        return _covar_func(linop.x1, linop.x2, **linop.tensor_params)


class TestKernelLinearOperator(LinearOperatorTestCase, unittest.TestCase):
    seed = 0

    def create_linear_op(self):
        x = torch.randn(3, 5, 6)
        lengthscale = torch.nn.Parameter(torch.ones(3, 4, 1, 6))
        # Adding an extraneous -3 dimension to test functionality
        outputscale = torch.nn.Parameter(torch.ones(2, 1))
        return KernelLinearOperator(
            x,
            x,
            lengthscale=lengthscale,
            outputscale=outputscale,
            covar_func=_covar_func,
            num_nonbatch_dimensions={"lengthscale": 3, "outputscale": 0},
        )

    def evaluate_linear_op(self, linop):
        return _covar_func(linop.x1, linop.x2, **linop.tensor_params)


class TestKernelLinearOperatorRectangularLinOpReturn(TestKernelLinearOperatorRectangular, unittest.TestCase):
    seed = 0

    def create_linear_op(self):
        x1 = torch.randn(3, 4, 6)
        x2 = torch.randn(3, 5, 6)
        inducing_points = torch.randn(3, 6)
        lengthscale = torch.nn.Parameter(torch.ones(3, 4, 1, 6))
        # Adding an extraneous -3 dimension to test functionality
        outputscale = torch.nn.Parameter(torch.ones(2, 1))
        return KernelLinearOperator(
            x1,
            x2,
            lengthscale=lengthscale,
            outputscale=outputscale,
            inducing_points=inducing_points,
            covar_func=_nystrom_covar_func,
            num_nonbatch_dimensions={"lengthscale": 3, "outputscale": 0},
        )

    def evaluate_linear_op(self, linop):
        return _nystrom_covar_func(linop.x1, linop.x2, **linop.tensor_params).to_dense()


class TestKernelLinearOperatorLinOpReturn(TestKernelLinearOperator, unittest.TestCase):
    seed = 0

    def create_linear_op(self):
        x = torch.randn(3, 4, 6)
        inducing_points = torch.randn(20, 6)  # Overparameterized nystrom approx for invertibility
        lengthscale = torch.nn.Parameter(torch.ones(3, 4, 1, 6))
        # Adding an extraneous -3 dimension to test functionality
        outputscale = torch.nn.Parameter(torch.ones(2, 1))
        return KernelLinearOperator(
            x,
            x,
            lengthscale=lengthscale,
            outputscale=outputscale,
            inducing_points=inducing_points,
            covar_func=_nystrom_covar_func,
            num_nonbatch_dimensions={"lengthscale": 3, "outputscale": 0},
        )

    def evaluate_linear_op(self, linop):
        return _nystrom_covar_func(linop.x1, linop.x2, **linop.tensor_params).to_dense()


class TestKernelLinearOperatorMultiOutput(TestKernelLinearOperator, unittest.TestCase):
    seed = 0

    def create_linear_op(self):
        x = torch.randn(3, 4, 6)
        lengthscale = torch.nn.Parameter(torch.ones(3, 4, 1, 6))
        # Adding an extraneous -3 dimension to test functionality
        outputscale = torch.nn.Parameter(torch.ones(2, 1))
        lmc_coeffs = torch.nn.Parameter(torch.tensor([[1.0, 0.5], [0.5, 1.0]]))
        return KernelLinearOperator(
            x,
            x,
            lengthscale=lengthscale,
            outputscale=outputscale,
            lmc_coeffs=lmc_coeffs,
            covar_func=_multitask_covar_func,
            num_outputs_per_input=(2, 2),
            num_nonbatch_dimensions={"lengthscale": 3, "outputscale": 0},
        )

    def evaluate_linear_op(self, linop):
        return _multitask_covar_func(linop.x1, linop.x2, **linop.tensor_params).to_dense()

    def test_getitem_different_outputs_per_input(self) -> None:
        """Paired column indices use the number of outputs per column input."""

        def covar_func(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
            values = x1 @ x2.mT
            return torch.stack((values, 10 * values), dim=-1).flatten(-2)

        x1 = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
        x2 = torch.tensor([[3.0], [5.0]])
        linear_op = KernelLinearOperator(x1, x2, covar_func, num_outputs_per_input=(1, 2))
        dense = covar_func(x1, x2)
        rows = torch.tensor([0, 2])
        for cols in (torch.tensor([0, 1]), torch.tensor([2, 3])):
            with self.subTest(cols=cols):
                torch.testing.assert_close(linear_op[rows, cols], dense[rows, cols])

    def test_transpose_different_outputs_per_input(self) -> None:
        # For f(t) = w*t with Var(w) = scale, observe f(x) against both f(y) and f'(y).
        def covar_func(x1, x2, scale, reverse, lazy):
            x, y = (x2, x1) if reverse else (x1, x2)
            features = torch.cat((y, torch.ones_like(y)), dim=-1).flatten(-2).unsqueeze(-1)
            left, right = (features, x) if reverse else (x, features)
            return MatmulLinearOperator(left * scale, right.mT) if lazy else (left * scale) @ right.mT

        for batch, reverse, lazy in product([(), (2,)], [False, True], [False, True]):
            with self.subTest(batch=batch, reverse=reverse, lazy=lazy):
                x = torch.randn(*batch, 3, 1, dtype=torch.double, requires_grad=True)
                y = torch.randn(*batch, 2, 1, dtype=torch.double, requires_grad=True)
                scale = torch.tensor([[1.5]], dtype=torch.double, requires_grad=True)
                values = x * y.mT
                dense = scale * torch.stack((values, x.expand_as(values)), dim=-1).flatten(-2)
                if reverse:
                    dense = dense.mT
                op = KernelLinearOperator(
                    y if reverse else x,
                    x if reverse else y,
                    covar_func,
                    num_outputs_per_input=(2, 1) if reverse else (1, 2),
                    scale=scale,
                    reverse=reverse,
                    lazy=lazy,
                )
                transposed = op.mT
                torch.testing.assert_close(transposed.to_dense(), dense.mT)
                torch.testing.assert_close(transposed.mT.to_dense(), dense)
                rhs = torch.randn(*batch, dense.size(-2), 2, dtype=torch.double, requires_grad=True)
                actual = transposed @ rhs
                expected = dense.mT @ rhs
                torch.testing.assert_close(actual, expected)
                inputs = (x, y, scale, rhs)
                torch.testing.assert_close(
                    torch.autograd.grad(actual.square().sum(), inputs),
                    torch.autograd.grad(expected.square().sum(), inputs),
                )
