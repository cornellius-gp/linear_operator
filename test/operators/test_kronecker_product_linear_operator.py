#!/usr/bin/env python3

import unittest

import torch

from linear_operator.operators import (
    ConstantMulLinearOperator,
    DenseLinearOperator,
    KroneckerProductLinearOperator,
    SumLinearOperator,
)
from linear_operator.test.linear_operator_test_case import LinearOperatorTestCase, RectangularLinearOperatorTestCase


def kron(a, b):
    res = []
    for i in range(a.size(-2)):
        row_res = []
        for j in range(a.size(-1)):
            row_res.append(b * a[..., i, j].unsqueeze(-1).unsqueeze(-2))
        res.append(torch.cat(row_res, -1))
    return torch.cat(res, -2)


class TestKroneckerProductLinearOperator(LinearOperatorTestCase, unittest.TestCase):
    seed = 0
    should_call_lanczos = True
    should_call_lanczos_diagonalization = False

    def create_linear_op(self):
        a = torch.tensor([[4, 0, 2], [0, 3, -1], [2, -1, 3]], dtype=torch.float)
        b = torch.tensor([[2, 1], [1, 2]], dtype=torch.float)
        c = torch.tensor(
            [[4, 0.5, 1, 0], [0.5, 4, -1, 0], [1, -1, 3, 0], [0, 0, 0, 4]],
            dtype=torch.float,
        )
        a.requires_grad_(True)
        b.requires_grad_(True)
        c.requires_grad_(True)
        kp_linear_op = KroneckerProductLinearOperator(
            DenseLinearOperator(a), DenseLinearOperator(b), DenseLinearOperator(c)
        )
        return kp_linear_op

    def evaluate_linear_op(self, linear_op):
        res = kron(linear_op.linear_ops[0].tensor, linear_op.linear_ops[1].tensor)
        res = kron(res, linear_op.linear_ops[2].tensor)
        return res

    def test_triangular_orientation(self):
        linear_op = self.create_linear_op()
        for upper in (False, True):
            with self.subTest(upper=upper):
                factor = linear_op.cholesky(upper=upper)
                self.assertEqual(factor.upper, upper)
                self.assertEqual(factor.mT.upper, not upper)
                self.assertAllClose(factor.mT.to_dense(), factor.to_dense().mT)

                evaluated = factor.evaluate_kernel()
                self.assertEqual(evaluated.upper, upper)
                self.assertAllClose(evaluated.to_dense(), factor.to_dense())

                expanded = factor.expand(2, *factor.shape)
                self.assertEqual(expanded.upper, upper)
                self.assertAllClose(expanded.to_dense(), factor.to_dense().expand(2, *factor.shape))


class TestKroneckerProductLinearOperatorBatch(TestKroneckerProductLinearOperator):
    seed = 0
    should_call_lanczos = True
    should_call_lanczos_diagonalization = False

    def create_linear_op(self):
        a = torch.tensor([[4, 0, 2], [0, 3, -1], [2, -1, 3]], dtype=torch.float).repeat(3, 1, 1)
        b = torch.tensor([[2, 1], [1, 2]], dtype=torch.float).repeat(3, 1, 1)
        c = torch.tensor(
            [[4, 0.1, 1, 0], [0.1, 4, -1, 0], [1, -1, 3, 0], [0, 0, 0, 4]],
            dtype=torch.float,
        ).repeat(3, 1, 1)
        a.requires_grad_(True)
        b.requires_grad_(True)
        c.requires_grad_(True)
        kp_linear_op = KroneckerProductLinearOperator(
            DenseLinearOperator(a), DenseLinearOperator(b), DenseLinearOperator(c)
        )
        return kp_linear_op


class TestKroneckerProductLinearOperatorRectangular(RectangularLinearOperatorTestCase, unittest.TestCase):
    seed = 0

    def create_linear_op(self):
        a = torch.randn(2, 3, requires_grad=True)
        b = torch.randn(5, 2, requires_grad=True)
        c = torch.randn(6, 4, requires_grad=True)
        kp_linear_op = KroneckerProductLinearOperator(
            DenseLinearOperator(a), DenseLinearOperator(b), DenseLinearOperator(c)
        )
        return kp_linear_op

    def evaluate_linear_op(self, linear_op):
        res = kron(linear_op.linear_ops[0].tensor, linear_op.linear_ops[1].tensor)
        res = kron(res, linear_op.linear_ops[2].tensor)
        return res


class TestKroneckerProductLinearOperatorRectangularMultiBatch(TestKroneckerProductLinearOperatorRectangular):
    seed = 0

    def create_linear_op(self):
        a = torch.randn(3, 4, 2, 3, requires_grad=True)
        b = torch.randn(3, 4, 5, 2, requires_grad=True)
        c = torch.randn(3, 4, 6, 4, requires_grad=True)
        kp_linear_op = KroneckerProductLinearOperator(
            DenseLinearOperator(a), DenseLinearOperator(b), DenseLinearOperator(c)
        )
        return kp_linear_op


class TestKroneckerProductRequiresGrad(unittest.TestCase):
    def test_frozen_tensor_stays_frozen_when_expansion_shares_it(self):
        # https://github.com/cornellius-gp/gpytorch/issues/2460
        mat = torch.rand(1, 4, 4, requires_grad=True)
        outputscale = torch.tensor([2.0])
        # Expanding a `BatchRepeatLinearOperator` does not create new tensors
        covar = ConstantMulLinearOperator(DenseLinearOperator(mat), outputscale).repeat(3, 1, 1)
        KroneckerProductLinearOperator(covar, torch.eye(2).expand(3, 2, 2))
        self.assertFalse(outputscale.requires_grad)

    def test_frozen_tensor_stays_frozen_under_no_grad(self):
        frozen = torch.rand(1, 4, 4)
        # Expanding this view under `no_grad` gives a tensor that does not require a gradient
        trainable = torch.rand(4, 4).expand(3, 4, 4).requires_grad_(True)
        linear_op = SumLinearOperator(DenseLinearOperator(frozen).repeat(3, 1, 1), DenseLinearOperator(trainable))
        with torch.no_grad():
            KroneckerProductLinearOperator(linear_op, torch.eye(2).expand(3, 2, 2))
        self.assertFalse(frozen.requires_grad)


if __name__ == "__main__":
    unittest.main()
