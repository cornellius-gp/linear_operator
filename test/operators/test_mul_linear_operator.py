#!/usr/bin/env python3

import itertools
import unittest
from unittest.mock import patch

import torch

from linear_operator.operators import (
    DenseLinearOperator,
    MulLinearOperator,
    RootLinearOperator,
    ToeplitzLinearOperator,
)
from linear_operator.test.linear_operator_test_case import LinearOperatorTestCase


def make_random_mat(size, rank, batch_shape=torch.Size(())):
    res = torch.randn(*batch_shape, size, rank)
    return res


class BatchConstantMulMixin:
    def test_constant_mul_batch(self):
        batch_shape = self.create_linear_op().batch_shape
        mats = [torch.randn(*batch_shape, 6, 6) for _ in range(2)]
        mul_linear_ops = [
            # Root decompositions given as RootLinearOperators.
            self.create_linear_op()._linear_op,
            # Cholesky (triangular) root decompositions of dense matrices.
            MulLinearOperator(*(DenseLinearOperator(mat @ mat.mT + torch.eye(6)) for mat in mats)),
        ]
        positive = torch.rand(*batch_shape, 1, 1) + 0.5
        mixed = positive.clone()
        mixed.view(-1)[0] *= -1
        for mul_linear_op, constant in itertools.product(mul_linear_ops, (positive, mixed)):
            res = mul_linear_op * constant
            # Positive constants keep the root decompositions.
            self.assertEqual(isinstance(res, MulLinearOperator), constant is positive)
            self.assertAllClose(res.to_dense(), mul_linear_op.to_dense() * constant)


class TestMulLinearOperator(LinearOperatorTestCase, unittest.TestCase):
    seed = 10

    def test_mul_broadcasts_structured_batches(self):
        left_root = torch.arange(1.0, 7.0).view(2, 1, 3, 1).requires_grad_()
        right_root = torch.arange(1.0, 10.0).view(3, 3, 1).requires_grad_()
        left = RootLinearOperator(left_root)
        right = RootLinearOperator(right_root)
        expected = left.to_dense() * right.to_dense()
        rhs = torch.arange(1.0, 4.0).view(3, 1)
        expected_matmul = expected.matmul(rhs)
        expected_grads = torch.autograd.grad(expected_matmul.sum(), (left_root, right_root), retain_graph=True)
        for product in (left * right, right * left, torch.mul(left, right)):
            self.assertAllClose(product.to_dense(), expected)
            matmul = product.matmul(rhs)
            self.assertAllClose(matmul, expected_matmul)
            grads = torch.autograd.grad(matmul.sum(), (left_root, right_root))
            for grad, expected_grad in zip(grads, expected_grads):
                self.assertAllClose(grad, expected_grad)

    def test_mul_broadcasts_after_root_decomposition(self):
        column = torch.tensor([3.0, 0.5, 0.25], dtype=torch.float64, requires_grad=True)
        root = torch.arange(1.0, 25.0, dtype=torch.float64).view(4, 3, 2).requires_grad_()
        left = ToeplitzLinearOperator(column)
        right = RootLinearOperator(root)

        with patch.object(torch.linalg, "cholesky_ex", wraps=torch.linalg.cholesky_ex) as cholesky:
            product = left * right
        self.assertEqual([call.args[0].shape for call in cholesky.call_args_list], [(3, 3)])

        offsets = torch.arange(3)
        expected = column[(offsets[:, None] - offsets).abs()] * (root @ root.mT)
        rhs = torch.arange(1.0, 4.0, dtype=torch.float64).unsqueeze(-1)
        torch.testing.assert_close(product.to_dense(), expected)
        torch.testing.assert_close(product @ rhs, expected @ rhs)
        gradients = torch.autograd.grad((product @ rhs).sum(), (column, root))
        expected_gradients = torch.autograd.grad((expected @ rhs).sum(), (column, root))
        torch.testing.assert_close(gradients, expected_gradients)

    def create_linear_op(self):
        mat1 = make_random_mat(6, 6)
        mat2 = make_random_mat(6, 6)
        res = torch.mul(RootLinearOperator(mat1), RootLinearOperator(mat2))
        return res.add_diagonal(torch.tensor(2.0))

    def evaluate_linear_op(self, linear_op):
        diag_tensor = linear_op._diag_tensor.to_dense()
        res = torch.mul(
            linear_op._linear_op.left_linear_op.to_dense(),
            linear_op._linear_op.right_linear_op.to_dense(),
        )
        res = res + diag_tensor
        return res


class TestMulLinearOperatorBatch(BatchConstantMulMixin, LinearOperatorTestCase, unittest.TestCase):
    seed = 2

    def create_linear_op(self):
        mat1 = make_random_mat(6, rank=6, batch_shape=torch.Size((2,)))
        mat2 = make_random_mat(6, rank=6, batch_shape=torch.Size((2,)))
        res = RootLinearOperator(mat1) * RootLinearOperator(mat2)
        return res.add_diagonal(torch.tensor(2.0))

    def evaluate_linear_op(self, linear_op):
        diag_tensor = linear_op._diag_tensor.to_dense()
        res = torch.mul(
            linear_op._linear_op.left_linear_op.to_dense(),
            linear_op._linear_op.right_linear_op.to_dense(),
        )
        res = res + diag_tensor
        return res


class TestMulLinearOperatorMultiBatch(BatchConstantMulMixin, LinearOperatorTestCase, unittest.TestCase):
    seed = 1
    skip_slq_tests = True

    def test_matmul_matrix_broadcast(self):
        # Float32 gradient reductions can cancel terms near zero in different orders.
        self.tolerances = {
            **self.tolerances,
            "matmul": {**self.tolerances["matmul"], "atol": 2e-5},
        }
        super().test_matmul_matrix_broadcast()

    def create_linear_op(self):
        mat1 = make_random_mat(6, rank=6, batch_shape=torch.Size((2, 3)))
        mat2 = make_random_mat(6, rank=6, batch_shape=torch.Size((2, 3)))
        res = RootLinearOperator(mat1) * RootLinearOperator(mat2)
        return res.add_diagonal(torch.tensor(0.5))

    def evaluate_linear_op(self, linear_op):
        diag_tensor = linear_op._diag_tensor.to_dense()
        res = torch.mul(
            linear_op._linear_op.left_linear_op.to_dense(),
            linear_op._linear_op.right_linear_op.to_dense(),
        )
        res = res + diag_tensor
        return res

    def test_inv_quad_logdet(self):
        pass


if __name__ == "__main__":
    unittest.main()
