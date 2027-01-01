#!/usr/bin/env python3

import pickle
import unittest
from unittest.mock import patch

import torch

from linear_operator.operators import (
    CholLinearOperator,
    DiagLinearOperator,
    KroneckerProductLinearOperator,
    KroneckerProductTriangularLinearOperator,
    TriangularLinearOperator,
)
from linear_operator.test.linear_operator_test_case import LinearOperatorTestCase


class TestCholLinearOperator(LinearOperatorTestCase, unittest.TestCase):
    seed = 0
    should_test_sample = True
    should_call_cg = False
    should_call_lanczos = False
    should_call_lanczos_diagonalization = True

    # Whether to pass the Cholesky factor as an upper triangular matrix R = L^T
    _upper = False

    def _create_chol_linear_op(self, chol: torch.Tensor) -> CholLinearOperator:
        if self._upper:
            chol = chol.detach().mT.contiguous().requires_grad_(chol.requires_grad)
        return CholLinearOperator(chol=TriangularLinearOperator(tensor=chol, upper=self._upper), upper=self._upper)

    def create_linear_op(self):
        chol = torch.tensor(
            [
                [3, 0, 0, 0, 0],
                [-1, 2, 0, 0, 0],
                [1, 4, 1, 0, 0],
                [0, 2, 3, 2, 0],
                [-4, -2, 1, 3, 4],
            ],
            dtype=torch.float,
            requires_grad=True,
        )
        return self._create_chol_linear_op(chol)

    def evaluate_linear_op(self, linear_op):
        chol = linear_op.root.to_dense()
        return chol.mT.matmul(chol) if linear_op.upper else chol.matmul(chol.mT)

    def _relevant_grad(self, grad):
        # torch.cholesky_solve returns zeros or nonzeros outside of the triangle, depending on the PyTorch version
        return grad.triu() if self._upper else grad.tril()

    def test_getitem_square_slices(self) -> None:
        linear_op = self.create_linear_op()
        evaluated = self.evaluate_linear_op(linear_op)
        for index in (slice(1, 4), slice(None, 2), slice(-2, None)):
            res = linear_op[..., index, index]
            self.assertAllClose(res.to_dense(), evaluated[..., index, index])

    def test_evaluate_kernel_preserves_upper(self):
        lower = self.create_linear_op()
        factor = lower.cholesky(upper=True)
        upper = CholLinearOperator(chol=TriangularLinearOperator(tensor=factor), upper=True)
        for reconstructed in (upper.evaluate_kernel(), upper.clone()):
            self.assertTrue(reconstructed.upper)
            self.assertAllClose(reconstructed.root.to_dense(), factor.to_dense())
            self.assertAllClose(reconstructed.to_dense(), lower.to_dense())

    def test_upper_batch_and_scalar_operations(self):
        lower = self.create_linear_op()
        upper = CholLinearOperator(chol=lower.cholesky(upper=True), upper=True)
        expanded = upper.expand(2, *upper.shape)

        self.assertTrue(expanded.upper)
        self.assertAllClose(expanded.to_dense(), lower.to_dense().expand(2, *lower.shape))
        self.assertTrue(expanded[0].upper)
        self.assertAllClose(expanded[0].to_dense(), lower.to_dense())
        self.assertAllClose((upper * 4).to_dense(), lower.to_dense() * 4)

    def test_inverse(self):
        linear_op = self.create_linear_op()
        linear_op_copy = linear_op.detach().clone()
        linear_op.requires_grad_(True)
        linear_op_copy.requires_grad_(True)
        evaluated = self.evaluate_linear_op(linear_op_copy)

        inverse = torch.linalg.inv(linear_op)
        inverse_dense = inverse.to_dense()
        inverse_actual = evaluated.inverse()
        self.assertAllClose(inverse_dense, inverse_actual)
        rhs = torch.randn(*evaluated.shape[:-1], 2)
        self.assertAllClose(inverse.matmul(rhs), inverse_actual.matmul(rhs), rtol=1e-3)
        self.assertAllClose(inverse.solve(rhs), evaluated.matmul(rhs), rtol=1e-3)

        # Verify deprecated torch.inverse also dispatches correctly
        inverse_deprecated = torch.inverse(linear_op).to_dense()
        self.assertAllClose(inverse_dense, inverse_deprecated)

        # Backwards
        inverse_dense.sum().backward()
        inverse_actual.sum().backward()

        # Check grads
        for arg, arg_copy in zip(linear_op.representation(), linear_op_copy.representation()):
            if arg.is_leaf and arg_copy.requires_grad and arg_copy.is_leaf and arg_copy.grad is not None:
                if self._upper:
                    self.assertAllClose(arg.grad.triu(), arg_copy.grad.triu())
                else:
                    self.assertAllClose(arg.grad.tril(), arg_copy.grad.tril())


class TestCholLinearOperatorBatch(TestCholLinearOperator):
    seed = 0

    def create_linear_op(self):
        chol = torch.tensor(
            [
                [
                    [3, 0, 0, 0, 0],
                    [-1, 2, 0, 0, 0],
                    [1, 4, 1, 0, 0],
                    [0, 2, 3, 2, 0],
                    [-4, -2, 1, 3, 4],
                ],
                [
                    [2, 0, 0, 0, 0],
                    [3, 1, 0, 0, 0],
                    [-2, 3, 2, 0, 0],
                    [-2, 1, -1, 3, 0],
                    [-4, -4, 5, 2, 3],
                ],
            ],
            dtype=torch.float,
        )
        chol.add_(torch.eye(5).unsqueeze(0))
        chol.requires_grad_(True)
        return self._create_chol_linear_op(chol)


class TestCholLinearOperatorMultiBatch(TestCholLinearOperator):
    seed = 0
    # Because these LTs are large, we'll skil the big tests
    should_test_sample = False
    skip_slq_tests = True

    def create_linear_op(self):
        chol = torch.tensor(
            [
                [
                    [3, 0, 0, 0, 0],
                    [-1, 2, 0, 0, 0],
                    [1, 4, 1, 0, 0],
                    [0, 2, 3, 2, 0],
                    [-4, -2, 1, 3, 4],
                ],
                [
                    [2, 0, 0, 0, 0],
                    [3, 1, 0, 0, 0],
                    [-2, 3, 2, 0, 0],
                    [-2, 1, -1, 3, 0],
                    [-4, -4, 5, 2, 3],
                ],
            ],
            dtype=torch.float,
        )
        chol = chol.repeat(3, 1, 1, 1)
        chol[1].mul_(2)
        chol[2].mul_(0.5)
        chol.add_(torch.eye(5).unsqueeze_(0).unsqueeze_(0))
        chol.requires_grad_(True)
        return self._create_chol_linear_op(chol)


class TestCholLinearOperatorUpper(TestCholLinearOperator):
    _upper = True


class TestCholLinearOperatorUpperBatch(TestCholLinearOperatorBatch):
    _upper = True


class TestCholLinearOperatorUpperMultiBatch(TestCholLinearOperatorMultiBatch):
    _upper = True


class TestCholLinearOperatorOrientation(unittest.TestCase):
    def test_pickle_without_inverse_factor_field(self) -> None:
        factor = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float64)
        op = CholLinearOperator(chol=TriangularLinearOperator(tensor=factor, upper=True))
        del op._inverse_factor
        restored = pickle.loads(pickle.dumps(op))
        rhs = torch.tensor([1.0, 0.0], dtype=factor.dtype)
        torch.testing.assert_close(restored.solve(rhs), torch.tensor([5 / 18, -1 / 18], dtype=factor.dtype))

    def test_upper_factor_numerical_accuracy(self) -> None:
        dtype = torch.float64
        factor = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=dtype)
        op = CholLinearOperator(chol=TriangularLinearOperator(tensor=factor, upper=True))
        rhs = torch.tensor([1.0, 0.0], dtype=dtype)
        expected = torch.tensor([[4.0, 2.0], [2.0, 10.0]], dtype=dtype)
        tolerance = {"rtol": 1e-12, "atol": 1e-12}

        self.assertTrue(op.upper)
        torch.testing.assert_close(op.to_dense(), expected, **tolerance)
        torch.testing.assert_close(op @ rhs, torch.tensor([4.0, 2.0], dtype=dtype), **tolerance)
        torch.testing.assert_close(op.diagonal(), torch.tensor([4.0, 10.0], dtype=dtype), **tolerance)
        torch.testing.assert_close(op.solve(rhs), torch.tensor([5 / 18, -1 / 18], dtype=dtype), **tolerance)

        with self.assertWarns(DeprecationWarning):
            op_tensor = CholLinearOperator(chol=factor)
        torch.testing.assert_close(op_tensor.to_dense(), expected, **tolerance)

    def test_diagonal_factor_inverse_stays_diagonal(self) -> None:
        diag = torch.tensor([2.0, 3.0], dtype=torch.float64)
        factor = DiagLinearOperator(diag=diag)
        op = CholLinearOperator(chol=factor, upper=True)
        inverse = op.inverse().evaluate_kernel()
        self.assertIs(op.root, factor)
        self.assertIsInstance(inverse.cholesky(), DiagLinearOperator)
        torch.testing.assert_close(inverse.cholesky().diagonal(), diag.reciprocal())
        torch.testing.assert_close(inverse.solve(diag), diag.pow(3))

    def test_upper_hadamard_matmul_and_gradient(self) -> None:
        factor = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float64, requires_grad=True)
        op = CholLinearOperator(chol=TriangularLinearOperator(tensor=factor, upper=True))
        rhs = torch.tensor([[1.0], [-2.0]], dtype=torch.float64)
        covariance = factor.mT @ factor
        actual = (op * op) @ rhs
        expected = covariance.square() @ rhs
        torch.testing.assert_close(actual, expected)
        actual_grad = torch.autograd.grad(actual.sum(), factor)[0]
        expected_grad = torch.autograd.grad(expected.sum(), factor)[0]
        torch.testing.assert_close(actual_grad, expected_grad)

    def test_structured_inverse_retains_factor_solves(self) -> None:
        factor = torch.tensor([[4.0, 2.0], [2.0, 10.0]], dtype=torch.float64)
        kron = KroneckerProductLinearOperator(factor, factor, factor)
        expected = kron.to_dense()
        rhs = torch.arange(1.0, 9.0, dtype=torch.float64).unsqueeze(-1)
        for upper in (False, True):
            with self.subTest(upper=upper):
                op = CholLinearOperator(chol=kron.cholesky(upper=upper), upper=upper)
                inverse = op.inverse().evaluate_kernel()
                with patch("torch.linalg.cholesky_ex", wraps=torch.linalg.cholesky_ex) as cholesky:
                    torch.testing.assert_close(inverse.solve(rhs), expected @ rhs)
                    cholesky.assert_not_called()
                torch.testing.assert_close(inverse @ rhs, torch.linalg.solve(expected, rhs))
                torch.testing.assert_close(inverse.inverse().to_dense(), expected)
                lower_op = inverse.cholesky()
                self.assertIsInstance(lower_op, KroneckerProductTriangularLinearOperator)
                lower = lower_op.to_dense()
                torch.testing.assert_close(lower @ lower.mT, torch.linalg.inv(expected))


if __name__ == "__main__":
    unittest.main()
