#!/usr/bin/env python3

import unittest
from unittest import mock

import torch

from linear_operator import settings
from linear_operator.operators import (
    ConstantDiagLinearOperator,
    DenseLinearOperator,
    DiagLinearOperator,
    KroneckerProductAddedDiagLinearOperator,
    KroneckerProductDiagLinearOperator,
    KroneckerProductLinearOperator,
)
from linear_operator.test.linear_operator_test_case import LinearOperatorTestCase


class TestKroneckerProductAddedDiagLinearOperator(unittest.TestCase, LinearOperatorTestCase):
    # this lazy tensor has an explicit inverse so we don't need to run these
    skip_slq_tests = True
    tolerances = {
        **LinearOperatorTestCase.tolerances,
        # eigh (used in Kronecker algebra) yields less precise solves
        "grad": {"rtol": 0.03, "atol": 1e-4},
        "solve": {"rtol": 0.02, "atol": 1e-4},
    }

    def create_linear_op(self):
        a = torch.tensor([[4, 0, 2], [0, 3, -1], [2, -1, 3]], dtype=torch.float)
        b = torch.tensor([[2, 1], [1, 2]], dtype=torch.float)
        c = torch.tensor(
            [[4, 0.5, 1, 0], [0.5, 4, -1, 0], [1, -1, 3, 0], [0, 0, 0, 4]],
            dtype=torch.float,
        )
        d = 0.5 * torch.rand(24, dtype=torch.float)
        a.requires_grad_(True)
        b.requires_grad_(True)
        c.requires_grad_(True)
        d.requires_grad_(True)
        kp_linear_op = KroneckerProductLinearOperator(
            DenseLinearOperator(a), DenseLinearOperator(b), DenseLinearOperator(c)
        )
        diag_linear_op = DiagLinearOperator(d)
        return KroneckerProductAddedDiagLinearOperator(kp_linear_op, diag_linear_op)

    def evaluate_linear_op(self, linear_op):
        tensor = linear_op._linear_op.to_dense()
        diag = linear_op._diag_tensor._diag
        return tensor + torch.diag_embed(diag)


class TestKroneckerProductAddedKroneckerDiagLinearOperator(TestKroneckerProductAddedDiagLinearOperator):
    # this lazy tensor has an explicit inverse so we don't need to run these
    skip_slq_tests = True
    should_call_cg = False
    should_call_lanczos = False

    def create_linear_op(self):
        a = torch.tensor([[4, 0, 2], [0, 3, -1], [2, -1, 3]], dtype=torch.float)
        b = torch.tensor([[2, 1], [1, 2]], dtype=torch.float)
        c = torch.tensor(
            [[4, 0.5, 1, 0], [0.5, 4, -1, 0], [1, -1, 3, 0], [0, 0, 0, 4]],
            dtype=torch.float,
        )
        d = torch.tensor([2, 1, 3], dtype=torch.float)
        e = torch.tensor([5], dtype=torch.float)
        f = torch.tensor([2.5], dtype=torch.float)
        a.requires_grad_(True)
        b.requires_grad_(True)
        c.requires_grad_(True)
        d.requires_grad_(True)
        e.requires_grad_(True)
        f.requires_grad_(True)
        kp_linear_op = KroneckerProductLinearOperator(
            DenseLinearOperator(a), DenseLinearOperator(b), DenseLinearOperator(c)
        )
        diag_linear_op = KroneckerProductDiagLinearOperator(
            DiagLinearOperator(d),
            ConstantDiagLinearOperator(e, diag_shape=2),
            ConstantDiagLinearOperator(f, diag_shape=4),
        )
        return KroneckerProductAddedDiagLinearOperator(kp_linear_op, diag_linear_op)

    def test_root_inv_decomposition_with_kronecker_noise(self) -> None:
        linear_op = self.create_linear_op()
        rhs = torch.eye(linear_op.size(-1), dtype=linear_op.dtype)
        # Use the structured inverse root while keeping the individual factors small enough for eigh.
        with settings.max_cholesky_size(4):
            actual = linear_op.root_inv_decomposition().matmul(rhs)
        expected = torch.linalg.solve(self.evaluate_linear_op(linear_op), rhs)
        torch.testing.assert_close(actual, expected)

        noise = linear_op.diag_tensor.representation()
        torch.testing.assert_close(
            torch.autograd.grad(actual.trace(), noise), torch.autograd.grad(expected.trace(), noise)
        )


class TestKroneckerProductAddedKroneckerConstDiagLinearOperator(TestKroneckerProductAddedKroneckerDiagLinearOperator):
    should_call_lanczos = True

    def create_linear_op(self):
        a = torch.tensor([[4, 0, 2], [0, 3, -1], [2, -1, 3]], dtype=torch.float)
        b = torch.tensor([[2, 1], [1, 2]], dtype=torch.float)
        c = torch.tensor(
            [[4, 0.5, 1, 0], [0.5, 4, -1, 0], [1, -1, 3, 0], [0, 0, 0, 4]],
            dtype=torch.float,
        )
        d = torch.tensor([2], dtype=torch.float)
        e = torch.tensor([5], dtype=torch.float)
        f = torch.tensor([2.5], dtype=torch.float)
        a.requires_grad_(True)
        b.requires_grad_(True)
        c.requires_grad_(True)
        d.requires_grad_(True)
        e.requires_grad_(True)
        f.requires_grad_(True)
        kp_linear_op = KroneckerProductLinearOperator(
            DenseLinearOperator(a), DenseLinearOperator(b), DenseLinearOperator(c)
        )
        diag_linear_op = KroneckerProductDiagLinearOperator(
            ConstantDiagLinearOperator(d, diag_shape=3),
            ConstantDiagLinearOperator(e, diag_shape=2),
            ConstantDiagLinearOperator(f, diag_shape=4),
        )
        return KroneckerProductAddedDiagLinearOperator(kp_linear_op, diag_linear_op)

    def test_index_inverse_with_batched_constant_noise(self) -> None:
        factor = torch.tensor([[1.0, 0.25], [0.25, 1.0]], dtype=torch.double)
        scales = factor.new_tensor([[[2.0]], [[0.5]]])
        noise = KroneckerProductDiagLinearOperator(
            ConstantDiagLinearOperator(scales, diag_shape=2),
            ConstantDiagLinearOperator(factor.new_tensor([1.5]), diag_shape=2),
        )
        linear_op = KroneckerProductLinearOperator(factor, factor) + noise
        with settings.max_cholesky_size(2):
            inverse = linear_op.root_inv_decomposition()

        matrix = torch.kron(factor, factor) + (1.5 * scales.unsqueeze(-1)) * torch.eye(4, dtype=factor.dtype)
        expected = torch.linalg.solve(matrix, factor.new_tensor([0.0, 1.0, 0.0, 0.0]))
        self.assertEqual(inverse.shape, matrix.shape)
        # A single entry only needs two rows of the inverse root.
        with mock.patch.object(KroneckerProductLinearOperator, "to_dense", side_effect=AssertionError):
            torch.testing.assert_close(inverse[..., 0, 1], expected[..., 0])


class TestKroneckerProductAddedConstDiagLinearOperator(TestKroneckerProductAddedDiagLinearOperator):
    should_call_cg = False
    should_call_lanczos = False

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
        diag_linear_op = ConstantDiagLinearOperator(
            torch.tensor([0.25], dtype=torch.float, requires_grad=True),
            kp_linear_op.shape[-1],
        )
        return KroneckerProductAddedDiagLinearOperator(kp_linear_op, diag_linear_op)

    def test_if_cholesky_used(self):
        linear_op = self.create_linear_op()
        rhs = torch.randn(linear_op.size(-1))
        # Check that cholesky is not called
        with mock.patch.object(linear_op, "cholesky") as chol_mock:
            self._test_solve(rhs, cholesky=False)
            chol_mock.assert_not_called()

    def test_root_inv_decomposition_no_cholesky(self):
        with settings.max_cholesky_size(0):
            linear_op = self.create_linear_op()
            test_mat = torch.randn(*linear_op.batch_shape, linear_op.size(-1), 5)
            # Check that cholesky is not called
            with mock.patch.object(linear_op, "cholesky") as chol_mock:
                root_approx = linear_op.root_inv_decomposition()
                res = root_approx.matmul(test_mat)
                actual = torch.linalg.solve(linear_op.to_dense(), test_mat)
                self.assertAllClose(res, actual, rtol=0.05, atol=0.02)
                chol_mock.assert_not_called()


class TestConstantKroneckerDiagonalLogdet(unittest.TestCase):
    def test_logdet_and_noise_derivatives(self):
        for dtype in (torch.float32, torch.float64):
            for constants in ((2.0, 3.0), (0.0, 3.0), (-2.0, -3.0)):
                with self.subTest(dtype=dtype, constants=constants):
                    a = torch.tensor([[2.0, 0.2], [0.2, 3.0]], dtype=dtype)
                    b = torch.tensor([[1.5, 0.3], [0.3, 2.5]], dtype=dtype)
                    noise = torch.tensor(constants, dtype=dtype, requires_grad=True)
                    kron = KroneckerProductLinearOperator(a, b)
                    diag = KroneckerProductDiagLinearOperator(
                        ConstantDiagLinearOperator(noise[:1], diag_shape=2),
                        ConstantDiagLinearOperator(noise[1:], diag_shape=2),
                    )
                    linear_op = KroneckerProductAddedDiagLinearOperator(kron, diag)
                    dense = torch.kron(a, b) + noise.prod() * torch.eye(4, dtype=dtype)
                    with settings.max_cholesky_size(0):
                        actual = linear_op.logdet()
                    expected = torch.linalg.slogdet(dense).logabsdet
                    torch.testing.assert_close(actual, expected)
                    actual_grad = torch.autograd.grad(actual, noise, create_graph=True)[0]
                    expected_grad = torch.autograd.grad(expected, noise, create_graph=True)[0]
                    torch.testing.assert_close(actual_grad, expected_grad)
                    actual_hessian = torch.stack(
                        [torch.autograd.grad(g, noise, retain_graph=True)[0] for g in actual_grad]
                    )
                    expected_hessian = torch.stack(
                        [torch.autograd.grad(g, noise, retain_graph=True)[0] for g in expected_grad]
                    )
                    torch.testing.assert_close(actual_hessian, expected_hessian)


if __name__ == "__main__":
    unittest.main()
