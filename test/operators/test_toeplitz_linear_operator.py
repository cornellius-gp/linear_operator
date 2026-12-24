#!/usr/bin/env python3

import unittest

import torch
from scipy.linalg import toeplitz as scipy_toeplitz

import linear_operator
import linear_operator.utils.toeplitz as toeplitz
from linear_operator.operators import ToeplitzLinearOperator
from linear_operator.test.linear_operator_test_case import LinearOperatorTestCase, RectangularLinearOperatorTestCase


class TestToeplitzLinearOperator(LinearOperatorTestCase, unittest.TestCase):
    seed = 1

    def create_linear_op(self):
        toeplitz_column = torch.tensor([4, 0.5, 0, 1], dtype=torch.float, requires_grad=True)
        return ToeplitzLinearOperator(toeplitz_column)

    def evaluate_linear_op(self, linear_op):
        return toeplitz.sym_toeplitz(linear_op.column)


class TestToeplitzLinearOperatorBatch(LinearOperatorTestCase, unittest.TestCase):
    seed = 0

    def create_linear_op(self):
        toeplitz_column = torch.tensor([[2, -1, 0.5, 0.25], [4, 0.5, 0, 1]], dtype=torch.float, requires_grad=True)
        return ToeplitzLinearOperator(toeplitz_column)

    def evaluate_linear_op(self, linear_op):
        return torch.cat(
            [
                toeplitz.sym_toeplitz(linear_op.column[0]).unsqueeze(0),
                toeplitz.sym_toeplitz(linear_op.column[1]).unsqueeze(0),
            ]
        )


class TestToeplitzLinearOperatorMultiBatch(LinearOperatorTestCase, unittest.TestCase):
    seed = 0

    def create_linear_op(self):
        toeplitz_column = torch.tensor([[2, -1, 0.5, 0.25], [4, 0.5, 0, 1]], dtype=torch.float)
        toeplitz_column = toeplitz_column.repeat(3, 1, 1)
        toeplitz_column.requires_grad_(True)
        return ToeplitzLinearOperator(toeplitz_column)

    def evaluate_linear_op(self, linear_op):
        return torch.cat(
            [
                toeplitz.sym_toeplitz(linear_op.column[0, 0]).unsqueeze(0),
                toeplitz.sym_toeplitz(linear_op.column[0, 1]).unsqueeze(0),
                toeplitz.sym_toeplitz(linear_op.column[1, 0]).unsqueeze(0),
                toeplitz.sym_toeplitz(linear_op.column[1, 1]).unsqueeze(0),
                toeplitz.sym_toeplitz(linear_op.column[2, 0]).unsqueeze(0),
                toeplitz.sym_toeplitz(linear_op.column[2, 1]).unsqueeze(0),
            ]
        ).view(3, 2, 4, 4)


class TestNonSymmetricToeplitzLinearOperator(RectangularLinearOperatorTestCase, unittest.TestCase):
    seed = 0

    def create_linear_op(self):
        column = torch.tensor([4, 0.5, 0, 1], dtype=torch.float, requires_grad=True)
        # The first element of the row is ignored
        row = torch.tensor([7, -1, 2, 0.3], dtype=torch.float, requires_grad=True)
        return ToeplitzLinearOperator(column, row)

    def evaluate_linear_op(self, linear_op):
        n = linear_op.size(-1)
        rows = [
            torch.stack(
                [linear_op.column[..., i - j] if i >= j else linear_op.row[..., j - i] for j in range(n)], dim=-1
            )
            for i in range(n)
        ]
        return torch.stack(rows, dim=-2)

    def test_matches_scipy(self):
        linear_op = self.create_linear_op().detach()
        column, row = linear_op.column.reshape(-1, 4).cpu(), linear_op.row.reshape(-1, 4).cpu()
        expected = torch.stack([torch.from_numpy(scipy_toeplitz(c, r)) for c, r in zip(column, row)])
        self.assertAllClose(linear_op.to_dense().cpu(), expected.view(linear_op.shape))

    def test_diagonal_and_jitter(self):
        linear_op = self.create_linear_op()
        evaluated = self.evaluate_linear_op(linear_op)
        self.assertAllClose(linear_op.diagonal(dim1=-1, dim2=-2), evaluated.diagonal(dim1=-1, dim2=-2))
        self.assertAllClose(linear_op.mT.to_dense(), evaluated.mT)
        self.assertAllClose(linear_op.add_jitter(0.4).to_dense(), evaluated + 0.4 * torch.eye(4))

    def test_solve_inv_quad_logdet(self):
        for cholesky_size in (0, 800):  # neither CG nor Cholesky may be used
            with linear_operator.settings.max_cholesky_size(cholesky_size):
                linear_op = self.create_linear_op()
                evaluated = self.evaluate_linear_op(linear_op)
                rhs = torch.randn(*linear_op.batch_shape, 4, 3)
                lhs = torch.randn(*linear_op.batch_shape, 2, 4)
                solve = torch.linalg.solve(evaluated, rhs)
                self.assertAllClose(torch.linalg.solve(linear_op, rhs), solve, rtol=1e-4, atol=1e-5)
                self.assertAllClose(linear_op.solve(rhs, lhs), lhs @ solve, rtol=1e-4, atol=1e-5)
                self.assertAllClose(
                    linear_op.mT.solve(rhs), torch.linalg.solve(evaluated.mT, rhs), rtol=1e-4, atol=1e-5
                )
                self.assertAllClose(torch.logdet(linear_op), torch.logdet(evaluated), rtol=1e-4, atol=1e-5)
                inv_quad = (rhs * solve).sum(-2)
                res, _ = linear_op.inv_quad_logdet(rhs, reduce_inv_quad=False)
                self.assertAllClose(res, inv_quad, rtol=1e-4, atol=1e-5)
                self.assertAllClose(linear_op.inv_quad(rhs), inv_quad.sum(-1), rtol=1e-4, atol=1e-5)
        vec = torch.randn(4)
        solve_vec = torch.linalg.solve(evaluated, vec.unsqueeze(-1)).squeeze(-1)
        self.assertAllClose(linear_op.solve(vec), solve_vec, rtol=1e-4, atol=1e-5)
        self.assertAllClose(linear_op.inv_quad(vec), (vec * solve_vec).sum(-1), rtol=1e-4, atol=1e-5)

    def test_svd(self):
        linear_op = self.create_linear_op()
        U, S, V = linear_op.svd()
        evaluated = self.evaluate_linear_op(linear_op)
        self.assertAllClose(S, torch.linalg.svdvals(evaluated), rtol=1e-4, atol=1e-5)
        self.assertAllClose((U.to_dense() * S.unsqueeze(-2)) @ V.to_dense().mT, evaluated, rtol=1e-4, atol=1e-5)

    def test_gradients(self):
        linear_op = self.create_linear_op()
        args = [arg.detach().double().requires_grad_(True) for arg in linear_op.representation()]
        rhs = torch.randn(*linear_op.batch_shape, 4, 2, dtype=torch.double)
        for func in (
            lambda column, row: ToeplitzLinearOperator(column, row) @ rhs,
            lambda column, row: ToeplitzLinearOperator(column, row).mT @ rhs,
            lambda column, row: ToeplitzLinearOperator(column, row).solve(rhs),
            lambda column, row: ToeplitzLinearOperator(column, row).logdet(),
        ):
            self.assertTrue(torch.autograd.gradcheck(func, args))

    def test_symmetric_decompositions_raise(self):
        linear_op = self.create_linear_op()
        rhs = torch.randn(*linear_op.batch_shape, 4, 1)
        for func in (
            linear_op.cholesky,
            linear_op.eigh,
            linear_op.root_decomposition,
            linear_op.root_inv_decomposition,
            lambda: linear_op.root_decomposition(method="lanczos"),
            lambda: linear_op.root_inv_decomposition(method="lanczos", initial_vectors=rhs),
            lambda: linear_op.pivoted_cholesky(rank=2),
            lambda: linear_op.sqrt_inv_matmul(rhs),
        ):
            with self.assertRaisesRegex(NotImplementedError, "non-symmetric"):
                func()

    def test_shape_mismatch(self):
        with self.assertRaisesRegex(ValueError, "must have the same shape"):
            ToeplitzLinearOperator(torch.ones(3), torch.ones(4))


class TestNonSymmetricToeplitzLinearOperatorBatch(TestNonSymmetricToeplitzLinearOperator):
    def create_linear_op(self):
        column = torch.tensor([[2, -1, 0.5, 0.25], [4, 0.5, 0, 1]], dtype=torch.float, requires_grad=True)
        row = torch.tensor([[2, 0.3, 1, -0.5], [4, 1, -1, 0.2]], dtype=torch.float, requires_grad=True)
        return ToeplitzLinearOperator(column, row)


class TestNonSymmetricToeplitzLinearOperatorMultiBatch(TestNonSymmetricToeplitzLinearOperator):
    def create_linear_op(self):
        column = torch.tensor([[2, -1, 0.5, 0.25], [4, 0.5, 0, 1]], dtype=torch.float).repeat(3, 1, 1)
        row = torch.tensor([[2, 0.3, 1, -0.5], [4, 1, -1, 0.2]], dtype=torch.float).repeat(3, 1, 1)
        return ToeplitzLinearOperator(column.requires_grad_(True), row.requires_grad_(True))


if __name__ == "__main__":
    unittest.main()
