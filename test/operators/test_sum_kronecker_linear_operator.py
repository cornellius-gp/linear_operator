#!/usr/bin/env python3

import unittest

import torch

from linear_operator.operators import DenseLinearOperator, KroneckerProductLinearOperator, SumKroneckerLinearOperator
from linear_operator.test.linear_operator_test_case import LinearOperatorTestCase


def kron(a, b):
    res = []
    for i in range(a.size(-2)):
        row_res = []
        for j in range(a.size(-1)):
            row_res.append(b * a[..., i, j].unsqueeze(-1).unsqueeze(-2))
        res.append(torch.cat(row_res, -1))
    return torch.cat(res, -2)


class TestSumKroneckerLinearOperator(LinearOperatorTestCase, unittest.TestCase):
    seed = 0
    should_call_lanczos = True
    should_call_cg = False
    skip_slq_tests = False

    def test_mismatched_factors(self) -> None:
        eye = torch.eye(6, dtype=torch.double)
        scale = torch.tensor(4.0, dtype=torch.double, requires_grad=True)
        lhs = KroneckerProductLinearOperator(eye[:2, :2], eye[:3, :3])
        for rhs in (
            KroneckerProductLinearOperator(eye[:2, :2], eye[:3, :3], scale.view(1, 1)),
            KroneckerProductLinearOperator(scale * eye[:3, :3], eye[:2, :2]),
        ):
            for op in (lhs + rhs, rhs + lhs):
                with self.subTest(factors=[x.shape for x in rhs.linear_ops], lhs_first=op.linear_ops[0] is lhs):
                    logdet = op.logdet()
                    torch.testing.assert_close(logdet, 6 * (1 + scale).log())
                    (grad,) = torch.autograd.grad(logdet, scale, retain_graph=True)
                    torch.testing.assert_close(grad, 6 / (1 + scale))

    def test_explicit_sum_does_not_drop_factors(self) -> None:
        lhs = KroneckerProductLinearOperator(torch.eye(2), torch.eye(3))
        rhs = KroneckerProductLinearOperator(torch.eye(2), torch.eye(3), 4 * torch.eye(1))
        with self.assertRaises(ValueError):
            SumKroneckerLinearOperator(lhs, rhs).logdet()

    def create_linear_op(self):
        a = torch.tensor([[4, 0, 2], [0, 3, -1], [2, -1, 3]], dtype=torch.float)
        b = torch.tensor([[2, 1], [1, 2]], dtype=torch.float)
        c = torch.tensor([[4, 0.5, 1], [0.5, 4, -1], [1, -1, 3]], dtype=torch.float)
        d = torch.tensor([[1.2, 0.75], [0.75, 1.2]], dtype=torch.float)

        a.requires_grad_(True)
        b.requires_grad_(True)
        c.requires_grad_(True)
        d.requires_grad_(True)
        kp_lt_1 = KroneckerProductLinearOperator(DenseLinearOperator(a), DenseLinearOperator(b))
        kp_lt_2 = KroneckerProductLinearOperator(DenseLinearOperator(c), DenseLinearOperator(d))

        return SumKroneckerLinearOperator(kp_lt_1, kp_lt_2)

    def evaluate_linear_op(self, linear_op):
        res1 = kron(
            linear_op.linear_ops[0].linear_ops[0].tensor,
            linear_op.linear_ops[0].linear_ops[1].tensor,
        )
        res2 = kron(
            linear_op.linear_ops[1].linear_ops[0].tensor,
            linear_op.linear_ops[1].linear_ops[1].tensor,
        )
        return res1 + res2
