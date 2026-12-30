#!/usr/bin/env python3

import unittest
from itertools import product

import torch

from linear_operator.operators import (
    BlockDiagLinearOperator,
    BlockInterleavedLinearOperator,
    CatLinearOperator,
    DenseLinearOperator,
    DiagLinearOperator,
)
from linear_operator.test.base_test_case import BaseTestCase
from linear_operator.test.linear_operator_test_case import LinearOperatorTestCase


class _BlockSliceTestMixin:
    def test_getitem_slices(self):
        linear_op = self.create_linear_op()
        evaluated = self.evaluate_linear_op(linear_op)
        num_blocks, block_size = linear_op.num_blocks, linear_op.base_linear_op.size(-1)
        size = num_blocks * block_size
        slices = [
            slice(0, block_size),  # one block
            slice(block_size, 3 * block_size),  # two blocks
            slice(block_size, size),
            slice(0, num_blocks),  # bounds are multiples of num_blocks
            slice(num_blocks, 2 * num_blocks),
            slice(1, num_blocks + 1),
            slice(-num_blocks, None),
            slice(None, num_blocks),
            slice(None, 0),
            slice(0, size + block_size),
            slice(0, num_blocks, 1),
            slice(0, 2 * num_blocks, 2),
        ]
        for row_index, col_index in product(slices, repeat=2):
            with self.subTest(row_index=row_index, col_index=col_index):
                res = linear_op[..., row_index, col_index]
                self.assertAllClose(res.to_dense(), evaluated[..., row_index, col_index])
                if linear_op.dim() > 2:
                    res = linear_op[1, ..., row_index, col_index]
                    self.assertAllClose(res.to_dense(), evaluated[1, ..., row_index, col_index])


class TestBlockDiagLinearOperatorCatBase(_BlockSliceTestMixin, BaseTestCase, unittest.TestCase):
    # MultitaskMultivariateNormal.from_independent_mvns in GPyTorch concatenates the blocks
    seed = 0

    def create_linear_op(self):
        blocks = [DenseLinearOperator(torch.randn(1, 4, 4)) for _ in range(3)]
        return BlockDiagLinearOperator(CatLinearOperator(*blocks, dim=0))

    def evaluate_linear_op(self, linear_op):
        return torch.block_diag(*(block.tensor[0] for block in linear_op.base_linear_op.linear_ops))


class TestEmptyBlockSliceAutograd(unittest.TestCase):
    def test_empty_rows_and_columns_preserve_gradients(self):
        layouts = (BlockDiagLinearOperator, BlockInterleavedLinearOperator)
        empty_ranges = (
            (slice(1, 1), slice(None)),
            (slice(None), slice(1, 1)),
        )
        for layout, (rows, cols) in product(layouts, empty_ranges):
            with self.subTest(layout=layout.__name__, rows=rows, cols=cols):
                first = torch.randn(1, 2, 2, dtype=torch.double, requires_grad=True)
                second = torch.randn(2, 2, 2, dtype=torch.double, requires_grad=True)
                base = CatLinearOperator(DenseLinearOperator(first), DenseLinearOperator(second), dim=0)
                op = layout(base)
                result = op[rows, cols].to_dense()
                expected = op.to_dense()[rows, cols]
                torch.testing.assert_close(result, expected)
                actual_grads = torch.autograd.grad(result.sum(), (first, second))
                expected_grads = torch.autograd.grad(expected.sum(), (first, second))
                for actual, reference in zip(actual_grads, expected_grads):
                    torch.testing.assert_close(actual, reference)


class TestBlockDiagLinearOperator(_BlockSliceTestMixin, LinearOperatorTestCase, unittest.TestCase):
    seed = 0
    should_test_sample = True

    # Whether to initialize `BlockDiagLinearOperator` from a tensor or a linear operator.
    _initialize_from_tensor = False

    def create_linear_op(self):
        blocks = torch.randn(8, 4, 4)
        blocks = blocks.matmul(blocks.mT)
        blocks.add_(torch.eye(4, 4).unsqueeze_(0))

        return (
            BlockDiagLinearOperator(blocks)
            if self._initialize_from_tensor
            else BlockDiagLinearOperator(DenseLinearOperator(blocks))
        )

    def evaluate_linear_op(self, linear_op):
        blocks = linear_op.base_linear_op.tensor
        actual = torch.zeros(32, 32)
        for i in range(8):
            actual[i * 4 : (i + 1) * 4, i * 4 : (i + 1) * 4] = blocks[i]
        return actual


class TestBlockDiagLinearOperatorFromTensor(TestBlockDiagLinearOperator):
    _initialize_from_tensor = True


class TestBlockDiagLinearOperatorBatch(_BlockSliceTestMixin, LinearOperatorTestCase, unittest.TestCase):
    seed = 0
    should_test_sample = True

    def create_linear_op(self):
        blocks = torch.randn(2, 6, 4, 4)
        blocks = blocks.matmul(blocks.mT)
        blocks.add_(torch.eye(4, 4))
        return BlockDiagLinearOperator(DenseLinearOperator(blocks), block_dim=2)

    def evaluate_linear_op(self, linear_op):
        blocks = linear_op.base_linear_op.tensor
        actual = torch.zeros(2, 24, 24)
        for i in range(2):
            for j in range(6):
                actual[i, j * 4 : (j + 1) * 4, j * 4 : (j + 1) * 4] = blocks[i, j]
        return actual


class TestBlockDiagLinearOperatorMultiBatch(_BlockSliceTestMixin, LinearOperatorTestCase, unittest.TestCase):
    seed = 0
    # Because these LTs are large, we'll skil the big tests
    should_test_sample = False
    skip_slq_tests = True

    def create_linear_op(self):
        blocks = torch.randn(2, 6, 5, 4, 4)
        blocks = blocks.matmul(blocks.mT)
        blocks.add_(torch.eye(4, 4))
        blocks.detach_()
        return BlockDiagLinearOperator(DenseLinearOperator(blocks), block_dim=1)

    def evaluate_linear_op(self, linear_op):
        blocks = linear_op.base_linear_op.tensor
        actual = torch.zeros(2, 5, 24, 24)
        for i in range(2):
            for j in range(6):
                for k in range(5):
                    actual[i, k, j * 4 : (j + 1) * 4, j * 4 : (j + 1) * 4] = blocks[i, k, j]
        return actual


class TestBlockDiagLinearOperatorMetaClass(unittest.TestCase):
    def test_metaclass_constructor(self):
        k, n = 3, 5  # number of blocks, block size
        b1, b2 = 2, 3  # batch dimensions
        base_operators = [torch.randn(k, n), torch.randn(b1, b2, k, n)]
        subtest_names = ["non-batched input", "batched input"]
        # repeats tests for both batched and non-batched tensors
        for base_op, test_name in zip(base_operators, subtest_names):
            with self.subTest(test_name):
                base_diag = DiagLinearOperator(base_op)
                linear_op = BlockDiagLinearOperator(base_diag)

                # checks that metaclass constructor returns a diagonal operator
                # if a DiagLinearOperator is passed to BlockDiagLinearOperator
                self.assertEqual(type(linear_op), DiagLinearOperator)

                # matrix-vector-multiplication test
                diag_values = base_op.flatten(start_dim=-2)  # operator of non-block diagonal values
                x = torch.randn_like(diag_values)
                self.assertTrue(torch.equal(diag_values * x, (linear_op @ x.unsqueeze(-1)).squeeze(-1)))

                # checks that the representation is numerically accurate
                dense_operator = linear_op.to_dense()
                truth_operator = torch.diag_embed(diag_values)  # creates batch of diagonal operators
                self.assertTrue(torch.equal(dense_operator, truth_operator))

                with self.assertRaisesRegex(NotImplementedError, "with block_dim = -2 != -3 is not supported"):
                    # beside the dimensions not working out here, this should never
                    # be allowed as long as there is no special case for it, because
                    # matmuls with the resulting object will fail
                    BlockDiagLinearOperator(base_diag, block_dim=-2)


class TestBlockDiagLinearOperatorMatmulDiag(unittest.TestCase):
    def test_matmul_diag_broadcast(self) -> None:
        # (batch shape of the block diagonal operator, batch shape of the diagonal operator)
        for block_batch, diag_batch in [((), (2,)), ((2,), ()), ((2, 1), (1, 2)), ((2,), (2,))]:
            with self.subTest(block_batch=block_batch, diag_batch=diag_batch):
                block_op = BlockDiagLinearOperator(DenseLinearOperator(torch.randn(*block_batch, 3, 2, 2)))
                diag_op = DiagLinearOperator(torch.randn(*diag_batch, 6))
                block, diag = block_op.to_dense(), diag_op.to_dense()
                torch.testing.assert_close((block_op @ diag_op).to_dense(), block @ diag)
                torch.testing.assert_close((diag_op @ block_op).to_dense(), diag @ block)

    def test_matmul_diag_wrong_size(self) -> None:
        # The number of entries matches, but the sizes do not
        block_op = BlockDiagLinearOperator(DenseLinearOperator(torch.randn(2, 3, 2, 2)))
        diag_op = DiagLinearOperator(torch.randn(12))
        with self.assertRaises(RuntimeError):
            block_op @ diag_op
        with self.assertRaises(RuntimeError):
            diag_op @ block_op


if __name__ == "__main__":
    unittest.main()
