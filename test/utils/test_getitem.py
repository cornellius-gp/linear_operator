#!/usr/bin/env python3

import unittest
from itertools import product

import torch

from linear_operator.operators import CatLinearOperator, DenseLinearOperator, IdentityLinearOperator
from linear_operator.utils.getitem import _compute_getitem_size, _convert_indices_to_tensors


class TestGetitem(unittest.TestCase):
    def test_boolean_mask(self) -> None:
        op = IdentityLinearOperator(4)
        mask = [True, False, False, True]
        torch.testing.assert_close(op[:, mask].to_dense(), torch.eye(4)[:, mask])
        with self.assertRaises(IndexError):
            op[:, mask[:-1]]

    def test_boolean_mask_with_tensor_index(self) -> None:
        dense = torch.arange(24.0).reshape(2, 3, 4)
        op = DenseLinearOperator(dense)
        mask = torch.tensor([False, True, True])
        cols = torch.tensor([3, 0])
        torch.testing.assert_close(op[..., mask, cols], dense[..., mask, cols])

    def test_boolean_mask_across_components(self) -> None:
        dense = torch.arange(12.0).reshape(3, 4)
        op = CatLinearOperator(DenseLinearOperator(dense[:, :2]), DenseLinearOperator(dense[:, 2:]), dim=-1)
        mask = torch.tensor([True, False, True, False])
        torch.testing.assert_close(op[..., mask].to_dense(), dense[..., mask])
        empty = torch.zeros(4, dtype=torch.bool)
        torch.testing.assert_close(op[:, empty].to_dense(), dense[:, empty])
        torch.testing.assert_close(op[[0], empty], dense[[0], empty])

    def test_compute_getitem_size(self):
        a = torch.tensor(0.0).expand(5, 5, 5, 5, 5)

        for indices in product(
            [torch.tensor([0, 1, 1, 0]), slice(None, None, None), 1, slice(0, 2, None)],
            repeat=5,
        ):
            res = _compute_getitem_size(a, indices)
            actual = a[indices].shape
            self.assertEqual(res, actual)

    def test_convert_indices_to_tensors(self):
        a = torch.randn(5, 5, 5, 5, 5)

        for indices in product(
            [torch.tensor([0, 1, 1, 0]), slice(None, None, None), 1, slice(0, 2, None)],
            repeat=5,
        ):
            if not any(torch.is_tensor(index) for index in indices):
                continue
            new_indices = _convert_indices_to_tensors(a, indices)
            self.assertTrue(all(torch.is_tensor(index) for index in new_indices))
            self.assertTrue(torch.equal(a[indices], a[new_indices]))
