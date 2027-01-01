#!/usr/bin/env python3

import unittest
from unittest.mock import patch

import torch

from linear_operator.operators import IdentityLinearOperator, ZeroLinearOperator
from linear_operator.test.utils import approx_equal


class TestZeroLinearOperator(unittest.TestCase):
    def test_mul_broadcasts_zero_operator(self):
        device = torch.device("cpu")
        op = IdentityLinearOperator(3, batch_shape=torch.Size([2]), device=device, dtype=torch.float64)
        zero = ZeroLinearOperator(3, 3, device=device, dtype=torch.float32)
        expected = zero.to_dense().expand(op.shape)
        for result in (op * zero, zero * op, torch.mul(op, zero), torch.mul(zero, op)):
            self.assertIsInstance(result, ZeroLinearOperator)
            torch.testing.assert_close(result.to_dense(), expected)

        incompatible = ZeroLinearOperator(4, 4)
        for left, right in ((op, incompatible), (incompatible, op)):
            with self.assertRaises(RuntimeError):
                left * right

    def test_constructor_uses_torch_defaults(self):
        default_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            with torch.device("meta"):
                implicit = ZeroLinearOperator(2, 3)
                explicit = ZeroLinearOperator(2, 3, device=torch.device("cpu"), dtype=torch.float32)
        finally:
            torch.set_default_dtype(default_dtype)

        implicit_dense = implicit.to_dense()
        self.assertEqual(implicit_dense.device, torch.device("meta"))
        self.assertEqual(implicit_dense.dtype, torch.float64)
        torch.testing.assert_close(explicit.to_dense(), torch.zeros(2, 3, device="cpu", dtype=torch.float32))

    def test_to_device(self):
        zero = ZeroLinearOperator(2, 4, 4, dtype=torch.float64, device=torch.device("meta"))
        expected = torch.zeros(2, 4, 4, dtype=torch.float64)
        for converted in (zero.to("cpu"), zero.to(device="cpu"), zero.to(torch.device("cpu"))):
            self.assertEqual(converted.device, torch.device("cpu"))
            torch.testing.assert_close(converted.to_dense(), expected)

    def test_cpu_and_cuda(self):
        zero = ZeroLinearOperator(2, 4, 4, dtype=torch.float64, device=torch.device("meta"))
        converted = zero.cpu()
        self.assertEqual((converted.dtype, converted.device), (torch.float64, torch.device("cpu")))
        torch.testing.assert_close(converted.to_dense(), torch.zeros(2, 4, 4, dtype=torch.float64))

        # The operator allocates no memory, so the CUDA metadata can be checked without a GPU.
        for device_id, index in ((None, 1), (0, 0), ("cuda:2", 2), (torch.device("cuda", 3), 3)):
            with self.subTest(device_id=device_id), patch("torch.cuda.current_device", return_value=1):
                converted = zero.cuda(device_id)
                self.assertEqual(converted.shape, zero.shape)
                self.assertEqual((converted.dtype, converted.device), (torch.float64, torch.device("cuda", index)))

    def test_clone_and_detach_preserve_metadata(self):
        zero = ZeroLinearOperator(2, 4, 4, dtype=torch.float64, device=torch.device("meta"))
        for result in (zero.clone(), zero.detach()):
            self.assertEqual(result.shape, zero.shape)
            self.assertEqual(result.dtype, zero.dtype)
            self.assertEqual(result.device, zero.device)

    def test_logdet_edge_cases(self):
        for shape in ((0, 0), (2, 0, 0), (0, 4, 4)):
            zero = ZeroLinearOperator(*shape, dtype=torch.float64)
            torch.testing.assert_close(zero.logdet(), torch.logdet(zero.to_dense()))

        with self.assertRaisesRegex(RuntimeError, "square matrices"):
            ZeroLinearOperator(2, 3, 4).logdet()
        for dtype in (torch.bool, torch.int64):
            with self.assertRaisesRegex(RuntimeError, "floating-point or complex"):
                ZeroLinearOperator(4, 4, dtype=dtype).logdet()

    def test_dtype_device_preservation(self):
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for device in devices:
            for dtype in (torch.float32, torch.float64):
                with self.subTest(device=device, dtype=dtype):
                    zero = ZeroLinearOperator(2, 4, 4, dtype=dtype, device=device)
                    dense = torch.zeros(2, 4, 4, dtype=dtype, device=device)
                    indices = torch.tensor([0, 1], device=device)
                    outputs = (
                        (zero.to_dense(), dense),
                        (zero[0].to_dense(), dense[0]),
                        (zero[:, 1, :], dense[:, 1, :]),
                        (zero[:, indices, indices], dense[:, indices, indices]),
                        (zero[0, 1, 2], dense[0, 1, 2]),
                        (zero.transpose(-1, -2).to_dense(), dense.mT),
                        (zero.transpose(0, 1).to_dense(), dense.transpose(0, 1)),
                        (zero.logdet(), torch.full((2,), -torch.inf, dtype=dtype, device=device)),
                        (zero.to(device).to_dense(), dense),
                        (
                            ZeroLinearOperator(2, 3, 4, 4, dtype=dtype, device=device).permute(1, 0, 2, 3).to_dense(),
                            torch.zeros(3, 2, 4, 4, dtype=dtype, device=device),
                        ),
                    )
                    for actual, expected in outputs:
                        torch.testing.assert_close(actual, expected)
                    converted = zero.type(torch.float64 if dtype == torch.float32 else torch.float32)
                    self.assertEqual(converted.device, device)
                    self.assertEqual(converted.dtype, torch.float64 if dtype == torch.float32 else torch.float32)

    def test_to_dense(self):
        lv = ZeroLinearOperator(5, 4, 3)
        actual = torch.zeros(5, 4, 3)
        res = lv.to_dense()
        self.assertLess(torch.linalg.norm(res - actual), 1e-4)

    def test_getitem(self):
        lv = ZeroLinearOperator(5, 4, 3)

        res_one = lv[0].to_dense()
        self.assertLess(torch.linalg.norm(res_one - torch.zeros(4, 3)), 1e-4)
        res_two = lv[:, 1, :]
        self.assertLess(torch.linalg.norm(res_two - torch.zeros(5, 3)), 1e-4)
        res_three = lv[:, :, 2]
        self.assertLess(torch.linalg.norm(res_three - torch.zeros(5, 4)), 1e-4)

    def test_getitem_complex(self):
        lv = ZeroLinearOperator(5, 4, 3)

        res_one = lv[[0, 1]].to_dense()
        self.assertLess(torch.linalg.norm(res_one - torch.zeros(2, 4, 3)), 1e-4)
        res_two = lv[:, [0, 1], :].to_dense()
        self.assertLess(torch.linalg.norm(res_two - torch.zeros(5, 2, 3)), 1e-4)
        res_three = lv[:, :, [0, 2]].to_dense()
        self.assertLess(torch.linalg.norm(res_three - torch.zeros(5, 4, 2)), 1e-4)

    def test_getitem_ellipsis(self):
        lv = ZeroLinearOperator(5, 4, 3)

        res_one = lv[[0, 1]].to_dense()
        self.assertLess(torch.linalg.norm(res_one - torch.zeros(2, 4, 3)), 1e-4)
        res_two = lv[:, [0, 1], ...].to_dense()
        self.assertLess(torch.linalg.norm(res_two - torch.zeros(5, 2, 3)), 1e-4)
        res_three = lv[..., [0, 2]].to_dense()
        self.assertLess(torch.linalg.norm(res_three - torch.zeros(5, 4, 2)), 1e-4)

    def test_get_item_tensor_index(self):
        # Tests the default LV.__getitem__ behavior
        linear_op = ZeroLinearOperator(5, 5)
        evaluated = linear_op.to_dense()

        index = (torch.tensor([0, 0, 1, 2]), torch.tensor([0, 1, 0, 2]))
        self.assertTrue(approx_equal(linear_op[index], evaluated[index]))
        index = (torch.tensor([0, 0, 1, 2]), slice(None, None, None))
        self.assertTrue(approx_equal(linear_op[index].to_dense(), evaluated[index]))
        index = (slice(None, None, None), torch.tensor([0, 0, 1, 2]))
        self.assertTrue(approx_equal(linear_op[index].to_dense(), evaluated[index]))
        index = (Ellipsis, slice(None, None, None), torch.tensor([0, 0, 1, 2]))
        self.assertTrue(approx_equal(linear_op[index].to_dense(), evaluated[index]))
        index = (Ellipsis, torch.tensor([0, 0, 1, 2]))
        self.assertTrue(approx_equal(linear_op[index].to_dense(), evaluated[index]))

    def test_get_item_tensor_index_on_batch(self):
        # Tests the default LV.__getitem__ behavior
        linear_op = ZeroLinearOperator(3, 5, 5)
        evaluated = linear_op.to_dense()

        index = (
            torch.tensor([0, 1, 1, 0]),
            torch.tensor([0, 1, 0, 2]),
            torch.tensor([1, 2, 0, 1]),
        )
        self.assertTrue(approx_equal(linear_op[index], evaluated[index]))
        index = (
            torch.tensor([0, 1, 1, 0]),
            torch.tensor([0, 1, 0, 2]),
            slice(None, None, None),
        )
        self.assertTrue(approx_equal(linear_op[index], evaluated[index]))
        index = (
            torch.tensor([0, 1, 1]),
            slice(None, None, None),
            torch.tensor([0, 1, 2]),
        )
        self.assertTrue(approx_equal(linear_op[index], evaluated[index]))
        index = (
            slice(None, None, None),
            torch.tensor([0, 1, 1, 0]),
            torch.tensor([0, 1, 0, 2]),
        )
        self.assertTrue(approx_equal(linear_op[index], evaluated[index]))
        index = (
            torch.tensor([0, 0, 1, 1]),
            slice(None, None, None),
            slice(None, None, None),
        )
        self.assertTrue(approx_equal(linear_op[index].to_dense(), evaluated[index]))
        index = (
            slice(None, None, None),
            torch.tensor([0, 0, 1, 2]),
            torch.tensor([0, 0, 1, 1]),
        )
        self.assertTrue(approx_equal(linear_op[index], evaluated[index]))
        index = (
            torch.tensor([0, 1, 1, 0]),
            torch.tensor([0, 1, 0, 2]),
            slice(None, None, None),
        )
        self.assertTrue(approx_equal(linear_op[index], evaluated[index]))
        index = (
            torch.tensor([0, 0, 1, 0]),
            slice(None, None, None),
            torch.tensor([0, 0, 1, 1]),
        )
        self.assertTrue(approx_equal(linear_op[index], evaluated[index]))
        index = (Ellipsis, torch.tensor([0, 1, 1, 0]))
        self.assertTrue(approx_equal(linear_op[index].to_dense(), evaluated[index]))

    def test_add_diagonal(self):
        diag = torch.tensor(1.5)
        res = ZeroLinearOperator(5, 5).add_diagonal(diag).to_dense()
        actual = torch.eye(5).mul(1.5)
        self.assertTrue(approx_equal(res, actual))

        diag = torch.tensor([1.5])
        res = ZeroLinearOperator(5, 5).add_diagonal(diag).to_dense()
        actual = torch.eye(5).mul(1.5)
        self.assertTrue(approx_equal(res, actual))

        diag = torch.tensor([1.5, 1.3, 1.2, 1.1, 2.0])
        res = ZeroLinearOperator(5, 5).add_diagonal(diag).to_dense()
        actual = torch.diag_embed(diag)
        self.assertTrue(approx_equal(res, actual))

        diag = torch.tensor(1.5)
        res = ZeroLinearOperator(2, 5, 5).add_diagonal(diag).to_dense()
        actual = torch.eye(5).repeat(2, 1, 1).mul(1.5)
        self.assertTrue(approx_equal(res, actual))

        diag = torch.tensor([1.5])
        res = ZeroLinearOperator(2, 5, 5).add_diagonal(diag).to_dense()
        actual = torch.eye(5).repeat(2, 1, 1).mul(1.5)
        self.assertTrue(approx_equal(res, actual))

        diag = torch.tensor([1.5, 1.3, 1.2, 1.1, 2.0])
        res = ZeroLinearOperator(2, 5, 5).add_diagonal(diag).to_dense()
        actual = torch.diag_embed(diag).repeat(2, 1, 1)
        self.assertTrue(approx_equal(res, actual))

        diag = torch.tensor([[1.5, 1.3, 1.2, 1.1, 2.0], [0, 1, 2, 1, 1]])
        res = ZeroLinearOperator(2, 5, 5).add_diagonal(diag).to_dense()
        actual = torch.diag_embed(diag)
        self.assertTrue(approx_equal(res, actual))

    def test_matmul(self):
        zero = ZeroLinearOperator(5, 4, 3)
        lazy_square = ZeroLinearOperator(5, 3, 3)
        actual = torch.zeros(5, 4, 3)
        product = zero.matmul(lazy_square)
        self.assertTrue(approx_equal(product, actual))

        tensor_square = torch.eye(3, dtype=float).repeat(5, 1, 1)
        product = zero._matmul(tensor_square)
        self.assertTrue(approx_equal(product, actual))
        self.assertEqual(product.dtype, tensor_square.dtype)

        tensor_square = torch.eye(4).repeat(5, 1, 1)
        actual = torch.zeros(5, 3, 4)
        product = zero._t_matmul(tensor_square)
        self.assertTrue(approx_equal(product, actual))


if __name__ == "__main__":
    unittest.main()
