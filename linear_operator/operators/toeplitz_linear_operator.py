#!/usr/bin/env python3
from __future__ import annotations

import torch
from torch import Tensor

from linear_operator.operators._linear_operator import IndexType, LinearOperator
from linear_operator.operators.dense_linear_operator import to_linear_operator

from linear_operator.utils.memoize import cached
from linear_operator.utils.toeplitz import (
    sym_toeplitz_derivative_quadratic_form,
    sym_toeplitz_matmul,
    toeplitz_derivative_quadratic_form,
    toeplitz_matmul,
)


class ToeplitzLinearOperator(LinearOperator):
    r"""
    A (batch of) square Toeplitz matrices, represented by the first column and, optionally, the first row.
    Matrix-vector products take :math:`O(N \log N)` time.

    If :attr:`row` is omitted, the matrix is symmetric and is assumed to be positive definite, as is the
    case for the other LinearOperators.

    If :attr:`row` is supplied, the matrix is treated as non-symmetric, even if the two vectors are equal. Then

    * :meth:`solve`, :meth:`inv_quad`, :meth:`logdet` and :meth:`svd` factorize the dense matrix, which takes
      :math:`O(N^3)` time and :math:`O(N^2)` memory, and
    * decompositions that only exist for symmetric matrices (e.g. :meth:`cholesky`, :meth:`eigh`) raise a
      :obj:`NotImplementedError`.

    :param column: The first column (... x N).
    :param row: The first row (... x N), of the same shape as :attr:`column`. Its first element is ignored:
        the diagonal is given by `column[..., 0]`. This is the convention of :func:`scipy.linalg.toeplitz`.
    """

    def __init__(self, column: Tensor, row: Tensor | None = None):
        if row is None:
            super().__init__(column)
        else:
            if row.shape != column.shape:
                raise ValueError(
                    f"column and row must have the same shape. Got {tuple(column.shape)} and {tuple(row.shape)}."
                )
            super().__init__(column, row)
        self.column = column
        self.row = row

    @property
    def _full_row(self) -> Tensor:
        """The first row, with the diagonal element taken from the column."""
        return torch.cat([self.column[..., :1], self.row[..., 1:]], dim=-1)

    def _raise_if_nonsymmetric(self, name: str) -> None:
        if self.row is not None:
            raise NotImplementedError(f"{name} is not implemented for a non-symmetric ToeplitzLinearOperator.")

    def _cholesky(
        self: LinearOperator, upper: bool | None = False  # shape: (*batch, N, N)
    ) -> LinearOperator:  # shape: (*batch, N, N)
        self._raise_if_nonsymmetric("cholesky")
        return super()._cholesky(upper=upper)

    def _diagonal(
        self: LinearOperator,  # shape: (..., M, N)
    ) -> torch.Tensor:  # shape: (..., N)
        diag_term = self.column[..., 0]
        if self.column.ndimension() > 1:
            diag_term = diag_term.unsqueeze(-1)
        return diag_term.expand(*self.column.size())

    def _expand_batch(
        self: LinearOperator, batch_shape: torch.Size | list[int]  # shape: (..., M, N)
    ) -> LinearOperator:  # shape: (..., M, N)
        return self.__class__(*(arg.expand(*batch_shape, arg.size(-1)) for arg in self._args))

    def _get_indices(self, row_index: IndexType, col_index: IndexType, *batch_indices: IndexType) -> torch.Tensor:
        if self.row is not None:
            offset = row_index - col_index
            return torch.where(
                offset >= 0,
                self.column[(*batch_indices, offset.clamp_min(0))],
                self.row[(*batch_indices, offset.neg().clamp_min(0))],
            )
        toeplitz_indices = (row_index - col_index).fmod(self.size(-1)).abs().long()
        return self.column[(*batch_indices, toeplitz_indices)]

    def _matmul(
        self: LinearOperator,  # shape: (*batch, M, N)
        rhs: torch.Tensor,  # shape: (*batch2, N, C) or (*batch2, N)
    ) -> torch.Tensor:  # shape: (..., M, C) or (..., M)
        if self.row is not None:
            return toeplitz_matmul(self.column, self._full_row, rhs)
        return sym_toeplitz_matmul(self.column, rhs)

    def _root_decomposition(
        self: LinearOperator,  # shape: (..., N, N)
    ) -> Tensor | LinearOperator:  # shape: (..., N, N)
        self._raise_if_nonsymmetric("root_decomposition")
        return super()._root_decomposition()

    def _root_inv_decomposition(
        self: LinearOperator,  # shape: (*batch, N, N)
        initial_vectors: Tensor | None = None,
        test_vectors: Tensor | None = None,
    ) -> Tensor | LinearOperator:  # shape: (..., N, N)
        self._raise_if_nonsymmetric("root_inv_decomposition")
        return super()._root_inv_decomposition(initial_vectors=initial_vectors, test_vectors=test_vectors)

    def _svd(
        self: LinearOperator,  # shape: (*batch, N, N)
    ) -> tuple[LinearOperator, Tensor, LinearOperator]:  # shape: (*batch, N, N), (..., N), (*batch, N, N)
        if self.row is None:
            return super()._svd()
        U, S, Vh = torch.linalg.svd(self.to_dense())
        return to_linear_operator(U), S, to_linear_operator(Vh.mT)

    def _symeig(
        self: LinearOperator,  # shape: (*batch, N, N)
        eigenvectors: bool = False,
        return_evals_as_lazy: bool | None = False,
    ) -> tuple[Tensor, LinearOperator | None]:  # shape: (*batch, M), (*batch, N, M)
        self._raise_if_nonsymmetric("eigh")
        return super()._symeig(eigenvectors=eigenvectors, return_evals_as_lazy=return_evals_as_lazy)

    def _t_matmul(
        self: LinearOperator,  # shape: (*batch, M, N)
        rhs: Tensor | LinearOperator,  # shape: (*batch2, M, P)
    ) -> LinearOperator | Tensor:  # shape: (..., N, P)
        if self.row is not None:
            return toeplitz_matmul(self._full_row, self.column, rhs)
        # Matrix is symmetric
        return self._matmul(rhs)

    def _bilinear_derivative(self, left_vecs: Tensor, right_vecs: Tensor) -> tuple[Tensor | None, ...]:
        if left_vecs.ndimension() == 1:
            left_vecs = left_vecs.unsqueeze(1)
            right_vecs = right_vecs.unsqueeze(1)

        if self.row is not None:
            column_grad, row_grad = toeplitz_derivative_quadratic_form(left_vecs, right_vecs)
            return column_grad.sum_to_size(self.column.shape), row_grad.sum_to_size(self.row.shape)

        res = sym_toeplitz_derivative_quadratic_form(left_vecs, right_vecs)

        # Collapse any expanded broadcast dimensions
        if res.dim() > self.column.dim():
            res = res.view(-1, *self.column.shape).sum(0)

        return (res,)

    def _size(self) -> torch.Size:
        return torch.Size((*self.column.shape, self.column.size(-1)))

    def _transpose_nonbatch(
        self: LinearOperator,  # shape: (*batch, M, N)
    ) -> LinearOperator:  # shape: (*batch, N, M)
        if self.row is not None:
            return ToeplitzLinearOperator(self._full_row, self.column)
        return ToeplitzLinearOperator(self.column)

    def add_jitter(
        self: LinearOperator, jitter_val: float = 1e-3  # shape: (*batch, N, N)
    ) -> LinearOperator:  # shape: (*batch, N, N)
        jitter = torch.zeros_like(self.column)
        jitter.narrow(-1, 0, 1).fill_(jitter_val)
        return ToeplitzLinearOperator(self.column.add(jitter), self.row)

    def inv_quad(
        self: LinearOperator,  # shape: (*batch, N, N)
        inv_quad_rhs: Tensor,  # shape: (*batch, N, M) or (*batch, N)
        reduce_inv_quad: bool = True,
    ) -> Tensor:  # shape: (*batch, M) or (*batch)
        if self.row is None:
            return super().inv_quad(inv_quad_rhs, reduce_inv_quad=reduce_inv_quad)
        return self.inv_quad_logdet(inv_quad_rhs, logdet=False, reduce_inv_quad=reduce_inv_quad)[0]

    def inv_quad_logdet(
        self: LinearOperator,  # shape: (*batch, N, N)
        inv_quad_rhs: Tensor | None = None,  # shape: (*batch, N, M) or (*batch, N)
        logdet: bool | None = False,
        reduce_inv_quad: bool | None = True,
    ) -> tuple[  # fmt: off
        Tensor | None,  # shape: (*batch, M) or (*batch) or (0)
        Tensor | None,  # shape: (...)
    ]:  # fmt: on
        if self.row is None:
            return super().inv_quad_logdet(inv_quad_rhs, logdet=logdet, reduce_inv_quad=reduce_inv_quad)
        inv_quad_term = torch.zeros([], dtype=self.dtype, device=self.device)
        logdet_term = torch.zeros([], dtype=self.dtype, device=self.device)
        if inv_quad_rhs is not None:
            inv_quad_term = (inv_quad_rhs * self.solve(inv_quad_rhs)).sum(-2 if inv_quad_rhs.dim() > 1 else -1)
            if reduce_inv_quad and inv_quad_rhs.dim() > 1:
                inv_quad_term = inv_quad_term.sum(-1)
        if logdet:
            logdet_term = torch.logdet(self.to_dense())
        return inv_quad_term, logdet_term

    def pivoted_cholesky(
        self: LinearOperator,  # shape: (*batch, N, N)
        rank: int,
        error_tol: float | None = None,
        return_pivots: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        self._raise_if_nonsymmetric("pivoted_cholesky")
        return super().pivoted_cholesky(rank, error_tol=error_tol, return_pivots=return_pivots)

    def solve(
        self: LinearOperator,  # shape: (..., N, N)
        right_tensor: Tensor,  # shape: (..., N, P) or (N)
        left_tensor: Tensor | None = None,  # shape: (..., O, N)
    ) -> Tensor:  # shape: (..., N, P) or (..., N) or (..., O, P) or (..., O)
        if self.row is None:
            return super().solve(right_tensor, left_tensor)
        # The base class relies on Cholesky or CG, which require a symmetric positive definite matrix.
        is_vector = right_tensor.dim() == 1
        res = torch.linalg.solve(self.to_dense(), right_tensor.unsqueeze(-1) if is_vector else right_tensor)
        if left_tensor is not None:
            res = left_tensor @ res
        return res.squeeze(-1) if is_vector else res

    def sqrt_inv_matmul(
        self: LinearOperator,  # shape: (*batch, N, N)
        rhs: Tensor,  # shape: (*batch, N, P)
        lhs: Tensor | None = None,  # shape: (*batch, O, N)
    ) -> Tensor | tuple[Tensor, Tensor]:
        self._raise_if_nonsymmetric("sqrt_inv_matmul")
        return super().sqrt_inv_matmul(rhs, lhs)

    @cached
    def to_dense(
        self: LinearOperator,  # shape: (*batch, M, N)
    ) -> Tensor:  # shape: (*batch, M, N)
        if self.row is None:
            return super().to_dense()
        # Entry (i, j) only depends on i - j, so index into the diagonals ordered from top right to bottom left.
        index = torch.arange(self.size(-1), device=self.device)
        diagonals = torch.cat([self.row[..., 1:].flip(-1), self.column], dim=-1)
        return diagonals[..., index.unsqueeze(-1) - index + self.size(-1) - 1]
