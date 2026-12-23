#!/usr/bin/env python3

from __future__ import annotations

import warnings
from typing import Callable

import torch
from torch import Tensor

from linear_operator.operators._linear_operator import IndexType, LinearOperator
from linear_operator.operators.diag_linear_operator import DiagLinearOperator
from linear_operator.operators.kronecker_product_linear_operator import (
    KroneckerProductLinearOperator,
    KroneckerProductTriangularLinearOperator,
)
from linear_operator.operators.root_linear_operator import RootLinearOperator
from linear_operator.operators.triangular_linear_operator import _TriangularLinearOperatorBase, TriangularLinearOperator
from linear_operator.utils.getitem import _is_noop_index
from linear_operator.utils.memoize import cached


class CholLinearOperator(RootLinearOperator):
    r"""
    A LinearOperator (... x N x N) that represents a positive definite matrix given
    a lower trinagular Cholesky factor :math:`\mathbf L`
    (or upper triangular Cholesky factor :math:`\mathbf R`).

    :param chol: The Cholesky factor :math:`\mathbf L` (or :math:`\mathbf R`).
    :type chol: TriangularLinearOperator (... x N x N)
    :param upper: If the orientation of the cholesky factor is an upper triangular matrix
        (i.e. :math:`\mathbf R^\top \mathbf R`).
        If false, then the orientation is assumed to be a lower triangular matrix
        (i.e. :math:`\mathbf L \mathbf L^\top`).
        If omitted, use the orientation of the supplied factor.
    """

    # Operators serialized before inverse factors were tracked have no instance field.
    _inverse_factor: bool = False

    def __init__(
        self, chol: _TriangularLinearOperatorBase | Tensor, upper: bool | None = None, *, _inverse_factor: bool = False
    ) -> None:
        if not isinstance(chol, _TriangularLinearOperatorBase):
            warnings.warn(
                "chol argument to CholLinearOperator should be a TriangularLinearOperator. "
                "Passing a dense tensor will cause errors in future versions.",
                DeprecationWarning,
            )
            if torch.all(torch.tril(chol) == chol):
                chol = TriangularLinearOperator(chol, upper=False)
            elif torch.all(torch.triu(chol) == chol):
                chol = TriangularLinearOperator(chol, upper=True)
            else:
                raise ValueError("chol must be either lower or upper triangular")
        upper = getattr(chol, "upper", False) if upper is None else upper
        # A caller may specify the orientation on this operator or on the triangular wrapper.
        factor_upper = upper != _inverse_factor
        if type(chol) is TriangularLinearOperator and chol.upper != factor_upper:
            chol = TriangularLinearOperator(tensor=chol, upper=factor_upper)
        kwargs = {"_inverse_factor": True} if _inverse_factor else {}
        super().__init__(root=chol, upper=upper, **kwargs)
        self.upper = upper
        self._inverse_factor = _inverse_factor

    @property
    def _chol_diag(
        self: LinearOperator,  # shape: (*batch, N, N)
    ) -> torch.Tensor:  # shape: (..., N)
        return self.root._diagonal()

    @cached(name="cholesky")
    def _cholesky(
        self: LinearOperator, upper: bool | None = False  # shape: (*batch, N, N)
    ) -> LinearOperator:  # shape: (*batch, N, N)
        if self._inverse_factor:
            # The inverse factor has the opposite triangular orientation from a Cholesky factor.
            if isinstance(self.root, KroneckerProductTriangularLinearOperator):
                factors = self._root_decomposition().linear_ops
                return KroneckerProductLinearOperator(*(factor @ factor.mT for factor in factors))._cholesky(
                    upper=upper
                )
            return super()._cholesky(upper=upper)
        return self.root if upper == self.upper else self.root._transpose_nonbatch()

    @cached
    def _diagonal(
        self: LinearOperator,  # shape: (..., M, N)
    ) -> torch.Tensor:  # shape: (..., N)
        return (self.root.to_dense() ** 2).sum(dim=-2 if self.upper else -1)

    def _get_indices(self, row_index: IndexType, col_index: IndexType, *batch_indices: IndexType) -> Tensor:
        if self.upper:
            return self.root_decomposition()._get_indices(row_index, col_index, *batch_indices)
        return super()._get_indices(row_index, col_index, *batch_indices)

    def _getitem(self, row_index: IndexType, col_index: IndexType, *batch_indices: IndexType) -> LinearOperator:
        if _is_noop_index(row_index) and _is_noop_index(col_index):
            return super()._getitem(row_index, col_index, *batch_indices)
        # Some rows of a Cholesky factor are not a triangular matrix, so return a RootLinearOperator
        return RootLinearOperator(self._root_decomposition())._getitem(row_index, col_index, *batch_indices)

    def _matmul(self, rhs: Tensor) -> Tensor:
        if self.upper:
            return self.root._t_matmul(self.root._matmul(rhs))
        return super()._matmul(rhs)

    def _solve(
        self: LinearOperator,  # shape: (..., N, N)
        rhs: torch.Tensor,  # shape: (..., N, C)
        preconditioner: Callable[[torch.Tensor], torch.Tensor] | None = None,  # shape: (..., N, C)
        num_tridiag: int | None = 0,
    ) -> (
        torch.Tensor  # shape: (..., N, C)
        | tuple[
            torch.Tensor,  # shape: (..., N, C)
            torch.Tensor,  # Note that in case of a tuple the second term size depends on num_tridiag  # shape: (...)
        ]
    ):
        if num_tridiag:
            return super()._solve(rhs, preconditioner, num_tridiag=num_tridiag)
        return self.solve(rhs)

    @cached
    def to_dense(
        self: LinearOperator,  # shape: (*batch, M, N)
    ) -> Tensor:  # shape: (*batch, M, N)
        root = self.root
        if self.upper:
            res = root._transpose_nonbatch() @ root
        else:
            res = root @ root._transpose_nonbatch()
        return res.to_dense()

    @cached
    def inverse(
        self: LinearOperator,  # shape: (*batch, N, N)
    ) -> LinearOperator:  # shape: (*batch, N, N)
        """
        Returns the inverse of the CholLinearOperator.
        """
        # Inverting the factor keeps its triangular orientation and reverses the product order.
        return CholLinearOperator(
            chol=self.root.inverse(),
            upper=not self.upper,
            _inverse_factor=not self._inverse_factor and not isinstance(self.root, DiagLinearOperator),
        )

    def inv_quad(
        self: LinearOperator,  # shape: (*batch, N, N)
        inv_quad_rhs: Tensor,  # shape: (*batch, N, M) or (*batch, N)
        reduce_inv_quad: bool = True,
    ) -> Tensor:  # shape: (*batch, M) or (*batch)
        R = self._root_decomposition().solve(inv_quad_rhs)
        inv_quad_term = (R**2).sum(dim=-2)
        if inv_quad_term.numel() and reduce_inv_quad:
            inv_quad_term = inv_quad_term.sum(-1)
        return inv_quad_term

    def inv_quad_logdet(
        self: LinearOperator,  # shape: (*batch, N, N)
        inv_quad_rhs: Tensor | None = None,  # shape: (*batch, N, M) or (*batch, N)
        logdet: bool | None = False,
        reduce_inv_quad: bool | None = True,
    ) -> tuple[  # fmt: off
        Tensor | None,  # shape: (*batch, M) or (*batch) or (0)
        Tensor | None,  # shape: (...)
    ]:  # fmt: on
        if not self.is_square:
            raise RuntimeError(
                "inv_quad_logdet only operates on (batches of) square (positive semi-definite) LinearOperators. "
                "Got a {} of size {}.".format(self.__class__.__name__, self.size())
            )

        if inv_quad_rhs is not None:
            if self.dim() == 2 and inv_quad_rhs.dim() == 1:
                if self.shape[-1] != inv_quad_rhs.numel():
                    raise RuntimeError(
                        "LinearOperator (size={}) cannot be multiplied with right-hand-side Tensor (size={}).".format(
                            self.shape, inv_quad_rhs.shape
                        )
                    )
            elif self.dim() != inv_quad_rhs.dim():
                raise RuntimeError(
                    "LinearOperator (size={}) and right-hand-side Tensor (size={}) should have the same number "
                    "of dimensions.".format(self.shape, inv_quad_rhs.shape)
                )
            elif self.shape[-1] != inv_quad_rhs.shape[-2]:
                raise RuntimeError(
                    "LinearOperator (size={}) cannot be multiplied with right-hand-side Tensor (size={}).".format(
                        self.shape, inv_quad_rhs.shape
                    )
                )

        inv_quad_term = None
        logdet_term = None

        if inv_quad_rhs is not None:
            inv_quad_term = self.inv_quad(inv_quad_rhs, reduce_inv_quad=reduce_inv_quad)

        if logdet:
            logdet_term = self._chol_diag.pow(2).log().sum(-1)

        return inv_quad_term, logdet_term

    def _root_decomposition(self) -> LinearOperator:
        return self.root._transpose_nonbatch() if self.upper else self.root

    def root_decomposition(self, method: str | None = None) -> LinearOperator:
        return RootLinearOperator(root=self._root_decomposition()) if self.upper else self

    def root_inv_decomposition(
        self: LinearOperator,  # shape: (*batch, N, N)
        initial_vectors: torch.Tensor | None = None,
        test_vectors: torch.Tensor | None = None,
        method: str | None = None,
    ) -> LinearOperator | Tensor:  # shape: (..., N, N)
        inverse_factor = self.root.inverse()
        return RootLinearOperator(root=inverse_factor if self.upper else inverse_factor._transpose_nonbatch())

    def solve(
        self: LinearOperator,  # shape: (..., N, N)
        right_tensor: Tensor,  # shape: (..., N, P) or (N)
        left_tensor: Tensor | None = None,  # shape: (..., O, N)
    ) -> Tensor:  # shape: (..., N, P) or (..., N) or (..., O, P) or (..., O)
        is_vector = right_tensor.ndim == 1
        if is_vector:
            right_tensor = right_tensor.unsqueeze(-1)
        if self._inverse_factor:
            transpose = self.root._transpose_nonbatch()
            left, right = (transpose, self.root) if self.upper else (self.root, transpose)
            res = right.solve(left.solve(right_tensor))
        else:
            res = self.root._cholesky_solve(right_tensor, upper=self.upper)
        if is_vector:
            res = res.squeeze(-1)
        if left_tensor is not None:
            res = left_tensor @ res
        return res
