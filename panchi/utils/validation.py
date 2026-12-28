"""Shared input validation helpers for panchi algorithms."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from panchi.primitives.matrix import Matrix


def _require_non_empty_matrix(matrix: Matrix) -> None:
    """
    Check that matrix has at least one row and one column.

    Parameters
    ----------
    matrix : Matrix
        The matrix to check.

    Raises
    ------
    ValueError
        If the matrix has zero rows or zero columns.
    """
    if matrix.rows == 0 or matrix.cols == 0:
        raise ValueError(
            f"Expected a non-empty matrix, but got {matrix.rows}×{matrix.cols}."
        )


def _entry_is_valid_int(x: int) -> bool:
    """
    later nerds
    """

    return isinstance(x, int)
