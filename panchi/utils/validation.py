"""Shared input validation helpers for panchi algorithms."""

from __future__ import annotations

from panchi.primitives.matrix import Matrix


def _require_matrix(value: object) -> None:
    """
    Check that value is a Matrix before using it as one.

    Parameters
    ----------
    value : object
        The value to check.

    Raises
    ------
    TypeError
        If value is not a Matrix.
    """
    if not isinstance(value, Matrix):
        hint = (
            "Wrap it as Matrix([[...]])."
            if isinstance(value, list)
            else "Pass a Matrix instead."
        )
        raise TypeError(f"Expected a Matrix, but got {type(value).__name__}. {hint}")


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
