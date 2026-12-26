"""
Markov chains: stochastic matrices, steady states and repeated steps.

A Markov chain moves a probability vector from one step to the next with a
stochastic matrix ``P``: ``x_{k+1} = P x_k``. A steady state is a probability
vector ``q`` that ``P`` leaves unchanged, ``P q = q``, which is the null space
of ``P - I`` scaled so its entries sum to 1.
"""

from __future__ import annotations

from fractions import Fraction

from panchi.algorithms.matrix_operations import (
    _null_space_basis,
    _require_square_matrix,
)
from panchi.algorithms.reductions import rref
from panchi.algorithms.results import SteadyStateResult
from panchi.primitives.factories import identity
from panchi.primitives.matrix import Matrix
from panchi.primitives.vector import Vector
from panchi.utils.types import Scalar


def _check_tolerance(tolerance: int | float | Fraction) -> None:
    """Raise if tolerance is not a non-negative real number."""
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float, Fraction)):
        raise TypeError(
            f"tolerance must be an int, float or Fraction. "
            f"Got {type(tolerance).__name__}."
        )
    if tolerance < 0:
        raise ValueError(f"tolerance must be zero or positive. Got {tolerance}.")


def _stochastic_problem(
    matrix: Matrix, tolerance: int | float | Fraction
) -> str | None:
    """
    Describe the first reason a square matrix is not column-stochastic.

    Returns None when every entry is non-negative and every column sums to 1
    within tolerance. Columns are numbered from 0, as in ``matrix[i, j]``.
    """
    entries = matrix.to_list()
    for j in range(matrix.cols):
        column_sum: Scalar = 0
        for i in range(matrix.rows):
            entry = entries[i][j]
            if entry < 0:
                return (
                    f"Entry [{i}, {j}] is {entry}, which is negative; "
                    f"a probability can't be negative."
                )
            column_sum += entry
        if abs(column_sum - 1) > tolerance:
            return (
                f"Column {j} sums to {column_sum}, not 1; each column of a "
                f"stochastic matrix holds the probabilities of leaving one state, "
                f"so it must sum to 1."
            )
    return None


def _require_stochastic(
    matrix: Matrix, what: str, tolerance: int | float | Fraction
) -> None:
    """Raise unless matrix is a square, column-stochastic Matrix."""
    _require_square_matrix(matrix, what)
    problem = _stochastic_problem(matrix, tolerance)
    if problem is not None:
        raise ValueError(f"Cannot compute the {what}: P is not stochastic. {problem}")


def is_stochastic(matrix: Matrix, tolerance: int | float | Fraction = 0) -> bool:
    """
    Return True if the matrix is a (column) stochastic matrix.

    A stochastic matrix is square, has no negative entries, and each of its
    columns sums to 1. Column ``j`` holds the probabilities of moving from
    state ``j`` to each state, so ``P @ x`` is the next probability vector.

    Parameters
    ----------
    matrix : Matrix
        The matrix to test.
    tolerance : int, float or Fraction, optional
        How far a column sum may be from 1 and still count as 1. The default
        of 0 compares exactly, which suits Fraction entries. Use a small value
        such as ``1e-9`` for float entries like ``0.1``, ``0.2`` and ``0.7``,
        whose sum is not exactly 1 in floating point.

    Returns
    -------
    bool
        True if the matrix is square, its entries are non-negative and each
        column sums to 1 within tolerance. False for a non-square matrix.

    Raises
    ------
    TypeError
        If matrix is not a Matrix, or tolerance is not a number.
    ValueError
        If tolerance is negative.

    See Also
    --------
    steady_state : The probability vector a stochastic matrix leaves unchanged.

    Examples
    --------
    >>> is_stochastic(exact_matrix([["6/10", "3/10"], ["4/10", "7/10"]]))
    True
    >>> is_stochastic(Matrix([[0.5, 0.5], [0.4, 0.5]]))
    False
    """
    if not isinstance(matrix, Matrix):
        raise TypeError(f"matrix must be a Matrix. Got {type(matrix).__name__}.")
    _check_tolerance(tolerance)
    if not matrix.is_square:
        return False
    return _stochastic_problem(matrix, tolerance) is None


def steady_state(
    matrix: Matrix, tolerance: int | float | Fraction = 0
) -> SteadyStateResult:
    """
    Find the steady-state vector of a stochastic matrix.

    A steady state is a probability vector ``q`` with ``P q = q``. That is
    ``(P - I) q = 0``, so ``q`` lies in the null space of ``P - I``. Row
    reducing ``P - I`` gives a null-space vector, which is then divided by the
    sum of its entries so that they add up to 1. With Fraction entries (see
    ``exact_matrix``) the answer is exact.

    Parameters
    ----------
    matrix : Matrix
        A square stochastic matrix ``P``.
    tolerance : int, float or Fraction, optional
        How far a column sum of ``P`` may be from 1 and still count as 1. The
        default of 0 compares exactly.

    Returns
    -------
    SteadyStateResult
        ``vector`` is the steady state. ``difference`` is ``P - I``,
        ``reduction`` is its RREF and ``null_vector`` is the null-space vector
        before it was scaled.

    Raises
    ------
    TypeError
        If matrix is not a Matrix, or tolerance is not a number.
    ValueError
        If the matrix is not square or not stochastic (the message names the
        column or entry), or if it has more than one independent steady
        state, or none could be found (which can happen with float rounding).

    See Also
    --------
    is_stochastic : Checks the matrix without raising.
    markov_chain : The probability vectors after each step.
    null_space : The null space of any matrix.

    Examples
    --------
    >>> P = exact_matrix([["6/10", "3/10"], ["4/10", "7/10"]])
    >>> result = steady_state(P)
    >>> print(result.vector)
    [3/7, 4/7]
    >>> P @ result.vector == result.vector
    True
    """
    _check_tolerance(tolerance)
    _require_stochastic(matrix, "steady state", tolerance)
    difference = matrix - identity(matrix.rows)
    reduction = rref(difference)
    basis = _null_space_basis(reduction)
    if len(basis) > 1:
        raise ValueError(
            f"P has {len(basis)} independent steady states: the null space of "
            f"P - I has dimension {len(basis)}, so there is no single steady state. "
            f"This happens when the chain splits into parts that never reach "
            f"each other."
        )
    if len(basis) == 0:
        raise ValueError(
            "Found no steady state: P - I row reduced to full rank. A stochastic "
            "matrix always has one, so this comes from floating-point rounding. "
            "Use exact_matrix to work with exact fractions."
        )
    null_vector = basis[0]
    total = sum(null_vector[i] for i in range(null_vector.dims))
    if total == 0:
        raise ValueError(
            f"The null-space vector {null_vector} of P - I sums to 0, so it "
            f"cannot be scaled into a probability vector."
        )
    return SteadyStateResult(
        matrix, difference, reduction, null_vector, null_vector / total
    )


def markov_chain(
    matrix: Matrix,
    start: Vector,
    steps: int,
    tolerance: int | float | Fraction = 0,
) -> list[Vector]:
    """
    Run a Markov chain: the probability vectors ``x0, x1, …, x_steps``.

    Each step multiplies by the stochastic matrix: ``x_{k+1} = P x_k``. The
    list starts with ``start`` itself, so it has ``steps + 1`` vectors.

    Parameters
    ----------
    matrix : Matrix
        A square stochastic matrix ``P``.
    start : Vector
        The starting probability vector ``x0``: non-negative entries that
        sum to 1, one per state.
    steps : int
        How many steps to take. 0 returns ``[start]``.
    tolerance : int, float or Fraction, optional
        How far a column sum of ``P``, or the sum of ``start``, may be from 1
        and still count as 1. The default of 0 compares exactly.

    Returns
    -------
    list[Vector]
        ``[x0, x1, …, x_steps]``, with ``steps + 1`` vectors.

    Raises
    ------
    TypeError
        If matrix is not a Matrix, start is not a Vector, steps is not an int,
        or tolerance is not a number.
    ValueError
        If the matrix is not square or not stochastic, start does not match
        its size or is not a probability vector, steps is negative, or
        tolerance is negative.

    See Also
    --------
    steady_state : Where the chain settles for a regular stochastic matrix.

    Examples
    --------
    >>> P = exact_matrix([["6/10", "3/10"], ["4/10", "7/10"]])
    >>> for x in markov_chain(P, exact_vector([1, 0]), 2):
    ...     print(x)
    [1, 0]
    [3/5, 2/5]
    [12/25, 13/25]
    """
    _check_tolerance(tolerance)
    _require_stochastic(matrix, "Markov chain", tolerance)
    if not isinstance(start, Vector):
        raise TypeError(f"start must be a Vector. Got {type(start).__name__}.")
    if start.dims != matrix.rows:
        raise ValueError(
            f"start has {start.dims} entries but P has {matrix.rows} states; "
            f"they must match."
        )
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise TypeError(f"steps must be an int. Got {type(steps).__name__}.")
    if steps < 0:
        raise ValueError(f"steps must be zero or positive. Got {steps}.")
    total: Scalar = 0
    for i in range(start.dims):
        if start[i] < 0:
            raise ValueError(
                f"start[{i}] is {start[i]}, which is negative; start must be a "
                f"probability vector."
            )
        total += start[i]
    if abs(total - 1) > tolerance:
        raise ValueError(
            f"start sums to {total}, not 1; start must be a probability vector."
        )

    states = [start]
    for _ in range(steps):
        states.append(matrix @ states[-1])
    return states
