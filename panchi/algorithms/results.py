from __future__ import annotations

import math
from typing import TYPE_CHECKING

from panchi.algorithms.row_operations import RowOperation
from panchi.algorithms.vector_operations import dot
from panchi.primitives.factories import diagonal, vector_column_matrix
from panchi.primitives.matrix import Matrix
from panchi.primitives.vector import Vector
from panchi.symbolic.polynomial import _SUPERSCRIPTS
from panchi.symbolic.quadratic_number import QuadraticNumber
from panchi.utils.latex import (
    aligned_to_latex,
    matrix_to_latex,
    scalar_to_latex,
    span_to_latex,
    vector_to_latex,
)

if TYPE_CHECKING:
    from panchi.primitives.vector_space import VectorSpace
    from panchi.symbolic.polynomial import Polynomial
    from panchi.utils.types import Scalar


class Reduction:
    """
    The result of a row reduction performed on a matrix.

    Stores the original matrix, the reduced form, every row operation
    applied as an ordered sequence of RowOperation objects, the pivot
    positions, and whether the result is in REF or RREF.

    Parameters
    ----------
    original : Matrix
        The matrix before any row operations were applied.
    result : Matrix
        The matrix after all row operations have been applied.
    steps : list[RowOperation]
        The ordered sequence of elementary row operations that transforms
        original into result.
    pivots : list[tuple[int, int]]
        The (row, col) positions of each pivot, in order of discovery.
    form : str
        Either 'REF' or 'RREF', indicating which reduced form was computed.

    Examples
    --------
    >>> A = Matrix([[1, 2], [3, 4]])
    >>> reduction = ref(A)
    >>> reduction.rank
    2
    >>> reduction.nullity
    0
    """

    def __init__(
        self,
        original: Matrix,
        result: Matrix,
        steps: list[RowOperation],
        pivots: list[tuple[int, int]],
        form: str,
    ) -> None:
        self.original = original
        self.result = result
        self.steps = steps
        self.pivots = pivots
        self.form = form

    @property
    def rank(self) -> int:
        """
        The rank of the matrix, equal to the number of pivot positions.

        Returns
        -------
        int
            Number of pivot positions found during reduction.
        """
        return len(self.pivots)

    @property
    def nullity(self) -> int:
        """
        The nullity of the matrix, equal to columns minus rank.

        By the rank-nullity theorem, rank + nullity equals the number
        of columns of the original matrix.

        Returns
        -------
        int
            Dimension of the null space.
        """
        return self.original.cols - self.rank

    def __str__(self) -> str:
        """
        Return a step-by-step walkthrough of the reduction.

        Shows the operation label and resulting matrix state after each
        step, followed by a summary of pivot positions, rank, and nullity.

        Returns
        -------
        str
            Human-readable reduction walkthrough.

        Examples
        --------
        >>> print(ref(Matrix([[1, 2], [3, 4]])))
        REF of 2×2 matrix — 1 steps, rank 2
        <BLANKLINE>
        Step 1: R1 -> R1 + (-3.0) * R0
        [[1, 2],
         [0.0, -2.0]]
        <BLANKLINE>
        Result:
        [[1, 2],
         [0.0, -2.0]]
        <BLANKLINE>
        Pivots: [(0, 0), (1, 1)]
        Rank: 2  |  Nullity: 0
        """
        header: str = (
            f"{self.form} of {self.original.rows}×{self.original.cols} matrix"
            f" — {len(self.steps)} steps, rank {self.rank}\n"
        )

        current: Matrix = self.original.copy()
        steps_str: str = ""
        for i, step in enumerate(self.steps):
            current = step.apply(current)
            steps_str += f"\nStep {i + 1}: {step}\n{current}\n"

        footer: str = (
            f"\nResult:\n{self.result}\n"
            f"\nPivots: {self.pivots}\n"
            f"Rank: {self.rank}  |  Nullity: {self.nullity}"
        )

        return header + steps_str + footer

    def __repr__(self) -> str:
        """
        Return a concise data inspection string for this Reduction.

        Returns
        -------
        str
            Compact representation showing form, shape, rank, nullity,
            pivot positions, number of steps, and the result matrix.

        Examples
        --------
        >>> ref(Matrix([[1, 2], [3, 4]]))
        Reduction(form=REF, shape=2×2, rank=2, nullity=0, pivots=[(0, 0), (1, 1)], steps=1)
        [[1, 2],
         [0.0, -2.0]]
        """
        summary: str = (
            f"Reduction("
            f"form={self.form}, "
            f"shape={self.original.rows}×{self.original.cols}, "
            f"rank={self.rank}, "
            f"nullity={self.nullity}, "
            f"pivots={self.pivots}, "
            f"steps={len(self.steps)})"
        )

        return f"{summary}\n{self.result}"

    def _repr_latex_(self) -> str:
        """Render the reduction as a stacked LaTeX arrow sequence."""
        current = self.original.copy()
        lines = [f"& {matrix_to_latex(current)}"]
        for step in self.steps:
            current = step.apply(current)
            lines.append(
                f"&\\xrightarrow{{{step._latex()}}} {matrix_to_latex(current)}"
            )
        return aligned_to_latex(lines)


class LUDecomposition:
    """
    The result of an LU decomposition with row swaps.

    Stores the original matrix, the lower triangular matrix L, the upper
    triangular matrix U, and the permutation matrix P encoding any row
    swaps applied during elimination. The decomposition satisfies
    P @ original == L @ U.

    A row swap happens only when the current pivot is zero. The swaps are
    recorded in P so that the factorisation relationship is exact.

    Parameters
    ----------
    original : Matrix
        The square matrix that was decomposed.
    lower : Matrix
        The lower triangular matrix L with ones on the diagonal.
    upper : Matrix
        The upper triangular matrix U produced by Gaussian elimination
        on P @ original.
    permutation : Matrix
        The permutation matrix P encoding all row swaps performed,
        satisfying P @ original == L @ U.
    steps : list[RowOperation]
        The ordered sequence of row operations applied to P @ original
        to produce U.

    Examples
    --------
    >>> A = Matrix([[2, 1], [4, 3]])
    >>> decomp = lu(A)
    >>> decomp.lower @ decomp.upper == decomp.permutation @ A
    True
    """

    def __init__(
        self,
        original: Matrix,
        lower: Matrix,
        upper: Matrix,
        permutation: Matrix,
        steps: list[RowOperation],
    ) -> None:
        self.original = original
        self.lower = lower
        self.upper = upper
        self.permutation = permutation
        self.steps = steps

    def __str__(self) -> str:
        """
        Return a readable summary of the LU decomposition.

        Shows P, L, and U individually and states the factorisation
        relationship P @ A = L @ U.

        Returns
        -------
        str
            Human-readable decomposition summary.

        Examples
        --------
        >>> print(lu(Matrix([[2, 1], [4, 3]])))
        LU decomposition of 2×2 matrix — 1 steps
        <BLANKLINE>
        P @ A = L @ U
        <BLANKLINE>
        P:
        [[1, 0],
         [0, 1]]
        <BLANKLINE>
        A:
        [[2, 1],
         [4, 3]]
        <BLANKLINE>
        L:
        [[1, 0],
         [2.0, 1]]
        <BLANKLINE>
        U:
        [[2, 1],
         [0.0, 1.0]]
        """
        header: str = (
            f"LU decomposition of "
            f"{self.original.rows}×{self.original.cols} matrix"
            f" — {len(self.steps)} steps\n"
        )

        body: str = (
            f"\nP @ A = L @ U\n"
            f"\nP:\n{self.permutation}\n"
            f"\nA:\n{self.original}\n"
            f"\nL:\n{self.lower}\n"
            f"\nU:\n{self.upper}"
        )

        return header + body

    def __repr__(self) -> str:
        """
        Return a concise data inspection string for this LUDecomposition.

        Returns
        -------
        str
            Compact representation showing shape and number of steps.

        Examples
        --------
        >>> lu(Matrix([[2, 1], [4, 3]]))
        LUDecomposition(shape=2×2, steps=1)
        """
        return (
            f"LUDecomposition("
            f"shape={self.original.rows}×{self.original.cols}, "
            f"steps={len(self.steps)})"
        )

    def _repr_latex_(self) -> str:
        """Render the factorization ``A = LU`` (or ``PA = LU`` when pivoted)."""
        n = self.permutation.rows
        is_identity = all(
            self.permutation[i, j] == (1 if i == j else 0)
            for i in range(n)
            for j in range(n)
        )
        rhs = f"{matrix_to_latex(self.lower)}\\,{matrix_to_latex(self.upper)}"
        if is_identity:
            return f"$${matrix_to_latex(self.original)} = {rhs}$$"
        return (
            f"$$P\\,{matrix_to_latex(self.original)} = {rhs}, \\quad "
            f"P = {matrix_to_latex(self.permutation)}$$"
        )


class QRDecomposition:
    """
    The result of a (thin) QR decomposition via Gram-Schmidt.

    Stores the original matrix, the matrix Q with orthonormal columns, the
    upper triangular matrix R, and the ordered list of Gram-Schmidt steps
    used to build Q. The decomposition satisfies original == Q @ R.

    Q is formed by orthonormalizing the columns of the original matrix, so
    its columns are an orthonormal basis for the column space. R = Qᵀ @ A is
    upper triangular and its diagonal entries record how much of each column
    survived orthogonalization. The recorded steps expose the column-by-column
    derivation of Q, mirroring how a Reduction exposes its row operations.

    Parameters
    ----------
    original : Matrix
        The matrix that was decomposed, with linearly independent columns.
    q : Matrix
        The matrix with orthonormal columns.
    r : Matrix
        The upper triangular matrix satisfying original == q @ r.
    steps : list[GramSchmidtStep]
        The ordered Gram-Schmidt steps, one per column, used to build Q.

    Examples
    --------
    >>> A = Matrix([[1, 0], [0, 1]])
    >>> decomp = qr(A)
    >>> decomp.q @ decomp.r == A
    True
    """

    def __init__(
        self,
        original: Matrix,
        q: Matrix,
        r: Matrix,
        steps: list,
    ) -> None:
        self.original = original
        self.q = q
        self.r = r
        self.steps = steps

    def __str__(self) -> str:
        """
        Return a readable summary of the QR decomposition.

        Shows the column-by-column Gram-Schmidt walkthrough, then Q and R
        individually, and states the factorisation relationship A = Q @ R.

        Returns
        -------
        str
            Human-readable decomposition summary.
        """
        header: str = (
            f"QR decomposition of "
            f"{self.original.rows}×{self.original.cols} matrix"
            f" — {len(self.steps)} steps\n"
        )

        steps_str: str = ""
        for step in self.steps:
            steps_str += f"\n{step}\n"

        body: str = (
            f"\nA = Q @ R\n"
            f"\nA:\n{self.original}\n"
            f"\nQ:\n{self.q}\n"
            f"\nR:\n{self.r}"
        )

        return header + steps_str + body

    def __repr__(self) -> str:
        """
        Return a concise data inspection string for this QRDecomposition.

        Returns
        -------
        str
            Compact representation showing shape and number of steps.

        Examples
        --------
        >>> qr(Matrix([[1, 0], [0, 1]]))
        QRDecomposition(shape=2×2, steps=2)
        """
        return (
            f"QRDecomposition("
            f"shape={self.original.rows}×{self.original.cols}, "
            f"steps={len(self.steps)})"
        )

    def _repr_latex_(self) -> str:
        """Render the factorization ``A = QR`` in LaTeX."""
        return (
            f"$${matrix_to_latex(self.original)} = "
            f"{matrix_to_latex(self.q)}\\,{matrix_to_latex(self.r)}$$"
        )


class InverseResult:
    """
    The result of a matrix inversion via Gauss-Jordan elimination.

    Stores the original matrix, its inverse, and the row operations applied
    during reduction of the augmented matrix [A | I]. The inverse satisfies
    original @ inverse == identity(n) == inverse @ original.

    Parameters
    ----------
    original : Matrix
        The square invertible matrix that was inverted.
    inverse : Matrix
        The inverse of the original matrix.
    steps : list[RowOperation]
        The ordered sequence of row operations applied to the augmented
        matrix [A | I] to produce [I | A⁻¹].

    Examples
    --------
    >>> A = Matrix([[1, 2], [3, 4]])
    >>> result = inverse(A)
    >>> result.original @ result.inverse == identity(2)
    True
    """

    def __init__(
        self,
        original: Matrix,
        inverse: Matrix,
        steps: list[RowOperation],
    ) -> None:
        self.original = original
        self.inverse = inverse
        self.steps = steps

    def __str__(self) -> str:
        """
        Return a readable summary of the inversion.

        Shows the number of steps taken and the computed inverse matrix.

        Returns
        -------
        str
            Human-readable inversion summary.

        Examples
        --------
        >>> print(inverse(Matrix([[1, 2], [3, 4]])))
        Inverse of 2×2 matrix — 3 steps
        <BLANKLINE>
        Inverse:
        [[-2.0, 1.0],
         [1.5, -0.5]]
        """
        header: str = (
            f"Inverse of {self.original.rows}×{self.original.cols} matrix"
            f" — {len(self.steps)} steps\n"
        )

        return header + f"\nInverse:\n{self.inverse}"

    def __repr__(self) -> str:
        """
        Return a concise data inspection string for this InverseResult.

        Returns
        -------
        str
            Compact representation showing shape, number of steps,
            and the inverse matrix.

        Examples
        --------
        >>> inverse(Matrix([[1, 2], [3, 4]]))
        InverseResult(shape=2×2, steps=3)
        [[-2.0, 1.0],
         [1.5, -0.5]]
        """
        summary: str = (
            f"InverseResult("
            f"shape={self.original.rows}×{self.original.cols}, "
            f"steps={len(self.steps)})"
        )

        return f"{summary}\n{self.inverse}"

    def _repr_latex_(self) -> str:
        """Render ``A^{-1} = ...`` in LaTeX."""
        return (
            f"$${matrix_to_latex(self.original)}^{{-1}} = "
            f"{matrix_to_latex(self.inverse)}$$"
        )


def _factor(value: Scalar) -> str:
    """Render a scalar for a product, wrapping negatives in parentheses."""
    text = str(value)
    return f"({text})" if text.startswith("-") else text


class CofactorTerm:
    """
    One term of a cofactor expansion: (-1)^(i+j) · a_ij · det(M_ij).

    Parameters
    ----------
    row : int
        The row index i of the entry (0-based).
    col : int
        The column index j of the entry (0-based).
    entry : Scalar
        The entry a_ij.
    minor : Matrix
        M_ij, the matrix left after deleting row i and column j.
    minor_determinant : Scalar
        det(M_ij).
    """

    def __init__(
        self,
        row: int,
        col: int,
        entry: Scalar,
        minor: Matrix,
        minor_determinant: Scalar,
    ) -> None:
        self.row = row
        self.col = col
        self.entry = entry
        self.minor = minor
        self.minor_determinant = minor_determinant

    @property
    def sign(self) -> int:
        """The checkerboard sign (-1)^(i+j)."""
        return (-1) ** (self.row + self.col)

    @property
    def cofactor(self) -> Scalar:
        """The cofactor C_ij = (-1)^(i+j) · det(M_ij)."""
        return self.sign * self.minor_determinant

    @property
    def value(self) -> Scalar:
        """This term's contribution to the determinant, a_ij · C_ij."""
        return self.entry * self.cofactor

    def __repr__(self) -> str:
        return (
            f"CofactorTerm(row={self.row}, col={self.col}, entry={self.entry}, "
            f"minor_determinant={self.minor_determinant})"
        )


class CofactorExpansion:
    """
    The determinant of a square matrix computed by cofactor expansion.

    Expanding along row i gives det(A) = Σ_j (-1)^(i+j) · a_ij · det(M_ij),
    and along column j gives det(A) = Σ_i (-1)^(i+j) · a_ij · det(M_ij). Every
    term is kept, including those whose entry is zero, so the derivation can
    be read off directly.

    Parameters
    ----------
    original : Matrix
        The square matrix whose determinant was computed.
    along : str
        "row" or "column".
    index : int
        The row or column expanded along (0-based).
    terms : list[CofactorTerm]
        One term per entry of that row or column, in order.

    Examples
    --------
    >>> result = cofactor_expansion(Matrix([[2, 1, 0], [1, 3, 1], [0, 1, 4]]))
    >>> result.determinant
    18
    >>> [term.value for term in result.terms]
    [22, -4, 0]
    """

    def __init__(
        self,
        original: Matrix,
        along: str,
        index: int,
        terms: list[CofactorTerm],
    ) -> None:
        self.original = original
        self.along = along
        self.index = index
        self.terms = terms

    @property
    def determinant(self) -> Scalar:
        """det(A), the sum of every term."""
        return sum(term.value for term in self.terms)

    def __str__(self) -> str:
        """
        Return the expansion written out term by term.

        Examples
        --------
        >>> print(cofactor_expansion(Matrix([[2, 1, 0], [1, 3, 1], [0, 1, 4]])))
        Cofactor expansion of 3×3 matrix along row 0
          (+1) · 2 · 11 = 22
          (-1) · 1 · 4 = -4
          (+1) · 0 · 1 = 0
        det(A) = 18
        """
        lines = [
            f"Cofactor expansion of {self.original.rows}×{self.original.cols} "
            f"matrix along {self.along} {self.index}"
        ]
        for term in self.terms:
            lines.append(
                f"  ({term.sign:+d}) · {_factor(term.entry)} · "
                f"{_factor(term.minor_determinant)} = {term.value}"
            )
        lines.append(f"det(A) = {self.determinant}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"CofactorExpansion("
            f"shape={self.original.rows}×{self.original.cols}, "
            f"along={self.along} {self.index}, "
            f"determinant={self.determinant})"
        )

    def _repr_latex_(self) -> str:
        """Render the expansion with each minor drawn as a determinant."""
        expanded = " + ".join(
            f"({term.sign:+d})\\,({scalar_to_latex(term.entry)})"
            f"{matrix_to_latex(term.minor, 'vmatrix')}"
            for term in self.terms
        )
        evaluated = " + ".join(
            f"({term.sign:+d})({scalar_to_latex(term.entry)})"
            f"({scalar_to_latex(term.minor_determinant)})"
            for term in self.terms
        )
        return aligned_to_latex(
            [
                f"{matrix_to_latex(self.original, 'vmatrix')} &= {expanded}",
                f"&= {evaluated}",
                f"&= {scalar_to_latex(self.determinant)}",
            ]
        )


class DeterminantReduction:
    """
    The determinant of a square matrix computed by row reduction.

    Reduces A to a row echelon form U using only row swaps and row
    additions. Adding a multiple of one row to another leaves the
    determinant unchanged and each swap flips its sign, so
    det(A) = (-1)^swaps · det(U), and det(U) is the product of its diagonal
    because U is upper triangular.

    Parameters
    ----------
    original : Matrix
        The square matrix whose determinant was computed.
    reduction : Reduction
        The REF reduction of original, with every step applied.
    swaps : int
        The number of row swaps among the reduction steps.

    Examples
    --------
    >>> result = determinant_by_reduction(Matrix([[0, 2], [3, 4]]))
    >>> result.swaps, result.diagonal, result.determinant
    (1, [3, 2], -6)
    """

    def __init__(self, original: Matrix, reduction: Reduction, swaps: int) -> None:
        self.original = original
        self.reduction = reduction
        self.swaps = swaps

    @property
    def diagonal(self) -> list[Scalar]:
        """The diagonal entries of the row echelon form U."""
        return [self.reduction.result[i][i] for i in range(self.original.rows)]

    @property
    def determinant(self) -> Scalar:
        """det(A) = (-1)^swaps · (product of the diagonal of U)."""
        product = 1
        for value in self.diagonal:
            product *= value
        return (-1) ** self.swaps * product

    def __str__(self) -> str:
        """
        Return the reduction summary and the final product.

        Examples
        --------
        >>> print(determinant_by_reduction(Matrix([[0, 2], [3, 4]])))
        Determinant of 2×2 matrix by row reduction — 1 step, 1 row swap
        U =
        [[3, 4],
         [0, 2]]
        det(A) = (-1)^1 · 3 · 2 = -6
        """
        product = " · ".join(_factor(value) for value in self.diagonal)
        steps = len(self.reduction.steps)
        return (
            f"Determinant of {self.original.rows}×{self.original.cols} matrix "
            f"by row reduction — {steps} step{'' if steps == 1 else 's'}, "
            f"{self.swaps} row swap{'' if self.swaps == 1 else 's'}\n"
            f"U =\n{self.reduction.result}\n"
            f"det(A) = (-1)^{self.swaps} · {product} = {self.determinant}"
        )

    def __repr__(self) -> str:
        return (
            f"DeterminantReduction("
            f"shape={self.original.rows}×{self.original.cols}, "
            f"swaps={self.swaps}, "
            f"determinant={self.determinant})"
        )

    def _repr_latex_(self) -> str:
        """Render det(A) = (-1)^s det(U) = (-1)^s · d1 · d2 ... = det."""
        product = "".join(f"({scalar_to_latex(value)})" for value in self.diagonal)
        return aligned_to_latex(
            [
                f"{matrix_to_latex(self.original, 'vmatrix')} "
                f"&= (-1)^{{{self.swaps}}}"
                f"{matrix_to_latex(self.reduction.result, 'vmatrix')}",
                f"&= (-1)^{{{self.swaps}}}{product}",
                f"&= {scalar_to_latex(self.determinant)}",
            ]
        )


class CramerResult:
    """
    The solution of a square system Ax = b by Cramer's rule.

    Each unknown is x_i = det(A_i) / det(A), where A_i is A with column i
    replaced by b. Only defined when det(A) ≠ 0.

    Parameters
    ----------
    original : Matrix
        The square coefficient matrix A.
    b : Vector
        The right-hand side vector.
    determinant : Scalar
        det(A), which is non-zero.
    replaced : list[Matrix]
        The matrices A_0, A_1, ..., each with one column replaced by b.
    replaced_determinants : list[Scalar]
        det(A_i) for each replaced matrix, in order.
    solution : Vector
        The unique solution x.

    Examples
    --------
    >>> result = cramer(Matrix([[2, 1], [1, 3]]), Vector([3, 5]))
    >>> result.replaced_determinants
    [4, 7]
    >>> print(result.solution)
    [0.8, 1.4]
    """

    def __init__(
        self,
        original: Matrix,
        b: Vector,
        determinant: Scalar,
        replaced: list[Matrix],
        replaced_determinants: list[Scalar],
        solution: Vector,
    ) -> None:
        self.original = original
        self.b = b
        self.determinant = determinant
        self.replaced = replaced
        self.replaced_determinants = replaced_determinants
        self.solution = solution

    def __str__(self) -> str:
        """
        Return each x_i = det(A_i) / det(A) and the solution.

        Examples
        --------
        >>> print(cramer(Matrix([[2, 1], [1, 3]]), Vector([3, 5])))
        Cramer's rule for 2×2 system, det(A) = 5
          x0 = det(A0) / det(A) = 4 / 5 = 0.8
          x1 = det(A1) / det(A) = 7 / 5 = 1.4
        x = [0.8, 1.4]
        """
        lines = [
            f"Cramer's rule for {self.original.rows}×{self.original.cols} system, "
            f"det(A) = {self.determinant}"
        ]
        for i, (value, x) in enumerate(
            zip(self.replaced_determinants, self.solution, strict=True)
        ):
            lines.append(
                f"  x{i} = det(A{i}) / det(A) = {value} / {self.determinant} = {x}"
            )
        lines.append(f"x = {self.solution}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"CramerResult("
            f"shape={self.original.rows}×{self.original.cols}, "
            f"solution={self.solution})"
        )

    def _repr_latex_(self) -> str:
        """Render x_i = |A_i| / |A| = value for every unknown."""
        denominator = matrix_to_latex(self.original, "vmatrix")
        lines = [
            f"x_{{{i}}} &= \\frac{{{matrix_to_latex(matrix, 'vmatrix')}}}"
            f"{{{denominator}}} = "
            f"\\frac{{{scalar_to_latex(value)}}}{{{scalar_to_latex(self.determinant)}}}"
            f" = {scalar_to_latex(x)}"
            for i, (matrix, value, x) in enumerate(
                zip(
                    self.replaced,
                    self.replaced_determinants,
                    self.solution,
                    strict=True,
                )
            )
        ]
        return aligned_to_latex(lines)


class Solution:
    """
    The result of solving a linear system Ax = b.

    Stores the coefficient matrix A, the right-hand side vector b, the
    solution status, the solution vector x if a unique solution exists,
    and the row operations applied during reduction of the augmented
    matrix [A | b].

    The three possible statuses reflect the three fundamentally different
    outcomes a linear system can have:

    - 'unique': exactly one solution exists, stored in solution.
    - 'infinite': infinitely many solutions exist (underdetermined system).
    - 'inconsistent': no solution exists (the system is contradictory).

    Parameters
    ----------
    original : Matrix
        The coefficient matrix A.
    target : Vector
        The right-hand side vector b.
    status : str
        One of 'unique', 'infinite', or 'inconsistent'.
    solution : Vector or None
        The unique solution vector x satisfying A @ x == b, or None if
        the system does not have a unique solution.
    steps : list[RowOperation]
        The ordered sequence of row operations applied to the augmented
        matrix [A | b] during reduction.
    particular : Vector or None
        A particular solution for infinite-solution systems. None for
        unique or inconsistent systems.
    null_space : VectorSpace or None
        A basis for the null space of A for infinite-solution systems.
        None for unique or inconsistent systems.

    Examples
    --------
    >>> A = Matrix([[1, 2], [3, 4]])
    >>> b = Vector([5, 6])
    >>> result = solve(A, b)
    >>> result.status
    'unique'
    >>> A @ result.solution == b
    True
    """

    def __init__(
        self,
        original: Matrix,
        target: Vector,
        status: str,
        solution: Vector | None,
        steps: list[RowOperation],
        particular: Vector | None = None,
        null_space: VectorSpace | None = None,
    ) -> None:
        self.original = original
        self.target = target
        self.status = status
        self.solution = solution
        self.steps = steps
        self.particular = particular
        self.null_space = null_space

    def __str__(self) -> str:
        """
        Return a readable summary of the solution.

        Shows the system dimensions, the status, and the solution vector
        if one exists.

        Returns
        -------
        str
            Human-readable solution summary.

        Examples
        --------
        >>> print(solve(Matrix([[1, 2], [3, 4]]), Vector([5, 6])))
        Solution to 2×2 system — unique
        <BLANKLINE>
        x = [-4.0, 4.5]
        """
        header: str = (
            f"Solution to "
            f"{self.original.rows}×{self.original.cols} system"
            f" — {self.status}\n"
        )

        if self.solution is not None:
            return header + f"\nx = {self.solution}"

        if self.particular is not None and self.null_space is not None:
            return header + "\n" + self._general_solution(latex=False)

        return header

    def _general_solution(self, latex: bool) -> str:
        basis = list(self.null_space)
        n = len(basis)

        if n == 1:
            params = ["t"]
        elif n == 2:
            params = ["s", "t"]
        else:
            params = [f"t_{{{i + 1}}}" if latex else f"t{i + 1}" for i in range(n)]

        render = vector_to_latex if latex else str
        times = "\\," if latex else "·"
        parts = []
        if any(x != 0 for x in self.particular):
            parts.append(render(self.particular))
        for param, vec in zip(params, basis, strict=False):
            parts.append(f"{param}{times}{render(vec)}")

        return "x = " + " + ".join(parts)

    def __repr__(self) -> str:
        """
        Return a concise data inspection string for this Solution.

        Returns
        -------
        str
            Compact representation showing shape, status, and solution.

        Examples
        --------
        >>> solve(Matrix([[1, 2], [3, 4]]), Vector([5, 6]))
        Solution(shape=2×2, status=unique, solution=[-4.0, 4.5])
        """
        return (
            f"Solution("
            f"shape={self.original.rows}×{self.original.cols}, "
            f"status={self.status}, "
            f"solution={self.solution})"
        )

    def _repr_latex_(self) -> str:
        """Render the solution (unique vector or general solution) in LaTeX."""
        if self.solution is not None:
            return f"$x = {vector_to_latex(self.solution)}$"
        if self.particular is not None and self.null_space is not None:
            return f"$${self._general_solution(latex=True)}$$"
        return "$\\text{No solution (inconsistent system).}$"


class QREigenResult:
    """
    The result of an eigenvalue computation via the QR algorithm.

    Stores the original matrix, the computed eigenvalues, the corresponding
    eigenvectors, and metadata about the iterative process: how many
    iterations were run, whether the iteration converged, and the final
    (near) upper-triangular matrix the QR algorithm produced.

    Eigenvalues are read off the diagonal of the QR iterate, and each
    eigenvector is paired with the eigenvalue at the same index. The values
    are numerical approximations, not exact or symbolic results.

    Only real eigenvalues are supported. Matrices with complex eigenvalues
    (or eigenvalues of equal magnitude) may not converge; in that case
    ``converged`` is False and ``eigenvectors`` is empty.

    Parameters
    ----------
    original : Matrix
        The square matrix whose spectrum was computed.
    eigenvalues : list[float]
        The computed eigenvalues, in the order they appear on the diagonal
        of the final iterate.
    eigenvectors : list[Vector]
        The eigenvectors, paired by index with eigenvalues. Empty when the
        iteration did not converge.
    iterations : int
        The number of QR iterations performed.
    converged : bool
        Whether the below-diagonal mass fell below the tolerance before the
        iteration limit was reached.
    triangular : Matrix
        The final (near) upper-triangular matrix produced by the iteration.

    Examples
    --------
    >>> result = eigen_qr(Matrix([[2, 1], [1, 2]]))
    >>> sorted(round(v, 6) for v in result.eigenvalues)
    [1.0, 3.0]
    """

    def __init__(
        self,
        original: Matrix,
        eigenvalues: list[float],
        eigenvectors: list[Vector],
        iterations: int,
        converged: bool,
        triangular: Matrix,
    ) -> None:
        self.original = original
        self.eigenvalues = eigenvalues
        self.eigenvectors = eigenvectors
        self.iterations = iterations
        self.converged = converged
        self.triangular = triangular

    @property
    def pairs(self) -> list[tuple[float, Vector]]:
        """
        The eigenvalue/eigenvector pairs, zipped by index.

        Returns
        -------
        list[tuple[float, Vector]]
            One (eigenvalue, eigenvector) tuple per computed eigenvector.
            Empty when no eigenvectors were computed.
        """
        return list(zip(self.eigenvalues, self.eigenvectors, strict=False))

    def __str__(self) -> str:
        """
        Return a readable summary of the eigenvalue computation.

        Shows the iteration count and convergence status, then each
        eigenvalue together with its eigenvector when available.

        Returns
        -------
        str
            Human-readable eigendecomposition summary.
        """
        header: str = (
            f"Eigendecomposition of "
            f"{self.original.rows}×{self.original.cols} matrix"
            f" — {self.iterations} iterations (converged: {self.converged})\n"
        )

        if self.eigenvectors:
            body = "\n" + "\n".join(
                f"λ = {value}\n  v = {vector}" for value, vector in self.pairs
            )
        else:
            body = "\nEigenvalues: " + ", ".join(str(v) for v in self.eigenvalues)

        return header + body

    def __repr__(self) -> str:
        """
        Return a concise data inspection string for this QREigenResult.

        Returns
        -------
        str
            Compact representation showing shape, iteration count, and
            convergence status.

        Examples
        --------
        >>> eigen_qr(Matrix([[2, 1], [1, 2]]))
        QREigenResult(shape=2×2, iterations=..., converged=True)
        """
        return (
            f"QREigenResult("
            f"shape={self.original.rows}×{self.original.cols}, "
            f"iterations={self.iterations}, "
            f"converged={self.converged})"
        )

    def _repr_latex_(self) -> str:
        """Render the eigenvalue/eigenvector pairs in LaTeX."""
        values = ",\\; ".join(scalar_to_latex(round(v, 6)) for v in self.eigenvalues)
        if not self.eigenvectors:
            body = f"\\lambda \\in \\left\\{{ {values} \\right\\}}"
            if not self.converged:
                body = "\\text{did not converge; } " + body
            return f"${body}$"
        lines = []
        for i, (value, vector) in enumerate(self.pairs):
            lines.append(
                f"\\lambda_{{{i + 1}}} = {scalar_to_latex(round(value, 6))}, "
                f"\\quad v_{{{i + 1}}} = {vector_to_latex(vector)}"
            )
        return aligned_to_latex(lines)


def _linear_factor(root: Scalar, variable: str, latex: bool) -> str:
    """Render the factor (λ - root), simplifying the sign where possible."""
    text = scalar_to_latex(root) if latex else str(root)
    if isinstance(root, QuadraticNumber):
        if " " not in text and text.startswith("-"):
            return f"({variable} + {text[1:]})"
        if " " in text and not text.startswith(("(", "\\frac")):
            text = f"({text})"
        return f"({variable} - {text})"
    if root == 0:
        return variable
    if root < 0:
        return f"({variable} + {text[1:]})"
    return f"({variable} - {text})"


def _power(base: str, exponent: int, latex: bool) -> str:
    if exponent == 1:
        return base
    if latex:
        return f"{base}^{{{exponent}}}"
    return base + str(exponent).translate(_SUPERSCRIPTS)


class EigenResult:
    """
    The exact eigenvalues and eigenspaces of a 2×2 or 3×3 matrix.

    Built the way eigenvalues are found by hand: the characteristic
    polynomial det(A - λI) is computed exactly, its roots are the
    eigenvalues, and each eigenspace is the null space of A - λI. Every
    value is exact: rational eigenvalues are ints or Fractions, and
    irrational or complex ones are QuadraticNumbers such as (1 + √5)/2 or
    1 - 2i.

    Parameters
    ----------
    original : Matrix
        The square matrix whose eigenvalues were computed.
    characteristic_polynomial : Polynomial
        The polynomial det(A - λI), written in powers of λ.
    eigenvalues : list[Scalar]
        The distinct eigenvalues: real ones in increasing order, then
        complex ones.
    algebraic_multiplicities : list[int]
        How many times each eigenvalue is a root of the characteristic
        polynomial, paired by index with eigenvalues.
    eigenspaces : list[VectorSpace]
        The eigenspace of each eigenvalue, paired by index with
        eigenvalues. Each is spanned by a basis of eigenvectors scaled to
        avoid fractions.

    Examples
    --------
    >>> result = eigen(Matrix([[2, 1], [1, 2]]))
    >>> result.eigenvalues
    [1, 3]
    >>> print(result.characteristic_polynomial)
    λ² - 4λ + 3
    """

    def __init__(
        self,
        original: Matrix,
        characteristic_polynomial: Polynomial,
        eigenvalues: list[Scalar],
        algebraic_multiplicities: list[int],
        eigenspaces: list[VectorSpace],
    ) -> None:
        self.original = original
        self.characteristic_polynomial = characteristic_polynomial
        self.eigenvalues = eigenvalues
        self.algebraic_multiplicities = algebraic_multiplicities
        self.eigenspaces = eigenspaces

    @property
    def geometric_multiplicities(self) -> list[int]:
        """
        The dimension of each eigenspace, paired by index with eigenvalues.

        The geometric multiplicity is never larger than the algebraic one.
        When it is smaller for some eigenvalue, the matrix is defective.
        """
        return [len(space) for space in self.eigenspaces]

    @property
    def is_diagonalizable(self) -> bool:
        """
        Whether the matrix can be written as P D P⁻¹ with D diagonal.

        True exactly when every eigenvalue's geometric multiplicity equals
        its algebraic multiplicity, so that the eigenvectors form a basis.
        Complex eigenvalues count: a rotation is diagonalizable over ℂ.
        """
        return self.geometric_multiplicities == self.algebraic_multiplicities

    @property
    def has_complex_eigenvalues(self) -> bool:
        """Whether any eigenvalue has a non-zero imaginary part."""
        return any(
            isinstance(value, QuadraticNumber) and not value.is_real
            for value in self.eigenvalues
        )

    @property
    def pairs(self) -> list[tuple[Scalar, Vector]]:
        """
        Every (eigenvalue, eigenvector) pair from the eigenspace bases.

        An eigenvalue with a two-dimensional eigenspace contributes two
        pairs, one for each basis vector.
        """
        return [
            (value, vector)
            for value, space in zip(self.eigenvalues, self.eigenspaces, strict=True)
            for vector in space
        ]

    def diagonalization(self) -> tuple[Matrix, Matrix]:
        """
        Return P and D with A = P D P⁻¹.

        The columns of P are the eigenvectors and D holds the matching
        eigenvalues on its diagonal, in the same order.

        Returns
        -------
        tuple[Matrix, Matrix]
            The eigenvector matrix P and the diagonal matrix D.

        Raises
        ------
        ValueError
            If the matrix is defective (not diagonalizable).

        Examples
        --------
        >>> p, d = eigen(Matrix([[2, 1], [1, 2]])).diagonalization()
        >>> print(d)
        [[1, 0],
         [0, 3]]
        """
        if not self.is_diagonalizable:
            shortfalls = [
                f"λ = {value} appears {alg} times but has only {geo} "
                f"independent eigenvector{'s' if geo != 1 else ''}"
                for value, alg, geo in zip(
                    self.eigenvalues,
                    self.algebraic_multiplicities,
                    self.geometric_multiplicities,
                    strict=True,
                )
                if alg != geo
            ]
            raise ValueError(
                "This matrix is not diagonalizable: "
                + "; ".join(shortfalls)
                + ". There are not enough independent eigenvectors to build "
                "an invertible P."
            )
        pairs = self.pairs
        p = vector_column_matrix([vector for _, vector in pairs])
        d = diagonal([value for value, _ in pairs])
        return p, d

    def _factored(self, latex: bool) -> str:
        variable = "\\lambda" if latex else self.characteristic_polynomial.variable
        sign = "-" if self.characteristic_polynomial.leading_coefficient < 0 else ""
        return sign + "".join(
            _power(_linear_factor(value, variable, latex), count, latex)
            for value, count in zip(
                self.eigenvalues, self.algebraic_multiplicities, strict=True
            )
        )

    def __str__(self) -> str:
        """
        Return the full by-hand derivation of the eigenvalues.

        Shows the characteristic polynomial and its factored form, then
        each eigenvalue with its multiplicities and eigenspace basis, and
        finally whether the matrix is diagonalizable.
        """
        n = self.original.rows
        lines = [
            f"Eigenvalues of {n}×{n} matrix",
            f"det(A - λI) = {self.characteristic_polynomial} = {self._factored(False)}",
            "",
        ]
        for value, alg, geo, space in zip(
            self.eigenvalues,
            self.algebraic_multiplicities,
            self.geometric_multiplicities,
            self.eigenspaces,
            strict=True,
        ):
            lines.append(
                f"λ = {value}  (algebraic multiplicity {alg}, "
                f"geometric multiplicity {geo})"
            )
            lines.extend(f"  v = {vector}" for vector in space)
        lines.append("")
        if self.is_diagonalizable:
            lines.append("Diagonalizable: yes")
        else:
            lines.append("Diagonalizable: no (not enough independent eigenvectors)")
        return "\n".join(lines)

    def __repr__(self) -> str:
        """
        Return a concise data inspection string for this EigenResult.

        Examples
        --------
        >>> eigen(Matrix([[2, 1], [1, 2]]))
        EigenResult(shape=2×2, eigenvalues=[1, 3], diagonalizable=True)
        """
        values = ", ".join(str(v) for v in self.eigenvalues)
        return (
            f"EigenResult(shape={self.original.rows}×{self.original.cols}, "
            f"eigenvalues=[{values}], diagonalizable={self.is_diagonalizable})"
        )

    def _repr_latex_(self) -> str:
        """Render the characteristic polynomial and eigenspaces in LaTeX."""
        lines = [
            f"\\det(A - \\lambda I) &= {self.characteristic_polynomial._latex()} "
            f"= {self._factored(True)}"
        ]
        for i, (value, space) in enumerate(
            zip(self.eigenvalues, self.eigenspaces, strict=True)
        ):
            lines.append(
                f"\\lambda_{{{i + 1}}} &= {scalar_to_latex(value)}, "
                f"\\quad E_{{\\lambda_{{{i + 1}}}}} = {span_to_latex(space)}"
            )
        return aligned_to_latex(lines)


class JacobiRotation:
    """
    One plane rotation applied during a one-sided Jacobi sweep.

    The rotation mixes columns p and q of the working matrix so that they
    become orthogonal. Before the rotation, alpha and beta are the squared
    lengths of the two columns and gamma is their dot product. The rotation
    replaces a_p with cos·a_p − sin·a_q and a_q with sin·a_p + cos·a_q.

    Parameters
    ----------
    sweep : int
        The 1-based index of the sweep this rotation belongs to.
    p : int
        The index of the first column, with p < q.
    q : int
        The index of the second column.
    cos : float
        The cosine of the rotation angle.
    sin : float
        The sine of the rotation angle.
    t : float
        The tangent of the rotation angle.
    alpha : float
        The squared length of column p before the rotation.
    beta : float
        The squared length of column q before the rotation.
    gamma : float
        The dot product of columns p and q before the rotation.

    Examples
    --------
    >>> result = svd(Matrix([[1, 1], [1, 1]]), record="rotations")
    >>> rotation = result.steps[0].rotations[0]
    >>> rotation.p, rotation.q
    (0, 1)
    """

    def __init__(
        self,
        sweep: int,
        p: int,
        q: int,
        cos: float,
        sin: float,
        t: float,
        alpha: float,
        beta: float,
        gamma: float,
    ) -> None:
        self.sweep = sweep
        self.p = p
        self.q = q
        self.cos = cos
        self.sin = sin
        self.t = t
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def __str__(self) -> str:
        """
        Return a readable description of the rotation.

        Returns
        -------
        str
            The rotated column pair, the column statistics and the angle.
        """
        return (
            f"rotate columns {self.p} and {self.q}: "
            f"‖a_p‖² = {self.alpha:.4g}, ‖a_q‖² = {self.beta:.4g}, "
            f"a_p·a_q = {self.gamma:.4g} → cos = {self.cos:.6f}, "
            f"sin = {self.sin:.6f}"
        )

    def __repr__(self) -> str:
        """
        Return a concise data inspection string for this JacobiRotation.

        Returns
        -------
        str
            Compact representation showing the sweep, the pair and the angle.
        """
        return (
            f"JacobiRotation(sweep={self.sweep}, p={self.p}, q={self.q}, "
            f"cos={self.cos:.6g}, sin={self.sin:.6g})"
        )


class JacobiSweep:
    """
    One full sweep of one-sided Jacobi over every column pair.

    A sweep visits each pair (p, q) with p < q once. It records how many
    pairs were rotated and the largest |cos(angle between columns)| seen,
    which measures how far the columns were from orthogonal. A sweep with
    zero rotations means the algorithm has converged.

    Parameters
    ----------
    index : int
        The 1-based index of the sweep.
    rotation_count : int
        The number of rotations applied in this sweep.
    max_off : float
        The largest |γ| / √(αβ) seen in this sweep, or 0.0 if none.
    rotations : list[JacobiRotation]
        Every rotation applied, when recorded with record="rotations".
        Empty otherwise.
    matrix : Matrix | None
        The working matrix after this sweep, when recorded with
        record="rotations". None otherwise.

    Examples
    --------
    >>> result = svd(Matrix([[1, 1], [1, 1]]))
    >>> print(result.steps[0])
    Sweep 1: 1 rotation, max |cos(angle between columns)| = 1.0e+00
    """

    def __init__(
        self,
        index: int,
        rotation_count: int,
        max_off: float,
        rotations: list[JacobiRotation],
        matrix: Matrix | None,
    ) -> None:
        self.index = index
        self.rotation_count = rotation_count
        self.max_off = max_off
        self.rotations = rotations
        self.matrix = matrix

    def __str__(self) -> str:
        """
        Return a one-line summary of the sweep.

        Returns
        -------
        str
            The sweep index, rotation count and largest off-orthogonality.
        """
        return (
            f"Sweep {self.index}: {self.rotation_count} "
            f"rotation{'' if self.rotation_count == 1 else 's'}, "
            f"max |cos(angle between columns)| = {self.max_off:.1e}"
        )

    def __repr__(self) -> str:
        """
        Return a concise data inspection string for this JacobiSweep.

        Returns
        -------
        str
            Compact representation showing the index, count and max_off.
        """
        return (
            f"JacobiSweep(index={self.index}, "
            f"rotation_count={self.rotation_count}, max_off={self.max_off:.1e})"
        )


class SVDResult:
    """
    The result of a (thin) singular value decomposition.

    Stores the original m×n matrix A and the factors U (m×k, orthonormal
    columns), Σ (k×k diagonal) and V (n×k, orthonormal columns), with
    k = min(m, n), so that A = U Σ Vᵀ. The singular values are sorted in
    descending order. The Jacobi sweeps used to compute the factors are
    kept in ``steps``.

    The helpers ``approximation``, ``error``, ``energy``, ``storage`` and
    ``compression_ratio`` describe the best rank-k approximation
    A_k = σ₀u₀v₀ᵀ + ... + σ_{k-1}u_{k-1}v_{k-1}ᵀ, which is how SVD is used
    for compression.

    Parameters
    ----------
    original : Matrix
        The matrix that was decomposed.
    u : Matrix
        The m×k matrix of left singular vectors.
    sigma : list[float]
        The k singular values, in descending order.
    v : Matrix
        The n×k matrix of right singular vectors.
    sweeps : int
        The number of Jacobi sweeps performed.
    converged : bool
        Whether the last sweep made no rotations.
    steps : list[JacobiSweep]
        The recorded sweeps.
    tolerance : float
        The tolerance used for convergence and for the numerical rank.

    Examples
    --------
    >>> result = svd(Matrix([[3, 0], [0, 4]]))
    >>> result.sigma
    [4.0, 3.0]
    >>> result.rank
    2
    """

    def __init__(
        self,
        original: Matrix,
        u: Matrix,
        sigma: list[float],
        v: Matrix,
        sweeps: int,
        converged: bool,
        steps: list[JacobiSweep],
        tolerance: float,
    ) -> None:
        self.original = original
        self.u = u
        self.sigma = sigma
        self.s = Matrix(
            [
                [value if i == j else 0.0 for j in range(len(sigma))]
                for i, value in enumerate(sigma)
            ]
        )
        self.v = v
        self.sweeps = sweeps
        self.converged = converged
        self.steps = steps
        self.tolerance = tolerance

    @property
    def vt(self) -> Matrix:
        """
        The transpose of V, the k×n matrix whose rows are the vᵢ.

        Returns
        -------
        Matrix
            Vᵀ.
        """
        return self.v.T

    @property
    def rank(self) -> int:
        """
        The numerical rank: the number of σ above tolerance · σ₀ · max(m, n).

        Returns
        -------
        int
            The number of singular values treated as nonzero.

        Examples
        --------
        >>> svd(Matrix([[1, 1], [1, 1]])).rank
        1
        """
        if not self.sigma or self.sigma[0] == 0:
            return 0
        threshold = (
            self.tolerance * self.sigma[0] * max(self.original.rows, self.original.cols)
        )
        return sum(1 for value in self.sigma if value > threshold)

    @property
    def pairs(self) -> list[tuple[float, Vector, Vector]]:
        """
        The singular triples (σᵢ, uᵢ, vᵢ), in descending order of σ.

        Returns
        -------
        list[tuple[float, Vector, Vector]]
            One tuple per singular value.
        """
        u_columns = self.u.col_vectors
        v_columns = self.v.col_vectors
        return [
            (self.sigma[i], u_columns[i], v_columns[i]) for i in range(len(self.sigma))
        ]

    def _check_rank(self, k: int) -> None:
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError(f"k must be an int. Got {type(k).__name__}.")
        if not 0 <= k <= len(self.sigma):
            raise ValueError(
                f"k must satisfy 0 <= k <= {len(self.sigma)} "
                f"(the number of singular values). Got {k}."
            )

    def component(self, i: int) -> Matrix:
        """
        Return the rank-1 component σᵢ uᵢ vᵢᵀ.

        Parameters
        ----------
        i : int
            The 0-based index of the singular value.

        Returns
        -------
        Matrix
            The m×n matrix σᵢ uᵢ vᵢᵀ.

        Raises
        ------
        TypeError
            If i is not an int.
        ValueError
            If i is not in 0 <= i < k.

        Examples
        --------
        >>> result = svd(Matrix([[3, 0], [0, 4]]))
        >>> print(result.component(0))
        [[0.0, 0.0],
         [0.0, 4.0]]
        """
        if isinstance(i, bool) or not isinstance(i, int):
            raise TypeError(f"i must be an int. Got {type(i).__name__}.")
        if not 0 <= i < len(self.sigma):
            raise ValueError(
                f"i must satisfy 0 <= i < {len(self.sigma)} "
                f"(the number of singular values). Got {i}."
            )
        sigma = self.sigma[i]
        u_column = [float(row[i]) for row in self.u.to_list()]
        v_column = [float(row[i]) for row in self.v.to_list()]
        return Matrix([[sigma * a * b for b in v_column] for a in u_column])

    def approximation(self, k: int) -> Matrix:
        """
        Return the best rank-k approximation A_k = Σ_{i<k} σᵢ uᵢ vᵢᵀ.

        Parameters
        ----------
        k : int
            The number of singular values to keep, 0 <= k <= len(sigma).

        Returns
        -------
        Matrix
            The m×n matrix A_k. For k = 0 this is the zero matrix.

        Raises
        ------
        TypeError
            If k is not an int.
        ValueError
            If k is out of range.

        Examples
        --------
        >>> result = svd(Matrix([[3, 0], [0, 4]]))
        >>> print(result.approximation(1))
        [[0.0, 0.0],
         [0.0, 4.0]]
        """
        self._check_rank(k)
        u = self.u.to_list()
        v = self.v.to_list()
        return Matrix(
            [
                [
                    sum(
                        (
                            self.sigma[i] * float(u[row][i]) * float(v[col][i])
                            for i in range(k)
                        ),
                        0.0,
                    )
                    for col in range(self.original.cols)
                ]
                for row in range(self.original.rows)
            ]
        )

    def error(self, k: int) -> float:
        """
        Return ‖A − A_k‖_F, computed as √(Σ_{i>=k} σᵢ²).

        Parameters
        ----------
        k : int
            The number of singular values kept, 0 <= k <= len(sigma).

        Returns
        -------
        float
            The Frobenius norm of the approximation error.

        Examples
        --------
        >>> svd(Matrix([[3, 0], [0, 4]])).error(1)
        3.0
        """
        self._check_rank(k)
        return math.sqrt(sum(value * value for value in self.sigma[k:]))

    def relative_error(self, k: int) -> float:
        """
        Return ‖A − A_k‖_F / ‖A‖_F.

        Parameters
        ----------
        k : int
            The number of singular values kept, 0 <= k <= len(sigma).

        Returns
        -------
        float
            The relative error, or 0.0 when A is the zero matrix.

        Examples
        --------
        >>> svd(Matrix([[3, 0], [0, 4]])).relative_error(1)
        0.6
        """
        self._check_rank(k)
        total = self.error(0)
        if total == 0:
            return 0.0
        return self.error(k) / total

    def energy(self, k: int) -> float:
        """
        Return the fraction of Σσᵢ² captured by the first k singular values.

        Parameters
        ----------
        k : int
            The number of singular values kept, 0 <= k <= len(sigma).

        Returns
        -------
        float
            Σ_{i<k} σᵢ² / Σ σᵢ², or 1.0 when every σ is zero.

        Examples
        --------
        >>> svd(Matrix([[3, 0], [0, 4]])).energy(1)
        0.64
        """
        self._check_rank(k)
        total = sum(value * value for value in self.sigma)
        if total == 0:
            return 1.0
        return sum(value * value for value in self.sigma[:k]) / total

    def storage(self, k: int) -> int:
        """
        Return the number of values needed to store A_k: k · (m + n + 1).

        Parameters
        ----------
        k : int
            The number of singular values kept, 0 <= k <= len(sigma).

        Returns
        -------
        int
            The count of stored numbers (k columns of U, k of V, k σ values).

        Examples
        --------
        >>> svd(Matrix([[3, 0], [0, 4]])).storage(1)
        5
        """
        self._check_rank(k)
        return k * (self.original.rows + self.original.cols + 1)

    def compression_ratio(self, k: int) -> float:
        """
        Return storage(k) / (m · n), the cost of A_k relative to A itself.

        Parameters
        ----------
        k : int
            The number of singular values kept, 0 <= k <= len(sigma).

        Returns
        -------
        float
            Values below 1 mean A_k is cheaper to store than A.

        Examples
        --------
        >>> svd(Matrix([[3, 0], [0, 4]])).compression_ratio(1)
        1.25
        """
        self._check_rank(k)
        return self.storage(k) / (self.original.rows * self.original.cols)

    def rank_for_energy(self, fraction: float) -> int:
        """
        Return the smallest k with energy(k) >= fraction.

        Parameters
        ----------
        fraction : float
            The target energy, 0 <= fraction <= 1.

        Returns
        -------
        int
            The smallest number of singular values reaching the target.

        Raises
        ------
        TypeError
            If fraction is not a number.
        ValueError
            If fraction is not in [0, 1].

        Examples
        --------
        >>> svd(Matrix([[3, 0], [0, 4]])).rank_for_energy(0.5)
        1
        """
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
            raise TypeError(
                f"fraction must be a number. Got {type(fraction).__name__}."
            )
        if not 0 <= fraction <= 1:
            raise ValueError(
                f"fraction must satisfy 0 <= fraction <= 1. Got {fraction}."
            )
        for k in range(len(self.sigma) + 1):
            if self.energy(k) >= fraction:
                return k
        return len(self.sigma)

    def __str__(self) -> str:
        """
        Return a readable summary of the singular value decomposition.

        Shows the Jacobi sweeps (every rotation for record="rotations" on
        small matrices), then σ, U, Σ and Vᵀ, and states A = U Σ Vᵀ.

        Returns
        -------
        str
            Human-readable decomposition summary.
        """
        rows = self.original.rows
        cols = self.original.cols
        sweep_word = "sweep" if self.sweeps == 1 else "sweeps"
        status = "converged" if self.converged else "not converged"
        header = f"SVD of {rows}×{cols} matrix — {self.sweeps} {sweep_word}, {status}\n"

        detailed = min(rows, cols) <= 4 and any(
            step.matrix is not None for step in self.steps
        )
        steps_str = ""
        for step in self.steps:
            steps_str += f"\n{step}"
            if detailed:
                for rotation in step.rotations:
                    steps_str += f"\n  {rotation}"
                if step.matrix is not None:
                    steps_str += f"\n{step.matrix}\n"
        if steps_str:
            steps_str += "\n"

        values = ", ".join(f"{value:.6g}" for value in self.sigma)
        body = (
            f"\nσ = [{values}]\n"
            f"\nA = U Σ Vᵀ\n"
            f"\nU:\n{self.u}\n"
            f"\nΣ:\n{self.s}\n"
            f"\nVᵀ:\n{self.vt}"
        )
        return header + steps_str + body

    def __repr__(self) -> str:
        """
        Return a concise data inspection string for this SVDResult.

        Returns
        -------
        str
            Compact representation showing shape, rank, sweeps and convergence.

        Examples
        --------
        >>> svd(Matrix([[3, 0], [0, 4]]))
        SVDResult(shape=2×2, rank=2, sweeps=1, converged=True)
        """
        return (
            f"SVDResult(shape={self.original.rows}×{self.original.cols}, "
            f"rank={self.rank}, sweeps={self.sweeps}, converged={self.converged})"
        )

    def _repr_latex_(self) -> str:
        """Render the factorization ``A = U Σ Vᵀ`` in LaTeX."""
        return (
            f"$${matrix_to_latex(self.original)} = "
            f"{matrix_to_latex(self.u)}\\,{matrix_to_latex(self.s)}\\,"
            f"{matrix_to_latex(self.vt)}$$"
        )


class Projection:
    """
    The orthogonal projection of a vector onto a subspace.

    By the Orthogonal Decomposition Theorem, a vector y can be written in
    exactly one way as y = ŷ + z, where ŷ lies in a subspace W and z lies in
    the orthogonal complement W⊥. The projection ŷ is the closest point to y
    in W, and ‖z‖ is the distance from y to W.

    Given an orthogonal basis u_0, ..., u_{k-1} of W, each term
    (y·u_i / u_i·u_i) u_i is the part of y along u_i, and their sum is ŷ.

    Parameters
    ----------
    original : Vector
        The vector y that was projected.
    space : VectorSpace
        The subspace W that y was projected onto.
    orthogonal_basis : list[Vector]
        An orthogonal basis u_0, ..., u_{k-1} of W.
    components : list[Vector]
        The projection terms (y·u_i / u_i·u_i) u_i, one per basis vector,
        in the same order as orthogonal_basis.
    projection : Vector
        ŷ, the sum of the components.
    orthogonal : Vector
        z = y - ŷ, the component of y orthogonal to W.

    Examples
    --------
    >>> from panchi import VectorSpace, exact_vector, project
    >>> W = VectorSpace([exact_vector([2, 5, -1]), exact_vector([-2, 1, 1])])
    >>> p = project(exact_vector([1, 2, 3]), W)
    >>> print(p.projection)
    [-2/5, 2, 1/5]
    >>> print(p.orthogonal)
    [7/5, 0, 14/5]
    """

    def __init__(
        self,
        original: Vector,
        space: VectorSpace,
        orthogonal_basis: list[Vector],
        components: list[Vector],
        projection: Vector,
        orthogonal: Vector,
    ) -> None:
        self.original = original
        self.space = space
        self.orthogonal_basis = orthogonal_basis
        self.components = components
        self.projection = projection
        self.orthogonal = orthogonal

    @property
    def distance(self) -> Scalar:
        """
        The distance from y to the subspace, equal to ‖z‖.

        Returns
        -------
        int | float | Fraction
            The magnitude of the orthogonal component.

        Examples
        --------
        >>> from panchi import VectorSpace, exact_vector, project
        >>> W = VectorSpace([exact_vector([2, 5, -1]), exact_vector([-2, 1, 1])])
        >>> round(project(exact_vector([1, 2, 3]), W).distance, 3)
        3.13
        """
        return self.orthogonal.magnitude

    def __str__(self) -> str:
        """
        Return the orthogonal decomposition y = ŷ + z step by step.

        Lists the orthogonal basis, the projection onto each basis vector,
        their sum ŷ, the orthogonal component z, and the distance ‖z‖.

        Returns
        -------
        str
            Human-readable projection walkthrough.

        Examples
        --------
        >>> from panchi import VectorSpace, exact_vector, project
        >>> W = VectorSpace([exact_vector([2, 5, -1]), exact_vector([-2, 1, 1])])
        >>> print(project(exact_vector([1, 2, 3]), W))
        Orthogonal projection of [1, 2, 3] onto a 2-dimensional subspace of R^3
        <BLANKLINE>
        Orthogonal basis:
          u0 = [2, 5, -1]
          u1 = [-2, 1, 1]
        <BLANKLINE>
        Components:
          (y·u0 / u0·u0) u0 = (3/10) · [2, 5, -1] = [3/5, 3/2, -3/10]
          (y·u1 / u1·u1) u1 = (1/2) · [-2, 1, 1] = [-1, 1/2, 1/2]
        <BLANKLINE>
        ŷ = [3/5, 3/2, -3/10] + [-1, 1/2, 1/2] = [-2/5, 2, 1/5]
        z = y - ŷ = [7/5, 0, 14/5]
        distance = ‖z‖ = 3.1304951684997055
        """
        dimension = len(self.orthogonal_basis)
        lines = [
            f"Orthogonal projection of {self.original} onto a "
            f"{dimension}-dimensional subspace of R^{self.original.dims}",
            "",
            "Orthogonal basis:",
        ]
        if self.orthogonal_basis:
            for i, u in enumerate(self.orthogonal_basis):
                lines.append(f"  u{i} = {u}")
        else:
            lines.append("  (none — W is the zero subspace)")

        lines.append("")
        lines.append("Components:")
        if self.components:
            for i, (u, component) in enumerate(
                zip(self.orthogonal_basis, self.components, strict=True)
            ):
                coefficient = dot(self.original, u) / dot(u, u)
                lines.append(
                    f"  (y·u{i} / u{i}·u{i}) u{i} = ({coefficient}) · {u}"
                    f" = {component}"
                )
        else:
            lines.append("  (none — y has no component in the zero subspace)")

        terms = " + ".join(str(component) for component in self.components)
        lines.append("")
        if len(self.components) > 1:
            lines.append(f"ŷ = {terms} = {self.projection}")
        else:
            lines.append(f"ŷ = {self.projection}")
        lines.append(f"z = y - ŷ = {self.orthogonal}")
        lines.append(f"distance = ‖z‖ = {self.distance}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        """
        Return a concise data inspection string for this Projection.

        Returns
        -------
        str
            Compact representation showing the ambient dimension, the
            subspace dimension, and the projection vector.

        Examples
        --------
        >>> from panchi import VectorSpace, exact_vector, project
        >>> W = VectorSpace([exact_vector([2, 5, -1]), exact_vector([-2, 1, 1])])
        >>> project(exact_vector([1, 2, 3]), W)
        Projection(dims=3, subspace_dim=2, projection=[-2/5, 2, 1/5])
        """
        return (
            f"Projection("
            f"dims={self.original.dims}, "
            f"subspace_dim={len(self.orthogonal_basis)}, "
            f"projection={self.projection})"
        )

    def _repr_latex_(self) -> str:
        """Render y = ŷ + z with every projection term in LaTeX."""
        coefficients = [
            scalar_to_latex(dot(self.original, u) / dot(u, u))
            for u in self.orthogonal_basis
        ]
        if coefficients:
            terms = " + ".join(
                f"{coefficient}\\,u_{{{i}}}"
                for i, coefficient in enumerate(coefficients)
            )
            basis = span_to_latex(self.orthogonal_basis)
        else:
            terms = "0"
            basis = "\\{0\\}"
        return aligned_to_latex(
            [
                f"y &= {vector_to_latex(self.original)}",
                f"W &= {basis}",
                f"\\hat{{y}} &= {terms} = {vector_to_latex(self.projection)}",
                f"z &= y - \\hat{{y}} = {vector_to_latex(self.orthogonal)}",
                f"\\lVert z \\rVert &= {scalar_to_latex(self.distance)}",
            ]
        )
