from panchi.algorithms.decompositions import lu
from panchi.algorithms.reductions import ref, rref
from panchi.algorithms.results import (
    CofactorExpansion,
    CofactorTerm,
    CramerResult,
    DeterminantReduction,
    InverseResult,
    Reduction,
    Solution,
)
from panchi.algorithms.row_operations import RowOperation, RowSwap
from panchi.primitives.factories import identity
from panchi.primitives.matrix import Matrix
from panchi.primitives.vector import Vector
from panchi.primitives.vector_space import VectorSpace
from panchi.utils.deprecation import warn_deprecated
from panchi.utils.types import Scalar
from panchi.utils.validation import _require_non_empty_matrix


def _require_square_matrix(matrix: Matrix, what: str) -> None:
    """
    Check that matrix is a square Matrix before computing something from it.

    Parameters
    ----------
    matrix : Matrix
        The object to check.
    what : str
        What is being computed, such as "inverse", used in the error message.

    Raises
    ------
    TypeError
        If matrix is not a Matrix instance.
    ValueError
        If matrix is not square.
    """
    if not isinstance(matrix, Matrix):
        raise TypeError(
            f"Expected a Matrix, but got {type(matrix).__name__}. "
            f"Cannot compute the {what} of a {type(matrix).__name__}."
        )
    if not matrix.is_square:
        raise ValueError(
            f"Cannot compute the {what} of a non-square matrix. "
            f"Your matrix is {matrix.rows}×{matrix.cols}; it must be square (n×n)."
        )


def _calculate_inverse(n: int, steps: list[RowOperation]) -> Matrix:
    """
    Reconstruct the inverse matrix by replaying row operations on the identity.

    Applies each step from the RREF reduction sequentially to an n×n identity
    matrix. The result is the inverse of the original matrix, since the same
    sequence of operations that reduces A to I also transforms I into A⁻¹.

    Parameters
    ----------
    n : int
        The size of the square matrix being inverted.
    steps : list[RowOperation]
        The ordered row operations produced by reducing the original matrix
        to RREF.

    Returns
    -------
    Matrix
        The n×n inverse matrix.
    """
    result = identity(n)
    for step in steps:
        result = step.apply(result)
    return result


def _main_diagonal_product(matrix: Matrix) -> Scalar:
    """
    Compute the product of all entries on the main diagonal.

    Parameters
    ----------
    matrix : Matrix
        A square matrix whose diagonal entries will be multiplied together.

    Returns
    -------
    float
        The product of entries matrix[0][0], matrix[1][1], ..., matrix[n-1][n-1].
    """
    result = 1
    n = matrix.rows
    for i in range(n):
        result *= matrix[i][i]
    return result


def _swap_parity(steps: list[RowOperation]) -> int:
    """
    Compute the sign contribution of all row swaps in a step sequence.

    Each row swap flips the sign of the determinant. This function counts
    the number of RowSwap operations and returns 1 if that count is even,
    -1 if it is odd.

    Parameters
    ----------
    steps : list[RowOperation]
        The ordered row operations from an LU decomposition.

    Returns
    -------
    int
        1 if the number of row swaps is even, -1 if it is odd.
    """
    swap_count = sum(1 for step in steps if isinstance(step, RowSwap))
    return (-1) ** swap_count


def _inconsistent_rows(
    matrix_rref: Reduction, applied_b: Vector, tolerance: float = 0.0
) -> list[int]:
    """
    Find row indices that make the system inconsistent.

    A row is inconsistent if it is a zero row in the RREF of A but the
    corresponding entry in the transformed b is non-zero. This represents
    a contradiction of the form 0 = c where c ≠ 0.

    Parameters
    ----------
    matrix_rref : Reduction
        The RREF reduction of the coefficient matrix A.
    applied_b : Vector
        The right-hand side vector b after the same row operations from
        matrix_rref have been applied to it.
    tolerance : float, optional
        Entries of the transformed b with magnitude at or below this value
        are treated as zero. The default of 0.0 means exact comparison.

    Returns
    -------
    list[int]
        The row indices where the system is contradicted. Empty if the
        system is consistent.
    """
    pivot_row_indices = {row for row, _ in matrix_rref.pivots}
    zero_row_indices = set(range(matrix_rref.result.rows)) - pivot_row_indices
    inconsistent_indices = []
    for i in zero_row_indices:
        if abs(applied_b[i]) > tolerance:
            inconsistent_indices.append(i)

    return inconsistent_indices


def inverse(matrix: Matrix) -> InverseResult:
    """
    Compute the inverse of a square, invertible matrix.

    Reduces the matrix to RREF using Gauss-Jordan elimination and replays
    the recorded row operations on the identity matrix to construct A⁻¹.
    The matrix must be square and have full rank; otherwise it is singular
    and no inverse exists.

    Parameters
    ----------
    matrix : Matrix
        The matrix to invert. Must be square and have full rank.

    Returns
    -------
    InverseResult
        An object containing the original matrix, the computed inverse, and
        the sequence of row operations used.

    Raises
    ------
    TypeError
        If matrix is not a Matrix instance.
    ValueError
        If matrix is not square, is empty (0×0), or if matrix is singular
        (rank < n).

    Examples
    --------
    >>> m = Matrix([[1, 2], [3, 4]])
    >>> result = inverse(m)
    >>> print(result.inverse)
    [[-2.0, 1.0],
     [1.5, -0.5]]
    """
    _require_square_matrix(matrix, "inverse")
    _require_non_empty_matrix(matrix)
    n = matrix.rows
    matrix_rref = rref(matrix)
    if matrix_rref.rank != n:
        raise ValueError(
            f"Cannot compute the inverse of a singular matrix. "
            f"Your matrix has rank {matrix_rref.rank}, but must have rank {n}. "
            f"Only matrices with full rank are invertible."
        )
    steps = matrix_rref.steps
    inv = _calculate_inverse(n, steps)
    return InverseResult(matrix, inv, steps)


def determinant_lu(matrix: Matrix) -> float:
    """
    Compute the determinant of a square matrix using LU decomposition.

    Deprecated since 3.1.0. Use ``determinant`` or the exact
    ``determinant_by_reduction`` instead. Removed in 4.0.

    Factors the matrix into P, L, and U with row swaps, then
    multiplies the main diagonal entries of U by the parity of the
    permutation. Each row swap in P contributes a factor of -1 to the
    determinant, so the sign is adjusted by counting the number of swaps
    performed during factorization.

    Parameters
    ----------
    matrix : Matrix
        The matrix whose determinant will be computed. Must be square.

    Returns
    -------
    float
        The determinant of the matrix.

    Raises
    ------
    TypeError
        If matrix is not a Matrix instance.
    ValueError
        If matrix is not square.

    Examples
    --------
    >>> determinant_lu(Matrix([[1, 2], [3, 4]]))
    -2.0
    >>> determinant_lu(Matrix([[0, 1], [1, 2]]))
    -1

    See Also
    --------
    determinant : Determinant via cofactor expansion.
    """
    warn_deprecated(
        "determinant_lu", "determinant() or determinant_by_reduction() (exact)"
    )
    _require_square_matrix(matrix, "determinant")
    matrix_lu = lu(matrix)
    parity = _swap_parity(matrix_lu.steps)
    upper_diagonal_product = _main_diagonal_product(matrix_lu.upper)
    return parity * upper_diagonal_product


def _submatrix(matrix: Matrix, excluded_row: int, excluded_col: int) -> Matrix:
    """
    Return the submatrix formed by deleting one row and one column.

    Used when computing cofactors for the determinant.

    Parameters
    ----------
    matrix : Matrix
        The matrix to take the submatrix of.
    excluded_row : int
        The index of the row to remove.
    excluded_col : int
        The index of the column to remove.

    Returns
    -------
    Matrix
        The (n-1)×(n-1) submatrix with the specified row and column removed.
    """
    result = []
    for i in range(matrix.rows):
        if i == excluded_row:
            continue
        row = []
        for j in range(matrix.cols):
            if j == excluded_col:
                continue
            row.append(matrix[i][j])
        result.append(row)

    return Matrix(result)


def determinant(matrix: Matrix) -> Scalar:
    """
    Compute the determinant of a square matrix using cofactor expansion.

    The determinant is a scalar that encodes properties of the matrix,
    including whether it is invertible (det ≠ 0) and how it scales areas or
    volumes under transformation. Only defined for square matrices.

    Computed by expanding along the first row: for each entry in the first
    row, multiply it by its cofactor (the signed determinant of the submatrix
    formed by removing that entry's row and column), then sum the results.
    This preserves exact ``int``/``Fraction`` arithmetic, at the cost of
    O(n!) work; ``determinant_by_reduction`` is exact too and takes O(n³).
    By convention, the determinant of the 0×0 matrix is 1.

    Parameters
    ----------
    matrix : Matrix
        The matrix whose determinant will be computed. Must be square.

    Returns
    -------
    int | float | Fraction
        The determinant of the matrix.

    Raises
    ------
    TypeError
        If matrix is not a Matrix instance.
    ValueError
        If matrix is not square.

    Examples
    --------
    >>> determinant(Matrix([[1, 2], [3, 4]]))
    -2
    >>> determinant(Matrix([[6]]))
    6

    See Also
    --------
    determinant_by_reduction : Exact determinant via row reduction, with steps.
    cofactor_expansion : This expansion with every term shown.
    """
    _require_square_matrix(matrix, "determinant")

    if matrix.rows == 0:
        return 1

    if matrix.rows == 1:
        return matrix[0][0]

    if matrix.rows == 2:
        return (matrix[0][0] * matrix[1][1]) - (matrix[0][1] * matrix[1][0])

    det = 0
    for j in range(matrix.cols):
        entry = matrix[0][j]
        if entry != 0:
            sign = (-1) ** j
            det += sign * entry * determinant(_submatrix(matrix, 0, j))

    return det


def cofactor_expansion(
    matrix: Matrix, along: str = "row", index: int = 0
) -> CofactorExpansion:
    """
    Compute the determinant by cofactor expansion, keeping every term.

    Expands along one row or column: each entry a_ij is multiplied by its
    cofactor (-1)^(i+j) · det(M_ij), where M_ij is the matrix left after
    deleting row i and column j, and the terms are summed. Choosing a row or
    column with many zeros makes the hand computation shortest; the result
    is the same whichever line is chosen.

    Parameters
    ----------
    matrix : Matrix
        The square matrix to expand. Must be at least 2×2.
    along : str, optional
        "row" (default) or "column".
    index : int, optional
        Which row or column to expand along (0-based). Defaults to 0.

    Returns
    -------
    CofactorExpansion
        Every term of the expansion and the determinant.

    Raises
    ------
    TypeError
        If matrix is not a Matrix instance, or index is not an integer.
    ValueError
        If matrix is not square or is 1×1, along is not "row" or "column",
        or index is out of range.

    Examples
    --------
    >>> A = Matrix([[2, 1, 0], [1, 3, 1], [0, 1, 4]])
    >>> cofactor_expansion(A).determinant
    18
    >>> cofactor_expansion(A, along="column", index=2).determinant
    18
    """
    _require_square_matrix(matrix, "cofactor expansion")
    n = matrix.rows
    if n < 2:
        raise ValueError(
            "Cofactor expansion needs at least a 2×2 matrix. "
            "The determinant of a 1×1 matrix is its only entry."
        )
    if along not in ("row", "column"):
        raise ValueError(f"along must be 'row' or 'column'. Got {along!r}.")
    if not isinstance(index, int):
        raise TypeError(f"index must be an integer. Got {type(index).__name__}.")
    if not (0 <= index < n):
        raise ValueError(
            f"{along.capitalize()} index {index} is out of range for a "
            f"{n}×{n} matrix. Valid indices are 0 to {n - 1}."
        )

    terms = []
    for k in range(n):
        i, j = (index, k) if along == "row" else (k, index)
        minor = _submatrix(matrix, i, j)
        terms.append(CofactorTerm(i, j, matrix[i][j], minor, determinant(minor)))
    return CofactorExpansion(matrix, along, index, terms)


def determinant_by_reduction(matrix: Matrix) -> DeterminantReduction:
    """
    Compute the determinant exactly by reducing to row echelon form.

    Reduces the matrix with ref(), which uses only row swaps and row
    additions. Row additions leave the determinant unchanged and each swap
    flips its sign, so det(A) = (-1)^swaps times the product of the
    diagonal of the echelon form. This takes O(n³) work instead of the O(n!)
    of cofactor expansion and stays exact for int and Fraction entries.

    Parameters
    ----------
    matrix : Matrix
        The square matrix whose determinant will be computed.

    Returns
    -------
    DeterminantReduction
        The reduction, the number of swaps, and the determinant.

    Raises
    ------
    TypeError
        If matrix is not a Matrix instance.
    ValueError
        If matrix is not square.

    Examples
    --------
    >>> determinant_by_reduction(Matrix([[0, 2], [3, 4]])).determinant
    -6
    """
    _require_square_matrix(matrix, "determinant")
    reduction = ref(matrix)
    swaps = sum(1 for step in reduction.steps if isinstance(step, RowSwap))
    return DeterminantReduction(matrix, reduction, swaps)


def adjugate(matrix: Matrix) -> Matrix:
    """
    Return the adjugate (classical adjoint) of a square matrix.

    The adjugate is the transpose of the cofactor matrix, whose entry (i, j)
    is (-1)^(i+j) · det(M_ij). It satisfies A @ adj(A) == det(A) · I, so
    when det(A) ≠ 0 the inverse is adj(A) / det(A).

    Parameters
    ----------
    matrix : Matrix
        The square matrix.

    Returns
    -------
    Matrix
        The adjugate, with the same shape as matrix.

    Raises
    ------
    TypeError
        If matrix is not a Matrix instance.
    ValueError
        If matrix is not square.

    Examples
    --------
    >>> print(adjugate(Matrix([[1, 2], [3, 4]])))
    [[4, -2],
     [-3, 1]]
    """
    _require_square_matrix(matrix, "adjugate")
    n = matrix.rows
    if n == 1:
        return Matrix([[1]])
    cofactors = [
        [(-1) ** (i + j) * determinant(_submatrix(matrix, i, j)) for j in range(n)]
        for i in range(n)
    ]
    return Matrix(cofactors).T


def cramer(A: Matrix, b: Vector) -> CramerResult:
    """
    Solve a square system Ax = b with Cramer's rule.

    Each unknown is x_i = det(A_i) / det(A), where A_i is A with column i
    replaced by b. Only works when det(A) ≠ 0, i.e. when the system has a
    unique solution.

    Parameters
    ----------
    A : Matrix
        The square coefficient matrix.
    b : Vector
        The right-hand side, with one component per row of A.

    Returns
    -------
    CramerResult
        The replaced matrices, their determinants, and the solution.

    Raises
    ------
    TypeError
        If A is not a Matrix or b is not a Vector.
    ValueError
        If A is not square, b has the wrong dimension, or det(A) is zero.

    Examples
    --------
    >>> print(cramer(Matrix([[2, 1], [1, 3]]), Vector([3, 5])).solution)
    [0.8, 1.4]
    """
    _require_square_matrix(A, "Cramer's rule solution")
    if not isinstance(b, Vector):
        raise TypeError(f"Expected b to be a Vector, but got {type(b).__name__}.")
    n = A.rows
    if b.dims != n:
        raise ValueError(
            f"b must have one component per row of A. "
            f"A has {n} rows but b has {b.dims} components."
        )

    det = determinant(A)
    if det == 0:
        raise ValueError(
            "Cramer's rule needs det(A) ≠ 0, but det(A) = 0. The system has "
            "either no solution or infinitely many; use solve() instead."
        )

    replaced = [
        Matrix([[b[i] if j == col else A[i][j] for j in range(n)] for i in range(n)])
        for col in range(n)
    ]
    replaced_determinants = [determinant(m) for m in replaced]
    solution = Vector([value / det for value in replaced_determinants])
    return CramerResult(A, b, det, replaced, replaced_determinants, solution)


def rank(obj: Matrix | VectorSpace) -> int:
    """
    Return the rank of a matrix or vector space.

    Rank is fundamentally a matrix property: the number of linearly
    independent rows (equivalently, columns) of a matrix, computed as the
    number of pivots in its reduced row echelon form. A ``VectorSpace``'s
    rank is *defined* as the rank of the matrix whose rows are its spanning
    vectors — so the same function answers both, and
    ``rank(m) == rank(VectorSpace(m.col_vectors))``.

    Parameters
    ----------
    obj : Matrix or VectorSpace
        The matrix, or the vector space whose generators to rank.

    Returns
    -------
    int
        The number of linearly independent rows/vectors.

    Examples
    --------
    >>> rank(Matrix([[1, 2], [2, 4]]))
    1
    >>> rank(VectorSpace([Vector([1, 0]), Vector([0, 1]), Vector([1, 1])]))
    2
    """
    if isinstance(obj, VectorSpace):
        matrix = Matrix([v.to_list() for v in obj.data])
    else:
        matrix = obj
    return ref(matrix).rank


def nullity(matrix: Matrix) -> int:
    """
    Return the nullity of a matrix — the dimension of its null space.

    By the rank–nullity theorem, ``rank(matrix) + nullity(matrix)`` equals
    the number of columns of the matrix.

    Parameters
    ----------
    matrix : Matrix
        The matrix whose nullity to compute.

    Returns
    -------
    int
        The dimension of the null space (number of free columns).

    Examples
    --------
    >>> nullity(Matrix([[1, 2, 3], [4, 5, 6]]))
    1
    """
    return ref(matrix).nullity


def is_invertible(matrix: Matrix) -> bool:
    """
    Return True if the matrix is non-empty, square, and invertible (full rank).

    A matrix is invertible when it is at least 1×1, square, and its rank
    equals its number of rows (equivalently, its determinant is non-zero).
    Empty (0×0) matrices return False, matching ``inverse()``. This uses
    the rank via RREF rather than the O(n!) cofactor determinant.

    Parameters
    ----------
    matrix : Matrix
        The matrix to test.

    Returns
    -------
    bool
        True if the matrix is non-empty, square, and full rank, False
        otherwise.

    Examples
    --------
    >>> is_invertible(Matrix([[1, 2], [3, 4]]))
    True
    >>> is_invertible(Matrix([[1, 2], [2, 4]]))
    False
    """
    return matrix.rows > 0 and matrix.is_square and rank(matrix) == matrix.rows


def is_symmetric(matrix: Matrix) -> bool:
    """
    Return True if the matrix equals its own transpose.

    Only square matrices can be symmetric. A symmetric matrix satisfies
    ``A == Aᵀ`` entrywise.

    Parameters
    ----------
    matrix : Matrix
        The matrix to test.

    Returns
    -------
    bool
        True if the matrix is square and equal to its transpose.

    Examples
    --------
    >>> is_symmetric(Matrix([[1, 2], [2, 1]]))
    True
    >>> is_symmetric(Matrix([[1, 2], [3, 4]]))
    False
    """
    return matrix.is_square and matrix == matrix.transpose()


def is_upper_triangular(matrix: Matrix) -> bool:
    """
    Check whether a matrix is upper triangular.

    A square matrix is upper triangular when every entry strictly below the main
    diagonal is zero. Entries on and above the diagonal can be anything.

    Parameters
    ----------
    matrix : Matrix
        The matrix to check.

    Returns
    -------
    bool
        True if matrix is square and all entries below the main diagonal
        are zero, False otherwise. Non-square matrices always return False.

    Examples
    --------
    >>> from panchi import Matrix, is_upper_triangular
    >>> is_upper_triangular(Matrix([[1, 2], [0, 3]]))
    True
    >>> is_upper_triangular(Matrix([[1, 2], [4, 3]]))
    False

    Non-square matrices are never upper triangular:

    >>> is_upper_triangular(Matrix([[1, 2, 3], [0, 4, 5]]))
    False

    See Also
    --------
    is_lower_triangular : Check for zeros above the main diagonal.
    is_diagonal : Check for zeros both above and below the main diagonal.
    lu : Factor a matrix into lower and upper triangular parts.
    """
    if not matrix.is_square:
        return False

    for r in range(matrix.rows):
        for c in range(matrix.cols):
            if r > c and matrix[r][c] != 0:
                return False

    return True


def is_lower_triangular(matrix: Matrix) -> bool:
    """
    Check whether a matrix is lower triangular.

    A square matrix is lower triangular when every entry strictly above the main
    diagonal is zero. Entries on and below the diagonal can be anything.

    Parameters
    ----------
    matrix : Matrix
        The matrix to check.

    Returns
    -------
    bool
        True if matrix is square and all entries above the main diagonal
        are zero, False otherwise. Non-square matrices always return False.

    Examples
    --------
    >>> from panchi import Matrix, is_lower_triangular
    >>> is_lower_triangular(Matrix([[1, 0], [4, 3]]))
    True
    >>> is_lower_triangular(Matrix([[1, 2], [4, 3]]))
    False

    Non-square matrices are never lower triangular:

    >>> is_lower_triangular(Matrix([[1, 0], [4, 3], [5, 6]]))
    False

    See Also
    --------
    is_upper_triangular : Check for zeros below the main diagonal.
    is_diagonal : Check for zeros both above and below the main diagonal.
    lu : Factor a matrix into lower and upper triangular parts.
    """
    if not matrix.is_square:
        return False

    for r in range(matrix.rows):
        for c in range(matrix.cols):
            if r < c and matrix[r][c] != 0:
                return False

    return True


def is_diagonal(matrix: Matrix) -> bool:
    """
    Check whether a matrix is diagonal.

    A square matrix is diagonal when every entry off the main diagonal is zero.
    This is the same as being both upper and lower triangular. Entries on the
    diagonal can be anything, including zero, so the zero matrix and the identity
    are both diagonal.

    Parameters
    ----------
    matrix : Matrix
        The matrix to check.

    Returns
    -------
    bool
        True if matrix is square and all entries off the main diagonal
        are zero, False otherwise. Non-square matrices always return False.

    Examples
    --------
    >>> from panchi import Matrix, is_diagonal
    >>> is_diagonal(Matrix([[2, 0], [0, 5]]))
    True

    A triangular matrix with a nonzero off-diagonal entry is not diagonal:

    >>> is_diagonal(Matrix([[2, 1], [0, 5]]))
    False

    See Also
    --------
    is_upper_triangular : Check for zeros below the main diagonal.
    is_lower_triangular : Check for zeros above the main diagonal.
    """
    return is_upper_triangular(matrix) and is_lower_triangular(matrix)


def _null_space_basis(reduction: Reduction) -> list[Vector]:
    """
    Extract a parametric basis for the null space from an RREF reduction.

    For each free (non-pivot) column, builds the null-space basis vector that
    sets that free variable to 1 and solves for the pivot variables. Returns
    an empty list when the reduction has full column rank.
    """
    n = reduction.original.cols
    pivot_cols = {col for _, col in reduction.pivots}
    pivot_map = {col: row for row, col in reduction.pivots}
    free_cols = [j for j in range(n) if j not in pivot_cols]

    null_vectors = []
    for fc in free_cols:
        components: list[Scalar] = [0] * n
        components[fc] = 1
        for pc, pr in pivot_map.items():
            components[pc] = -reduction.result[pr][fc]
        null_vectors.append(Vector(components))

    return null_vectors


def solve(A: Matrix, b: Vector, tolerance: float = 0.0) -> Solution:
    """
    Solve the linear system Ax = b.

    Reduces A to RREF and applies the same row operations to b. The
    system's status is determined by inspecting the reduced forms: an
    inconsistent row (zero row in A with a non-zero corresponding entry
    in b) means no solution exists; fewer pivots than variables means
    infinitely many solutions exist; otherwise a unique solution is
    extracted from the pivot rows of the transformed b.

    Parameters
    ----------
    A : Matrix
        The coefficient matrix in the system Ax = b.
    b : Vector
        The right-hand side vector in the system Ax = b.
    tolerance : float, optional
        Pivot and right-hand-side magnitudes at or below this value are
        treated as zero during reduction. The default of 0.0 performs an
        exact solve. A small positive tolerance lets the solver treat a
        matrix that is only approximately rank-deficient as singular, which
        is how eigenvectors are recovered as the null space of A - λI for a
        floating-point eigenvalue estimate λ.

    Returns
    -------
    Solution
        An object containing the original matrix and vector, the status
        ('unique', 'infinite', or 'inconsistent'), the solution vector
        if unique, and the row operations applied.

    Raises
    ------
    TypeError
        If A is not a Matrix instance, or b is not a Vector instance.
    ValueError
        If the number of rows in A does not match the length of b.

    Examples
    --------
    >>> A = Matrix([[2, 1], [5, 3]])
    >>> b = Vector([1, 2])
    >>> result = solve(A, b)
    >>> result.status
    'unique'
    >>> print(result.solution)
    [1.0, -1.0]
    """
    if not isinstance(A, Matrix):
        raise TypeError(
            f"Expected a Matrix for A, but got {type(A).__name__}. "
            f"Solve is only defined for Matrix objects."
        )
    if not isinstance(b, Vector):
        raise TypeError(
            f"Expected a Vector for b, but got {type(b).__name__}. "
            f"Solve is only defined for Vector objects."
        )
    if A.rows != b.dims:
        raise ValueError(
            f"The number of rows in A must match the length of b. "
            f"A has {A.rows} rows but b has {b.dims} entries."
        )

    matrix_rref = rref(A, tolerance)
    steps = matrix_rref.steps

    applied_b = b
    for step in steps:
        applied_b = step.apply(applied_b)

    if _inconsistent_rows(matrix_rref, applied_b, tolerance):
        return Solution(A, b, "inconsistent", None, steps)

    if matrix_rref.nullity > 0:
        n = A.cols
        pivot_map = {col: row for row, col in matrix_rref.pivots}
        null_vectors = _null_space_basis(matrix_rref)

        particular_components: list[Scalar] = [0] * n
        for pc, pr in pivot_map.items():
            particular_components[pc] = applied_b[pr]
        particular = Vector(particular_components)

        null_space = VectorSpace(null_vectors)
        return Solution(A, b, "infinite", None, steps, particular, null_space)

    pivot_row_indices = [
        row for row, _ in sorted(matrix_rref.pivots, key=lambda p: p[1])
    ]
    solution = Vector([applied_b[row] for row in pivot_row_indices])
    return Solution(A, b, "unique", solution, steps)
