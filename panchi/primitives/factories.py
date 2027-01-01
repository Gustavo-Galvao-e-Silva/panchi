from __future__ import annotations

import random
from fractions import Fraction
from math import cos, pi, sin

from panchi.primitives.matrix import Matrix
from panchi.primitives.vector import Vector
from panchi.symbolic.quadratic_number import QuadraticNumber
from panchi.utils.deprecation import warn_deprecated
from panchi.utils.types import Scalar


def _is_int(value: object) -> bool:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _check_dims(dims: int) -> None:
    """Raise if dims is not a positive integer."""
    if not _is_int(dims):
        raise TypeError(f"Dimension must be an integer. Got {type(dims).__name__}.")
    if dims <= 0:
        raise ValueError(f"Dimension must be positive. Got {dims}.")


def _check_shape(rows: int, cols: int) -> None:
    """Raise if rows or cols is not a positive integer."""
    if not _is_int(rows) or not _is_int(cols):
        raise TypeError(
            f"Rows and columns must be integers. Got rows: {type(rows).__name__}, cols: {type(cols).__name__}."
        )
    if rows <= 0 or cols <= 0:
        raise ValueError(
            f"Rows and columns must be positive. Got rows: {rows}, cols: {cols}."
        )


def _to_fraction(value: Scalar | str) -> Fraction:
    """Convert one exact_vector or exact_matrix entry to a Fraction."""
    if isinstance(value, bool):
        raise TypeError(
            "Cannot convert bool to a Fraction. "
            "Booleans are not valid scalars; use 1 or 0 explicitly."
        )
    if isinstance(value, QuadraticNumber):
        raise TypeError(
            "exact_matrix and exact_vector produce Fraction entries, and a "
            "QuadraticNumber is already exact. Pass it to Matrix or Vector directly."
        )
    try:
        return Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        raise TypeError(
            f"Cannot convert {value!r} ({type(value).__name__}) to a Fraction. "
            f"Use a number such as 2, 0.5 or Fraction(1, 3), or a string like '1/3'."
        ) from None


def identity(n: int) -> Matrix:
    """
    Create an n×n identity matrix.

    The identity matrix is a square matrix with ones on the diagonal
    and zeros elsewhere. It acts as the multiplicative identity in
    matrix operations (I × A = A × I = A).

    Parameters
    ----------
    n : int
        Size of the identity matrix (number of rows and columns).

    Returns
    -------
    Matrix
        An n×n identity matrix.

    Raises
    ------
    TypeError
        If n is not an integer or is a bool.
    ValueError
        If n is not a positive integer.

    Examples
    --------
    >>> I = identity(3)
    >>> print(I)
    [[1, 0, 0],
     [0, 1, 0],
     [0, 0, 1]]
    """
    if not _is_int(n):
        raise TypeError(f"Size must be an integer. Got {type(n).__name__}.")
    if n <= 0:
        raise ValueError(f"Size must be positive. Got {n}.")

    return Matrix([[1 if i == j else 0 for j in range(n)] for i in range(n)])


def zero_matrix(rows: int, cols: int) -> Matrix:
    """
    Create a matrix filled with zeros.

    Parameters
    ----------
    rows : int
        Number of rows in the matrix.
    cols : int
        Number of columns in the matrix.

    Returns
    -------
    Matrix
        A rows×cols matrix filled with zeros.

    Raises
    ------
    TypeError
        If rows or cols is not an integer or is a bool.
    ValueError
        If rows or cols is not positive.

    Examples
    --------
    >>> Z = zero_matrix(2, 3)
    >>> print(Z)
    [[0, 0, 0],
     [0, 0, 0]]
    """
    _check_shape(rows, cols)

    return Matrix([[0 for _ in range(cols)] for _ in range(rows)])


def one_matrix(rows: int, cols: int) -> Matrix:
    """
    Create a matrix filled with ones.

    Deprecated since 3.1.0. Use ``Matrix([[1] * cols for _ in
    range(rows)])`` instead. Removed in 4.0.

    Parameters
    ----------
    rows : int
        Number of rows in the matrix.
    cols : int
        Number of columns in the matrix.

    Returns
    -------
    Matrix
        A rows×cols matrix filled with ones.

    Raises
    ------
    TypeError
        If rows or cols is not an integer or is a bool.
    ValueError
        If rows or cols is not positive.

    Examples
    --------
    >>> O = one_matrix(2, 3)
    >>> print(O)
    [[1, 1, 1],
     [1, 1, 1]]
    """
    warn_deprecated(
        "one_matrix(rows, cols)", "Matrix([[1] * cols for _ in range(rows)])"
    )
    _check_shape(rows, cols)

    return Matrix([[1 for _ in range(cols)] for _ in range(rows)])


def zero_vector(dims: int) -> Vector:
    """
    Create a vector filled with zeros.

    The zero vector is the additive identity in vector spaces
    (v + 0 = v for any vector v).

    Parameters
    ----------
    dims: int
        Number of components in the vector.

    Returns
    -------
    Vector
        A vector with all components equal to zero.

    Raises
    ------
    TypeError
        If dims is not an integer or is a bool.
    ValueError
        If dims is not positive.

    Examples
    --------
    >>> z = zero_vector(3)
    >>> print(z)
    [0, 0, 0]
    """
    _check_dims(dims)

    return Vector([0 for _ in range(dims)])


def one_vector(dims: int) -> Vector:
    """
    Create a vector filled with ones.

    Deprecated since 3.1.0. Use ``Vector([1] * dims)`` instead. Removed in
    4.0.

    Parameters
    ----------
    dims: int
        Number of components in the vector.

    Returns
    -------
    Vector
        A vector with all components equal to one.

    Raises
    ------
    TypeError
        If dims is not an integer or is a bool.
    ValueError
        If dims is not positive.

    Examples
    --------
    >>> o = one_vector(3)
    >>> print(o)
    [1, 1, 1]
    """
    warn_deprecated("one_vector(dims)", "Vector([1] * dims)")
    _check_dims(dims)

    return Vector([1 for _ in range(dims)])


def unit_vector(dims: int, index: int) -> Vector:
    """
    Create a unit vector (standard basis vector).

    A unit vector has a single component equal to 1 and all others equal to 0.
    These form the standard basis for vector spaces.

    Parameters
    ----------
    dims: int
        Number of components in the vector.
    index : int
        Position of the 1 component (0-indexed).

    Returns
    -------
    Vector
        A unit vector with 1 at the specified index.

    Raises
    ------
    TypeError
        If dims or index is not an integer or is a bool.
    ValueError
        If dims is not positive or index is out of range.

    Examples
    --------
    >>> e2 = unit_vector(3, 1)
    >>> print(e2)
    [0, 1, 0]
    """
    if not _is_int(dims) or not _is_int(index):
        raise TypeError(
            f"Dimension and index must be integers. Got dimension: {type(dims).__name__}, index: {type(index).__name__}."
        )
    if dims <= 0:
        raise ValueError(f"Dimension must be positive. Got {dims}.")
    if index < 0 or index >= dims:
        raise ValueError(f"Index must be between 0 and {dims - 1}. Got {index}.")

    return Vector([1 if i == index else 0 for i in range(dims)])


def diagonal(values: list | Vector) -> Matrix:
    """
    Create a diagonal matrix from a list of values.

    A diagonal matrix has the specified values on its main diagonal
    and zeros everywhere else.

    Parameters
    ----------
    values : list[int | float | Fraction] | Vector
        The diagonal values.

    Returns
    -------
    Matrix
        A square matrix with values on the diagonal.

    Raises
    ------
    TypeError
        If values is not a list or Vector.
    ValueError
        If values is empty.

    Examples
    --------
    >>> D = diagonal([1, 2, 3])
    >>> print(D)
    [[1, 0, 0],
     [0, 2, 0],
     [0, 0, 3]]
    """
    if not isinstance(values, (list, Vector)):
        raise TypeError(
            f"Values must be a list or Vector. Got {type(values).__name__}."
        )
    if len(values) == 0:
        raise ValueError("Values must not be empty.")

    n = len(values)
    return Matrix([[values[i] if i == j else 0 for j in range(n)] for i in range(n)])


def random_vector(dims: int, low: int | float = 0.0, high: int | float = 1.0) -> Vector:
    """
    Create a vector with random components.

    Components are uniformly distributed in the range [low, high).

    Parameters
    ----------
    dims : int
        Number of components in the vector.
    low : int | float, optional
        Lower bound of the random range (inclusive). Default is 0.0.
    high : int | float, optional
        Upper bound of the random range (exclusive). Default is 1.0.

    Returns
    -------
    Vector
        A vector with random components.

    Raises
    ------
    TypeError
        If dims is not an integer or is a bool.
    ValueError
        If dims is not positive.
    ValueError
        If low is not smaller than high.

    Examples
    --------
    >>> v = random_vector(3, low=-1.0, high=1.0)
    >>> v.dims
    3
    """
    _check_dims(dims)

    if low >= high:
        raise ValueError(
            f"Low must be smaller than high. Got low: {low}, high: {high}."
        )

    return Vector([random.uniform(low, high) for _ in range(dims)])


def random_matrix(
    rows: int, cols: int, low: int | float = 0.0, high: int | float = 1.0
) -> Matrix:
    """
    Create a matrix with random elements.

    Elements are uniformly distributed in the range [low, high).

    Parameters
    ----------
    rows : int
        Number of rows in the matrix.
    cols : int
        Number of columns in the matrix.
    low : int | float, optional
        Lower bound of the random range (inclusive). Default is 0.0.
    high : int | float, optional
        Upper bound of the random range (exclusive). Default is 1.0.

    Returns
    -------
    Matrix
        A matrix with random elements.

    Raises
    ------
    TypeError
        If rows or cols is not an integer or is a bool.
    ValueError
        If rows or cols is not positive.
    ValueError
        If low is not smaller than high.

    Examples
    --------
    >>> m = random_matrix(2, 3, low=0.0, high=10.0)
    >>> m.shape
    (2, 3)
    """
    _check_shape(rows, cols)

    if low >= high:
        raise ValueError(
            f"Low must be smaller than high. Got low: {low}, high: {high}."
        )

    return Matrix(
        [[random.uniform(low, high) for _ in range(cols)] for _ in range(rows)]
    )


def rotation_matrix_2d(angle: int | float, radians: bool = True) -> Matrix:
    """
    Create a 2D rotation matrix.

    Produces a matrix that rotates vectors in 2D space by the specified angle
    counterclockwise around the origin.

    Parameters
    ----------
    angle : int | float
        The rotation angle.
    radians : bool, optional
        If True, angle is in radians. If False, angle is in degrees.
        Default is True.

    Returns
    -------
    Matrix
        A 2×2 rotation matrix.

    Examples
    --------
    >>> import math
    >>> R = rotation_matrix_2d(math.pi / 2)
    >>> v = Vector([1, 0])
    >>> rotated = R @ v
    >>> print(Vector([round(x, 10) for x in rotated]))
    [0.0, 1.0]
    """
    angle_radians = angle if radians else (angle * pi / 180)
    cos_angle = cos(angle_radians)
    sin_angle = sin(angle_radians)

    return Matrix([[cos_angle, -sin_angle], [sin_angle, cos_angle]])


def rotation_matrix_3d(
    angle: int | float, axis: Vector, radians: bool = True
) -> Matrix:
    """
    Create a 3D rotation matrix using Rodrigues' rotation formula.

    Produces a matrix that rotates vectors in 3D space by the specified angle
    around the given axis vector.

    Parameters
    ----------
    angle : int | float
        The rotation angle.
    axis : Vector
        The axis of rotation (will be normalized automatically).
    radians : bool, optional
        If True, angle is in radians. If False, angle is in degrees.
        Default is True.

    Returns
    -------
    Matrix
        A 3×3 rotation matrix.

    Raises
    ------
    ValueError
        If the axis is the zero vector.

    Examples
    --------
    >>> import math
    >>> axis = Vector([0, 0, 1])
    >>> R = rotation_matrix_3d(math.pi / 2, axis)
    >>> v = Vector([1, 0, 0])
    >>> rotated = R @ v
    >>> print(Vector([round(x, 10) for x in rotated]))
    [0.0, 1.0, 0.0]
    """
    if axis.magnitude == 0:
        raise ValueError("Rotation axis cannot be the zero vector.")

    angle_radians = angle if radians else (angle * pi / 180)
    cos_angle = cos(angle_radians)
    sin_angle = sin(angle_radians)
    ver = 1 - cos_angle

    norm_vector = axis.normalize()
    unit_x, unit_y, unit_z = norm_vector.to_tuple()

    row_1 = [
        cos_angle + unit_x**2 * ver,
        unit_x * unit_y * ver - unit_z * sin_angle,
        unit_x * unit_z * ver + unit_y * sin_angle,
    ]

    row_2 = [
        unit_y * unit_x * ver + unit_z * sin_angle,
        cos_angle + unit_y**2 * ver,
        unit_y * unit_z * ver - unit_x * sin_angle,
    ]

    row_3 = [
        unit_z * unit_x * ver - unit_y * sin_angle,
        unit_z * unit_y * ver + unit_x * sin_angle,
        cos_angle + unit_z**2 * ver,
    ]

    return Matrix([row_1, row_2, row_3])


def exact_vector(data: list) -> Vector:
    """
    Create a Vector with all elements converted to Fraction for exact arithmetic.

    This is a convenience factory for working with exact rational arithmetic.
    All numeric inputs (int, float, string fractions) are converted to Fraction
    values, ensuring that all subsequent arithmetic stays exact.

    Parameters
    ----------
    data : list
        A list of values to convert. Accepts int, float, Fraction, or strings
        like '1/3'.

    Returns
    -------
    Vector
        A Vector with all Fraction components.

    Raises
    ------
    TypeError
        If an entry is a bool, a QuadraticNumber, or a value that Fraction
        cannot convert, such as None, "abc" or float("inf").

    Examples
    --------
    >>> v = exact_vector([1, 2, 3])
    >>> print(v)
    [1, 2, 3]
    >>> v2 = exact_vector([1, 2, 3])
    >>> result = v2 / 3
    >>> print(result)
    [1/3, 2/3, 1]
    """
    return Vector([_to_fraction(x) for x in data])


def exact_matrix(data: list[list]) -> Matrix:
    """
    Create a Matrix with all elements converted to Fraction for exact arithmetic.

    This is a convenience factory for working with exact rational arithmetic.
    All numeric inputs (int, float, string fractions) are converted to Fraction
    values, ensuring that all subsequent arithmetic stays exact.

    Parameters
    ----------
    data : list[list]
        A 2D list of values to convert. Accepts int, float, Fraction, or strings
        like '1/3'.

    Returns
    -------
    Matrix
        A Matrix with all Fraction components.

    Raises
    ------
    TypeError
        If an entry is a bool, a QuadraticNumber, or a value that Fraction
        cannot convert, such as None, "abc" or float("inf").

    Examples
    --------
    >>> m = exact_matrix([[1, 2], [3, 4]])
    >>> print(m)
    [[1, 2],
     [3, 4]]
    """
    return Matrix([[_to_fraction(x) for x in row] for row in data])


def vector_column_matrix(vectors: list[Vector]) -> Matrix:
    """
    Build a Matrix whose columns are the given vectors.

    Each vector becomes one column, in order, so the resulting matrix has
    as many rows as the vectors' shared dimension and as many columns as
    there are vectors. This is the natural way to assemble a matrix from a
    set of column vectors, such as the orthonormal basis produced by
    Gram-Schmidt when forming Q in a QR decomposition.

    Parameters
    ----------
    vectors : list[Vector]
        The vectors to place as columns. Must be non-empty and all share
        the same dimension.

    Returns
    -------
    Matrix
        A matrix with the given vectors as its columns.

    Raises
    ------
    ValueError
        If vectors is empty, or if the vectors do not all share the same
        dimension.

    Examples
    --------
    >>> a = Vector([1, 2, 3])
    >>> b = Vector([4, 5, 6])
    >>> print(vector_column_matrix([a, b]))
    [[1, 4],
     [2, 5],
     [3, 6]]
    """
    if not vectors:
        raise ValueError("vector_column_matrix() requires at least one vector.")

    for vector in vectors[1:]:
        if vector.dims != vectors[0].dims:
            raise ValueError(
                f"All vectors must share the same dimension. "
                f"Got {vectors[0].dims} and {vector.dims}."
            )

    return Matrix([vector.to_list() for vector in vectors]).T


def augment(A: Matrix, B: Matrix | Vector) -> Matrix:
    """
    Build the augmented matrix [A | B] by placing B to the right of A.

    Augmenting with a vector gives [A | b], the matrix you row reduce by hand
    to solve Ax = b. Augmenting with the identity gives [A | I], which row
    reduces to [I | A⁻¹].

    Parameters
    ----------
    A : Matrix
        The matrix on the left.
    B : Matrix | Vector
        What to place on the right. A Vector becomes a single column.

    Returns
    -------
    Matrix
        A new matrix with the columns of A followed by the columns of B.

    Raises
    ------
    TypeError
        If A is not a Matrix, or B is not a Matrix or Vector.
    ValueError
        If A and B do not have the same number of rows, or a matrix is empty.

    Examples
    --------
    >>> print(augment(Matrix([[1, 2], [3, 4]]), Vector([5, 6])))
    [[1, 2, 5],
     [3, 4, 6]]
    """
    if not isinstance(A, Matrix):
        raise TypeError(f"Expected A to be a Matrix, but got {type(A).__name__}.")
    if not isinstance(B, (Matrix, Vector)):
        raise TypeError(
            f"Expected B to be a Matrix or Vector, but got {type(B).__name__}."
        )

    right_columns = [B] if isinstance(B, Vector) else B.col_vectors
    right_rows = right_columns[0].dims
    if A.rows != right_rows:
        raise ValueError(
            f"A and B must have the same number of rows to sit side by side. "
            f"A has {A.rows} rows but B has {right_rows}."
        )

    return vector_column_matrix(A.col_vectors + right_columns)
