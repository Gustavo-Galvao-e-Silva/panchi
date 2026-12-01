from __future__ import annotations

from panchi.primitives.vector import Vector
from panchi.utils.latex import aligned_to_latex, vector_to_latex
from panchi.utils.types import Scalar


def dot(vector_1: Vector, vector_2: Vector) -> Scalar:
    """
    Compute the dot product (inner product) of two vectors.

    The dot product is the sum of the products of corresponding components.
    It measures the extent to which two vectors point in the same direction.

    Parameters
    ----------
    vector_1 : Vector
        The first vector.
    vector_2 : Vector
        The second vector.

    Returns
    -------
    int | float | Fraction
        The dot product of the two vectors.

    Raises
    ------
    ValueError
        If the vectors have different dimensions.

    Examples
    --------
    >>> v1 = Vector([1, 2, 3])
    >>> v2 = Vector([4, 5, 6])
    >>> dot(v1, v2)
    32
    """
    if vector_1.dims != vector_2.dims:
        raise ValueError(
            f"Vector dimensions must match for dot product. Got vector_1: {vector_1.dims}, vector_2: {vector_2.dims}."
        )

    n = vector_1.dims
    return sum(vector_1[i] * vector_2[i] for i in range(n))


def cross(vector_1: Vector, vector_2: Vector) -> Vector:
    """
    Compute the cross product of two 3D vectors.

    The cross product produces a vector perpendicular to both input vectors.
    Its magnitude equals the area of the parallelogram formed by the vectors.

    Parameters
    ----------
    vector_1 : Vector
        The first 3D vector.
    vector_2 : Vector
        The second 3D vector.

    Returns
    -------
    Vector
        The cross product vector, perpendicular to both inputs.

    Raises
    ------
    ValueError
        If either vector is not 3-dimensional.

    Examples
    --------
    >>> v1 = Vector([1, 0, 0])
    >>> v2 = Vector([0, 1, 0])
    >>> v3 = cross(v1, v2)
    >>> print(v3)
    [0, 0, 1]
    """
    if not (vector_1.dims == 3 and vector_2.dims == 3):
        raise ValueError(
            f"Both vectors must be 3D. Got vector_1: {vector_1.dims}, vector_2: {vector_2.dims}."
        )

    x = (vector_1[1] * vector_2[2]) - (vector_1[2] * vector_2[1])
    y = (vector_1[2] * vector_2[0]) - (vector_1[0] * vector_2[2])
    z = (vector_1[0] * vector_2[1]) - (vector_1[1] * vector_2[0])

    return Vector([x, y, z])


def vector_projection(projected_vector: Vector, axis_vector: Vector) -> Vector:
    """
    Project one vector orthogonally onto the line spanned by another.

    The projection of v onto a is the component of v that lies along a,
    computed as (v . a) / (a . a) * a. It is the closest point to v on the
    line through the origin in the direction of a.

    Parameters
    ----------
    projected_vector : Vector
        The vector being projected (v).
    axis_vector : Vector
        The vector defining the direction to project onto (a). Must be
        non-zero.

    Returns
    -------
    Vector
        The projection of projected_vector onto axis_vector.

    Raises
    ------
    ValueError
        If the vectors have different dimensions, or if axis_vector is the
        zero vector.

    Examples
    --------
    >>> v = Vector([2, 3])
    >>> a = Vector([1, 0])
    >>> print(vector_projection(v, a))
    [2.0, 0.0]
    """
    numerator = dot(projected_vector, axis_vector)
    axis_length_squared = dot(axis_vector, axis_vector)
    if axis_length_squared == 0:
        raise ValueError(
            "Cannot project onto axis_vector: axis_vector · axis_vector is 0, "
            "so the projection formula would divide by zero. For real vectors "
            "this means axis_vector is the zero vector."
        )
    scalar_projection = numerator / axis_length_squared
    return scalar_projection * axis_vector


class GramSchmidtStep:
    """
    The derivation of a single orthonormal vector in Gram-Schmidt.

    Records, for one input vector, the projections that were removed to make
    it orthogonal to the previously produced directions, the resulting
    orthogonal vector before normalization, and the final unit vector.

    Parameters
    ----------
    index : int
        The position of this vector in the input list (0-based).
    original : Vector
        The input vector this step started from.
    projections : list[Vector]
        The projections onto each previously produced orthogonal vector,
        subtracted in order, that were removed from original.
    orthogonal : Vector
        The orthogonalized vector, before normalization.
    orthonormal : Vector
        The final unit vector (orthogonal normalized to length 1).
    """

    def __init__(
        self,
        index: int,
        original: Vector,
        projections: list[Vector],
        orthogonal: Vector,
        orthonormal: Vector,
    ) -> None:
        self.index = index
        self.original = original
        self.projections = projections
        self.orthogonal = orthogonal
        self.orthonormal = orthonormal

    def __str__(self) -> str:
        lines = [f"Step {self.index + 1}: v{self.index} = {self.original}"]
        for j, projection in enumerate(self.projections):
            lines.append(f"  remove projection onto q{j}: {projection}")
        lines.append(f"  orthogonal: {self.orthogonal}")
        lines.append(f"  normalize -> q{self.index}: {self.orthonormal}")
        return "\n".join(lines)

    def _repr_latex_(self) -> str:
        """Render the Gram-Schmidt derivation of this vector in LaTeX."""
        lines = [f"& v_{{{self.index}}} = {vector_to_latex(self.original)}"]
        for j, projection in enumerate(self.projections):
            lines.append(
                f"&\\text{{remove proj onto }} q_{{{j}}}: {vector_to_latex(projection)}"
            )
        lines.append(f"&\\text{{orthogonal}}: {vector_to_latex(self.orthogonal)}")
        lines.append(f"& q_{{{self.index}}} = {vector_to_latex(self.orthonormal)}")
        return aligned_to_latex(lines)


class DependentVectorsError(ValueError):
    """
    Raised by Gram-Schmidt when a vector reduces to squared length 0.

    Gram-Schmidt removes each vector's projections onto the previously
    produced orthogonal directions. If the remainder has squared length 0
    (v · v = 0), it cannot be normalized. For real vectors this means the
    vector is in the span of the earlier ones. This subclass of ValueError
    lets callers keep catching ValueError, while eigen_qr catches this class
    to tell dependent input apart from other errors.
    """


def _gram_schmidt_steps(vectors: list[Vector]) -> list[GramSchmidtStep]:
    """
    Run Gram-Schmidt, recording the derivation of each orthonormal vector.

    Shared internal implementation behind gram_schmidt (which keeps only the
    final orthonormal vectors) and qr (which keeps the full
    step-by-step walkthrough).
    """
    if not vectors:
        raise ValueError("gram_schmidt() requires at least one vector.")

    steps: list[GramSchmidtStep] = []
    orthogonal_vectors: list[Vector] = []
    for i, vector in enumerate(vectors):
        orthogonal_vector = vector
        projections: list[Vector] = []
        for previous in orthogonal_vectors:
            projection = vector_projection(vector, previous)
            projections.append(projection)
            orthogonal_vector -= projection

        if orthogonal_vector.magnitude_squared == 0:
            if i == 0:
                raise DependentVectorsError(
                    "Vector 0 has squared length 0 (v · v = 0), so it cannot be "
                    "normalized. For real vectors this means it is the zero "
                    "vector. Gram-Schmidt needs linearly independent input; "
                    "try basis(span(vectors)) first."
                )
            raise DependentVectorsError(
                f"Vector {i} has squared length 0 after removing its "
                "projections onto the earlier vectors, so it cannot be "
                "normalized. For real vectors this means it is a linear "
                "combination of the earlier vectors. Gram-Schmidt needs "
                "linearly independent input; try basis(span(vectors)) first."
            )

        orthogonal_vectors.append(orthogonal_vector)
        orthonormal = orthogonal_vector.normalize()
        steps.append(
            GramSchmidtStep(i, vector, projections, orthogonal_vector, orthonormal)
        )

    return steps


def gram_schmidt(vectors: list[Vector], normalize: bool = True) -> list[Vector]:
    """
    Orthogonalize (and optionally normalize) a list of vectors using the
    Gram-Schmidt process.

    Given a list of linearly independent vectors, produces an orthogonal
    list spanning the same subspace: each output vector is orthogonal to
    all the others. Each input vector has its components along the
    previously produced directions removed. By default, each remainder is
    then normalized to unit length, giving an orthonormal list. With
    normalize = False, the unnormalized orthogonal remainders are returned
    as is, which keeps exact inputs exact.

    Parameters
    ----------
    vectors : list[Vector]
        The vectors to orthogonalize. Must be non-empty; the vectors are
        expected to be linearly independent.
    normalize : bool, optional
        If True, each vector is normalized to unit length. If False, the
        orthogonal vectors are returned unnormalized. Default is True.

    Returns
    -------
    list[Vector]
        An orthonormal list of vectors spanning the same subspace, in the
        same order as the inputs. With normalize = False, the vectors are
        orthogonal but not normalized.

    Raises
    ------
    ValueError
        If vectors is empty, or if the vectors are linearly dependent (a
        vector is the zero vector or reduces to the zero vector).

    Examples
    --------
    >>> a = Vector([1, 1, 0])
    >>> b = Vector([1, 0, 1])
    >>> q = gram_schmidt([a, b])
    >>> round(dot(q[0], q[1]), 10)
    0.0
    >>> round(q[0].magnitude, 10)
    1.0

    >>> a = Vector([3, 6, 0])
    >>> b = Vector([1, 2, 2])
    >>> g = gram_schmidt([a, b], normalize=False)
    >>> round(dot(g[0], g[1]), 10)
    0.0
    >>> round(g[1].magnitude, 10)
    2.0
    """
    if normalize:
        return [step.orthonormal for step in _gram_schmidt_steps(vectors)]
    else:
        return [step.orthogonal for step in _gram_schmidt_steps(vectors)]
