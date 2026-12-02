from fractions import Fraction

import pytest

from panchi import (
    Matrix,
    Vector,
    gram_schmidt,
    identity,
    is_orthogonal_matrix,
    is_orthogonal_set,
    is_orthonormal_set,
    rotation_matrix_2d,
    rotation_matrix_3d,
)


def standard_basis_vectors(n):
    return [Vector([1 if i == j else 0 for j in range(n)]) for i in range(n)]


class TestIsOrthogonalSet:
    """is_orthogonal_set()."""

    def test_standard_basis(self):
        assert is_orthogonal_set(standard_basis_vectors(3)) is True

    def test_orthogonal_but_not_unit(self):
        assert is_orthogonal_set([Vector([3, 1, 1]), Vector([-1, 2, 1])]) is True

    def test_one_pair_not_orthogonal(self):
        vectors = [Vector([1, 0, 0]), Vector([0, 1, 0]), Vector([1, 1, 0])]
        assert is_orthogonal_set(vectors) is False

    def test_single_vector(self):
        assert is_orthogonal_set([Vector([2, 5])]) is True

    def test_zero_vector_is_orthogonal_to_everything(self):
        assert is_orthogonal_set([Vector([0, 0]), Vector([1, 2])]) is True

    def test_fractions_compare_exactly(self):
        u = Vector([Fraction(1, 3), Fraction(2, 3)])
        v = Vector([Fraction(2, 3), Fraction(-1, 3)])
        assert is_orthogonal_set([u, v]) is True

    def test_gram_schmidt_output_with_tolerance(self):
        q = gram_schmidt([Vector([1, 1, 0]), Vector([1, 0, 1]), Vector([0, 1, 1])])
        assert is_orthogonal_set(q, tolerance=1e-9) is True

    def test_tolerance_is_an_upper_bound(self):
        vectors = [Vector([1, 0]), Vector([0.001, 1])]
        assert is_orthogonal_set(vectors) is False
        assert is_orthogonal_set(vectors, tolerance=0.01) is True

    def test_empty_list_raises(self):
        with pytest.raises(ValueError, match="at least one Vector"):
            is_orthogonal_set([])

    def test_not_a_list_raises(self):
        with pytest.raises(TypeError, match="must be a list"):
            is_orthogonal_set((Vector([1, 0]), Vector([0, 1])))

    def test_non_vector_item_raises(self):
        with pytest.raises(TypeError, match="Item 1 is list"):
            is_orthogonal_set([Vector([1, 0]), [0, 1]])

    def test_mismatched_dimensions_raise(self):
        with pytest.raises(ValueError, match="same dimension"):
            is_orthogonal_set([Vector([1, 0]), Vector([0, 1, 0])])

    def test_negative_tolerance_raises(self):
        with pytest.raises(ValueError, match="zero or positive"):
            is_orthogonal_set([Vector([1, 0])], tolerance=-1e-9)

    @pytest.mark.parametrize("tolerance", ["0.1", None, True])
    def test_non_number_tolerance_raises(self, tolerance):
        with pytest.raises(TypeError, match="tolerance must be"):
            is_orthogonal_set([Vector([1, 0])], tolerance=tolerance)


class TestIsOrthonormalSet:
    """is_orthonormal_set()."""

    def test_standard_basis(self):
        assert is_orthonormal_set(standard_basis_vectors(4)) is True

    def test_orthogonal_but_not_unit(self):
        assert is_orthonormal_set([Vector([2, 0]), Vector([0, 1])]) is False

    def test_unit_but_not_orthogonal(self):
        assert is_orthonormal_set([Vector([1, 0]), Vector([0.6, 0.8])]) is False

    def test_zero_vector_is_not_unit(self):
        assert is_orthonormal_set([Vector([0, 0]), Vector([1, 0])]) is False

    def test_exact_fractions(self):
        u = Vector([Fraction(3, 5), Fraction(4, 5)])
        v = Vector([Fraction(-4, 5), Fraction(3, 5)])
        assert is_orthonormal_set([u, v]) is True

    def test_gram_schmidt_output_with_tolerance(self):
        q = gram_schmidt([Vector([1, 1, 0]), Vector([1, 0, 1]), Vector([0, 1, 1])])
        assert is_orthonormal_set(q, tolerance=1e-9) is True

    def test_unnormalized_gram_schmidt_is_not_orthonormal(self):
        g = gram_schmidt([Vector([3, 6, 0]), Vector([1, 2, 2])], normalize=False)
        assert is_orthogonal_set(g, tolerance=1e-9) is True
        assert is_orthonormal_set(g, tolerance=1e-9) is False

    def test_empty_list_raises(self):
        with pytest.raises(ValueError, match="at least one Vector"):
            is_orthonormal_set([])

    def test_non_number_tolerance_raises(self):
        with pytest.raises(TypeError, match="tolerance must be"):
            is_orthonormal_set([Vector([1, 0])], tolerance="small")


class TestIsOrthogonalMatrix:
    """is_orthogonal_matrix()."""

    def test_identity(self):
        assert is_orthogonal_matrix(identity(3)) is True

    def test_permutation(self):
        assert is_orthogonal_matrix(Matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]])) is True

    def test_reflection(self):
        assert is_orthogonal_matrix(Matrix([[1, 0], [0, -1]])) is True

    def test_rotation_2d_with_tolerance(self):
        assert is_orthogonal_matrix(rotation_matrix_2d(0.7), tolerance=1e-9) is True

    def test_rotation_3d_with_tolerance(self):
        assert (
            is_orthogonal_matrix(
                rotation_matrix_3d(0.4, Vector([1, 2, 2])), tolerance=1e-9
            )
            is True
        )

    def test_exact_fractions(self):
        U = Matrix(
            [[Fraction(3, 5), Fraction(-4, 5)], [Fraction(4, 5), Fraction(3, 5)]]
        )
        assert is_orthogonal_matrix(U) is True

    def test_orthogonal_columns_that_are_not_unit(self):
        assert is_orthogonal_matrix(Matrix([[2, 0], [0, 1]])) is False

    def test_shear_is_not_orthogonal(self):
        assert is_orthogonal_matrix(Matrix([[1, 1], [0, 1]])) is False

    def test_tall_matrix_with_orthonormal_columns_is_not_orthogonal(self):
        U = Matrix([[1, 0], [0, 1], [0, 0]])
        assert U.T @ U == identity(2)
        assert is_orthogonal_matrix(U) is False

    def test_wide_matrix_is_not_orthogonal(self):
        assert is_orthogonal_matrix(Matrix([[1, 0, 0], [0, 1, 0]])) is False

    def test_not_a_matrix_raises(self):
        with pytest.raises(TypeError, match="must be a Matrix"):
            is_orthogonal_matrix([[1, 0], [0, 1]])

    def test_negative_tolerance_raises(self):
        with pytest.raises(ValueError, match="zero or positive"):
            is_orthogonal_matrix(identity(2), tolerance=-1)
