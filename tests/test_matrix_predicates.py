import pytest

from panchi import (
    Fraction,
    Matrix,
    Vector,
    VectorSpace,
    is_diagonal,
    is_invertible,
    is_lower_triangular,
    is_symmetric,
    is_upper_triangular,
    lu,
    nullity,
    rank,
)
from panchi.symbolic import QuadraticNumber


class TestRankMatrix:
    """rank() on matrices."""

    def test_full_rank_square(self):
        assert rank(Matrix([[1, 2], [3, 4]])) == 2

    def test_rank_deficient_square(self):
        assert rank(Matrix([[1, 2], [2, 4]])) == 1

    def test_zero_matrix(self):
        assert rank(Matrix([[0, 0], [0, 0]])) == 0

    def test_wide_matrix(self):
        assert rank(Matrix([[1, 2, 3], [4, 5, 6]])) == 2

    def test_tall_matrix(self):
        assert rank(Matrix([[1, 2], [3, 4], [5, 6]])) == 2

    def test_single_row_matrix(self):
        # A 1-row matrix is reducible via ref (no RowScale), so rank works.
        assert rank(Matrix([[1, 2, 3]])) == 1

    def test_single_element(self):
        assert rank(Matrix([[7]])) == 1
        assert rank(Matrix([[0]])) == 0


class TestRankVectorSpace:
    """rank() on vector spaces — unified with the matrix rank."""

    def test_independent_generators(self):
        assert rank(VectorSpace([Vector([1, 0]), Vector([0, 1])])) == 2

    def test_dependent_generators(self):
        assert rank(VectorSpace([Vector([1, 2]), Vector([2, 4])])) == 1

    def test_single_vector(self):
        assert rank(VectorSpace([Vector([3, 1, 4])])) == 1

    def test_matches_column_space_rank(self):
        m = Matrix([[1, 2, 3], [4, 5, 6]])
        assert rank(VectorSpace(m.col_vectors)) == rank(m)


class TestNullity:
    """nullity() and the rank-nullity theorem."""

    def test_rank_nullity_theorem(self):
        m = Matrix([[1, 2, 3], [4, 5, 6]])
        assert rank(m) + nullity(m) == m.cols

    def test_full_rank_square_has_zero_nullity(self):
        assert nullity(Matrix([[1, 2], [3, 4]])) == 0

    def test_rank_deficient(self):
        assert nullity(Matrix([[1, 2], [2, 4]])) == 1


class TestIsInvertible:
    """is_invertible()."""

    def test_invertible(self):
        assert is_invertible(Matrix([[1, 2], [3, 4]])) is True

    def test_singular(self):
        assert is_invertible(Matrix([[1, 2], [2, 4]])) is False

    def test_non_square(self):
        assert is_invertible(Matrix([[1, 2, 3], [4, 5, 6]])) is False

    def test_identity(self):
        assert is_invertible(Matrix([[1, 0], [0, 1]])) is True

    def test_empty_matrix(self):
        assert is_invertible(Matrix([])) is False


class TestIsSymmetric:
    """is_symmetric()."""

    def test_symmetric(self):
        assert is_symmetric(Matrix([[1, 2], [2, 1]])) is True

    def test_not_symmetric(self):
        assert is_symmetric(Matrix([[1, 2], [3, 4]])) is False

    def test_non_square(self):
        assert is_symmetric(Matrix([[1, 2, 3], [4, 5, 6]])) is False

    def test_diagonal_is_symmetric(self):
        assert is_symmetric(Matrix([[5, 0], [0, 3]])) is True


class TestIsUpperTriangular:
    """is_upper_triangular()."""

    def test_upper_triangular(self):
        assert is_upper_triangular(Matrix([[1, 2], [0, 3]])) is True

    def test_not_upper_triangular(self):
        assert is_upper_triangular(Matrix([[1, 0], [2, 3]])) is False

    def test_non_square(self):
        assert is_upper_triangular(Matrix([[1, 2, 3], [4, 5, 6]])) is False

    def test_identity(self):
        assert is_upper_triangular(Matrix([[1, 0], [0, 1]])) is True

    def test_zero_matrix(self):
        assert is_upper_triangular(Matrix([[0, 0], [0, 0]])) is True

    def test_empty_matrix(self):
        assert is_upper_triangular(Matrix([])) is True

    def test_lu_upper(self):
        A = Matrix([[2, 1, 1], [4, 3, 3], [8, 7, 9]])
        assert is_upper_triangular(lu(A).upper) is True

    def test_tall_non_square(self):
        assert is_upper_triangular(Matrix([[1, 2], [0, 3], [0, 0]])) is False

    def test_one_by_one(self):
        assert is_upper_triangular(Matrix([[5]])) is True

    def test_float_entries(self):
        assert is_upper_triangular(Matrix([[1.5, 2.5], [0.0, 3.5]])) is True

    def test_fraction_entries(self):
        m = Matrix([[Fraction(1, 2), Fraction(3, 4)], [0, Fraction(5, 6)]])
        assert is_upper_triangular(m) is True

    def test_quadratic_number_entries(self):
        root_two = QuadraticNumber(0, 1, 2)
        assert (
            is_upper_triangular(Matrix([[root_two, root_two], [0, root_two]])) is True
        )

    def test_no_tolerance_for_tiny_nonzero_float(self):
        assert is_upper_triangular(Matrix([[1.0, 2.0], [1e-12, 3.0]])) is False

    def test_only_bottom_left_corner_nonzero(self):
        m = Matrix([[1, 2, 3], [0, 4, 5], [7, 0, 6]])
        assert is_upper_triangular(m) is False


class TestIsLowerTriangular:
    """is_lower_triangular()."""

    def test_lower_triangular(self):
        assert is_lower_triangular(Matrix([[1, 0], [2, 3]])) is True

    def test_not_lower_triangular(self):
        assert is_lower_triangular(Matrix([[1, 2], [0, 3]])) is False

    def test_non_square(self):
        assert is_lower_triangular(Matrix([[1, 2, 3], [4, 5, 6]])) is False

    def test_identity(self):
        assert is_lower_triangular(Matrix([[1, 0], [0, 1]])) is True

    def test_zero_matrix(self):
        assert is_lower_triangular(Matrix([[0, 0], [0, 0]])) is True

    def test_empty_matrix(self):
        assert is_lower_triangular(Matrix([])) is True

    def test_lu_lower(self):
        A = Matrix([[2, 1, 1], [4, 3, 3], [8, 7, 9]])
        assert is_lower_triangular(lu(A).lower) is True

    def test_tall_non_square(self):
        assert is_lower_triangular(Matrix([[1, 0], [2, 3], [4, 5]])) is False

    def test_one_by_one(self):
        assert is_lower_triangular(Matrix([[5]])) is True

    def test_float_entries(self):
        assert is_lower_triangular(Matrix([[1.5, 0.0], [2.5, 3.5]])) is True

    def test_fraction_entries(self):
        m = Matrix([[Fraction(1, 2), 0], [Fraction(3, 4), Fraction(5, 6)]])
        assert is_lower_triangular(m) is True

    def test_quadratic_number_entries(self):
        root_two = QuadraticNumber(0, 1, 2)
        assert (
            is_lower_triangular(Matrix([[root_two, 0], [root_two, root_two]])) is True
        )

    def test_no_tolerance_for_tiny_nonzero_float(self):
        assert is_lower_triangular(Matrix([[1.0, 1e-12], [2.0, 3.0]])) is False

    def test_only_top_right_corner_nonzero(self):
        m = Matrix([[1, 0, 7], [2, 3, 0], [4, 5, 6]])
        assert is_lower_triangular(m) is False


class TestIsDiagonal:
    """is_diagonal()."""

    def test_diagonal(self):
        assert is_diagonal(Matrix([[3, 0], [0, 3]])) is True

    def test_not_diagonal(self):
        assert is_diagonal(Matrix([[1, 2], [4, 3]])) is False

    def test_non_square(self):
        assert is_diagonal(Matrix([[1, 2, 3], [4, 5, 6]])) is False

    def test_identity(self):
        assert is_diagonal(Matrix([[1, 0], [0, 1]])) is True

    def test_zero_matrix(self):
        assert is_diagonal(Matrix([[0, 0], [0, 0]])) is True

    def test_empty_matrix(self):
        assert is_diagonal(Matrix([])) is True

    def test_upper_triangular_is_not_diagonal(self):
        assert is_diagonal(Matrix([[1, 2], [0, 3]])) is False

    def test_lower_triangular_is_not_diagonal(self):
        assert is_diagonal(Matrix([[1, 0], [2, 3]])) is False

    def test_tall_non_square(self):
        assert is_diagonal(Matrix([[1, 0], [0, 2], [0, 0]])) is False

    def test_one_by_one(self):
        assert is_diagonal(Matrix([[5]])) is True

    def test_zeros_allowed_on_the_diagonal(self):
        assert is_diagonal(Matrix([[0, 0], [0, 7]])) is True

    def test_float_entries(self):
        assert is_diagonal(Matrix([[1.5, 0.0], [0.0, 3.5]])) is True

    def test_fraction_entries(self):
        assert is_diagonal(Matrix([[Fraction(1, 2), 0], [0, Fraction(5, 6)]])) is True

    def test_quadratic_number_entries(self):
        root_two = QuadraticNumber(0, 1, 2)
        assert is_diagonal(Matrix([[root_two, 0], [0, root_two]])) is True

    def test_no_tolerance_for_tiny_nonzero_float(self):
        assert is_diagonal(Matrix([[1.0, 1e-12], [0.0, 3.0]])) is False

    def test_diagonal_is_upper_and_lower_triangular(self):
        m = Matrix([[2, 0, 0], [0, 3, 0], [0, 0, 4]])
        assert is_upper_triangular(m) is True
        assert is_lower_triangular(m) is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
