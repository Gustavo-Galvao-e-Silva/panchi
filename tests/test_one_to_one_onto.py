from math import pi

import pytest

from panchi import (
    Matrix,
    exact_matrix,
    is_invertible,
    is_one_to_one,
    is_onto,
    rotation_matrix_2d,
)

TALL = [[1, 0], [0, 1], [1, 1]]
WIDE = [[1, 0, 2], [0, 1, 3]]


class TestIsOneToOne:
    """is_one_to_one() asks for a pivot in every column."""

    def test_tall_matrix_with_independent_columns(self):
        assert is_one_to_one(Matrix(TALL)) is True

    def test_tall_matrix_with_dependent_columns(self):
        assert is_one_to_one(Matrix([[1, 2], [2, 4], [3, 6]])) is False

    def test_wide_matrix_never_is(self):
        assert is_one_to_one(Matrix(WIDE)) is False

    def test_exact_entries(self):
        assert is_one_to_one(exact_matrix([["1/3", "1/2"], ["2/3", 1]])) is False


class TestIsOnto:
    """is_onto() asks for a pivot in every row."""

    def test_wide_matrix_with_independent_rows(self):
        assert is_onto(Matrix(WIDE)) is True

    def test_wide_matrix_with_dependent_rows(self):
        assert is_onto(Matrix([[1, 2, 3], [2, 4, 6]])) is False

    def test_tall_matrix_never_is(self):
        assert is_onto(Matrix(TALL)) is False


class TestSharedBehaviour:
    """What the two predicates have in common."""

    @pytest.mark.parametrize(
        "matrix",
        [
            rotation_matrix_2d(pi / 3),
            Matrix([[1, 0], [0, 0]]),
            Matrix([[0, 0], [0, 0]]),
            Matrix([[7]]),
            Matrix([[0]]),
            Matrix([[0, 1, 2], [1, 0, 3], [4, -3, 8]]),
        ],
        ids=["rotation", "projection", "zero", "1x1", "zero 1x1", "3x3"],
    )
    def test_square_matrices_are_both_or_neither(self, matrix):
        assert is_one_to_one(matrix) == is_onto(matrix) == is_invertible(matrix)

    @pytest.mark.parametrize("predicate", [is_one_to_one, is_onto])
    def test_non_matrix_raises_type_error(self, predicate):
        with pytest.raises(TypeError, match="Expected a Matrix, but got list"):
            predicate([[1, 2], [3, 4]])

    @pytest.mark.parametrize("predicate", [is_one_to_one, is_onto])
    @pytest.mark.parametrize("data", [[], [[], []]])
    def test_empty_matrix_raises_value_error(self, predicate, data):
        with pytest.raises(ValueError, match="non-empty matrix"):
            predicate(Matrix(data))
