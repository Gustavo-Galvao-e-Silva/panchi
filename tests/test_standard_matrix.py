from fractions import Fraction
from math import pi

import pytest

from panchi import Matrix, Vector, rotation_matrix_2d, standard_matrix, unit_vector
from panchi.symbolic import sqrt


def _standard_basis(n):
    return [unit_vector(n, i) for i in range(n)]


class TestStandardMatrix:
    """standard_matrix() recovers A from A @ source == destination."""

    @pytest.mark.parametrize(
        "matrix",
        [
            rotation_matrix_2d(pi / 5),
            Matrix([[1, 0, 0], [0, 1, 0]]),
            Matrix([[1, 2], [3, 4], [5, 6]]),
            Matrix([[7]]),
            Matrix([[0, 0], [0, 0]]),
        ],
        ids=["rotation", "projection", "tall", "1x1", "zero"],
    )
    def test_round_trip_through_the_standard_basis(self, matrix):
        sources = _standard_basis(matrix.cols)
        destinations = [matrix @ source for source in sources]
        assert standard_matrix(sources, destinations) == matrix

    def test_round_trip_through_another_basis_is_exact(self):
        matrix = Matrix([[2, -1, 4], [0, 5, 1]])
        sources = [Vector([1, 2, 3]), Vector([0, 3, 7]), Vector([2, 0, 11])]
        destinations = [matrix @ source for source in sources]
        assert standard_matrix(sources, destinations) == matrix

    def test_int_input_gives_exact_fractions(self):
        result = standard_matrix([Vector([3])], [Vector([1])])
        assert result[0, 0] == Fraction(1, 3)
        assert isinstance(result[0, 0], Fraction)

    def test_quadratic_number_sources(self):
        result = standard_matrix(
            [Vector([sqrt(2), 0]), Vector([0, 1])], [Vector([2, 0]), Vector([0, 1])]
        )
        assert result == Matrix([[sqrt(2), 0], [0, 1]])


class TestStandardMatrixValidation:
    """Each way the input can fail to determine a transformation."""

    @pytest.mark.parametrize(
        "sources",
        [
            [Vector([1, 2]), Vector([2, 4])],
            [Vector([1, 0])],
            [Vector([1, 0]), Vector([0, 1]), Vector([1, 1])],
        ],
        ids=["dependent", "too few", "too many"],
    )
    def test_sources_that_are_not_a_basis(self, sources):
        with pytest.raises(ValueError, match="sources must be a basis of R\\^2"):
            standard_matrix(sources, sources)

    def test_different_lengths(self):
        with pytest.raises(ValueError, match="Got 2 sources and 1 destinations"):
            standard_matrix(_standard_basis(2), [Vector([1, 2])])

    def test_mixed_dimensions(self):
        with pytest.raises(ValueError, match="same dimension"):
            standard_matrix(_standard_basis(2), [Vector([1]), Vector([1, 2])])

    @pytest.mark.parametrize("name", ["sources", "destinations"])
    def test_bad_lists_are_named_in_the_error(self, name):
        good = _standard_basis(2)
        for bad, error, message in [
            (Vector([1, 2]), TypeError, f"{name} must be a list"),
            ([[1, 0], [0, 1]], TypeError, f"{name} must contain only Vector"),
            ([], ValueError, f"{name} must contain at least one"),
        ]:
            arguments = {"sources": good, "destinations": good, name: bad}
            with pytest.raises(error, match=message):
                standard_matrix(**arguments)
