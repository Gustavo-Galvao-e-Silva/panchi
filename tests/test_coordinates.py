from fractions import Fraction

import pytest

from panchi.algorithms.vector_space_operations import coordinates
from panchi.primitives import Vector, exact_vector, vector_column_matrix
from panchi.symbolic import sqrt


class TestCoordinates:
    """Test cases for coordinates in a basis (issue #183)."""

    def test_textbook_example(self):
        b1, b2 = Vector([1, 1]), Vector([1, -1])
        result = coordinates(Vector([3, 1]), [b1, b2])
        print(f"\n✓ [3, 1] in basis {{[1, 1], [1, -1]}} → {result.solution}")
        assert result.status == "unique"
        assert result.solution == Vector([2.0, 1.0])
        assert all(isinstance(c, float) for c in result.solution)
        assert result.steps

    def test_round_trip_with_exact_entries(self):
        basis = [exact_vector([1, 1]), exact_vector([1, -1])]
        x = exact_vector([1, 0])
        result = coordinates(x, basis)
        print(f"\n✓ exact coordinates of {x} → {result.solution}")
        assert result.solution == Vector([Fraction(1, 2), Fraction(1, 2)])
        assert all(isinstance(c, Fraction) for c in result.solution)
        assert vector_column_matrix(basis) @ result.solution == x

    def test_standard_basis(self):
        basis = [Vector([1, 0]), Vector([0, 1])]
        result = coordinates(Vector([3, -2]), basis)
        print(f"\n✓ [3, -2] in the standard basis → {result.solution}")
        assert result.solution == Vector([3, -2])

    def test_subspace_basis(self):
        basis = [Vector([1, 0, 1]), Vector([0, 1, 1])]
        result = coordinates(Vector([2, 3, 5]), basis)
        print(f"\n✓ [2, 3, 5] in a plane basis → {result.solution}")
        assert result.solution == Vector([2, 3])

    def test_quadratic_number_coordinates(self):
        s = sqrt(2)
        basis = [Vector([1, s]), Vector([1, -s])]
        result = coordinates(Vector([s, 0]), basis)
        print(f"\n✓ [{s}, 0] in a √2 basis → {result.solution}")
        assert result.solution == Vector([s / 2, s / 2])

    def test_x_not_vector(self):
        print("\n✓ non-Vector x → TypeError")
        with pytest.raises(TypeError, match="requires a Vector. Got list"):
            coordinates([1, 2], [Vector([1, 0])])

    @pytest.mark.parametrize(
        ("basis", "error", "message"),
        [
            (Vector([1, 0]), TypeError, "list of vectors"),
            ([], ValueError, "at least one vector"),
            ([Vector([1, 0]), [0, 1]], TypeError, "Vector instances"),
            (
                [Vector([1, 0]), Vector([1, 0, 0])],
                ValueError,
                "same number of components",
            ),
        ],
    )
    def test_invalid_basis(self, basis, error, message):
        print(f"\n✓ invalid basis {basis} → {error.__name__}")
        with pytest.raises(error, match=message):
            coordinates(Vector([1, 0]), basis)

    def test_x_wrong_dims(self):
        basis = [Vector([1, 0]), Vector([0, 1])]
        print("\n✓ 3-vector x in a 2-dimensional basis → ValueError")
        with pytest.raises(ValueError, match=r"3 component\(s\).*have 2"):
            coordinates(Vector([1, 0, 0]), basis)

    def test_dependent_vectors(self):
        basis = [Vector([1, 0]), Vector([2, 0]), Vector([0, 1])]
        print("\n✓ dependent basis vectors → ValueError")
        with pytest.raises(ValueError, match=r"3 vector\(s\) but rank 2"):
            coordinates(Vector([1, 0]), basis)

    def test_x_outside_span(self):
        basis = [Vector([1, 0, 1]), Vector([0, 1, 1])]
        print("\n✓ x outside the span → ValueError")
        with pytest.raises(ValueError, match="not in the span.*exact_vector"):
            coordinates(Vector([0, 0, 1]), basis)
