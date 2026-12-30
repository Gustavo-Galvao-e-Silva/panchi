from decimal import Decimal
from fractions import Fraction
from math import isclose, pi

import pytest

import panchi as pan
from panchi.symbolic import sqrt


class TestIdentityMatrix:
    """Test cases for identity matrix creation."""

    def test_identity_2x2(self):
        ident = pan.identity(2)
        print(f"\n✓ identity(2) = {ident.data}")
        assert ident.data == [[1, 0], [0, 1]]
        assert ident.shape == (2, 2)

    def test_identity_3x3(self):
        ident = pan.identity(3)
        print(f"\n✓ identity(3) = {ident.data}")
        assert ident.data == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

    def test_identity_1x1(self):
        ident = pan.identity(1)
        print(f"\n✓ identity(1) = {ident.data}")
        assert ident.data == [[1]]

    def test_identity_invalid_type(self):
        print("\n✓ identity(2.5), identity(True) → raise TypeError")
        with pytest.raises(TypeError):
            pan.identity(2.5)
        with pytest.raises(TypeError, match="bool"):
            pan.identity(True)

    def test_identity_negative(self):
        print("\n✓ identity(-1) → raises ValueError")
        with pytest.raises(ValueError):
            pan.identity(-1)

    def test_identity_zero(self):
        print("\n✓ identity(0) → raises ValueError")
        with pytest.raises(ValueError):
            pan.identity(0)


class TestZeroMatrix:
    """Test cases for zero matrix creation."""

    def test_zero_matrix_2x3(self):
        Z = pan.zero_matrix(2, 3)
        print(f"\n✓ zero_matrix(2, 3) = {Z.data}")
        assert Z.data == [[0, 0, 0], [0, 0, 0]]
        assert Z.shape == (2, 3)

    def test_zero_matrix_square(self):
        Z = pan.zero_matrix(2, 2)
        print(f"\n✓ zero_matrix(2, 2) = {Z.data}")
        assert Z.data == [[0, 0], [0, 0]]

    def test_zero_matrix_invalid_type(self):
        print("\n✓ zero_matrix(2.5, 3), zero_matrix(True, 2) → raise TypeError")
        with pytest.raises(TypeError):
            pan.zero_matrix(2.5, 3)
        with pytest.raises(TypeError, match="bool"):
            pan.zero_matrix(True, 2)

    def test_zero_matrix_negative(self):
        print("\n✓ zero_matrix(-1, 2) → raises ValueError")
        with pytest.raises(ValueError):
            pan.zero_matrix(-1, 2)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
class TestOneMatrix:
    """Test cases for one matrix creation."""

    def test_one_matrix_2x3(self):
        ones = pan.one_matrix(2, 3)
        print(f"\n✓ one_matrix(2, 3) = {ones.data}")
        assert ones.data == [[1, 1, 1], [1, 1, 1]]
        assert ones.shape == (2, 3)

    def test_one_matrix_square(self):
        ones = pan.one_matrix(2, 2)
        print(f"\n✓ one_matrix(2, 2) = {ones.data}")
        assert ones.data == [[1, 1], [1, 1]]

    def test_one_matrix_invalid_type(self):
        print("\n✓ one_matrix(2, 3.5), one_matrix(2, True) → raise TypeError")
        with pytest.raises(TypeError):
            pan.one_matrix(2, 3.5)
        with pytest.raises(TypeError, match="bool"):
            pan.one_matrix(2, True)

    def test_one_matrix_zero(self):
        print("\n✓ one_matrix(0, 2) → raises ValueError")
        with pytest.raises(ValueError):
            pan.one_matrix(0, 2)


class TestZeroVector:
    """Test cases for zero vector creation."""

    def test_zero_vector_3d(self):
        z = pan.zero_vector(3)
        print(f"\n✓ zero_vector(3) = {z.data}")
        assert z.data == [0, 0, 0]
        assert z.dims == 3

    def test_zero_vector_1d(self):
        z = pan.zero_vector(1)
        print(f"\n✓ zero_vector(1) = {z.data}")
        assert z.data == [0]

    def test_zero_vector_invalid_type(self):
        print("\n✓ zero_vector(3.5), zero_vector(True) → raise TypeError")
        with pytest.raises(TypeError):
            pan.zero_vector(3.5)
        with pytest.raises(TypeError, match="bool"):
            pan.zero_vector(True)

    def test_zero_vector_negative(self):
        print("\n✓ zero_vector(-1) → raises ValueError")
        with pytest.raises(ValueError):
            pan.zero_vector(-1)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
class TestOneVector:
    """Test cases for one vector creation."""

    def test_one_vector_3d(self):
        o = pan.one_vector(3)
        print(f"\n✓ one_vector(3) = {o.data}")
        assert o.data == [1, 1, 1]
        assert o.dims == 3

    def test_one_vector_1d(self):
        o = pan.one_vector(1)
        print(f"\n✓ one_vector(1) = {o.data}")
        assert o.data == [1]

    def test_one_vector_invalid_type(self):
        print("\n✓ one_vector('3'), one_vector(True) → raise TypeError")
        with pytest.raises(TypeError):
            pan.one_vector("3")
        with pytest.raises(TypeError, match="bool"):
            pan.one_vector(True)


class TestUnitVector:
    """Test cases for unit vector creation."""

    def test_unit_vector_first(self):
        e0 = pan.unit_vector(3, 0)
        print(f"\n✓ unit_vector(3, 0) = {e0.data}")
        assert e0.data == [1, 0, 0]

    def test_unit_vector_middle(self):
        e1 = pan.unit_vector(3, 1)
        print(f"\n✓ unit_vector(3, 1) = {e1.data}")
        assert e1.data == [0, 1, 0]

    def test_unit_vector_last(self):
        e2 = pan.unit_vector(3, 2)
        print(f"\n✓ unit_vector(3, 2) = {e2.data}")
        assert e2.data == [0, 0, 1]

    def test_unit_vector_invalid_index(self):
        print("\n✓ unit_vector(3, 5) → raises ValueError")
        with pytest.raises(ValueError):
            pan.unit_vector(3, 5)

    def test_unit_vector_negative_index(self):
        print("\n✓ unit_vector(3, -1) → raises ValueError")
        with pytest.raises(ValueError):
            pan.unit_vector(3, -1)

    def test_unit_vector_bool_arguments(self):
        print("\n✓ unit_vector(True, 0), unit_vector(2, True) → TypeError")
        with pytest.raises(TypeError, match="bool"):
            pan.unit_vector(True, 0)
        with pytest.raises(TypeError, match="bool"):
            pan.unit_vector(2, True)


class TestExactFactories:
    """Test cases for exact Fraction factory functions."""

    def test_exact_vector_converts_supported_inputs(self):
        v = pan.exact_vector(
            [2, 0.5, Fraction(1, 3), "1/3", "2", "2.5", "0.1", Decimal("0.1")]
        )
        print(
            "\n✓ exact_vector accepts int, float, Fraction, Decimal and numeric strings"
        )
        assert v.data[:3] == [Fraction(2), Fraction(1, 2), Fraction(1, 3)]
        assert v.data[3:] == [
            Fraction(1, 3),
            2,
            Fraction(5, 2),
            Fraction(1, 10),
            Fraction(1, 10),
        ]

    def test_exact_factories_reject_bool(self):
        print("\n✓ exact_vector([True, 0]), exact_matrix([[True, 0]]) → TypeError")
        with pytest.raises(TypeError, match="bool"):
            pan.exact_vector([True, 0])
        with pytest.raises(TypeError, match="bool"):
            pan.exact_matrix([[True, 0]])

    def test_exact_matrix_rejects_quadratic_number(self):
        print("\n✓ exact_matrix([[sqrt(2)]]) → TypeError explains Fraction entries")
        with pytest.raises(TypeError, match="already exact"):
            pan.exact_matrix([[sqrt(2)]])

    def test_exact_vector_rejects_unsupported_entries(self):
        print("\n✓ exact_vector rejects None, non-numeric strings, inf and 1/0")
        with pytest.raises(TypeError, match="NoneType"):
            pan.exact_vector([None])
        with pytest.raises(TypeError, match="abc"):
            pan.exact_vector(["abc"])
        with pytest.raises(TypeError, match="inf"):
            pan.exact_vector([float("inf")])
        with pytest.raises(TypeError, match="1/0"):
            pan.exact_vector(["1/0"])


class TestDiagonal:
    """Test cases for diagonal matrix creation."""

    def test_diagonal_from_list(self):
        D = pan.diagonal([1, 2, 3])
        print(f"\n✓ diagonal([1,2,3]) = {D.data}")
        assert D.data == [[1, 0, 0], [0, 2, 0], [0, 0, 3]]

    def test_diagonal_from_vector(self):
        v = pan.Vector([2, 3])
        D = pan.diagonal(v)
        print(f"\n✓ diagonal(Vector([2,3])) = {D.data}")
        assert D.data == [[2, 0], [0, 3]]

    def test_diagonal_empty_list(self):
        with pytest.raises(ValueError):
            pan.diagonal([])

    def test_diagonal_empty_vector(self):
        with pytest.raises(ValueError):
            pan.diagonal(pan.Vector([]))

    def test_diagonal_invalid_tuple(self):
        with pytest.raises(TypeError):
            pan.diagonal((1, 2))

    def test_diagonal_none(self):
        with pytest.raises(TypeError):
            pan.diagonal(None)

    def test_diagonal_integer(self):
        with pytest.raises(TypeError):
            pan.diagonal(3)


class TestRandomVector:
    """Test cases for random vector creation."""

    def test_random_vector_dimensions(self):
        v = pan.random_vector(5)
        print(f"\n✓ random_vector(5) has {v.dims} dimensions")
        assert v.dims == 5

    def test_random_vector_range(self):
        v = pan.random_vector(100, 0.0, 1.0)
        print("\n✓ random_vector range check")
        assert all(0.0 <= x <= 1.0 for x in v.data)

    def test_random_vector_custom_range(self):
        v = pan.random_vector(50, -5.0, 5.0)
        print("\n✓ random_vector custom range [-5, 5]")
        assert all(-5.0 <= x <= 5.0 for x in v.data)

    def test_random_vector_invalid_range(self):
        print("\n✓ random_vector with low >= high → raises ValueError")
        with pytest.raises(ValueError):
            pan.random_vector(3, 5.0, 1.0)

    def test_random_vector_invalid_dimensions(self):
        with pytest.raises(ValueError):
            pan.random_vector(0)
        with pytest.raises(ValueError):
            pan.random_vector(-3)
        with pytest.raises(TypeError):
            pan.random_vector(2.5)
        with pytest.raises(TypeError, match="bool"):
            pan.random_vector(True)


class TestRandomMatrix:
    """Test cases for random matrix creation."""

    def test_random_matrix_shape(self):
        M = pan.random_matrix(3, 4)
        print(f"\n✓ random_matrix(3, 4) shape = {M.shape}")
        assert M.shape == (3, 4)

    def test_random_matrix_range(self):
        M = pan.random_matrix(5, 5, 0.0, 1.0)
        print("\n✓ random_matrix range check")
        for row in M.data:
            assert all(0.0 <= x <= 1.0 for x in row)

    def test_random_matrix_invalid_range(self):
        print("\n✓ random_matrix with low >= high → raises ValueError")
        with pytest.raises(ValueError):
            pan.random_matrix(2, 2, 10.0, 1.0)

    def test_random_matrix_invalid_dimensions(self):
        with pytest.raises(ValueError):
            pan.random_matrix(0, 5)
        with pytest.raises(ValueError):
            pan.random_matrix(-1, 2)
        with pytest.raises(TypeError):
            pan.random_matrix(2.5, 2)
        with pytest.raises(TypeError):
            pan.random_matrix(2, 2.5)
        with pytest.raises(TypeError, match="bool"):
            pan.random_matrix(True, 2)
        with pytest.raises(ValueError):
            pan.random_matrix(2, 0)
        with pytest.raises(ValueError):
            pan.random_matrix(2, -1)


class TestRotationMatrix2D:
    """Test cases for 2D rotation matrix creation."""

    def test_rotation_90_degrees(self):
        R = pan.rotation_matrix_2d(pi / 2, radians=True)
        print("\n✓ rotation_matrix_2d(90°) ≈ [[0,-1],[1,0]]")
        assert isclose(R[0][0], 0, abs_tol=1e-10)
        assert isclose(R[0][1], -1, abs_tol=1e-10)
        assert isclose(R[1][0], 1, abs_tol=1e-10)
        assert isclose(R[1][1], 0, abs_tol=1e-10)

    def test_rotation_180_degrees(self):
        R = pan.rotation_matrix_2d(pi, radians=True)
        print("\n✓ rotation_matrix_2d(180°) ≈ [[-1,0],[0,-1]]")
        assert isclose(R[0][0], -1, abs_tol=1e-10)
        assert isclose(R[1][1], -1, abs_tol=1e-10)

    def test_rotation_degrees_mode(self):
        R = pan.rotation_matrix_2d(90, radians=False)
        print("\n✓ rotation_matrix_2d(90, radians=False)")
        assert isclose(R[0][0], 0, abs_tol=1e-10)
        assert isclose(R[0][1], -1, abs_tol=1e-10)

    def test_rotation_zero(self):
        R = pan.rotation_matrix_2d(0)
        print("\n✓ rotation_matrix_2d(0) = identity")
        assert isclose(R[0][0], 1, abs_tol=1e-10)
        assert isclose(R[1][1], 1, abs_tol=1e-10)
        assert isclose(R[0][1], 0, abs_tol=1e-10)
        assert isclose(R[1][0], 0, abs_tol=1e-10)


class TestRotationMatrix3D:
    """Test cases for 3D rotation matrix creation."""

    def test_rotation_z_axis(self):
        axis = pan.Vector([0, 0, 1])
        R = pan.rotation_matrix_3d(pi / 2, axis, radians=True)
        print("\n✓ rotation_matrix_3d(90° around z-axis)")
        assert R.shape == (3, 3)
        v = pan.Vector([1, 0, 0])
        result = R @ v
        assert isclose(result[0], 0, abs_tol=1e-10)
        assert isclose(result[1], 1, abs_tol=1e-10)
        assert isclose(result[2], 0, abs_tol=1e-10)

    def test_rotation_zero_axis(self):
        axis = pan.Vector([0, 0, 0])
        print("\n✓ rotation with zero axis → raises ValueError")
        with pytest.raises(ValueError):
            pan.rotation_matrix_3d(pi / 2, axis)

    def test_rotation_axis_must_be_a_vector(self):
        with pytest.raises(TypeError) as excinfo:
            pan.rotation_matrix_3d(pi / 2, [0, 0, 1])
        print(f"\n✓ rotation with list axis → {excinfo.value}")
        assert "must be a Vector" in str(excinfo.value)
        assert "Got list" in str(excinfo.value)

    @pytest.mark.parametrize("components", [[1, 0], [0, 0], [1, 0, 0, 0]])
    def test_rotation_axis_must_be_3_dimensional(self, components):
        with pytest.raises(ValueError) as excinfo:
            pan.rotation_matrix_3d(pi / 2, pan.Vector(components))
        print(f"\n✓ rotation with axis {components} → {excinfo.value}")
        assert "must be 3-dimensional" in str(excinfo.value)
        assert f"Got {len(components)} components" in str(excinfo.value)

    def test_rotation_degrees_mode_3d(self):
        axis = pan.Vector([0, 0, 1])
        R = pan.rotation_matrix_3d(90, axis, radians=False)
        print("\n✓ rotation_matrix_3d(90, radians=False)")
        assert R.shape == (3, 3)


class TestDotProduct:
    """Test cases for vector dot product."""

    def test_dot_orthogonal(self):
        v1 = pan.Vector([1, 0, 0])
        v2 = pan.Vector([0, 1, 0])
        result = pan.dot(v1, v2)
        print(f"\n✓ dot([1,0,0], [0,1,0]) = {result} (expected 0)")
        assert result == 0

    def test_dot_parallel(self):
        v1 = pan.Vector([1, 2, 3])
        v2 = pan.Vector([2, 4, 6])
        result = pan.dot(v1, v2)
        print(f"\n✓ dot([1,2,3], [2,4,6]) = {result} (expected 28)")
        assert result == 28

    def test_dot_self(self):
        v = pan.Vector([3, 4])
        result = pan.dot(v, v)
        print(f"\n✓ dot([3,4], [3,4]) = {result} (expected 25)")
        assert result == 25

    def test_dot_different_dimensions(self):
        v1 = pan.Vector([1, 2])
        v2 = pan.Vector([1, 2, 3])
        print("\n✓ dot with different dimensions → raises ValueError")
        with pytest.raises(ValueError):
            pan.dot(v1, v2)


class TestCrossProduct:
    """Test cases for vector cross product."""

    def test_cross_standard_basis(self):
        v1 = pan.Vector([1, 0, 0])
        v2 = pan.Vector([0, 1, 0])
        result = pan.cross(v1, v2)
        print(f"\n✓ cross([1,0,0], [0,1,0]) = {result.data} (expected [0,0,1])")
        assert result.data == [0, 0, 1]

    def test_cross_anticommutative(self):
        v1 = pan.Vector([1, 2, 3])
        v2 = pan.Vector([4, 5, 6])
        result1 = pan.cross(v1, v2)
        result2 = pan.cross(v2, v1)
        print(f"\n✓ cross(v1, v2) = -{result2.data}")
        assert result1.data == [-x for x in result2.data]

    def test_cross_parallel_vectors(self):
        v1 = pan.Vector([1, 2, 3])
        v2 = pan.Vector([2, 4, 6])
        result = pan.cross(v1, v2)
        print(f"\n✓ cross of parallel vectors = {result.data} (expected [0,0,0])")
        assert result.data == [0, 0, 0]

    def test_cross_non_3d_vectors(self):
        v1 = pan.Vector([1, 2])
        v2 = pan.Vector([3, 4])
        print("\n✓ cross with non-3D vectors → raises ValueError")
        with pytest.raises(ValueError):
            pan.cross(v1, v2)
