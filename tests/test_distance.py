import math
from fractions import Fraction

import pytest

from panchi import Matrix, Vector, distance


class TestDistanceValidation:
    """Test cases for distance input types and dimension"""

    def test_vector1_wrong_type(self):
        with pytest.raises(TypeError):
            distance([3, 7], Vector([1, 2]))

    def test_vector2_wrong_type(self):
        with pytest.raises(TypeError):
            distance(Vector([1, 2]), Matrix([[3, 4], [5, 6]]))

    def test_wrong_dim(self):
        with pytest.raises(ValueError):
            distance(Vector([1, 2]), Vector([3, 4, 5]))


class TestDistance:
    """Test cases for distance"""

    def test_2d_int_distance(self):
        dist = distance(Vector([-1, 2]), Vector([2, 6]))
        assert dist == 5
        assert isinstance(dist, int)

    def test_3d_int_distance(self):
        dist = distance(Vector([1, 1, 1]), Vector([3, 4, 7]))
        assert dist == 7
        assert isinstance(dist, int)

    def test_same_vectors(self):
        dist = distance(Vector([4, 1]), Vector([4, 1]))
        assert dist == 0
        assert isinstance(dist, int)

    def test_fraction_distance(self):
        u = Vector([Fraction(0), Fraction(0)])
        v = Vector([Fraction(3, 2), Fraction(2)])
        dist = distance(u, v)
        assert dist == Fraction(5, 2)
        assert isinstance(dist, Fraction)

    def test_float_distance(self):
        dist = distance(Vector([0, 0]), Vector([1, 1]))
        assert dist == pytest.approx(math.sqrt(2))
        assert isinstance(dist, float)

    def test_commutativity(self):
        u = Vector([1, -4, 2])
        v = Vector([5, 3, -2])
        assert distance(u, v) == distance(v, u)
