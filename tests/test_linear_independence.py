from fractions import Fraction

import pytest

from panchi import IndependenceResult, Vector, linear_independence, zero_vector


def combine(weights, vectors):
    total = zero_vector(vectors[0].dims)
    for weight, vector in zip(weights, vectors, strict=True):
        total = total + weight * vector
    return total


class TestLinearIndependence:
    """linear_independence()."""

    def test_independent_set(self):
        vectors = [Vector([1, 0, 0]), Vector([1, 1, 0]), Vector([1, 1, 1])]
        result = linear_independence(vectors)
        assert isinstance(result, IndependenceResult)
        assert result.is_independent is True
        assert result.relations == []
        assert result.pivot_columns == [0, 1, 2]
        assert result.free_columns == []

    def test_relation_from_the_issue(self):
        v1, v2, v3 = Vector([1, 2, 3]), Vector([4, 5, 6]), Vector([2, 1, 0])
        result = linear_independence([v1, v2, v3])
        assert result.is_independent is False
        assert result.pivot_columns == [0, 1]
        assert result.free_columns == [2]
        assert result.relations == [Vector([2, -1, 1])]

    def test_set_containing_the_zero_vector(self):
        result = linear_independence([Vector([1, 2]), Vector([0, 0])])
        assert result.is_independent is False
        assert result.free_columns == [1]
        assert result.relations == [Vector([0, 1])]

    def test_more_vectors_than_dimensions(self):
        vectors = [Vector([1, 2]), Vector([3, 4]), Vector([5, 7])]
        result = linear_independence(vectors)
        assert result.is_independent is False
        assert len(result.relations) == 1

    def test_parallel_vectors(self):
        result = linear_independence([Vector([1, -2, 3]), Vector([-2, 4, -6])])
        assert result.is_independent is False
        assert result.relations == [Vector([2, 1])]

    def test_single_nonzero_vector_is_independent(self):
        assert linear_independence([Vector([0, 3])]).is_independent is True

    def test_single_zero_vector_is_dependent(self):
        assert linear_independence([Vector([0, 0, 0])]).is_independent is False

    @pytest.mark.parametrize(
        "vectors",
        [
            [Vector([1, 2, 3]), Vector([4, 5, 6]), Vector([7, 8, 9])],
            [Vector([1, 0]), Vector([0, 1]), Vector([1, 1]), Vector([2, -1])],
            [Vector([1, 1, 0, 0]), Vector([2, 2, 0, 0]), Vector([0, 0, 1, 1])],
            [Vector([Fraction(1, 2), 1]), Vector([1, 2]), Vector([0, 0])],
        ],
    )
    def test_every_relation_sums_to_the_zero_vector(self, vectors):
        result = linear_independence(vectors)
        assert result.relations
        for weights in result.relations:
            assert any(w != 0 for w in weights)
            assert combine(weights, vectors) == zero_vector(vectors[0].dims)

    def test_one_relation_per_free_column(self):
        vectors = [Vector([1, 0]), Vector([2, 0]), Vector([3, 0])]
        result = linear_independence(vectors)
        assert result.free_columns == [1, 2]
        assert len(result.relations) == 2

    def test_reduction_is_rref_of_the_column_matrix(self):
        result = linear_independence([Vector([1, 2]), Vector([3, 4])])
        assert result.reduction.form == "RREF"
        assert result.reduction.original.to_list() == [[1, 3], [2, 4]]

    def test_empty_list_raises(self):
        with pytest.raises(ValueError, match="at least one Vector"):
            linear_independence([])

    def test_mismatched_dimensions_raise(self):
        with pytest.raises(ValueError, match="same dimension"):
            linear_independence([Vector([1, 2]), Vector([1, 2, 3])])

    def test_not_a_list_raises(self):
        with pytest.raises(TypeError, match="must be a list"):
            linear_independence((Vector([1, 0]), Vector([0, 1])))

    def test_non_vector_item_raises(self):
        with pytest.raises(TypeError, match="Item 1 is list"):
            linear_independence([Vector([1, 0]), [0, 1]])


class TestIndependenceResultDisplay:
    """IndependenceResult __str__, __repr__ and _repr_latex_."""

    def test_str_for_a_dependent_set(self):
        text = str(linear_independence([Vector([1, 2]), Vector([2, 4])]))
        assert text == (
            "2 vectors in R^2 — linearly dependent\n"
            "\n"
            "RREF of [v1 v2]: rank 1\n"
            "Pivot columns: v1\n"
            "Free columns: v2\n"
            "\n"
            "Dependence relation:\n"
            "  -2·v1 + v2 = 0"
        )

    def test_str_skips_zero_weights_and_lists_each_relation(self):
        vectors = [Vector([1, 0]), Vector([2, 0]), Vector([0, 0])]
        text = str(linear_independence(vectors))
        assert "Dependence relations:\n  -2·v1 + v2 = 0\n  v3 = 0" in text

    def test_str_for_an_independent_set(self):
        text = str(linear_independence([Vector([1, 0]), Vector([0, 1])]))
        assert text.startswith("2 vectors in R^2 — linearly independent")
        assert text.endswith("Free columns: none")

    def test_repr(self):
        result = linear_independence([Vector([1, 2]), Vector([2, 4])])
        assert repr(result) == (
            "IndependenceResult(vectors=2, dims=2, independent=False, relations=1)"
        )

    def test_repr_latex(self):
        dependent = linear_independence([Vector([1, 2]), Vector([2, 4])])
        assert dependent._repr_latex_() == (
            "$$\\begin{gathered}-2\\,v_{1} + v_{2} = 0\\end{gathered}$$"
        )
        independent = linear_independence([Vector([1, 0]), Vector([0, 1])])
        assert "linearly independent" in independent._repr_latex_()
