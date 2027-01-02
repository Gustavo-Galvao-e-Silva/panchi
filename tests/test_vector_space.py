import pytest

from panchi.algorithms.matrix_operations import rank
from panchi.algorithms.vector_space_operations import (
    basis,
    contains,
    is_full_rank,
    orthogonal_complement,
    project,
    same_subspace,
    span,
)
from panchi.primitives import Vector, exact_vector
from panchi.primitives.vector_space import VectorSpace
from panchi.symbolic import sqrt

# ==================== VECTOR SPACE TESTS ====================


class TestVectorSpaceInitialization:
    """Test cases for VectorSpace object initialization and validation."""

    def test_valid_single_vector(self):
        v = Vector([1, 2, 3])
        vs = VectorSpace([v])
        print(f"\n✓ VectorSpace([Vector([1,2,3])]) → data={vs.data}")
        assert vs.data == [v]

    def test_valid_two_independent_vectors(self):
        v1 = Vector([1, 0])
        v2 = Vector([0, 1])
        vs = VectorSpace([v1, v2])
        print(f"\n✓ VectorSpace([e1, e2]) → data has {len(vs.data)} vectors")
        assert len(vs.data) == 2

    def test_valid_with_dependent_vector(self):
        v1 = Vector([1, 0])
        v2 = Vector([0, 1])
        v3 = Vector([1, 1])  # linearly dependent on v1 and v2
        vs = VectorSpace([v1, v2, v3])
        print(
            f"\n✓ VectorSpace([e1, e2, e1+e2]) → data has {len(vs.data)} vectors (all 3 stored)"
        )
        assert len(vs.data) == 3

    def test_valid_float_vectors(self):
        v1 = Vector([1.0, 0.0])
        v2 = Vector([0.0, 1.0])
        vs = VectorSpace([v1, v2])
        print(f"\n✓ VectorSpace with float vectors → {len(vs.data)} vectors stored")
        assert len(vs.data) == 2

    def test_does_not_alias_the_caller_list(self):
        vectors = [Vector([1, 0])]
        vs = span(vectors)
        vectors.append(Vector([1, 2, 3]))
        print(f"\n✓ appended to caller list → space still has {len(vs)} vector(s)")
        assert len(vs) == 1

    def test_invalid_not_a_list(self):
        print("\n✓ VectorSpace(Vector([1,2])) → raises TypeError")
        with pytest.raises(TypeError):
            VectorSpace(Vector([1, 2]))

    def test_invalid_empty_list(self):
        print("\n✓ VectorSpace([]) → raises ValueError")
        with pytest.raises(ValueError):
            VectorSpace([])

    def test_invalid_non_vector_element(self):
        print("\n✓ VectorSpace([[1,2,3]]) → raises TypeError (list not Vector)")
        with pytest.raises(TypeError):
            VectorSpace([[1, 2, 3]])

    def test_invalid_mixed_elements(self):
        v = Vector([1, 2])
        print("\n✓ VectorSpace([Vector, 5]) → raises TypeError")
        with pytest.raises(TypeError):
            VectorSpace([v, 5])

    def test_invalid_inconsistent_dimensions(self):
        v1 = Vector([1, 2])
        v2 = Vector([1, 2, 3])
        print("\n✓ VectorSpace([2d, 3d]) → raises ValueError (dimension mismatch)")
        with pytest.raises(ValueError):
            VectorSpace([v1, v2])

    def test_invalid_inconsistent_dimensions_first_matches(self):
        v1 = Vector([1, 0, 0])
        v2 = Vector([0, 1, 0])
        v3 = Vector([1, 1])  # wrong dims
        print("\n✓ VectorSpace([3d, 3d, 2d]) → raises ValueError")
        with pytest.raises(ValueError):
            VectorSpace([v1, v2, v3])


class TestVectorSpaceBasis:
    """Test cases for VectorSpace basis computation."""

    def test_basis_all_independent(self):
        v1 = Vector([1, 0])
        v2 = Vector([0, 1])
        vs = VectorSpace([v1, v2])
        computed = basis(vs)
        print(f"\n✓ basis([e1, e2]) → {len(computed)} vectors (expected 2)")
        assert len(computed) == 2

    def test_basis_with_one_dependent(self):
        v1 = Vector([1, 0])
        v2 = Vector([0, 1])
        v3 = Vector([1, 1])  # v1 + v2
        vs = VectorSpace([v1, v2, v3])
        computed = basis(vs)
        print(f"\n✓ basis([e1, e2, e1+e2]) → {len(computed)} vectors (expected 2)")
        assert len(computed) == 2

    def test_basis_all_dependent_same_vector(self):
        v1 = Vector([1, 0])
        v2 = Vector([2, 0])  # 2 * v1
        v3 = Vector([3, 0])  # 3 * v1
        vs = VectorSpace([v1, v2, v3])
        computed = basis(vs)
        print(f"\n✓ basis([v, 2v, 3v]) → {len(computed)} vector (expected 1)")
        assert len(computed) == 1

    def test_basis_3d_three_independent(self):
        v1 = Vector([1, 0, 0])
        v2 = Vector([0, 1, 0])
        v3 = Vector([0, 0, 1])
        vs = VectorSpace([v1, v2, v3])
        computed = basis(vs)
        print(f"\n✓ basis(standard R³ basis) → {len(computed)} vectors (expected 3)")
        assert len(computed) == 3

    def test_basis_3d_with_dependent(self):
        v1 = Vector([1, 2, 3])
        v2 = Vector([4, 5, 6])
        v3 = Vector([7, 8, 9])  # v3 = 2*v2 - v1
        vs = VectorSpace([v1, v2, v3])
        computed = basis(vs)
        print(
            f"\n✓ basis([v1,v2,v3]) with v3 dependent → {len(computed)} vectors (expected 2)"
        )
        assert len(computed) == 2

    def test_basis_returns_vectors_from_original_set(self):
        v1 = Vector([1, 0])
        v2 = Vector([0, 1])
        vs = VectorSpace([v1, v2])
        computed = basis(vs)
        print("\n✓ basis vectors are drawn from original data")
        assert all(b in vs.data for b in computed)

    def test_basis_single_vector(self):
        v = Vector([3, 1, 4])
        vs = VectorSpace([v])
        computed = basis(vs)
        print(f"\n✓ basis([v]) → {len(computed)} vector (expected 1)")
        assert len(computed) == 1
        assert computed[0] is v


class TestVectorSpaceGetItem:
    """Test cases for VectorSpace __getitem__."""

    def test_getitem_first(self):
        v1 = Vector([1, 0])
        v2 = Vector([0, 1])
        vs = VectorSpace([v1, v2])
        print(f"\n✓ vs[0] = {vs[0]} (expected Vector([1, 0]))")
        assert vs[0] == v1

    def test_getitem_last(self):
        v1 = Vector([1, 0])
        v2 = Vector([0, 1])
        vs = VectorSpace([v1, v2])
        print(f"\n✓ vs[1] = {vs[1]} (expected Vector([0, 1]))")
        assert vs[1] == v2

    def test_getitem_negative_index(self):
        v1 = Vector([1, 0])
        v2 = Vector([0, 1])
        vs = VectorSpace([v1, v2])
        print(f"\n✓ vs[-1] = {vs[-1]} (expected Vector([0, 1]))")
        assert vs[-1] == v2

    def test_getitem_invalid_index_type(self):
        vs = VectorSpace([Vector([1, 0])])
        print("\n✓ vs[1.0] → raises TypeError")
        with pytest.raises(TypeError):
            _ = vs[1.0]

    def test_getitem_invalid_index_string(self):
        vs = VectorSpace([Vector([1, 0])])
        print("\n✓ vs['0'] → raises TypeError")
        with pytest.raises(TypeError):
            _ = vs["0"]


class TestVectorSpaceSetItem:
    """Test cases for VectorSpace __setitem__."""

    def test_setitem_valid(self):
        v1 = Vector([1, 0])
        v2 = Vector([0, 1])
        vs = VectorSpace([v1, v2])
        new_v = Vector([3, 0])
        vs[0] = new_v
        print(f"\n✓ vs[0] = Vector([3, 0]) → vs[0] = {vs[0]}")
        assert vs[0] == new_v

    def test_setitem_negative_index(self):
        v1 = Vector([1, 0])
        v2 = Vector([0, 1])
        vs = VectorSpace([v1, v2])
        new_v = Vector([2, 2])
        vs[-1] = new_v
        print(f"\n✓ vs[-1] = Vector([2, 2]) → vs[-1] = {vs[-1]}")
        assert vs[-1] == new_v

    def test_setitem_invalid_index_type(self):
        vs = VectorSpace([Vector([1, 0])])
        print("\n✓ vs[1.0] = Vector([1, 0]) → raises TypeError")
        with pytest.raises(TypeError):
            vs[1.0] = Vector([1, 0])

    def test_setitem_invalid_value_not_vector(self):
        vs = VectorSpace([Vector([1, 0])])
        print("\n✓ vs[0] = [1, 0] → raises TypeError (list not Vector)")
        with pytest.raises(TypeError):
            vs[0] = [1, 0]

    def test_setitem_invalid_dims_mismatch(self):
        vs = VectorSpace([Vector([1, 0])])
        print("\n✓ vs[0] = Vector([1, 0, 0]) → raises ValueError (wrong dims)")
        with pytest.raises(ValueError):
            vs[0] = Vector([1, 0, 0])


class TestVectorSpaceLen:
    """Test cases for VectorSpace __len__."""

    def test_len_single(self):
        vs = VectorSpace([Vector([1, 2])])
        print(f"\n✓ len(VectorSpace([v])) = {len(vs)} (expected 1)")
        assert len(vs) == 1

    def test_len_multiple(self):
        v1, v2, v3 = Vector([1, 0]), Vector([0, 1]), Vector([1, 1])
        vs = VectorSpace([v1, v2, v3])
        print(f"\n✓ len(VectorSpace([v1,v2,v3])) = {len(vs)} (expected 3)")
        assert len(vs) == 3

    def test_len_not_equal_to_dims(self):
        v1 = Vector([1, 0])
        v2 = Vector([0, 1])
        v3 = Vector([1, 1])  # dependent
        vs = VectorSpace([v1, v2, v3])
        print(f"\n✓ len={len(vs)} != dims={rank(vs)} when dependent vectors present")
        assert len(vs) == 3
        assert rank(vs) == 2


class TestVectorSpaceIter:
    """Test cases for VectorSpace __iter__."""

    def test_iter_yields_all_vectors(self):
        v1 = Vector([1, 0])
        v2 = Vector([0, 1])
        vs = VectorSpace([v1, v2])
        result = list(vs)
        print(f"\n✓ list(vs) = {result}")
        assert result == [v1, v2]

    def test_iter_order_preserved(self):
        v1 = Vector([3, 0])
        v2 = Vector([0, 5])
        v3 = Vector([1, 1])
        vs = VectorSpace([v1, v2, v3])
        result = list(vs)
        print("\n✓ iteration order matches insertion order")
        assert result[0] == v1
        assert result[1] == v2
        assert result[2] == v3


class TestVectorSpaceEquality:
    """Test cases for VectorSpace __eq__."""

    def test_equal_same_data(self):
        v1, v2 = Vector([1, 0]), Vector([0, 1])
        vs1 = VectorSpace([v1, v2])
        vs2 = VectorSpace([v1, v2])
        print("\n✓ VectorSpace([v1,v2]) == VectorSpace([v1,v2]) → True")
        assert vs1 == vs2

    def test_equal_different_order(self):
        v1, v2 = Vector([1, 0]), Vector([0, 1])
        vs1 = VectorSpace([v1, v2])
        vs2 = VectorSpace([v2, v1])
        print(
            "\n✓ VectorSpace([v1,v2]) == VectorSpace([v2,v1]) → True (order does not matter)"
        )
        assert vs1 == vs2

    def test_not_equal_different_vectors(self):
        vs1 = VectorSpace([Vector([1, 0])])
        vs2 = VectorSpace([Vector([0, 1])])
        print("\n✓ VectorSpace([v1]) != VectorSpace([v2]) → False")
        assert vs1 != vs2

    def test_not_equal_different_length(self):
        v1, v2 = Vector([1, 0]), Vector([0, 1])
        vs1 = VectorSpace([v1])
        vs2 = VectorSpace([v1, v2])
        print("\n✓ VectorSpace([v1]) != VectorSpace([v1, v2]) → False")
        assert vs1 != vs2

    def test_not_equal_to_non_vectorspace(self):
        vs = VectorSpace([Vector([1, 0])])
        print("\n✓ VectorSpace != list → NotImplemented")
        assert vs.__eq__([Vector([1, 0])]) is NotImplemented

    def test_equal_complex_distinct_instances_swapped(self):
        vs1 = VectorSpace([Vector([sqrt(-1), 1]), Vector([-sqrt(-1), 1])])
        vs2 = VectorSpace([Vector([-sqrt(-1), 1]), Vector([sqrt(-1), 1])])
        assert vs1 == vs2

    def test_not_equal_different_complex_vectors(self):
        i = sqrt(-1)
        vs1 = VectorSpace([Vector([i, 1]), Vector([1, i])])
        vs2 = VectorSpace([Vector([i, 2]), Vector([1, i])])
        assert vs1 != vs2

    def test_not_equal_different_multiplicity(self):
        i = sqrt(-1)
        v, w = Vector([i, 1]), Vector([1, i])
        vs1 = VectorSpace([v, v, w])
        vs2 = VectorSpace([v, w, w])
        assert vs1 != vs2


class TestVectorSpaceStrRepr:
    """Test cases for VectorSpace __str__ and __repr__."""

    def test_str_contains_ambient_dim(self):
        vs = VectorSpace([Vector([1, 0, 0]), Vector([0, 1, 0])])
        result = str(vs)
        print(f"\n✓ str(vs) = '{result}'")
        assert "R^3" in result

    def test_str_contains_generator_count(self):
        vs = VectorSpace([Vector([1, 0]), Vector([0, 1])])
        result = str(vs)
        print("\n✓ str(vs) contains 'spanned by 2 vectors'")
        assert "spanned by 2 vectors" in result

    def test_str_contains_generator_vectors(self):
        v1 = Vector([1, 0])
        v2 = Vector([0, 1])
        vs = VectorSpace([v1, v2])
        result = str(vs)
        print("\n✓ str(vs) contains generator vector representations")
        assert "[1, 0]" in result
        assert "[0, 1]" in result

    def test_repr_format(self):
        vs = VectorSpace([Vector([1, 0, 0]), Vector([0, 1, 0]), Vector([1, 1, 0])])
        result = repr(vs)
        print(f"\n✓ repr(vs) = '{result}'")
        assert result == "VectorSpace(ambient=3, generators=3)"

    def test_repr_single_vector(self):
        vs = VectorSpace([Vector([1, 2])])
        result = repr(vs)
        print(f"\n✓ repr(single vector space) = '{result}'")
        assert result == "VectorSpace(ambient=2, generators=1)"


class TestVectorSpaceDims:
    """Test cases for VectorSpace dims property."""

    def test_dims_two_independent(self):
        v1 = Vector([1, 0])
        v2 = Vector([0, 1])
        vs = VectorSpace([v1, v2])
        print(f"\n✓ dims([e1, e2]) = {rank(vs)} (expected 2)")
        assert rank(vs) == 2

    def test_dims_with_dependent_vector(self):
        v1 = Vector([1, 0])
        v2 = Vector([0, 1])
        v3 = Vector([1, 1])
        vs = VectorSpace([v1, v2, v3])
        print(f"\n✓ dims([e1, e2, e1+e2]) = {rank(vs)} (expected 2)")
        assert rank(vs) == 2

    def test_dims_single_vector(self):
        v = Vector([1, 2, 3])
        vs = VectorSpace([v])
        print(f"\n✓ dims([v]) = {rank(vs)} (expected 1)")
        assert rank(vs) == 1

    def test_dims_all_dependent(self):
        v1 = Vector([2, 4])
        v2 = Vector([1, 2])  # 0.5 * v1
        v3 = Vector([3, 6])  # 1.5 * v1
        vs = VectorSpace([v1, v2, v3])
        print(f"\n✓ dims of collinear set = {rank(vs)} (expected 1)")
        assert rank(vs) == 1

    def test_dims_equals_len_basis(self):
        v1 = Vector([1, 0, 0])
        v2 = Vector([0, 1, 0])
        v3 = Vector([1, 1, 0])  # dependent
        vs = VectorSpace([v1, v2, v3])
        print(f"\n✓ dims == len(basis): {rank(vs)} == {len(basis(vs))}")
        assert rank(vs) == len(basis(vs))

    def test_dims_full_rank_3d(self):
        v1 = Vector([1, 0, 0])
        v2 = Vector([0, 1, 0])
        v3 = Vector([0, 0, 1])
        vs = VectorSpace([v1, v2, v3])
        print(f"\n✓ dims(standard R³) = {rank(vs)} (expected 3)")
        assert rank(vs) == 3


class TestVectorSpaceAmbientDims:
    """Test cases for VectorSpace ambient_dims property."""

    def test_ambient_dims_2d(self):
        vs = VectorSpace([Vector([1, 0])])
        print(f"\n✓ ambient_dims of R²-space = {vs.ambient_dims} (expected 2)")
        assert vs.ambient_dims == 2

    def test_ambient_dims_3d(self):
        vs = VectorSpace([Vector([1, 0, 0]), Vector([0, 1, 0])])
        print(f"\n✓ ambient_dims of R³-subspace = {vs.ambient_dims} (expected 3)")
        assert vs.ambient_dims == 3

    def test_ambient_dims_independent_of_num_vectors(self):
        vs = VectorSpace([Vector([1, 0, 0]), Vector([0, 1, 0]), Vector([0, 0, 1])])
        print("\n✓ ambient_dims unchanged by number of spanning vectors")
        assert vs.ambient_dims == 3


class TestVectorSpaceIsFullRank:
    """Test cases for VectorSpace is_full_rank property."""

    def test_full_rank_standard_basis_2d(self):
        vs = VectorSpace([Vector([1, 0]), Vector([0, 1])])
        print("\n✓ standard R² basis is full rank")
        assert is_full_rank(vs) is True

    def test_full_rank_standard_basis_3d(self):
        vs = VectorSpace([Vector([1, 0, 0]), Vector([0, 1, 0]), Vector([0, 0, 1])])
        print("\n✓ standard R³ basis is full rank")
        assert is_full_rank(vs) is True

    def test_not_full_rank_subspace(self):
        vs = VectorSpace([Vector([1, 0, 0]), Vector([0, 1, 0])])
        print("\n✓ plane in R³ is not full rank")
        assert is_full_rank(vs) is False

    def test_not_full_rank_single_vector_in_3d(self):
        vs = VectorSpace([Vector([1, 2, 3])])
        print("\n✓ line in R³ is not full rank")
        assert is_full_rank(vs) is False

    def test_not_full_rank_with_dependent_vectors(self):
        vs = VectorSpace([Vector([1, 0, 0]), Vector([0, 1, 0]), Vector([1, 1, 0])])
        print("\n✓ dependent spanning set in R³ does not become full rank")
        assert is_full_rank(vs) is False


class TestVectorSpaceContains:
    """Test cases for VectorSpace contains method."""

    def test_contains_basis_vector(self):
        v1 = Vector([1, 0])
        v2 = Vector([0, 1])
        vs = VectorSpace([v1, v2])
        print("\n✓ basis vector is contained in its own space")
        assert contains(vs, v1) is True

    def test_contains_linear_combination(self):
        vs = VectorSpace([Vector([1, 0]), Vector([0, 1])])
        print("\n✓ [3, 4] is in span of standard R² basis")
        assert contains(vs, Vector([3, 4])) is True

    def test_not_contains_out_of_plane(self):
        vs = VectorSpace([Vector([1, 0, 0]), Vector([0, 1, 0])])
        print("\n✓ [0, 0, 1] is not in the xy-plane subspace")
        assert contains(vs, Vector([0, 0, 1])) is False

    def test_contains_vector_in_line(self):
        vs = VectorSpace([Vector([1, 2])])
        print("\n✓ [3, 6] = 3*[1,2] is in the span")
        assert contains(vs, Vector([3, 6])) is True

    def test_not_contains_off_line(self):
        vs = VectorSpace([Vector([1, 2])])
        print("\n✓ [1, 3] is not a multiple of [1, 2]")
        assert contains(vs, Vector([1, 3])) is False

    def test_contains_invalid_type(self):
        vs = VectorSpace([Vector([1, 0])])
        print("\n✓ contains([1, 0]) → raises TypeError")
        with pytest.raises(TypeError):
            contains(vs, [1, 0])

    def test_contains_wrong_dims(self):
        vs = VectorSpace([Vector([1, 0])])
        print("\n✓ contains(Vector([1, 0, 0])) in R²-space → raises ValueError")
        with pytest.raises(ValueError):
            contains(vs, Vector([1, 0, 0]))

    def test_contains_zero_vector_in_zero_subspace(self):
        vs = VectorSpace([Vector([0, 0])])
        print("\n✓ [0, 0] is contained in zero subspace of R²")
        assert contains(vs, Vector([0, 0])) is True

    def test_not_contains_nonzero_vector_in_zero_subspace(self):
        vs = VectorSpace([Vector([0, 0])])
        print("\n✓ [0, 0] is contained in zero subspace of R²")
        assert contains(vs, Vector([1, 0])) is False


class TestVectorSpaceSameSubspace:
    """Test cases for mathematical subspace equality comparison."""

    def test_same_generators(self):
        v1, v2 = Vector([1, 0]), Vector([0, 1])
        vs1 = VectorSpace([v1, v2])
        vs2 = VectorSpace([v1, v2])
        assert same_subspace(vs1, vs2) is True

    def test_different_generators_same_span(self):
        v1, v2 = Vector([1, 0]), Vector([0, 1])
        vs1 = VectorSpace([v1, v2])
        vs2 = VectorSpace([v1, v1 + v2])
        assert same_subspace(vs1, vs2) is True

    def test_scalar_multiple_single_vector(self):
        vs1 = VectorSpace([Vector([1, 2])])
        vs2 = VectorSpace([Vector([2, 4])])
        assert same_subspace(vs1, vs2) is True

    def test_different_dimensions(self):
        vs1 = VectorSpace([Vector([1, 0, 0])])
        vs2 = VectorSpace([Vector([1, 0, 0]), Vector([0, 1, 0])])
        assert same_subspace(vs1, vs2) is False

    def test_same_dimension_different_subspaces(self):
        vs1 = VectorSpace([Vector([1, 0])])
        vs2 = VectorSpace([Vector([0, 1])])
        assert same_subspace(vs1, vs2) is False

    def test_full_space_different_bases(self):
        vs1 = VectorSpace([Vector([1, 0]), Vector([0, 1])])
        vs2 = VectorSpace([Vector([1, 1]), Vector([1, -1])])
        assert same_subspace(vs1, vs2) is True

    def test_planes_in_r3(self):
        vs1 = VectorSpace([Vector([1, 0, 0]), Vector([0, 1, 0])])
        vs2 = VectorSpace([Vector([1, 1, 0]), Vector([1, -1, 0])])
        assert same_subspace(vs1, vs2) is True

    def test_different_planes_in_r3(self):
        vs1 = VectorSpace([Vector([1, 0, 0]), Vector([0, 1, 0])])
        vs2 = VectorSpace([Vector([1, 0, 0]), Vector([0, 0, 1])])
        assert same_subspace(vs1, vs2) is False

    def test_type_error(self):
        vs = VectorSpace([Vector([1, 0])])
        with pytest.raises(TypeError):
            same_subspace(vs, "not a space")

    def test_ambient_dimension_mismatch(self):
        vs1 = VectorSpace([Vector([1, 0])])
        vs2 = VectorSpace([Vector([1, 0, 0])])
        with pytest.raises(ValueError):
            same_subspace(vs1, vs2)


class TestBasisCaching:
    """Test cases for the basis cache (issue #97)."""

    def test_repeated_calls_return_same_result(self):
        vs = VectorSpace([Vector([1, 2, 3]), Vector([4, 5, 6]), Vector([7, 8, 9])])
        first = basis(vs)
        second = basis(vs)
        assert first == second
        assert len(first) == 2

    def test_cache_hit_avoids_recomputation(self, monkeypatch):
        from panchi.algorithms import vector_space_operations

        calls = {"ref": 0}
        original_ref = vector_space_operations.ref

        def counting_ref(matrix):
            calls["ref"] += 1
            return original_ref(matrix)

        monkeypatch.setattr(vector_space_operations, "ref", counting_ref)

        vs = VectorSpace([Vector([1, 0]), Vector([0, 1]), Vector([1, 1])])
        basis(vs)
        basis(vs)
        basis(vs)
        assert calls["ref"] == 1

    def test_cache_invalidated_by_setitem(self, monkeypatch):
        from panchi.algorithms import vector_space_operations

        calls = {"ref": 0}
        original_ref = vector_space_operations.ref

        def counting_ref(matrix):
            calls["ref"] += 1
            return original_ref(matrix)

        monkeypatch.setattr(vector_space_operations, "ref", counting_ref)

        vs = VectorSpace([Vector([1, 0]), Vector([0, 1])])
        first = basis(vs)
        assert len(first) == 2

        vs[0] = Vector([2, 4])  # still independent, but a different vector
        second = basis(vs)
        assert second[0] == Vector([2, 4])
        assert calls["ref"] == 2  # recomputed after mutation

    def test_cache_invalidated_by_direct_data_mutation(self):
        vs = VectorSpace([Vector([1, 0]), Vector([0, 1])])
        assert len(basis(vs)) == 2

        vs.data.append(Vector([1, 1]))  # bypass __setitem__ on purpose
        result = basis(vs)
        assert len(result) == 2  # still rank 2, but computed from 3 vectors

    def test_returned_list_is_a_copy(self):
        vs = VectorSpace([Vector([1, 0]), Vector([0, 1])])
        first = basis(vs)
        first.append(Vector([5, 5]))  # mutate the returned list
        second = basis(vs)
        assert len(second) == 2  # cache not corrupted


class TestVectorSpaceConversions:
    """Test cases for VectorSpace conversion methods (issue #118)."""

    def test_to_tuple(self):
        vs = VectorSpace([Vector([1, 0, 0]), Vector([0, 1, 0])])
        result = vs.to_tuple()
        print(f"\n✓ to_tuple() = {result} (expected ((1,0,0),(0,1,0)))")
        assert result == ((1, 0, 0), (0, 1, 0))
        assert isinstance(result, tuple)
        assert all(isinstance(vector, tuple) for vector in result)

    def test_to_tuple_preserves_generator_order(self):
        vs = VectorSpace([Vector([0, 1]), Vector([1, 0])])
        result = vs.to_tuple()
        print(f"\n✓ to_tuple() keeps generator order: {result}")
        assert result == ((0, 1), (1, 0))

    def test_to_tuple_is_immutable_snapshot(self):
        vs = VectorSpace([Vector([1, 2])])
        snapshot = vs.to_tuple()
        vs[0][0] = 99
        print(f"\n✓ snapshot unchanged after mutation: {snapshot} (expected ((1,2),))")
        assert snapshot == ((1, 2),)
        assert vs.to_tuple() == ((99, 2),)


class TestProject:
    """Test cases for orthogonal projection onto a subspace (issue #180)."""

    def test_lay_6_3_example_2(self):
        W = VectorSpace([exact_vector([2, 5, -1]), exact_vector([-2, 1, 1])])
        y = exact_vector([1, 2, 3])
        p = project(y, W)
        print(f"\n✓ project([1,2,3], W) → ŷ = {p.projection}, z = {p.orthogonal}")
        assert p.original == y
        assert p.space is W
        assert p.orthogonal_basis == [
            exact_vector([2, 5, -1]),
            exact_vector([-2, 1, 1]),
        ]
        assert p.components == [
            exact_vector(["3/5", "3/2", "-3/10"]),
            exact_vector(["-1", "1/2", "1/2"]),
        ]
        assert p.projection == exact_vector(["-2/5", 2, "1/5"])
        assert p.orthogonal == exact_vector(["7/5", 0, "14/5"])
        assert round(p.distance, 3) == 3.13

    def test_vector_in_subspace_is_its_own_projection(self):
        W = VectorSpace([exact_vector([1, 4]), exact_vector([2, 1])])
        y = exact_vector([7, 14])  # 3*[1,4] + 2*[2,1]
        p = project(y, W)
        print(f"\n✓ project(y in W, W) → z = {p.orthogonal} (expected zero)")
        assert p.projection == y
        assert p.orthogonal == Vector([0, 0])
        assert p.distance == 0

    def test_vector_orthogonal_to_subspace_projects_to_zero(self):
        W = VectorSpace([Vector([1, 0, 0]), Vector([0, 1, 0])])
        y = Vector([0, 0, 5])
        p = project(y, W)
        print(f"\n✓ project([0,0,5], xy-plane) → ŷ = {p.projection} (expected zero)")
        assert p.projection == Vector([0, 0, 0])
        assert p.orthogonal == y
        assert p.distance == 5

    def test_orthogonal_component_lies_in_the_complement(self):
        W = VectorSpace([exact_vector([2, 5, -1]), exact_vector([-2, 1, 1])])
        p = project(exact_vector([1, 2, 3]), W)
        print(f"\n✓ z = {p.orthogonal} lies in W⊥")
        assert contains(W, p.projection)
        assert contains(orthogonal_complement(W), p.orthogonal)

    def test_dependent_spanning_set_matches_its_basis(self):
        independent = [exact_vector([2, 5, -1]), exact_vector([-2, 1, 1])]
        W = VectorSpace(independent)
        dependent = VectorSpace(independent + [exact_vector([0, 6, 0])])
        y = exact_vector([1, 2, 3])
        p = project(y, W)
        q = project(y, dependent)
        print(f"\n✓ dependent spanning set → {len(q.orthogonal_basis)} basis vectors")
        assert len(q.orthogonal_basis) == 2
        assert q.projection == p.projection
        assert q.orthogonal == p.orthogonal

    def test_int_dependent_spanning_set_drops_rounding_remainder(self):
        W = VectorSpace([Vector([0, 3, -1]), Vector([-4, 5, 5]), Vector([-2, 1, 3])])
        p = project(Vector([1, 0, 0]), W)
        print(
            f"\n✓ int dependent set → ŷ = {p.projection} (expected [2/7, -1/7, -3/7])"
        )
        assert len(p.orthogonal_basis) == 2
        assert p.projection.to_list() == pytest.approx([2 / 7, -1 / 7, -3 / 7])

    def test_float_redundant_spanning_set_matches_exact(self):
        gens = [[-3, -3, -2, 0], [2, 3, 0, -3], [-7, -9, -2, 6], [3, 3, 2, 0]]
        y = [1, -3, 0, -1]
        exact = project(exact_vector(y), VectorSpace([exact_vector(g) for g in gens]))
        floats = project(
            Vector([float(x) for x in y]),
            VectorSpace([Vector([float(x) for x in g]) for g in gens]),
        )
        print(f"\n✓ float redundant set → ŷ = {floats.projection}")
        assert len(floats.orthogonal_basis) == 2
        assert floats.projection.to_list() == pytest.approx(
            [float(x) for x in exact.projection]
        )

    def test_nearly_parallel_float_spanning_set_stays_accurate(self):
        W = VectorSpace([Vector([1, 1e-8, 0]), Vector([1, 0, 1e-8]), Vector([1, 0, 0])])
        p = project(Vector([0, 1, 0]), W)
        print(f"\n✓ nearly parallel floats spanning R³ → ŷ = {p.projection}")
        assert p.projection.to_list() == pytest.approx([0, 1, 0], abs=1e-6)

    def test_float_rounding_does_not_add_a_false_basis_vector(self):
        W = VectorSpace([Vector([1, 1e-8, 0]), Vector([1, 0, 0]), Vector([0, 1, 0])])
        p = project(Vector([1, 0, 0]), W)
        print(f"\n✓ float plane with a near-parallel pair → ŷ = {p.projection}")
        assert len(p.orthogonal_basis) == 2
        assert p.projection.to_list() == pytest.approx([1, 0, 0], abs=1e-6)

    def test_zero_subspace_projects_to_zero(self):
        W = VectorSpace([Vector([0, 0, 0])])
        y = Vector([1, 2, 3])
        p = project(y, W)
        print(f"\n✓ project onto zero subspace → ŷ = {p.projection}")
        assert p.orthogonal_basis == []
        assert p.components == []
        assert p.projection == Vector([0, 0, 0])
        assert p.orthogonal == y
        assert round(p.distance, 3) == round(y.magnitude, 3)

    def test_wrong_dimension_raises_value_error(self):
        W = VectorSpace([Vector([1, 0, 0]), Vector([0, 1, 0])])
        print("\n✓ project(Vector([1, 2]), R³-space) → raises ValueError")
        with pytest.raises(ValueError) as excinfo:
            project(Vector([1, 2]), W)
        assert "Dimensions must match" in str(excinfo.value)

    def test_non_vector_raises_type_error(self):
        W = VectorSpace([Vector([1, 0])])
        print("\n✓ project([1, 2], W) → raises TypeError")
        with pytest.raises(TypeError) as excinfo:
            project([1, 2], W)
        assert "requires a Vector" in str(excinfo.value)

    def test_non_vector_space_raises_type_error(self):
        print("\n✓ project(Vector([1, 2]), 'not a space') → raises TypeError")
        with pytest.raises(TypeError) as excinfo:
            project(Vector([1, 2]), "not a space")
        assert "requires a VectorSpace" in str(excinfo.value)

    def test_str_shows_the_decomposition(self):
        W = VectorSpace([exact_vector([2, 5, -1]), exact_vector([-2, 1, 1])])
        p = project(exact_vector([1, 2, 3]), W)
        text = str(p)
        print("\n✓ str(projection) lists basis, components, ŷ, z and distance")
        assert "Orthogonal basis:" in text
        assert "u0 = [2, 5, -1]" in text
        assert "(y·u0 / u0·u0) u0 = (3/10) · [2, 5, -1] = [3/5, 3/2, -3/10]" in text
        assert "ŷ = [3/5, 3/2, -3/10] + [-1, 1/2, 1/2] = [-2/5, 2, 1/5]" in text
        assert "z = y - ŷ = [7/5, 0, 14/5]" in text
        assert "distance = ‖z‖ = " in text

    def test_repr_and_latex(self):
        W = VectorSpace([exact_vector([2, 5, -1]), exact_vector([-2, 1, 1])])
        p = project(exact_vector([1, 2, 3]), W)
        print(f"\n✓ repr(projection) = {repr(p)}")
        assert (
            repr(p) == "Projection(dims=3, subspace_dim=2, projection=[-2/5, 2, 1/5])"
        )
        latex = p._repr_latex_()
        assert "\\begin{aligned}" in latex
        assert "\\hat{y}" in latex
        assert "\\frac{3}{10}" in latex
        assert "\\lVert z \\rVert" in latex
