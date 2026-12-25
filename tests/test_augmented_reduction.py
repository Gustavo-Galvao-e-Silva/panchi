import pytest

from panchi import Matrix, Vector, augment, exact_matrix, identity, solve


class TestAugment:
    """augment() places B to the right of A."""

    def test_vector_becomes_the_last_column(self):
        result = augment(Matrix([[1, 2], [3, 4]]), Vector([5, 6]))
        assert result == Matrix([[1, 2, 5], [3, 4, 6]])

    def test_matrix_on_the_right(self):
        A = Matrix([[1, 2], [3, 4]])
        assert augment(A, identity(2)) == Matrix([[1, 2, 1, 0], [3, 4, 0, 1]])

    def test_does_not_modify_its_inputs(self):
        A, b = Matrix([[1], [2]]), Vector([3, 4])
        augment(A, b)[0, 0] = 99
        assert A == Matrix([[1], [2]])
        assert b == Vector([3, 4])

    def test_row_mismatch_raises_value_error(self):
        with pytest.raises(ValueError, match="A has 2 rows but B has 3"):
            augment(identity(2), Vector([1, 2, 3]))

    def test_wrong_types_raise_type_error(self):
        with pytest.raises(TypeError, match="Expected A to be a Matrix"):
            augment([[1, 2]], Vector([1]))
        with pytest.raises(TypeError, match="Expected B to be a Matrix or Vector"):
            augment(identity(2), [1, 2])


class TestSolutionReduction:
    """Solution.reduction row reduces [A | b]."""

    def test_unique_solution_is_the_last_column(self):
        A = exact_matrix([[0, 2, 1], [1, 1, 1], [2, 0, 3]])
        solution = solve(A, Vector([7, 6, 11]))
        reduction = solution.reduction
        assert reduction.form == "RREF"
        assert reduction.original == augment(A, solution.target)
        assert reduction.result == augment(identity(3), solution.solution)

    @pytest.mark.parametrize("rows", [[[0, 2], [3, 4]], [[1, 2, 3], [4, 5, 6]]])
    def test_consistent_systems_take_the_stored_steps(self, rows):
        solution = solve(Matrix(rows), Vector([7, 8]))
        assert repr(solution.reduction.steps) == repr(solution.steps)

    def test_inconsistent_system_has_a_pivot_in_the_last_column(self):
        solution = solve(exact_matrix([[1, 2], [2, 4]]), Vector([1, 3]))
        assert solution.status == "inconsistent"
        assert solution.reduction.result[1] == [0, 0, 1]
        assert solution.reduction.pivots == [(0, 0), (1, 2)]

    def test_tolerance_is_respected(self):
        A = Matrix([[1.0, 1.0], [1.0, 1.0 + 1e-12]])
        solution = solve(A, Vector([1.0, 1.0]), tolerance=1e-9)
        assert solution.reduction.pivots == [(0, 0)]
