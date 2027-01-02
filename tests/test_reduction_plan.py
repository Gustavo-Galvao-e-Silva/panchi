import pytest

from panchi import Matrix, Vector, exact_matrix, identity, inverse
from panchi.algorithms import ref, rref
from panchi.symbolic import sqrt
from panchi.visualizations.backends.geometry import _to_float_matrix, _to_float_vector
from panchi.visualizations.backends.reduction_plan import build_reduction_plan

MATRICES = {
    "2x2 plain": [[1, 2], [3, 4]],
    "2x3 wide": [[1, 2, 3], [3, 4, 5]],
    "needs swap": [[0, 1, 2], [2, 4, 6]],
    "rank deficient": [[1, 2], [2, 4]],
    "3x3": [[1, 2, 3], [2, 5, 7], [0, 1, 2]],
    "3x4 augmented": [[2, 1, 1, 5], [4, 3, 3, 9], [8, 7, 9, 1]],
    "fractions": [["1/2", "1/3"], ["1/4", "1/5"]],
}


def _close(left, right):
    return len(left) == len(right) and all(
        len(a) == len(b) and all(abs(x - y) < 1e-9 for x, y in zip(a, b, strict=True))
        for a, b in zip(left, right, strict=True)
    )


class TestBuildReductionPlan:
    @pytest.mark.parametrize("rows", MATRICES.values(), ids=MATRICES.keys())
    def test_each_stage_matches_replaying_the_steps(self, rows):
        reduction = rref(Matrix(rows))
        plan = build_reduction_plan(reduction)
        current = reduction.original.copy()
        assert len(plan.stages) == len(reduction.steps)
        for stage, step in zip(plan.stages, reduction.steps, strict=True):
            current = step.apply(current)
            assert _close(stage.columns, current.col_vectors)

    @pytest.mark.parametrize("rows", MATRICES.values(), ids=MATRICES.keys())
    def test_last_stage_is_the_result(self, rows):
        reduction = rref(Matrix(rows))
        plan = build_reduction_plan(reduction)
        assert _close(
            plan.columns_after(len(plan.stages) - 1), reduction.result.col_vectors
        )

    def test_works_for_ref(self):
        reduction = ref(Matrix([[2, 1, 1, 5], [4, 3, 3, 9], [8, 7, 9, 1]]))
        plan = build_reduction_plan(reduction)
        assert plan.form == "REF"
        assert _close(
            plan.columns_after(len(plan.stages) - 1), reduction.result.col_vectors
        )

    def test_pivot_columns_land_on_standard_basis_in_rref(self):
        reduction = rref(Matrix([[1, 2, 3], [3, 4, 5]]))
        plan = build_reduction_plan(reduction)
        final = plan.columns_after(len(plan.stages) - 1)
        for row_index, column_index in enumerate(plan.pivot_columns):
            expected = tuple(1.0 if i == row_index else 0.0 for i in range(plan.dims))
            assert _close([final[column_index]], [expected])

    def test_metadata(self):
        plan = build_reduction_plan(rref(Matrix([[1, 2], [2, 4]])))
        assert plan.dims == 2
        assert plan.rank == 1
        assert plan.form == "RREF"
        assert plan.pivot_columns == [0]

    def test_labels_use_row_operation_notation(self):
        reduction = rref(Matrix([[1, 2], [3, 4]]))
        plan = build_reduction_plan(reduction)
        assert [stage.label for stage in plan.stages] == [
            str(s) for s in reduction.steps
        ]

    def test_already_reduced_has_no_stages(self):
        plan = build_reduction_plan(rref(Matrix([[1, 0], [0, 1]])))
        assert plan.stages == []
        assert plan.max_extent() >= 1.0

    def test_plan_holds_float_matrices_and_vectors(self):
        plan = build_reduction_plan(rref(exact_matrix([[2, 1], [4, 3]])))
        stage = plan.stages[0]
        assert isinstance(stage.cumulative, Matrix)
        assert isinstance(stage.columns[0], Vector)
        for entry in stage.cumulative.data[0] + stage.columns[0].data:
            assert isinstance(entry, float)

    def test_cumulative_product_is_exact_until_it_is_converted(self):
        matrix = exact_matrix([["1/3", "1/7"], ["1/11", "1/13"]])
        plan = build_reduction_plan(rref(matrix))
        exact_inverse = inverse(matrix).inverse
        assert plan.stages[-1].cumulative == _to_float_matrix(exact_inverse)
        assert plan.matrix_after(len(plan.stages) - 1) == identity(2)

    @pytest.mark.parametrize(
        "matrix",
        [Matrix([[0, 2], [sqrt(2), 0]]), Matrix([[sqrt(3), 1], [0, sqrt(2)]])],
        ids=["a root and a float step", "two different roots"],
    )
    def test_numbers_with_no_exact_product_fall_back_to_floats(self, matrix):
        reduction = rref(matrix)
        plan = build_reduction_plan(reduction)
        final = plan.columns_after(len(plan.stages) - 1)
        assert _close(
            final, [_to_float_vector(v) for v in reduction.result.col_vectors]
        )

    def test_complex_entries_raise_an_informative_error(self):
        reduction = rref(Matrix([[sqrt(-1), 1], [0, 1]]))
        with pytest.raises(TypeError, match="visualizations need real"):
            build_reduction_plan(reduction)
        with pytest.raises(TypeError, match="visualizations need real entries"):
            _to_float_matrix(reduction.original)

    def test_rejects_non_reduction(self):
        with pytest.raises(TypeError, match="Reduction"):
            build_reduction_plan(Matrix([[1, 2], [3, 4]]))


def _linear(t):
    return t


class TestFrameAt:
    def test_first_frame_shows_the_original(self):
        plan = build_reduction_plan(rref(Matrix([[1, 2], [3, 4]])))
        current = plan.frame_at(0, 10, _linear)
        assert _close(current.transform, plan.cumulative_after(-1))
        assert current.matrix == plan.matrix_after(-1)
        assert current.caption.startswith("Step 1/")
        assert not current.finished

    def test_last_frame_is_finished_and_shows_the_result(self):
        reduction = rref(Matrix([[1, 2], [3, 4]]))
        plan = build_reduction_plan(reduction)
        current = plan.frame_at(plan.total_frames(10) - 1, 10, _linear)
        assert current.finished
        assert _close(current.transform, plan.stages[-1].cumulative)
        assert current.matrix == plan.matrix_after(len(plan.stages) - 1)

    def test_rref_caption_mentions_standard_basis(self):
        plan = build_reduction_plan(rref(Matrix([[2, 1], [4, 3]])))
        caption = plan.frame_at(plan.total_frames(10) - 1, 10, _linear).caption
        assert caption.startswith("RREF reached")
        assert "standard basis" in caption

    def test_ref_caption_does_not_claim_standard_basis(self):
        plan = build_reduction_plan(ref(Matrix([[2, 1], [4, 3]])))
        caption = plan.frame_at(plan.total_frames(10) - 1, 10, _linear).caption
        assert caption.startswith("REF reached")
        assert "standard basis" not in caption

    def test_already_reduced_is_finished_from_the_start(self):
        plan = build_reduction_plan(rref(Matrix([[1, 0], [0, 1]])))
        current = plan.frame_at(0, 10, _linear)
        assert current.finished
        assert current.caption.startswith("No row operations needed")

    def test_total_frames_includes_a_pause_per_step(self):
        plan = build_reduction_plan(rref(Matrix([[1, 2], [3, 4]])))
        assert plan.total_frames(9) == len(plan.stages) * (9 + 3)


class TestTransformAt:
    def test_progress_zero_is_the_state_before_the_step(self):
        plan = build_reduction_plan(rref(Matrix([[1, 2, 3], [3, 4, 5]])))
        for index in range(len(plan.stages)):
            before = plan.cumulative_after(index - 1)
            assert _close(plan.transform_at(index, 0.0), before)

    def test_progress_one_is_the_state_after_the_step(self):
        plan = build_reduction_plan(rref(Matrix([[1, 2, 3], [3, 4, 5]])))
        for index, stage in enumerate(plan.stages):
            assert _close(plan.transform_at(index, 1.0), stage.cumulative)

    def test_max_extent_covers_every_stage(self):
        plan = build_reduction_plan(rref(Matrix([[1, 2, 3], [3, 4, 5]])))
        for index in range(-1, len(plan.stages)):
            for column in plan.columns_after(index):
                assert plan.max_extent() >= max(abs(x) for x in column)
