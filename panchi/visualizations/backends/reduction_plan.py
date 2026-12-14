"""Backend-agnostic data prepared from a ``Reduction`` for animation.

A row operation acts on the columns of a matrix as a linear map: if ``E`` is
the elementary matrix of one step, the columns of the matrix after the step
are ``E`` applied to the columns before it. So a reduction of an ``m x n``
matrix is a sequence of linear maps on R^m acting on ``n`` column vectors.

This module multiplies those maps in the reduction's own number type, so exact
input stays exact, and converts to floats at the end. The drawing backends
receive float ``Matrix`` and ``Vector`` objects and never need to know about
row operations or fractions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from panchi.algorithms.results import Reduction
from panchi.primitives.factories import identity, vector_column_matrix
from panchi.primitives.matrix import Matrix
from panchi.primitives.vector import Vector
from panchi.visualizations.backends.geometry import _to_float_matrix, _to_float_vector


@dataclass(frozen=True)
class ReductionStage:
    """One row operation, ready to draw.

    Attributes
    ----------
    label : str
        The operation in standard notation, e.g. ``R1 -> R1 + (-3) * R0``.
    step_matrix : Matrix
        The elementary matrix E of this single operation.
    cumulative : Matrix
        The product of every elementary matrix up to and including this one.
    columns : list[Vector]
        The columns of the matrix after this operation.
    """

    label: str
    step_matrix: Matrix
    cumulative: Matrix
    columns: list[Vector]


@dataclass(frozen=True)
class ReductionFrame:
    """What to draw on one frame of a reduction animation.

    Attributes
    ----------
    transform : Matrix
        The total transformation applied to the space on this frame.
    matrix : Matrix
        The matrix to show on screen.
    caption : str
        The text describing the current step.
    finished : bool
        True once the last row operation has completed.
    """

    transform: Matrix
    matrix: Matrix
    caption: str
    finished: bool


@dataclass(frozen=True)
class ReductionPlan:
    """Everything a backend needs to animate a reduction.

    Attributes
    ----------
    dims : int
        Number of rows of the matrix, so columns live in R^dims.
    start_columns : list[Vector]
        The columns of the original matrix.
    stages : list[ReductionStage]
        One stage per row operation, in order. Empty if the matrix was
        already in the requested form.
    pivot_columns : list[int]
        Column indices (0-based) that contain a pivot.
    rank : int
        The rank of the original matrix.
    form : str
        ``"REF"`` or ``"RREF"``.
    """

    dims: int
    start_columns: list[Vector]
    stages: list[ReductionStage]
    pivot_columns: list[int]
    rank: int
    form: str

    def columns_after(self, stage_index: int) -> list[Vector]:
        """Columns after ``stage_index`` operations; ``-1`` is the original."""
        if stage_index < 0:
            return self.start_columns
        return self.stages[stage_index].columns

    def cumulative_after(self, stage_index: int) -> Matrix:
        """Product of the first ``stage_index + 1`` elementary matrices."""
        if stage_index < 0:
            return identity(self.dims)
        return self.stages[stage_index].cumulative

    def matrix_after(self, stage_index: int) -> Matrix:
        """The matrix after ``stage_index`` operations."""
        return vector_column_matrix(self.columns_after(stage_index))

    def transform_at(self, stage_index: int, progress: float) -> Matrix:
        """The total transformation part-way through one row operation.

        Blends the identity into this step's elementary matrix E with
        ``(1 - progress) * I + progress * E`` and applies it on top of every
        earlier step. ``progress`` 0 gives the state before the step and 1
        the state after it.
        """
        step = self.stages[stage_index].step_matrix
        blended = (1 - progress) * identity(self.dims) + progress * step
        return blended @ self.cumulative_after(stage_index - 1)

    def frames_per_stage(self, frames: int) -> int:
        """Frames for one row operation plus the pause that follows it."""
        return frames + max(1, frames // 3)

    def total_frames(self, frames: int) -> int:
        """Number of frames in the whole animation."""
        return max(len(self.stages), 1) * self.frames_per_stage(frames)

    def final_caption(self) -> str:
        """The caption shown once the reduction is complete."""
        if self.form == "RREF":
            return (
                f"RREF reached (rank {self.rank}): pivot columns are now "
                f"standard basis vectors"
            )
        return f"REF reached (rank {self.rank}): every pivot has only zeros below it"

    def frame_at(
        self,
        frame: int,
        frames: int,
        ease: Callable[[float], float],
    ) -> ReductionFrame:
        """Describe frame number ``frame`` of the animation.

        Parameters
        ----------
        frame : int
            The frame index, from 0 to ``total_frames(frames) - 1``.
        frames : int
            Frames used to animate each row operation.
        ease : Callable[[float], float]
            Maps linear progress in [0, 1] to eased progress.
        """
        if not self.stages:
            return ReductionFrame(
                transform=self.cumulative_after(-1),
                matrix=self.matrix_after(-1),
                caption=f"No row operations needed: already in {self.form}",
                finished=True,
            )

        stage_count = len(self.stages)
        per_stage = self.frames_per_stage(frames)
        stage_index = min(frame // per_stage, stage_count - 1)
        local = frame - stage_index * per_stage
        progress = ease(min(local / (frames - 1), 1.0))
        step_done = local >= frames - 1
        finished = step_done and stage_index == stage_count - 1

        if finished:
            caption = self.final_caption()
        else:
            label = self.stages[stage_index].label
            caption = f"Step {stage_index + 1}/{stage_count}: {label}"

        return ReductionFrame(
            transform=self.transform_at(stage_index, progress),
            matrix=self.matrix_after(stage_index if step_done else stage_index - 1),
            caption=caption,
            finished=finished,
        )

    def max_extent(self) -> float:
        """Largest absolute coordinate any column reaches during the reduction."""
        values = [1.0]
        for stage_index in range(-1, len(self.stages)):
            for column in self.columns_after(stage_index):
                values.extend(abs(x) for x in column)
        return max(values)


def _cumulative_products(matrices: list[Matrix]) -> list[Matrix]:
    """Return [E1, E2 @ E1, E3 @ E2 @ E1, ...] for matrices E1, E2, E3, ..."""
    products: list[Matrix] = []
    for matrix in matrices:
        products.append(matrix @ products[-1] if products else matrix)
    return products


def build_reduction_plan(reduction: Reduction) -> ReductionPlan:
    """Convert a ``Reduction`` into a ``ReductionPlan`` of float matrices.

    Parameters
    ----------
    reduction : Reduction
        The result of ``ref`` or ``rref``.

    Returns
    -------
    ReductionPlan
        The original columns plus one stage per row operation.

    Raises
    ------
    TypeError
        If ``reduction`` is not a ``Reduction``, or holds non-real entries.
    """
    if not isinstance(reduction, Reduction):
        raise TypeError(
            f"animate_reduction expects a Reduction (the result of ref or rref). "
            f"Got {type(reduction).__name__}."
        )

    original = reduction.original
    n = original.rows

    columns = original.col_vectors
    elementary_matrices = [step.elementary_matrix(n) for step in reduction.steps]

    try:
        products = _cumulative_products(elementary_matrices)
        stage_columns = [[E @ column for column in columns] for E in products]
    except (TypeError, ValueError):
        # A QuadraticNumber can't be combined with a float or with another root,
        # so these reductions have no exact product and use floats throughout.
        products = _cumulative_products(
            [_to_float_matrix(E) for E in elementary_matrices]
        )
        columns = [_to_float_vector(column) for column in columns]
        stage_columns = [[E @ column for column in columns] for E in products]

    stages = [
        ReductionStage(
            label=str(step),
            step_matrix=_to_float_matrix(elementary_matrices[k]),
            cumulative=_to_float_matrix(products[k]),
            columns=[_to_float_vector(column) for column in stage_columns[k]],
        )
        for k, step in enumerate(reduction.steps)
    ]

    return ReductionPlan(
        dims=n,
        start_columns=[_to_float_vector(column) for column in columns],
        stages=stages,
        pivot_columns=[column for _, column in reduction.pivots],
        rank=reduction.rank,
        form=reduction.form,
    )
