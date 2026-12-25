import matplotlib

matplotlib.use("Agg")

import pytest

from panchi import Vector, identity
from panchi.visualizations import Animator2D, Animator3D


@pytest.fixture(
    params=["matplotlib", pytest.param("manim", marks=pytest.mark.manim)],
)
def backend(request):
    if request.param == "manim":
        pytest.importorskip("manim")
    return request.param


@pytest.mark.parametrize(("animator_class", "dims"), [(Animator2D, 2), (Animator3D, 3)])
class TestEmptyVectorLists:
    """An empty list is rejected the same way by every backend."""

    def test_plot_vectors_rejects_empty_list(
        self, tmp_path, backend, animator_class, dims
    ):
        animator = animator_class(backend=backend, save_path=tmp_path)
        with pytest.raises(ValueError, match="plot_vectors requires at least one"):
            animator.plot_vectors([])
        assert list(tmp_path.iterdir()) == []

    def test_animate_transform_rejects_empty_list(
        self, tmp_path, backend, animator_class, dims
    ):
        animator = animator_class(backend=backend, save_path=tmp_path)
        with pytest.raises(ValueError, match="Leave vectors out"):
            animator.animate_transform(identity(dims), vectors=[])
        assert list(tmp_path.iterdir()) == []

    def test_animate_transform_defaults_to_standard_basis(
        self, tmp_path, animator_class, dims
    ):
        animator = animator_class(save_path=tmp_path)
        animator.animate_transform(identity(dims), vectors=None, frames=2)
        assert (tmp_path / "animate_transform.gif").exists()

    def test_plot_span_still_accepts_an_empty_overlay(
        self, tmp_path, animator_class, dims
    ):
        animator = animator_class(save_path=tmp_path)
        animator.plot_span([Vector([1] * dims)], vectors=[])
        assert (tmp_path / "plot_span.png").exists()
