import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from panchi import Vector, identity
from panchi.algorithms import rref
from panchi.visualizations import Animator2D, Animator3D

ANIMATORS = [(Animator2D, 2), (Animator3D, 3)]


def _draw_everything(animator, dims, **kwargs):
    ones = Vector([1] * dims)
    animator.plot_vectors([ones], **kwargs)
    animator.plot_span([ones], **kwargs)
    animator.animate_addition(ones, ones, frames=2, **kwargs)
    animator.animate_scaling(ones, 2, frames=2, **kwargs)
    animator.animate_transform(identity(dims), frames=2, **kwargs)
    animator.animate_reduction(rref(2 * identity(dims)), frames=2, **kwargs)


@pytest.fixture(autouse=True)
def _user_figure():
    """A figure the user already has open, which panchi must leave alone."""
    plt.close("all")
    figure = plt.figure()
    yield figure
    plt.close("all")


@pytest.mark.parametrize(("animator_class", "dims"), ANIMATORS)
class TestFiguresAreClosed:
    """No method leaves its figure open once there is nothing left to show."""

    @pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
    def test_without_save_path(self, animator_class, dims, _user_figure):
        _draw_everything(animator_class(), dims)
        assert plt.get_fignums() == [_user_figure.number]

    def test_after_an_error(self, tmp_path, animator_class, dims, _user_figure):
        animator = animator_class(save_path=tmp_path)
        with pytest.raises(ValueError, match="not-a-color"):
            animator.plot_vectors([Vector([1] * dims)], colors=["not-a-color"])
        with pytest.raises(ValueError, match="not-a-color"):
            animator.animate_addition(
                Vector([1] * dims), Vector([2] * dims), colors=["not-a-color"]
            )
        assert plt.get_fignums() == [_user_figure.number]

    def test_interactive_window_stays_open(
        self, monkeypatch, animator_class, dims, _user_figure
    ):
        monkeypatch.setattr(plt, "get_backend", lambda: "macosx")
        monkeypatch.setattr(plt, "show", lambda: None)
        animator_class().plot_vectors([Vector([1] * dims)])
        assert len(plt.get_fignums()) == 2


@pytest.mark.parametrize(("animator_class", "dims"), ANIMATORS)
class TestSavePaths:
    """Output names and folders."""

    @pytest.mark.parametrize(
        ("name", "expected"),
        [("pic", "pic.png"), ("pic.png", "pic.png"), ("v1.5", "v1.5.png")],
    )
    def test_extension_is_not_doubled(
        self, tmp_path, animator_class, dims, name, expected
    ):
        animator = animator_class(save_path=tmp_path)
        animator.plot_vectors([Vector([1] * dims)], name=name)
        assert [path.name for path in tmp_path.iterdir()] == [expected]

    def test_gif_extension_is_not_doubled(self, tmp_path, animator_class, dims):
        animator = animator_class(save_path=tmp_path)
        animator.animate_scaling(Vector([1] * dims), 2, frames=2, name="clip.gif")
        assert [path.name for path in tmp_path.iterdir()] == ["clip.gif"]

    def test_save_path_that_is_a_file(self, tmp_path, animator_class, dims):
        existing = tmp_path / "notes.txt"
        existing.write_text("keep me")
        with pytest.raises(ValueError, match="save_path must be a directory"):
            animator_class(save_path=existing)
        assert existing.read_text() == "keep me"
