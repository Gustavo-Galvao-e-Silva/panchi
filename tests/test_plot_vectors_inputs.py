"""Tests for how plot_vectors handles colors, labels and vector counts."""

import matplotlib.pyplot as plt
import pytest

from panchi import Vector
from panchi.visualizations import Animator2D, Animator3D
from panchi.visualizations.backends.matplotlib_base import _MatplotlibBackendBase

SEVEN_2D = [Vector([i + 1, i + 2]) for i in range(7)]
SEVEN_3D = [Vector([i + 1, i + 2, i + 3]) for i in range(7)]

DIMENSIONS = [
    (Animator2D, SEVEN_2D),
    (Animator3D, SEVEN_3D),
]


@pytest.fixture
def figure(monkeypatch):
    """Capture the finished figure instead of showing or saving it."""
    captured = {}

    def capture(self, fig, name):
        captured["fig"] = fig

    monkeypatch.setattr(_MatplotlibBackendBase, "_finalize_figure", capture)
    yield captured
    plt.close("all")


@pytest.mark.parametrize(("animator_class", "vectors"), DIMENSIONS)
def test_draws_every_vector(figure, animator_class, vectors):
    animator_class().plot_vectors(vectors)
    ax = figure["fig"].axes[0]
    arrows = len(ax.patches) + len(ax.collections)
    assert arrows == len(vectors)


@pytest.mark.parametrize(("animator_class", "vectors"), DIMENSIONS)
def test_cycles_colors_shorter_than_vectors(monkeypatch, animator_class, vectors):
    animator = animator_class()
    sent = {}

    def record(self, vecs, colors, labels, grid, name):
        sent["colors"] = colors

    monkeypatch.setattr(type(animator._backend), "plot_vectors", record)
    animator.plot_vectors(vectors[:3], colors=["red"])
    assert sent["colors"] == ["red", "red", "red"]


@pytest.mark.parametrize(("animator_class", "vectors"), DIMENSIONS)
def test_labels_must_match_vectors(animator_class, vectors):
    with pytest.raises(ValueError, match="got 1 labels for 2 vectors"):
        animator_class().plot_vectors(vectors[:2], labels=["only one"])
