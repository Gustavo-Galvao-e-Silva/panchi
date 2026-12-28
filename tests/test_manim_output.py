import base64

import pytest

from panchi import Matrix, Vector
from panchi.visualizations import Animator2D, Animator3D

# ==================== OUTPUT FORMAT VALIDATION ====================


class TestOutputFormatValidation:
    """output_format is checked before any backend is imported."""

    @pytest.mark.parametrize("cls", [Animator2D, Animator3D])
    def test_rejected_with_matplotlib(self, cls):
        with pytest.raises(ValueError, match="only applies to the manim backend"):
            cls(backend="matplotlib", output_format="gif")

    @pytest.mark.parametrize("cls", [Animator2D, Animator3D])
    def test_unknown_format_rejected(self, cls):
        with pytest.raises(ValueError, match="Choose 'mp4' or 'gif'"):
            cls(backend="manim", output_format="webm")

    def test_unknown_backend_still_reported(self):
        with pytest.raises(ValueError, match="Unknown backend"):
            Animator2D(backend="plotly", output_format="gif")


class TestThemeValidation:
    """theme is checked before any backend is imported."""

    @pytest.mark.parametrize("cls", [Animator2D, Animator3D])
    def test_rejected_with_matplotlib(self, cls):
        with pytest.raises(ValueError, match="only applies to the manim backend"):
            cls(backend="matplotlib", theme="light")

    @pytest.mark.parametrize("cls", [Animator2D, Animator3D])
    def test_unknown_theme_rejected(self, cls):
        with pytest.raises(ValueError, match="Choose 'dark' or 'light'"):
            cls(backend="manim", theme="sepia")


# ==================== INLINE NOTEBOOK OUTPUT ====================

_TINY_GIF = base64.b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")


class TestManimOutput:
    """_ManimOutput embeds the rendered file for Jupyter."""

    @pytest.fixture(autouse=True)
    def _manim(self):
        pytest.importorskip("manim")

    def _output(self, path):
        from panchi.visualizations.backends.manim_base import _ManimOutput

        return _ManimOutput(path)

    def test_gif_embeds_as_image(self, tmp_path):
        path = tmp_path / "clip.gif"
        path.write_bytes(_TINY_GIF)
        html = self._output(path)._repr_html_()
        assert html.startswith('<img src="data:image/gif;base64,')
        assert base64.b64encode(_TINY_GIF).decode("ascii") in html

    def test_mp4_embeds_as_looping_video(self, tmp_path):
        path = tmp_path / "clip.mp4"
        path.write_bytes(b"not really a video")
        html = self._output(path)._repr_html_()
        assert html.startswith("<video autoplay loop muted controls playsinline")
        assert 'src="data:video/mp4;base64,' in html

    def test_repr_and_path(self, tmp_path):
        path = tmp_path / "clip.gif"
        output = self._output(path)
        assert output.path == path
        assert repr(output) == f"ManimOutput('{path}')"


# ==================== ADDITION LABELS ====================


class _SceneLayout:
    """Lays 2D scenes out without rendering them."""

    @pytest.fixture(autouse=True)
    def _manim(self, tmp_path):
        manim = pytest.importorskip("manim")
        with manim.tempconfig({"media_dir": str(tmp_path)}):
            yield

    def _lay_out(self, monkeypatch, method, *args, theme="dark", **kwargs):
        """Return the scene and every mobject it played, in order."""
        from panchi.visualizations.backends.manim_2d import (
            _FunctionScene,
            _ManimBackend2D,
        )

        played = []
        scenes = []

        def lay_out(backend, name, builder):
            scene = _FunctionScene(builder, backend.theme)

            def play(*animations, **kwargs):
                for animation in animations:
                    animation.begin()
                    animation.finish()
                    scene.add(animation.mobject)
                    played.append(animation.mobject)

            monkeypatch.setattr(scene, "play", play)
            monkeypatch.setattr(scene, "wait", lambda *args, **kwargs: None)
            scene.construct()
            scenes.append(scene)

        monkeypatch.setattr(_ManimBackend2D, "_render", lay_out)
        animator = Animator2D(backend="manim", theme=theme)
        getattr(animator, method)(*args, **kwargs)
        return scenes[0], played


@pytest.mark.manim
class TestAdditionLabels(_SceneLayout):
    """The labels of a 2D addition stay readable."""

    def _labels(self, monkeypatch, v1, v2):
        from manim import MathTex

        _, played = self._lay_out(
            monkeypatch, "animate_addition", Vector(v1), Vector(v2)
        )
        return {mob.tex_string: mob for mob in played if isinstance(mob, MathTex)}

    @pytest.mark.parametrize(
        ("v1", "v2"),
        [
            ([3, 1], [1, 3]),
            ([-3, 2], [1, 3]),
            ([3, -4], [0, 2]),
            ([4, -1], [0, 1]),
            ([-1, -1], [3, 0]),
        ],
    )
    def test_sum_label_does_not_overlap_moved_v2(self, monkeypatch, v1, v2):
        labels = self._labels(monkeypatch, v1, v2)
        moved, total = labels["v_2"], labels["v_1 + v_2"]
        apart_x = abs(moved.get_x() - total.get_x()) >= (moved.width + total.width) / 2
        apart_y = (
            abs(moved.get_y() - total.get_y()) >= (moved.height + total.height) / 2
        )
        assert apart_x or apart_y

    @pytest.mark.parametrize(
        ("v1", "v2"),
        [([1, 1], [2, 2]), ([2, 1], [-2, -1]), ([2, 1], [0, 0]), ([0, 0], [1, 2])],
    )
    def test_degenerate_additions_are_labelled(self, monkeypatch, v1, v2):
        assert "v_1 + v_2" in self._labels(monkeypatch, v1, v2)


# ==================== TRANSFORM SCENES ====================


@pytest.mark.manim
class TestTransformScene(_SceneLayout):
    """The 2D transform ends on the image of the plane and stays in frame."""

    def _final_labels(self, played, count):
        from manim import MathTex

        labels = [mob for mob in played if isinstance(mob, MathTex)]
        return labels[-count:]

    def test_labels_end_on_image_coordinates(self, monkeypatch):
        _, played = self._lay_out(
            monkeypatch,
            "animate_transform",
            Matrix([[1, 0], [0, 2]]),
            vectors=[Vector([1, 3]), Vector([3, 1])],
        )
        labels = self._final_labels(played, 2)
        assert [label.tex_string for label in labels] == ["[1, 6]", "[3, 2]"]
        for label in labels:
            assert abs(label.get_x()) + label.width / 2 <= 64 / 9
            assert abs(label.get_y()) + label.height / 2 <= 4

    @pytest.mark.parametrize("entries", [[[1, 0], [0, 0]], [[0, 0], [0, 0]]])
    def test_singular_matrices(self, monkeypatch, entries):
        _, played = self._lay_out(monkeypatch, "animate_transform", Matrix(entries))
        assert self._final_labels(played, 1)[0].tex_string == "[0, 0]"

    def test_theme_sets_the_background(self, monkeypatch):
        from panchi.visualizations.backends.manim_base import THEMES

        for theme in ("dark", "light"):
            scene, _ = self._lay_out(
                monkeypatch, "animate_transform", Matrix([[1, 1], [0, 1]]), theme=theme
            )
            assert scene.camera.background_color == THEMES[theme].background


@pytest.mark.manim
class TestTransformGeometry:
    """The path from the identity to the matrix, and the grid that covers it."""

    @pytest.fixture(autouse=True)
    def _manim(self):
        pytest.importorskip("manim")

    @pytest.mark.parametrize(
        "entries",
        [[[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[1, 1], [0, 1]], [[2, 0], [0, 3]]],
    )
    def test_path_runs_from_identity_to_matrix(self, entries):
        from panchi.visualizations.backends.manim_2d import _matrix_at

        for t, expected in ((0, [[1, 0], [0, 1]]), (1, entries)):
            for row, expected_row in zip(_matrix_at(entries, t), expected, strict=True):
                assert row == pytest.approx(expected_row)

    @pytest.mark.parametrize("entries", [[[0, -1], [1, 0]], [[-1, 0], [0, -1]]])
    def test_rotation_keeps_lengths(self, entries):
        from panchi.visualizations.backends.manim_2d import _matrix_at

        halfway = _matrix_at(entries, 0.5)
        assert halfway[0][0] ** 2 + halfway[1][0] ** 2 == pytest.approx(1)

    def test_grid_covers_the_frame_after_a_shear(self):
        from panchi.visualizations.backends.manim_2d import _covering_extent

        assert _covering_extent([[1, 1], [0, 1]], 6, 3) >= 9

    def test_grid_extent_is_capped(self):
        from panchi.visualizations.backends.manim_2d import _covering_extent

        assert _covering_extent([[0.001, 0], [0, 1]], 6, 3) == 40


# ==================== REAL RENDERS ====================


@pytest.mark.manim
class TestManimRender:
    """Low-quality renders in each format return the saved file."""

    @pytest.fixture(autouse=True)
    def _manim(self):
        pytest.importorskip("manim")

    @pytest.mark.parametrize("fmt", ["gif", "mp4"])
    def test_2d_animation_saves_requested_format(self, tmp_path, fmt):
        animator = Animator2D(
            backend="manim", save_path=tmp_path, quality="low", output_format=fmt
        )
        output = animator.animate_scaling(Vector([1, 2]), 2, name="scale")
        assert output.path == tmp_path / f"scale.{fmt}"
        assert output.path.exists()

    def test_3d_plot_returns_output(self, tmp_path):
        animator = Animator3D(
            backend="manim", save_path=tmp_path, quality="low", output_format="gif"
        )
        output = animator.plot_vectors([Vector([1, 0, 1])], name="vec")
        assert output.path.suffix == ".gif"
        assert output.path.exists()

    def test_formats_do_not_leak_between_animators(self, tmp_path):
        Animator2D(
            backend="manim", save_path=tmp_path, quality="low", output_format="gif"
        ).animate_scaling(Vector([1, 2]), 2, name="first")
        second = Animator2D(
            backend="manim", save_path=tmp_path, quality="low"
        ).animate_transform(Matrix([[0, -1], [1, 0]]), name="second")
        assert second.path.suffix == ".mp4"

    def test_transform_without_matrix_or_labels(self, tmp_path):
        output = Animator2D(
            backend="manim", save_path=tmp_path, quality="low"
        ).animate_transform(
            Matrix([[1, -2], [1, 3]]),
            vectors=[Vector([1, 0]), Vector([1, 1])],
            name="bare",
            show_matrix=False,
            show_labels=False,
        )
        assert output.path.exists()

    def test_3d_transform_without_matrix(self, tmp_path):
        output = Animator3D(
            backend="manim", save_path=tmp_path, quality="low"
        ).animate_transform(
            Matrix([[1, 0, 0], [0, 0, -1], [0, 1, 0]]), show_matrix=False
        )
        assert output.path.exists()

    def test_plot_span_overlay_2d(self, tmp_path):
        y, p = Vector([3, 4]), Vector([3, 0])
        output = Animator2D(
            backend="manim", save_path=tmp_path, quality="low"
        ).plot_span(
            [Vector([1, 0])],
            vectors=[y, p],
            vector_labels=["y", "p"],
            gaps=[(y, p)],
            name="overlay_2d",
        )
        assert output.path.exists()

    def test_plot_span_overlay_3d_edge_view(self, tmp_path):
        y, p = Vector([3, 4, 5]), Vector([3, 4, 0])
        output = Animator3D(
            backend="manim", save_path=tmp_path, quality="low"
        ).plot_span(
            [Vector([1, 0, 0]), Vector([0, 1, 0])],
            vectors=[y, p],
            vector_labels=["y", "p"],
            gaps=[(y, p)],
            view="edge",
            name="overlay_3d",
        )
        assert output.path.exists()

    def test_only_final_files_remain(self, tmp_path):
        Animator2D(
            backend="manim", save_path=tmp_path, quality="low", output_format="gif"
        ).animate_scaling(Vector([1, 2]), 2, name="clean")
        assert sorted(p.name for p in tmp_path.iterdir()) == ["clean.gif"]
