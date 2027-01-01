from __future__ import annotations

from typing import Any

import manim
from manim import (
    DEGREES,
    Arrow3D,
    Create,
    DashedLine,
    Dot3D,
    FadeIn,
    FadeOut,
    Line,
    Line3D,
    MathTex,
    Polygon,
    ThreeDAxes,
    ThreeDScene,
    Transform,
    VGroup,
    Write,
)

from panchi.algorithms.matrix_operations import rank
from panchi.algorithms.vector_space_operations import basis as compute_basis
from panchi.primitives.matrix import Matrix
from panchi.primitives.vector import Vector
from panchi.primitives.vector_space import VectorSpace
from panchi.utils.latex import scalar_to_latex
from panchi.visualizations.backends.geometry import (
    CUBE_EDGES,
    CUBE_VERTS,
    apply_3x3,
    coordinates,
    plane_in_cube,
)
from panchi.visualizations.backends.manim_base import (
    _EPSILON,
    _axis_range,
    _BuilderSceneMixin,
    _ManimBackendBase,
    _ManimOutput,
    _resolve_colors,
    _resolve_n_colors,
    _SpanOverlay,
    _Theme,
)

CAMERA_PHI = 70 * DEGREES
CAMERA_THETA = -50 * DEGREES
CAMERA_DRIFT = -0.04
ARROW_THICKNESS = 0.035
# Equal lengths keep right angles looking right from any camera angle.
EQUAL_AXIS_LENGTH = 7


def _arrow3d(start: Any, end: Any, color: str) -> Arrow3D:
    """A 3D arrow thick enough to read against the grid."""
    return Arrow3D(
        start,
        end,
        color=color,
        thickness=ARROW_THICKNESS,
        base_radius=0.11,
        height=0.32,
    )


class _VectorScene3D(ThreeDScene):
    """Base 3D scene with a tilted camera and a vector-drawing helper."""

    theme: _Theme

    def setup_axes(
        self,
        x_range: tuple[int, int],
        y_range: tuple[int, int],
        z_range: tuple[int, int],
        view: tuple[float, ...] | None = None,
        grid: bool = True,
    ) -> None:
        self.axes = ThreeDAxes(
            x_range=[*x_range, 1],
            y_range=[*y_range, 1],
            z_range=[*z_range, 1],
            x_length=EQUAL_AXIS_LENGTH,
            y_length=EQUAL_AXIS_LENGTH,
            z_length=EQUAL_AXIS_LENGTH,
            axis_config={
                "color": self.theme.axis,
                "stroke_width": 2,
                "include_tip": True,
            },
        )

        if view is None:
            self.set_camera_orientation(phi=CAMERA_PHI, theta=CAMERA_THETA)
        else:
            elevation, azimuth, *roll = view
            self.set_camera_orientation(
                phi=(90 - elevation) * DEGREES,
                theta=azimuth * DEGREES,
                gamma=(roll[0] if roll else 0) * DEGREES,
            )
        if grid:
            floor = VGroup()
            (x_min, x_max), (y_min, y_max) = x_range, y_range
            for x in range(x_min, x_max + 1):
                floor.add(Line(self.axes.c2p(x, y_min, 0), self.axes.c2p(x, y_max, 0)))
            for y in range(y_min, y_max + 1):
                floor.add(Line(self.axes.c2p(x_min, y, 0), self.axes.c2p(x_max, y, 0)))
            floor.set_stroke(self.theme.grid, width=1.5, opacity=0.6)
            self.play(FadeIn(floor), run_time=0.5)
        self.play(Create(self.axes))
        if view is None:
            self.begin_ambient_camera_rotation(rate=CAMERA_DRIFT)

        # Labels sit just past each axis tip and face the camera (fixed
        # orientation), so they stay legible and anchored to their own axis
        # instead of lying flat in the world plane.
        ends = ((x_range[1], 0, 0), (0, y_range[1], 0), (0, 0, z_range[1]))
        for name, end in zip(("x", "y", "z"), ends, strict=False):
            label = MathTex(name, color=self.theme.text).scale(0.8)
            label.move_to(self.axes.c2p(*end) * 1.08)
            self.add_fixed_orientation_mobjects(label)
        self.wait(0.3)

    def add_vector(
        self,
        coords,
        color,
        label: str | None = None,
        *,
        start=(0, 0, 0),
        opacity: float = 1.0,
        run_time: float = 0.8,
        wait: float = 0.0,
    ) -> tuple[Arrow3D, MathTex | None]:
        """Draw a 3D arrow (optionally from a non-origin ``start``) with a label.

        The label is a fixed-orientation mobject: it sits just past the arrow
        tip in space but always faces the camera, so it stays legible under the
        tilted 3D view instead of lying flat in the world plane.
        """
        tip = self.axes.c2p(*coords)
        arrow = _arrow3d(self.axes.c2p(*start), tip, color)
        if opacity != 1.0:
            arrow.set_opacity(opacity)
        self.play(Create(arrow), run_time=run_time)

        label_mob = None
        if label is not None:
            label_mob = MathTex(label, color=color).scale(0.9)
            label_mob.move_to(tip * 1.15)
            if opacity != 1.0:
                label_mob.set_opacity(opacity)
            self.add_fixed_orientation_mobjects(label_mob)
            self.play(FadeIn(label_mob), run_time=0.3)

        if wait:
            self.wait(wait)
        return arrow, label_mob


class _FunctionScene3D(_BuilderSceneMixin, _VectorScene3D):
    """A 3D scene whose ``construct`` delegates to a supplied builder callable."""


class _ManimBackend3D(_ManimBackendBase):
    """Manim-based 3D visualization backend."""

    _function_scene_cls = _FunctionScene3D

    def plot_vectors(
        self,
        vectors: list[Vector],
        colors: list[str] | None,
        labels: list[str] | None,
        grid: bool,
        name: str,
    ) -> _ManimOutput:
        color_list = colors or list(self.theme.palette[: len(vectors)])
        label_list = labels or [f"v_{{{i + 1}}}" for i in range(len(vectors))]

        def build(scene: _VectorScene3D) -> None:
            range_val = _axis_range(c for v in vectors for c in (v[0], v[1], v[2]))
            axis_range = (-range_val, range_val)
            scene.setup_axes(axis_range, axis_range, axis_range, grid=grid)

            for vec, color, label in zip(vectors, color_list, label_list, strict=False):
                scene.add_vector((vec[0], vec[1], vec[2]), color, label)

            scene.wait(1.5)

        return self._render(name, build)

    def animate_addition(
        self,
        v1: Vector,
        v2: Vector,
        frames: int,
        interval: int,
        name: str,
        colors: list[str] | None = None,
    ) -> _ManimOutput:
        color_v1, color_v2, color_result = _resolve_colors(
            colors, self.theme.palette[:3]
        )

        v1c = (v1[0], v1[1], v1[2])
        v2c = (v2[0], v2[1], v2[2])
        result = (v1[0] + v2[0], v1[1] + v2[1], v1[2] + v2[2])

        def build(scene: _VectorScene3D) -> None:
            range_val = _axis_range((*v1c, *v2c, *result))
            axis_range = (-range_val, range_val)
            scene.setup_axes(axis_range, axis_range, axis_range)

            scene.add_vector(v1c, color_v1, r"v_1", run_time=1, wait=0.4)
            scene.add_vector(v2c, color_v2, r"v_2", opacity=0.35, run_time=1, wait=0.4)
            scene.add_vector(result, color_v2, start=v1c, run_time=1.2, wait=0.4)

            parallelogram = Polygon(
                scene.axes.c2p(0, 0, 0),
                scene.axes.c2p(*v1c),
                scene.axes.c2p(*result),
                scene.axes.c2p(*v2c),
                color=scene.theme.region,
                fill_opacity=0.25,
                stroke_width=0,
            )
            scene.play(FadeIn(parallelogram), run_time=1)
            scene.wait(0.3)

            scene.add_vector(result, color_result, r"v_1 + v_2", run_time=1.5, wait=2)

        return self._render(name, build)

    def animate_scaling(
        self,
        vector: Vector,
        scale_factor: float,
        frames: int,
        interval: int,
        name: str,
        colors: list[str] | None = None,
    ) -> _ManimOutput:
        color_start, color_end = _resolve_colors(colors, self.theme.palette[:2])
        factor = float(scale_factor)

        v_coords = (vector[0], vector[1], vector[2])
        scaled_coords = (
            vector[0] * factor,
            vector[1] * factor,
            vector[2] * factor,
        )

        def build(scene: _VectorScene3D) -> None:
            range_val = _axis_range((*v_coords, *scaled_coords))
            axis_range = (-range_val, range_val)
            scene.setup_axes(axis_range, axis_range, axis_range)

            arrow, label = scene.add_vector(
                v_coords, color_start, r"v", run_time=1, wait=0.5
            )

            scaled_arrow = _arrow3d(
                scene.axes.c2p(0, 0, 0), scene.axes.c2p(*scaled_coords), color_end
            )
            scaled_label = MathTex(
                f"{scalar_to_latex(scale_factor)} \\cdot v", color=color_end
            ).scale(0.9)
            scaled_label.move_to(scene.axes.c2p(*scaled_coords) * 1.15)

            if label is not None:
                scene.play(FadeOut(label), run_time=0.3)
            scene.play(Transform(arrow, scaled_arrow), run_time=2)
            scene.add_fixed_orientation_mobjects(scaled_label)
            scene.play(FadeIn(scaled_label), run_time=0.3)
            scene.wait(1.5)

        return self._render(name, build)

    def animate_transform(
        self,
        matrix: Matrix,
        vectors: list[Vector] | None = None,
        frames: int = 60,
        interval: int = 30,
        name: str = "animate_transform",
        colors: list[str] | None = None,
        show_matrix: bool = True,
        show_labels: bool = True,
    ) -> _ManimOutput:
        vecs = (
            [(float(v[0]), float(v[1]), float(v[2])) for v in vectors]
            if vectors
            else [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
        )
        vec_colors = _resolve_n_colors(colors, len(vecs), self.theme.palette[:3])
        target = [[float(matrix[i][j]) for j in range(3)] for i in range(3)]

        def build(scene: _VectorScene3D) -> None:
            image = [apply_3x3(target, v) for v in vecs] + list(vecs)
            coords = [c for corner in image for c in corner]
            range_val = max(_axis_range(coords) if coords else 2, 2)
            axis_range = (-range_val, range_val)
            scene.setup_axes(axis_range, axis_range, axis_range)

            matrix_tex = MathTex(
                r"\begin{bmatrix}"
                + r"\\".join(
                    " & ".join(f"{target[i][j]:.2g}" for j in range(3))
                    for i in range(3)
                )
                + r"\end{bmatrix}",
                color=scene.theme.matrix,
            ).scale(0.7)
            matrix_tex.to_corner(manim.UR, buff=0.4)
            if show_matrix:
                scene.add_fixed_in_frame_mobjects(matrix_tex)
                scene.play(Write(matrix_tex), run_time=0.6)

            arrows = [
                _arrow3d(scene.axes.c2p(0, 0, 0), scene.axes.c2p(*v), color)
                for v, color in zip(vecs, vec_colors, strict=False)
            ]
            scene.play(*[Create(a) for a in arrows], run_time=1.2)
            scene.wait(0.4)

            arrow_targets = [
                _arrow3d(
                    scene.axes.c2p(0, 0, 0),
                    scene.axes.c2p(*apply_3x3(target, v)),
                    color,
                )
                for v, color in zip(vecs, vec_colors, strict=False)
            ]
            scene.play(
                *[
                    Transform(a, at)
                    for a, at in zip(arrows, arrow_targets, strict=False)
                ],
                run_time=3,
            )
            scene.wait(2)

        return self._render(name, build)

    def plot_span(
        self,
        spaces: list[VectorSpace],
        colors: list[str] | None,
        labels: list[str] | None,
        grid: bool,
        name: str,
        span_color: str | None = None,
        overlay: _SpanOverlay | None = None,
        view: tuple[float, ...] | None = None,
    ) -> _ManimOutput:
        overlay = overlay or _SpanOverlay()
        per_space = [(compute_basis(s), rank(s)) for s in spaces]
        plotted = [v for basis, _ in per_space for v in basis] + overlay.points()
        single = len(per_space) == 1

        if single:
            basis0 = per_space[0][0]
            fill_colors = [span_color or self.theme.palette[0]]
            arrow_color_sets = [colors or list(self.theme.palette[: len(basis0)])]
            arrow_label_sets = [
                labels or [f"b_{{{i + 1}}}" for i in range(len(basis0))]
            ]
        else:
            fill_colors = _resolve_n_colors(colors, len(per_space), self.theme.palette)
            arrow_color_sets = [
                [fill_colors[i]] * len(basis) for i, (basis, _) in enumerate(per_space)
            ]
            arrow_label_sets = [
                [labels[i] if labels and i < len(labels) else f"span_{{{i + 1}}}"]
                + [None] * (len(basis) - 1)
                for i, (basis, _) in enumerate(per_space)
            ]

        def build(scene: _VectorScene3D) -> None:
            if plotted:
                range_val = _axis_range(c for v in plotted for c in (v[0], v[1], v[2]))
            else:
                range_val = 3
            axis_range = (-range_val, range_val)
            scene.setup_axes(axis_range, axis_range, axis_range, view, grid)

            for idx, (basis, dim) in enumerate(per_space):
                fill = fill_colors[idx]
                if dim == 0:
                    dot = Dot3D(scene.axes.c2p(0, 0, 0), color=fill)
                    scene.play(Create(dot))
                elif dim == 1:
                    b = basis[0]
                    scale = (
                        range_val / max(abs(b[0]), abs(b[1]), abs(b[2]), _EPSILON) * 1.4
                    )
                    line = Line3D(
                        scene.axes.c2p(-b[0] * scale, -b[1] * scale, -b[2] * scale),
                        scene.axes.c2p(b[0] * scale, b[1] * scale, b[2] * scale),
                        color=fill,
                    )
                    scene.play(Create(line))
                elif dim == 2:
                    corners = plane_in_cube(
                        coordinates(basis[0]), coordinates(basis[1]), range_val
                    )
                    plane = Polygon(
                        *[scene.axes.c2p(*corner) for corner in corners],
                        color=fill,
                        fill_opacity=0.25,
                        stroke_opacity=0.4,
                    )
                    scene.play(FadeIn(plane))
                else:  # dim == 3
                    h = range_val * 0.7
                    verts = [tuple((2 * c - 1) * h for c in v) for v in CUBE_VERTS]
                    edges = VGroup(
                        *[
                            Line3D(
                                scene.axes.c2p(*verts[i]),
                                scene.axes.c2p(*verts[j]),
                                color=fill,
                                thickness=0.01,
                            )
                            for i, j in CUBE_EDGES
                        ]
                    )
                    scene.play(Create(edges))

                for vec, color, label in zip(
                    basis, arrow_color_sets[idx], arrow_label_sets[idx], strict=False
                ):
                    scene.add_vector((vec[0], vec[1], vec[2]), color, label)

            for vec, color, tip_label in zip(
                overlay.vectors, overlay.colors, overlay.labels, strict=True
            ):
                scene.add_vector((vec[0], vec[1], vec[2]), color, tip_label)
            for start, end in overlay.gaps:
                gap = DashedLine(
                    scene.axes.c2p(*coordinates(start)),
                    scene.axes.c2p(*coordinates(end)),
                    color=scene.theme.text,
                )
                scene.play(Create(gap), run_time=0.8)

            scene.wait(1.5)

        return self._render(name, build)
