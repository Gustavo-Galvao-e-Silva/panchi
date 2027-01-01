from __future__ import annotations

from collections.abc import Sequence
from math import atan2, ceil, cos, hypot, sin
from typing import Any

import manim
from manim import (
    Arrow,
    Axes,
    Create,
    DashedLine,
    FadeIn,
    GrowArrow,
    Line,
    MathTex,
    Polygon,
    Rectangle,
    Scene,
    Transform,
    UpdateFromAlphaFunc,
    VGroup,
    Write,
)

from panchi.algorithms.matrix_operations import rank
from panchi.algorithms.vector_space_operations import basis as compute_basis
from panchi.primitives.matrix import Matrix
from panchi.primitives.vector import Vector
from panchi.primitives.vector_space import VectorSpace
from panchi.utils.latex import scalar_to_latex
from panchi.visualizations.backends.geometry import coordinates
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

_USABLE_WIDTH = 12.4
_USABLE_HEIGHT = 6.4
_FRAME_HALF_WIDTH = 64 / 9
_FRAME_HALF_HEIGHT = 4.0
_MIN_TRANSFORM_RANGE = 3
_MAX_GRID_EXTENT = 40

Matrix2x2 = list[list[float]]
Segment = tuple[tuple[float, float], tuple[float, float]]


def _grid_segments(x_half: int, y_half: int, step: int = 1) -> list[Segment]:
    """Endpoints of the lines ``x = k`` and ``y = k`` for every multiple of ``step``."""
    segments: list[Segment] = []
    for x in range(-(x_half // step) * step, x_half + 1, step):
        segments.append(((x, -y_half), (x, y_half)))
    for y in range(-(y_half // step) * step, y_half + 1, step):
        segments.append(((-x_half, y), (x_half, y)))
    return segments


def _apply_2x2(m: Matrix2x2, p: Sequence[float]) -> tuple[float, float]:
    """Apply a 2x2 matrix (list of rows) to a 2-point."""
    return (m[0][0] * p[0] + m[0][1] * p[1], m[1][0] * p[0] + m[1][1] * p[1])


def _matrix_at(m: Matrix2x2, t: float) -> Matrix2x2:
    """The matrix ``t`` of the way from the identity to ``m``.

    A rotation, possibly scaled, turns through its angle. Any other matrix
    moves every point along a straight line.
    """
    if m[0][0] == m[1][1] and m[0][1] == -m[1][0]:
        angle = t * atan2(m[1][0], m[0][0])
        scale = 1 + t * (hypot(m[0][0], m[1][0]) - 1)
        return [
            [scale * cos(angle), -scale * sin(angle)],
            [scale * sin(angle), scale * cos(angle)],
        ]
    return [
        [(1 - t) * (1 if i == j else 0) + t * m[i][j] for j in range(2)]
        for i in range(2)
    ]


def _covering_extent(m: Matrix2x2, half_width: float, half_height: float) -> int:
    """Grid half-extent that keeps the frame covered while the plane moves to ``m``."""
    extent = max(half_width, half_height)
    for step in range(1, 11):
        a, b = _matrix_at(m, step / 10)
        det = a[0] * b[1] - a[1] * b[0]
        if abs(det) < _EPSILON:
            continue
        x = (abs(b[1]) * half_width + abs(a[1]) * half_height) / abs(det)
        y = (abs(b[0]) * half_width + abs(a[0]) * half_height) / abs(det)
        extent = max(extent, x, y)
    return min(ceil(extent), max(_MAX_GRID_EXTENT, ceil(half_width)))


def _label_direction(vx: float, vy: float) -> manim.Vector:
    ax, ay = abs(vx), abs(vy)
    if ax < 0.3 and ay < 0.3:
        return manim.UP + manim.RIGHT
    if ax < 0.3:
        return manim.RIGHT if vy > 0 else manim.RIGHT
    if ay < 0.3:
        return manim.UP if vx > 0 else manim.UP
    if vx > 0 and vy > 0:
        return manim.UP + manim.LEFT
    if vx < 0 and vy > 0:
        return manim.UP + manim.RIGHT
    if vx < 0 and vy < 0:
        return manim.DOWN + manim.RIGHT
    return manim.DOWN + manim.LEFT


def _arrow(
    coords,
    start,
    end,
    color,
    stroke_width: float = 6,
    tip_ratio: float = 0.15,
) -> Arrow:
    """Build an arrow between two data-space points on ``coords`` (Axes/NumberPlane)."""
    return Arrow(
        coords.c2p(*start),
        coords.c2p(*end),
        buff=0,
        color=color,
        stroke_width=stroke_width,
        max_tip_length_to_length_ratio=tip_ratio,
    )


def _label(
    text: str,
    color,
    arrow: Arrow,
    direction_coords,
    scale: float = 0.9,
    buff: float = 0.2,
) -> MathTex:
    """Build a ``MathTex`` label placed just past an arrow's tip."""
    mob = MathTex(text, color=color).scale(scale)
    mob.next_to(
        arrow.get_end(),
        _label_direction(direction_coords[0], direction_coords[1]),
        buff=buff,
    )
    return mob


def _outline(mob: MathTex, theme: _Theme) -> MathTex:
    """Outline a label in the background color so lines behind it stay legible."""
    mob.set_stroke(theme.background, width=8, background=True)
    return mob


def _unit(v: Sequence[float]) -> tuple[float, float]:
    """Unit vector along ``v``, or ``(0, 0)`` when ``v`` has no direction."""
    length = hypot(v[0], v[1])
    if length < _EPSILON:
        return (0.0, 0.0)
    return (v[0] / length, v[1] / length)


def _offset_label(
    text: str,
    color: str,
    point: Any,
    direction: Sequence[float],
    scale: float = 0.9,
    buff: float = 0.2,
) -> MathTex:
    """Build a ``MathTex`` label that clears ``point`` along ``direction``."""
    mob: MathTex = MathTex(text, color=color).scale(scale)
    dx, dy = _unit(direction)
    if dx == 0 and dy == 0:
        dy = 1.0
    offset = (abs(dx) * mob.width + abs(dy) * mob.height) / 2 + buff
    mob.move_to(point + offset * (dx * manim.RIGHT + dy * manim.UP))
    return mob


def _outward_normal(v1: Sequence[float], v2: Sequence[float]) -> tuple[float, float]:
    """Normal of ``v2`` pointing out of the parallelogram, from the side at ``v1``."""
    normal = (v2[1], -v2[0])
    if normal[0] * v1[0] + normal[1] * v1[1] < 0:
        return (-normal[0], -normal[1])
    return normal


def _past_shared_tip(v1: Sequence[float], v2: Sequence[float]) -> tuple[float, float]:
    """Direction leaving the tip where two arrows along ``v1`` and ``v2`` meet."""
    u1, u2 = _unit(v1), _unit(v2)
    return (u1[0] + u2[0], u1[1] + u2[1])


def _beside_tip(
    tip: Sequence[float], tips: list[tuple[float, float]]
) -> tuple[float, float]:
    """Direction off one arrow's tip, on the side facing away from the others."""
    along = _unit(tip)
    side = (along[1], -along[0])
    if sum(side[0] * x + side[1] * y for x, y in tips) > 0:
        side = (-side[0], -side[1])
    return (side[0] + 0.4 * along[0], side[1] + 0.4 * along[1])


class _VectorScene(Scene):
    """Shared base scene with coordinate-plane setup and a vector-drawing helper."""

    theme: _Theme

    def setup_axes(self, half_range: int, grid: bool = True) -> None:
        """Draw axes reaching ``half_range`` up and down, over a full-frame grid."""
        unit = _USABLE_HEIGHT / (2 * half_range)
        step = ceil(half_range / 6)
        x_half = int(_USABLE_WIDTH / (2 * unit))

        self.axes = Axes(
            x_range=[-x_half, x_half, step],
            y_range=[-half_range, half_range, step],
            x_length=2 * unit * x_half,
            y_length=2 * unit * half_range,
            axis_config={
                "color": self.theme.axis,
                "stroke_width": 2,
                "include_tip": True,
                "tip_width": 0.16,
                "tip_height": 0.16,
                "include_ticks": False,
            },
        )
        numbers = VGroup()
        for value in range(step, x_half, step):
            for x in (-value, value):
                number = MathTex(str(x), color=self.theme.axis).scale(0.55)
                point = self.axes.c2p(x, 0)
                numbers.add(number.next_to(point, manim.DOWN, buff=0.15))
        for value in range(step, half_range, step):
            for y in (-value, value):
                number = MathTex(str(y), color=self.theme.axis).scale(0.55)
                point = self.axes.c2p(0, y)
                numbers.add(number.next_to(point, manim.LEFT, buff=0.15))
        for number in numbers:
            _outline(number, self.theme)

        x_label = MathTex("x", color=self.theme.text).scale(0.8)
        x_label.next_to(self.axes.x_axis.get_end(), manim.UP, buff=0.2)
        y_label = MathTex("y", color=self.theme.text).scale(0.8)
        y_label.next_to(self.axes.y_axis.get_end(), manim.RIGHT, buff=0.2)

        if grid:
            segments = _grid_segments(
                ceil(_FRAME_HALF_WIDTH / unit), ceil(_FRAME_HALF_HEIGHT / unit), step
            )
            self.play(FadeIn(self.grid_lines(self.axes, segments)), run_time=0.5)
        self.play(Create(self.axes), FadeIn(numbers), Write(x_label), Write(y_label))
        self.wait(0.3)

    def grid_lines(self, coords: Axes, segments: list[Segment]) -> VGroup:
        """Faint grid lines between the given data-space endpoints."""
        return VGroup(
            *[
                Line(
                    coords.c2p(*start),
                    coords.c2p(*end),
                    color=self.theme.grid,
                    stroke_width=1.5,
                    stroke_opacity=0.6,
                )
                for start, end in segments
            ]
        )

    def add_vector(
        self,
        coords,
        color,
        label: str | None = None,
        *,
        start=(0, 0),
        label_at=None,
        label_dir=None,
        stroke_width: float = 6,
        label_scale: float = 0.9,
        run_time: float = 0.8,
        opacity: float = 1.0,
        wait: float = 0.0,
    ) -> tuple[Arrow, MathTex | None]:
        """Grow an arrow (optionally from a non-origin ``start``) with a label.

        The label sits near the arrow's tip. Pass ``label_dir`` to push it off in
        an exact direction instead, from the data-space point ``label_at`` (the
        tip by default). In an addition, this keeps the tip-to-tail second vector
        and the sum, which share a tip, from sharing a label position.
        """
        arrow = _arrow(self.axes, start, coords, color, stroke_width)
        label_mob = None
        if label is not None:
            if label_dir is None:
                label_mob = _label(label, color, arrow, coords, label_scale)
            else:
                point = self.axes.c2p(*(label_at or coords))
                label_mob = _offset_label(label, color, point, label_dir, label_scale)

        if label_mob is not None:
            _outline(label_mob, self.theme)
        if opacity != 1.0:
            arrow.set_opacity(opacity)
            if label_mob is not None:
                label_mob.set_fill(opacity=opacity)

        anims = [GrowArrow(arrow)]
        if label_mob is not None:
            anims.append(Write(label_mob))
        self.play(*anims, run_time=run_time)
        if wait:
            self.wait(wait)
        return arrow, label_mob


class _FunctionScene(_BuilderSceneMixin, _VectorScene):
    """A 2D scene whose ``construct`` delegates to a supplied builder callable."""


class _ManimBackend2D(_ManimBackendBase):
    """Manim-based 2D visualization backend."""

    _function_scene_cls = _FunctionScene

    def plot_vectors(
        self,
        vectors: list[Vector],
        colors: list[str] | None,
        labels: list[str] | None,
        grid: bool,
        name: str,
    ) -> _ManimOutput:
        vec_data = vectors
        color_list = colors or list(self.theme.palette[: len(vec_data)])
        label_list = labels or [f"v_{{{i + 1}}}" for i in range(len(vec_data))]

        def build(scene: _VectorScene) -> None:
            range_val = _axis_range(c for v in vec_data for c in (v[0], v[1]))
            scene.setup_axes(range_val, grid)

            for vec, color, label in zip(
                vec_data, color_list, label_list, strict=False
            ):
                scene.add_vector((vec[0], vec[1]), color, label)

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

        v1c = (float(v1[0]), float(v1[1]))
        v2c = (float(v2[0]), float(v2[1]))
        result = (v1c[0] + v2c[0], v1c[1] + v2c[1])

        def build(scene: _VectorScene) -> None:
            range_val = _axis_range((*v1c, *v2c, *result))
            scene.setup_axes(range_val)

            scene.add_vector(
                v1c, color_v1, r"v_1", stroke_width=7, run_time=1, wait=0.5
            )
            scene.add_vector(
                v2c, color_v2, r"v_2", stroke_width=7, run_time=1, opacity=0.3, wait=0.5
            )
            scene.add_vector(
                result,
                color_v2,
                r"v_2",
                start=v1c,
                label_at=(v1c[0] + v2c[0] / 2, v1c[1] + v2c[1] / 2),
                label_dir=_outward_normal(v1c, v2c),
                stroke_width=7,
                run_time=1.2,
                wait=0.5,
            )

            dashed_line_1 = DashedLine(
                scene.axes.c2p(*v2c),
                scene.axes.c2p(*result),
                color=scene.theme.axis,
                stroke_width=2,
                dash_length=0.1,
            )
            dashed_line_2 = DashedLine(
                scene.axes.c2p(0, 0),
                scene.axes.c2p(*v2c),
                color=scene.theme.axis,
                stroke_width=2,
                dash_length=0.1,
            )
            parallelogram = Polygon(
                scene.axes.c2p(0, 0),
                scene.axes.c2p(*v1c),
                scene.axes.c2p(*result),
                scene.axes.c2p(*v2c),
                color=scene.theme.region,
                fill_opacity=0.2,
                stroke_width=0,
            )
            scene.play(
                Create(dashed_line_1),
                Create(dashed_line_2),
                FadeIn(parallelogram),
                run_time=1,
            )
            scene.wait(0.5)

            scene.add_vector(
                result,
                color_result,
                r"v_1 + v_2",
                label_dir=_past_shared_tip(v2c, result),
                stroke_width=8,
                label_scale=1.0,
                run_time=1.5,
                wait=2,
            )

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

        v_coords = (vector[0], vector[1])
        scaled_coords = (vector[0] * factor, vector[1] * factor)

        def build(scene: _VectorScene) -> None:
            range_val = _axis_range((*v_coords, *scaled_coords))
            scene.setup_axes(range_val)

            arrow, label = scene.add_vector(
                v_coords, color_start, r"v", stroke_width=7, run_time=1, wait=0.5
            )

            scaled_arrow = _arrow(
                scene.axes, (0, 0), scaled_coords, color_end, stroke_width=7
            )
            scale_text = _outline(
                _label(
                    f"{scalar_to_latex(scale_factor)} \\cdot v",
                    color_end,
                    scaled_arrow,
                    scaled_coords,
                ),
                scene.theme,
            )
            scene.play(
                Transform(arrow, scaled_arrow),
                Transform(label, scale_text),
                run_time=2,
            )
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
            [(float(v[0]), float(v[1])) for v in vectors]
            if vectors
            else [(1.0, 0.0), (0.0, 1.0)]
        )
        vec_colors = _resolve_n_colors(colors, len(vecs), self.theme.palette[:2])

        mat = [
            [float(matrix[0][0]), float(matrix[0][1])],
            [float(matrix[1][0]), float(matrix[1][1])],
        ]
        images = [_apply_2x2(mat, v) for v in vecs]

        def build(scene: _VectorScene) -> None:
            range_val = max(
                _axis_range(c for v in vecs + images for c in v), _MIN_TRANSFORM_RANGE
            )
            unit = _FRAME_HALF_HEIGHT / range_val
            half_width = _FRAME_HALF_WIDTH / unit
            step = ceil(range_val / 6)
            coords = Axes(
                x_range=[-1, 1], y_range=[-1, 1], x_length=2 * unit, y_length=2 * unit
            )

            fixed_grid = scene.grid_lines(
                coords, _grid_segments(ceil(half_width), range_val, step)
            )
            extent = _covering_extent(mat, half_width, range_val)
            segments = _grid_segments(extent, extent, step)
            moving_grid = VGroup()
            for start, end in segments:
                on_axis = start[0] == end[0] == 0 or start[1] == end[1] == 0
                moving_grid.add(
                    Line(
                        coords.c2p(*start),
                        coords.c2p(*end),
                        color=scene.theme.text if on_axis else scene.theme.space,
                        stroke_width=3 if on_axis else 2,
                        stroke_opacity=0.9 if on_axis else 0.6,
                    )
                )
            scene.play(FadeIn(fixed_grid), FadeIn(moving_grid), run_time=1)

            if show_matrix:
                matrix_tex = MathTex(
                    r"\begin{bmatrix}"
                    f" {mat[0][0]:.3g} & {mat[0][1]:.3g} "
                    r"\\"
                    f" {mat[1][0]:.3g} & {mat[1][1]:.3g} "
                    r"\end{bmatrix}",
                    color=scene.theme.matrix,
                )
                panel = manim.BackgroundRectangle(
                    matrix_tex,
                    color=scene.theme.background,
                    fill_opacity=0.85,
                    buff=0.2,
                    corner_radius=0.1,
                )
                VGroup(panel, matrix_tex).to_corner(manim.UR, buff=0.4)
                panel.set_z_index(2)
                matrix_tex.set_z_index(3)
                scene.play(FadeIn(panel), Write(matrix_tex), run_time=0.8)

            def arrow_to(point: Sequence[float], color: str) -> Arrow:
                return _arrow(coords, (0, 0), point, color, 8, tip_ratio=0.2)

            def labels_at(points: list[tuple[float, float]]) -> list[MathTex]:
                return [
                    _outline(
                        _offset_label(
                            f"[{point[0]:.3g}, {point[1]:.3g}]",
                            color,
                            coords.c2p(*point),
                            _beside_tip(point, points),
                            0.8,
                        ),
                        scene.theme,
                    )
                    for point, color in zip(points, vec_colors, strict=True)
                ]

            arrows = VGroup(
                *[arrow_to(v, c) for v, c in zip(vecs, vec_colors, strict=True)]
            )
            labels = labels_at(vecs) if show_labels else []
            scene.play(
                *[GrowArrow(arrow) for arrow in arrows],
                *[Write(label) for label in labels],
                run_time=1,
            )
            scene.wait(0.5)
            if show_labels:
                scene.play(*[manim.FadeOut(label) for label in labels], run_time=0.4)

            def move_plane(mob: manim.Mobject, t: float = 1) -> None:
                current = _matrix_at(mat, t)
                for line, (start, end) in zip(moving_grid, segments, strict=True):
                    line.set_points_by_ends(
                        coords.c2p(*_apply_2x2(current, start)),
                        coords.c2p(*_apply_2x2(current, end)),
                    )
                for arrow, vec, color in zip(arrows, vecs, vec_colors, strict=True):
                    arrow.become(arrow_to(_apply_2x2(current, vec), color))

            scene.play(
                UpdateFromAlphaFunc(
                    VGroup(moving_grid, arrows), move_plane, rate_func=manim.smooth
                ),
                run_time=3,
            )
            if show_labels:
                scene.play(*[Write(lab) for lab in labels_at(images)], run_time=0.8)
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

        def build(scene: _VectorScene) -> None:
            if plotted:
                range_val = _axis_range(c for v in plotted for c in (v[0], v[1]))
            else:
                range_val = 3
            scene.setup_axes(range_val, grid)

            for idx, (basis, dim) in enumerate(per_space):
                fill = fill_colors[idx]
                if dim == 0:
                    dot = manim.Dot(scene.axes.c2p(0, 0), color=fill, radius=0.08)
                    scene.play(Create(dot))
                elif dim == 1:
                    bx, by = float(basis[0][0]), float(basis[0][1])
                    extent = range_val * 3
                    scale = (
                        extent / max(abs(bx), abs(by))
                        if max(abs(bx), abs(by)) > _EPSILON
                        else 1
                    )
                    span_line = Line(
                        scene.axes.c2p(-bx * scale, -by * scale),
                        scene.axes.c2p(bx * scale, by * scale),
                        color=fill,
                        stroke_width=3,
                        stroke_opacity=0.5,
                    )
                    scene.play(Create(span_line), run_time=0.8)
                elif dim == 2:
                    rect = Rectangle(
                        width=2 * _FRAME_HALF_WIDTH,
                        height=2 * _FRAME_HALF_HEIGHT,
                        color=fill,
                        fill_opacity=0.1,
                        stroke_width=0,
                    )
                    rect.move_to(scene.axes.c2p(0, 0))
                    scene.play(FadeIn(rect), run_time=0.8)

                for vec, color, label in zip(
                    basis, arrow_color_sets[idx], arrow_label_sets[idx], strict=False
                ):
                    scene.add_vector((vec[0], vec[1]), color, label)

            for vec, color, tip_label in zip(
                overlay.vectors, overlay.colors, overlay.labels, strict=True
            ):
                scene.add_vector((vec[0], vec[1]), color, tip_label)
            for start, end in overlay.gaps:
                gap = DashedLine(
                    scene.axes.c2p(*coordinates(start)),
                    scene.axes.c2p(*coordinates(end)),
                    color=scene.theme.text,
                )
                scene.play(Create(gap), run_time=0.8)

            scene.wait(1.5)

        return self._render(name, build)
