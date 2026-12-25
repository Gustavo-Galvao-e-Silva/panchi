from __future__ import annotations

from pathlib import Path

from panchi.algorithms.matrix_operations import rank
from panchi.algorithms.results import Reduction
from panchi.algorithms.vector_operations import cross, dot
from panchi.algorithms.vector_space_operations import basis
from panchi.primitives.matrix import Matrix
from panchi.primitives.vector import Vector
from panchi.primitives.vector_space import VectorSpace
from panchi.visualizations.backends.base import (
    OVERLAY_COLORS,
    _resolve_n_colors,
    _SpanOverlay,
)
from panchi.visualizations.backends.geometry import coordinates, edge_view
from panchi.visualizations.backends.reduction_plan import build_reduction_plan

_ON_PLANE_TOLERANCE = 1e-12


def _build_backend(
    backend: str,
    dims: int,
    save_path: Path | None,
    quality: str,
    figsize: tuple[int, int],
    include_extra_files: bool,
    output_format: str | None,
):
    """Construct a 2D or 3D backend from the facade's constructor arguments."""
    if backend == "matplotlib":
        if output_format is not None:
            raise ValueError(
                "output_format only applies to the manim backend. matplotlib "
                "already saves animations as .gif and still plots as .png."
            )
        if dims == 2:
            from panchi.visualizations.backends.matplotlib_2d import (
                _MatplotlibBackend2D as backend_class,
            )
        else:
            from panchi.visualizations.backends.matplotlib_3d import (
                _MatplotlibBackend3D as backend_class,
            )
        return backend_class(save_path=save_path, quality=quality, figsize=figsize)
    if backend == "manim":
        if output_format not in (None, "mp4", "gif"):
            raise ValueError(
                f"Unknown output_format {output_format!r}. Choose 'mp4' or 'gif'."
            )
        if dims == 2:
            from panchi.visualizations.backends.manim_2d import (
                _ManimBackend2D as backend_class,
            )
        else:
            from panchi.visualizations.backends.manim_3d import (
                _ManimBackend3D as backend_class,
            )
        return backend_class(
            save_path=save_path or Path("./media"),
            quality=quality,
            include_extra_files=include_extra_files,
            output_format=output_format or "mp4",
        )
    raise ValueError(f"Unknown backend '{backend}'. Choose 'matplotlib' or 'manim'.")


def _to_float_vector(vector: Vector) -> Vector:
    """Return a float copy of ``vector`` for drawing."""
    try:
        return Vector([float(x) for x in vector.data])
    except TypeError:
        raise TypeError(
            f"Cannot plot {vector}: visualizations need real components."
        ) from None


def _to_float_space(space: VectorSpace) -> VectorSpace:
    """Return a float ``VectorSpace`` spanned by the exact basis of ``space``."""
    vectors = basis(space) or list(space.data)
    return VectorSpace([_to_float_vector(v) for v in vectors])


def _resolve_single_span(
    item: list[Vector] | VectorSpace,
) -> tuple[list[Vector], VectorSpace]:
    """Resolve one span (a ``VectorSpace`` or a list of ``Vector``) to a pair."""
    if isinstance(item, VectorSpace):
        return list(item.data), item
    space = VectorSpace(item)
    return list(space.data), space


def _resolve_span_inputs(
    arg: list[Vector] | VectorSpace | list[list[Vector] | VectorSpace],
) -> list[tuple[list[Vector], VectorSpace]]:
    """Resolve a ``plot_span`` argument into a list of ``(vectors, VectorSpace)``.

    Accepts a single span (a ``VectorSpace`` or a flat list of ``Vector``) or
    several spans (a list whose items are each a ``VectorSpace`` or a list of
    ``Vector``). A single span yields a one-element list.
    """
    if isinstance(arg, VectorSpace):
        return [_resolve_single_span(arg)]

    if not isinstance(arg, list):
        raise TypeError(
            f"plot_span expects a list of vectors, a VectorSpace, or a list of "
            f"those. Got {type(arg).__name__}."
        )

    if len(arg) == 0:
        raise ValueError("plot_span requires at least one vector or span.")

    if all(isinstance(item, (VectorSpace, list)) for item in arg):
        return [_resolve_single_span(item) for item in arg]

    return [_resolve_single_span(arg)]


class _Animator:
    """Shared facade for Animator2D and Animator3D.

    Validates and converts inputs, then delegates drawing to the backend.
    Subclasses set ``_dims`` to the dimension of the space they draw.
    """

    _dims: int

    def __init__(
        self,
        backend: str = "matplotlib",
        save_path: str | Path | None = None,
        quality: str = "medium",
        figsize: tuple[int, int] = (8, 8),
        include_extra_files: bool = False,
        output_format: str | None = None,
    ) -> None:
        resolved_path = Path(save_path) if save_path else None
        self._backend = _build_backend(
            backend,
            self._dims,
            resolved_path,
            quality,
            figsize,
            include_extra_files,
            output_format,
        )
        self.backend = backend

    def plot_vectors(
        self,
        vectors: list[Vector],
        *,
        colors: list[str] | None = None,
        labels: list[str] | None = None,
        grid: bool = True,
        name: str | None = None,
    ) -> object | None:
        """Plot a list of vectors.

        Parameters
        ----------
        vectors : list[Vector]
            Vectors to plot, with 2 components for Animator2D or 3 for
            Animator3D.
        colors : list[str], optional
            Colors for each vector.
        labels : list[str], optional
            Labels for each vector.
        grid : bool
            Whether to show grid lines. Default ``True``.
        name : str, optional
            Output filename (without extension) when saving.
        """
        self._validate_vectors(vectors)
        return self._backend.plot_vectors(
            [_to_float_vector(v) for v in vectors],
            colors=colors,
            labels=labels,
            grid=grid,
            name=name or "plot_vectors",
        )

    def animate_addition(
        self,
        v1: Vector,
        v2: Vector,
        frames: int = 60,
        interval: int = 30,
        name: str | None = None,
        colors: list[str] | None = None,
    ) -> object | None:
        """Animate the addition of two vectors.

        Parameters
        ----------
        v1 : Vector
            First vector.
        v2 : Vector
            Second vector.
        frames : int
            Number of animation frames. Default ``60``.
        interval : int
            Milliseconds between frames. Default ``30``.
        name : str, optional
            Output filename (without extension) when saving.
        colors : list[str], optional
            Up to three colors for ``[v1, v2, v1 + v2]``. Any omitted role
            keeps its default. ``None`` uses the default palette.

        Raises
        ------
        TypeError
            If ``frames`` or ``interval`` is not an int.
        ValueError
            If ``frames`` is less than 2 or ``interval`` is less than 1.
        """
        self._validate_vectors([v1, v2])
        self._validate_timing(frames, interval)
        return self._backend.animate_addition(
            _to_float_vector(v1),
            _to_float_vector(v2),
            frames=frames,
            interval=interval,
            name=name or "animate_addition",
            colors=colors,
        )

    def animate_scaling(
        self,
        vector: Vector,
        scale_factor: float,
        frames: int = 60,
        interval: int = 30,
        name: str | None = None,
        colors: list[str] | None = None,
    ) -> object | None:
        """Animate scalar multiplication of a vector.

        Parameters
        ----------
        vector : Vector
            Vector to scale.
        scale_factor : float
            Scaling factor.
        frames : int
            Number of animation frames. Default ``60``.
        interval : int
            Milliseconds between frames. Default ``30``.
        name : str, optional
            Output filename (without extension) when saving.
        colors : list[str], optional
            Up to two colors for ``[original, scaled]``. Any omitted role
            keeps its default. ``None`` uses the default palette.

        Raises
        ------
        TypeError
            If ``frames`` or ``interval`` is not an int.
        ValueError
            If ``frames`` is less than 2 or ``interval`` is less than 1.
        """
        self._validate_vectors([vector])
        self._validate_timing(frames, interval)
        return self._backend.animate_scaling(
            _to_float_vector(vector),
            scale_factor,
            frames=frames,
            interval=interval,
            name=name or "animate_scaling",
            colors=colors,
        )

    def animate_transform(
        self,
        matrix: Matrix,
        vectors: list[Vector] | None = None,
        frames: int = 60,
        interval: int = 30,
        name: str | None = None,
        colors: list[str] | None = None,
        show_matrix: bool = True,
        show_labels: bool = True,
    ) -> object | None:
        """Animate a linear transformation (2x2 for Animator2D, 3x3 for Animator3D).

        Each vector in ``vectors`` slides smoothly from ``v`` to ``matrix @ v``;
        when ``vectors`` is ``None`` the standard basis is shown. In 2D the
        coordinate grid deforms along with them; in 3D the image of the
        standard basis is the parallelepiped spanned by the matrix columns.

        Parameters
        ----------
        matrix : Matrix
            The transformation matrix.
        vectors : list[Vector], optional
            Vectors to transform. ``None`` uses the standard basis.
        frames : int
            Number of animation frames. Default ``60``.
        interval : int
            Milliseconds between frames. Default ``30``.
        name : str, optional
            Output filename (without extension) when saving.
        colors : list[str], optional
            One color per transformed vector, cycling if fewer are supplied.
            ``None`` uses the default palette.
        show_matrix : bool
            Draw the matrix in the corner of the frame. Default ``True``. Turn it
            off to show only the motion, e.g. when students should judge a
            transformation by eye before computing anything. (The matplotlib 2D
            backend never draws the matrix.)
        show_labels : bool
            Label each vector tip with its coordinates. Default ``True``. (The 3D
            backends never label tips.)

        Raises
        ------
        TypeError
            If ``frames`` or ``interval`` is not an int, or ``show_matrix`` or
            ``show_labels`` is not a bool.
        ValueError
            If ``frames`` is less than 2 or ``interval`` is less than 1.

        Examples
        --------
        Watch a shear without giving its entries away:

        >>> animator = Animator2D(backend="manim")
        >>> animator.animate_transform(
        ...     Matrix([[1, 1], [0, 1]]), show_matrix=False, show_labels=False
        ... )  # doctest: +SKIP
        """
        self._validate_matrix(matrix)
        if vectors is not None:
            self._validate_vectors(vectors)
        for flag_name, flag in (
            ("show_matrix", show_matrix),
            ("show_labels", show_labels),
        ):
            if not isinstance(flag, bool):
                raise TypeError(
                    f"{flag_name} must be True or False. Got {type(flag).__name__}: "
                    f"{flag!r}."
                )
        self._validate_timing(frames, interval)
        return self._backend.animate_transform(
            matrix,
            vectors=None if vectors is None else [_to_float_vector(v) for v in vectors],
            frames=frames,
            interval=interval,
            name=name or "animate_transform",
            colors=colors,
            show_matrix=show_matrix,
            show_labels=show_labels,
        )

    def animate_reduction(
        self,
        reduction: Reduction,
        frames: int = 40,
        interval: int = 30,
        name: str | None = None,
        colors: list[str] | None = None,
    ) -> object | None:
        """Animate every row operation of a row reduction.

        A row operation acts on the columns of a matrix as a linear map, so
        each step is shown as the elementary matrix ``E`` moving the space:
        the columns of the matrix are drawn as vectors and slide from where
        they were to where ``E`` sends them. The deformation accumulates from
        one step to the next. For an ``rref`` result the pivot columns end on
        standard basis vectors; for ``ref`` every pivot ends with only zeros
        below it.

        Parameters
        ----------
        reduction : Reduction
            The result of ``ref`` or ``rref``. Its matrix must have 2 rows
            for ``Animator2D`` or 3 rows for ``Animator3D``; any number of
            columns is fine, so augmented matrices ``[A | b]`` work too.
        frames : int
            Animation frames for each row operation. Default ``40``.
        interval : int
            Milliseconds between frames. Default ``30``.
        name : str, optional
            Output filename (without extension) when saving.
        colors : list[str], optional
            One color per matrix column, cycling if fewer are supplied.
            ``None`` uses the default palette.

        Raises
        ------
        TypeError
            If ``reduction`` is not a ``Reduction``, or ``frames`` or
            ``interval`` is not an int.
        ValueError
            If the matrix does not have the right number of rows, ``frames`` is
            less than 2, or ``interval`` is less than 1.

        Examples
        --------
        >>> from panchi import Matrix
        >>> from panchi.algorithms import rref
        >>> from panchi.visualizations import Animator2D
        >>>
        >>> animator = Animator2D()
        >>> animator.animate_reduction(rref(Matrix([[1, 2], [3, 4]])))
        """
        if not isinstance(reduction, Reduction):
            raise TypeError(
                f"animate_reduction expects a Reduction (the result of ref or "
                f"rref). Got {type(reduction).__name__}."
            )
        self._validate_reduction(reduction)
        self._validate_timing(frames, interval)
        plan = build_reduction_plan(reduction)
        return self._backend.animate_reduction(
            plan,
            frames=frames,
            interval=interval,
            name=name or "animate_reduction",
            colors=colors,
        )

    def plot_span(
        self,
        vectors_or_space: list[Vector] | VectorSpace | list[list[Vector] | VectorSpace],
        *,
        colors: list[str] | None = None,
        labels: list[str] | None = None,
        grid: bool = True,
        name: str | None = None,
        span_color: str | None = None,
        vectors: list[Vector] | None = None,
        vector_colors: list[str] | None = None,
        vector_labels: list[str | None] | None = None,
        gaps: list[tuple[Vector, Vector]] | None = None,
        view: tuple[float, ...] | str | None = None,
    ) -> object | None:
        """Visualize the span of vectors with a shaded region and basis arrows.

        Accepts a single span (a ``VectorSpace`` or a list of ``Vector``) or
        several spans to compare (a list whose items are each a ``VectorSpace``
        or a list of ``Vector``). A 1D subspace is drawn as a line through the
        origin, a 2D subspace as a plane (in 2D it shades the whole view), and
        a 3D subspace as a translucent volume. With multiple spans each is
        drawn in its own color with a legend.

        ``vectors`` and ``gaps`` add to the same figure, which shows how
        vectors sit relative to the span. Drawing ``y``, a candidate ``p`` and
        the gap between them makes least squares something you can see: ``p``
        is the best approximation when the gap meets the plane at a right angle.

        Parameters
        ----------
        vectors_or_space : list[Vector], VectorSpace, or list of those
            One span, or a list of spans to compare.
        colors : list[str], optional
            For a single span, colors for the basis vectors; for multiple
            spans, one color per span.
        labels : list[str], optional
            For a single span, labels for the basis vectors; for multiple
            spans, one legend label per span.
        grid : bool
            Whether to show grid lines. Default ``True``.
        name : str, optional
            Output filename (without extension) when saving.
        span_color : str, optional
            Color of the shaded region (single span only). ``None`` uses the
            default.
        vectors : list[Vector], optional
            Extra arrows from the origin, drawn on top of the span. Unlike the
            basis arrows, these don't have to lie in the span.
        vector_colors : list[str], optional
            Colors for ``vectors``. Cycles if shorter than ``vectors``.
        vector_labels : list[str or None], optional
            One label per vector in ``vectors``. Use ``None`` to skip a label.
        gaps : list[tuple[Vector, Vector]], optional
            Pairs of points to join with a dashed line, such as ``(y, p)``.
        view : tuple[float, ...] or str, optional
            Camera position (``Animator3D`` only). Either ``(elevation,
            azimuth)`` or ``(elevation, azimuth, roll)`` in degrees, or
            ``"edge"``, which needs a single plane and looks across it so
            anything off the plane is easy to see.

        Raises
        ------
        TypeError
            If ``vectors``, ``gaps`` or ``view`` have the wrong type.
        ValueError
            If a vector has the wrong dimension, ``vector_labels`` has the
            wrong length, ``view`` is used in 2D, or ``view="edge"`` isn't
            given a single plane.

        Examples
        --------
        >>> from panchi import Vector
        >>> from panchi.visualizations import Animator3D
        >>>
        >>> u, v = Vector([1, 0, 0]), Vector([0, 1, 0])
        >>> y, p = Vector([1, 2, 3]), Vector([1, 2, 0])
        >>> Animator3D().plot_span(
        ...     [u, v],
        ...     vectors=[y, p],
        ...     vector_labels=["y", "p"],
        ...     gaps=[(y, p)],
        ...     view="edge",
        ... )  # doctest: +SKIP
        """
        spans = _resolve_span_inputs(vectors_or_space)
        for span_vectors, _ in spans:
            self._validate_vectors(span_vectors)
        spaces = [_to_float_space(space) for _, space in spans]
        overlay = self._build_overlay(vectors, vector_colors, vector_labels, gaps)
        return self._backend.plot_span(
            spaces,
            colors=colors,
            labels=labels,
            grid=grid,
            name=name or "plot_span",
            span_color=span_color,
            overlay=overlay,
            view=self._resolve_view(view, spaces, overlay),
        )

    def _build_overlay(
        self,
        vectors: list[Vector] | None,
        colors: list[str] | None,
        labels: list[str | None] | None,
        gaps: list[tuple[Vector, Vector]] | None,
    ) -> _SpanOverlay:
        """Validate the ``plot_span`` extras and convert them for drawing."""
        vectors = [] if vectors is None else vectors
        gaps = [] if gaps is None else gaps

        if not isinstance(vectors, list):
            raise TypeError(
                f"vectors must be a list. Wrap a single vector as [v]. "
                f"Got {type(vectors).__name__}."
            )
        for vector in vectors:
            if not isinstance(vector, Vector):
                raise TypeError(
                    f"vectors must contain only Vector objects. "
                    f"Got {type(vector).__name__}."
                )
        self._validate_vectors(vectors)

        if labels is not None and len(labels) != len(vectors):
            raise ValueError(
                f"vector_labels needs one label per vector: got {len(labels)} "
                f"labels for {len(vectors)} vectors."
            )

        if not isinstance(gaps, list):
            raise TypeError(
                f"gaps must be a list of (start, end) pairs of vectors. "
                f"Got {type(gaps).__name__}."
            )
        float_gaps = []
        for gap in gaps:
            if (
                not isinstance(gap, tuple)
                or len(gap) != 2
                or not all(isinstance(point, Vector) for point in gap)
            ):
                raise TypeError(
                    f"Each gap must be a (start, end) pair of vectors. Got {gap!r}."
                )
            self._validate_vectors(list(gap))
            float_gaps.append((_to_float_vector(gap[0]), _to_float_vector(gap[1])))

        return _SpanOverlay(
            vectors=[_to_float_vector(vector) for vector in vectors],
            colors=_resolve_n_colors(colors, len(vectors), OVERLAY_COLORS),
            labels=[None] * len(vectors) if labels is None else list(labels),
            gaps=float_gaps,
        )

    def _resolve_view(
        self,
        view: tuple[float, ...] | str | None,
        spaces: list[VectorSpace],
        overlay: _SpanOverlay,
    ) -> tuple[float, ...] | None:
        """Turn a ``view`` argument into camera angles for the backend."""
        if view is None:
            return None

        if self._dims != 3:
            raise ValueError(
                f"view sets a 3D camera, so {type(self).__name__} can't use it. "
                f"Use Animator3D, or remove view."
            )

        if view == "edge":
            return self._edge_view(spaces, overlay)

        if not isinstance(view, tuple):
            raise TypeError(
                f'view must be "edge" or a tuple of angles in degrees. Got {view!r}.'
            )
        if len(view) not in (2, 3):
            raise ValueError(
                f"view must be (elevation, azimuth) or (elevation, azimuth, roll). "
                f"Got {len(view)} values: {view!r}."
            )
        for angle in view:
            if isinstance(angle, bool) or not isinstance(angle, (int, float)):
                raise TypeError(f"view angles must be numbers. Got {angle!r}.")
        return view

    def _edge_view(
        self, spaces: list[VectorSpace], overlay: _SpanOverlay
    ) -> tuple[float, ...]:
        if len(spaces) != 1 or rank(spaces[0]) != 2:
            raise ValueError(
                'view="edge" looks across a plane, so it needs a single span of '
                "dimension 2. Pass (elevation, azimuth) instead."
            )

        b1, b2 = basis(spaces[0])
        normal = cross(b1, b2)
        along = b1
        along_found = False
        highest = 0.0

        for point in overlay.points():
            height = float(dot(point, normal) / dot(normal, normal))
            shadow = point - normal * height
            if not along_found and dot(shadow, shadow) > _ON_PLANE_TOLERANCE:
                along = shadow
                along_found = True
            if abs(height) > abs(highest):
                highest = height

        if highest < 0:
            normal = normal * -1

        return edge_view(coordinates(normal), coordinates(along))

    def _validate_vectors(self, vectors: list[Vector]) -> None:
        if not isinstance(vectors, list):
            raise TypeError(
                f"Vectors must be passed as a list. Wrap a single vector as [v]. "
                f"Got {type(vectors).__name__}."
            )
        for v in vectors:
            if not isinstance(v, Vector):
                raise TypeError(
                    f"Expected a list of Vector objects, but got {type(v).__name__}. "
                    f"Wrap each object as a Vector([1,2])."
                )
            if v.dims != self._dims:
                raise ValueError(
                    f"Only {self._dims}D vectors are supported for "
                    f"{type(self).__name__}. Got {v.dims}D vector: {v}"
                )

    def _validate_matrix(self, matrix: Matrix) -> None:
        if not isinstance(matrix, Matrix):
            raise TypeError(
                f"Expected a Matrix, but got {type(matrix).__name__}. "
                f"Wrap it as a Matrix([[1,2],[3,4]])."
            )
        n = self._dims
        if matrix.shape != (n, n):
            raise ValueError(
                f"Only {n}x{n} matrices are supported for transformation "
                f"visualization. Got shape {matrix.rows}x{matrix.cols}."
            )

    def _validate_reduction(self, reduction: Reduction) -> None:
        n = self._dims
        rows = reduction.original.rows
        if rows != n:
            other = "Animator3D" if rows == 3 else "Animator2D"
            hint = (
                f" Use {other} for matrices with {rows} rows." if rows in (2, 3) else ""
            )
            raise ValueError(
                f"{type(self).__name__} can only animate reductions of matrices "
                f"with {n} rows, because the columns are drawn as vectors in "
                f"R{n}. Got a {rows}x{reduction.original.cols} matrix.{hint}"
            )

    def _validate_timing(self, frames: int, interval: int) -> None:
        for name, value in (("frames", frames), ("interval", interval)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} must be an integer. Got {type(value).__name__}: "
                    f"{value!r}."
                )
        if frames < 2:
            raise ValueError(
                f"frames must be at least 2 so the animation has a start and an "
                f"end. Got {frames}."
            )
        if interval < 1:
            raise ValueError(
                f"interval must be at least 1 millisecond between frames. "
                f"Got {interval}."
            )


class Animator2D(_Animator):
    """2D visualization of vectors, matrices, and linear transformations.

    Parameters
    ----------
    backend : str
        Visualization backend: ``"matplotlib"`` (default) or ``"manim"``.
    save_path : str or Path, optional
        Directory for saving output. If ``None``, matplotlib displays
        interactively and manim saves to ``./media``.
    quality : str
        Render quality: ``"low"``, ``"medium"`` (default), ``"high"``,
        or ``"production"`` (manim only).
    figsize : tuple[int, int]
        Figure size in inches (matplotlib only). Default ``(8, 8)``.
    include_extra_files : bool
        Keep manim's scratch directories next to the output (manim only).
        Default ``False``.
    output_format : str, optional
        ``"mp4"`` (default) or ``"gif"`` (manim only). With the manim
        backend every method returns the saved file, which plays inline
        when it is the last value in a Jupyter cell.

    Examples
    --------
    >>> from panchi import Vector, Matrix
    >>> from panchi.visualizations import Animator2D
    >>>
    >>> animator = Animator2D()
    >>> animator.plot_vectors([Vector([3, 2]), Vector([1, 3])])
    >>> animator.animate_transform(Matrix([[0, -1], [1, 0]]))
    """

    _dims = 2


class Animator3D(_Animator):
    """3D visualization of vectors in R³.

    Mirrors :class:`Animator2D` for three-dimensional vectors.

    Parameters
    ----------
    backend : str
        Visualization backend: ``"matplotlib"`` (default) or ``"manim"``.
    save_path : str or Path, optional
        Directory for saving output. If ``None``, matplotlib displays
        interactively and manim saves to ``./media``.
    quality : str
        Render quality: ``"low"``, ``"medium"`` (default), ``"high"``,
        or ``"production"`` (manim only).
    figsize : tuple[int, int]
        Figure size in inches (matplotlib only). Default ``(8, 8)``.
    include_extra_files : bool
        Keep manim's scratch directories next to the output (manim only).
        Default ``False``.
    output_format : str, optional
        ``"mp4"`` (default) or ``"gif"`` (manim only). With the manim
        backend every method returns the saved file, which plays inline
        when it is the last value in a Jupyter cell.

    Examples
    --------
    >>> from panchi import Vector
    >>> from panchi.visualizations import Animator3D
    >>>
    >>> animator = Animator3D()
    >>> animator.plot_vectors([Vector([3, 2, 1]), Vector([1, 3, 2])])
    """

    _dims = 3
