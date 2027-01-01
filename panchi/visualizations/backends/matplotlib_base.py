from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import ParamSpec, TypeVar

import matplotlib.animation as animation
import matplotlib.pyplot as plt

from panchi.primitives.vector import Vector
from panchi.visualizations.backends.base import (  # noqa: F401
    ADDITION_COLORS,
    DEFAULT_COLORS,
    GAP_COLOR,
    SCALING_COLORS,
    SPAN_COLOR,
    TRANSFORM_COLORS,
    TRANSFORM_COLORS_3D,
    _BaseBackend,
    _resolve_colors,
    _resolve_n_colors,
    _SpanOverlay,
)

GRID_COLOR = "#CCCCCC"

AXIS_PADDING = 1.3
MIN_AXIS_RANGE = 0.5
PAUSE_SECONDS = 0.4
_EPSILON = 1e-12

_NON_INTERACTIVE_BACKENDS = ("agg", "cairo", "pdf", "pgf", "ps", "svg", "template")

_P = ParamSpec("_P")
_T = TypeVar("_T")

_QUALITY_DPI = {
    "low": 72,
    "medium": 100,
    "high": 150,
}


def _calculate_axis_range(vectors: list[Vector]) -> tuple[float, float]:
    coords = [v[i] for v in vectors for i in range(v.dims)]
    max_coord = max((abs(c) for c in coords), default=0.0) * AXIS_PADDING
    max_coord = max(max_coord, MIN_AXIS_RANGE)
    return (-max_coord, max_coord)


def _smooth_step(t: float) -> float:
    return t * t * (3 - 2 * t)


def _is_non_interactive() -> bool:
    """True when the matplotlib backend only writes files and opens no window."""
    return plt.get_backend().lower() in _NON_INTERACTIVE_BACKENDS


def _closes_figures_on_error(
    draw: Callable[_P, _T],
) -> Callable[_P, _T]:
    """Close the figures ``draw`` opened if it raises, so none are leaked."""

    @wraps(draw)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        already_open = plt.get_fignums()
        try:
            return draw(*args, **kwargs)
        except BaseException:
            for number in plt.get_fignums():
                if number not in already_open:
                    plt.close(number)
            raise

    return wrapper


def _in_notebook() -> bool:
    """True when matplotlib is using an inline/notebook backend (Jupyter, Colab)."""
    backend = plt.get_backend().lower()
    return "inline" in backend or "nbagg" in backend or "ipympl" in backend


class _InlineAnimation:
    """Play a matplotlib animation inline in a notebook.

    Holds the JS player HTML that matplotlib's own ``to_jshtml`` produced, so
    Jupyter renders the animation via ``_repr_html_`` — no IPython import and no
    global rcParams mutation. Outside a notebook this object is simply ignored.
    """

    def __init__(self, html: str) -> None:
        self._html = html

    def _repr_html_(self) -> str:
        return self._html


class _MatplotlibBackendBase(_BaseBackend):
    """Shared scaffolding for matplotlib backends, independent of dimension.

    Holds output finalization (figures and animations) and the quality/figure
    configuration common to the 2D and 3D backends; the dimension-specific
    drawing lives in the subclasses.
    """

    def __init__(
        self,
        save_path: Path | None,
        quality: str,
        figsize: tuple[int, int],
    ) -> None:
        super().__init__(save_path=save_path, quality=quality)
        self.figsize = figsize
        self._dpi = _QUALITY_DPI.get(quality, 100)

    def _output_path(self, save_path: Path, name: str, suffix: str) -> Path:
        """Create ``save_path`` and return the file to write in it."""
        save_path.mkdir(parents=True, exist_ok=True)
        return save_path / f"{str(name).removesuffix(suffix)}{suffix}"

    def _show(self, fig: plt.Figure) -> None:
        """Show ``fig``, then close it if there is no window to keep open."""
        plt.show()
        if _is_non_interactive():
            plt.close(fig)

    def _finalize_figure(self, fig: plt.Figure, name: str) -> None:
        plt.tight_layout()
        if self.save_path:
            path = self._output_path(self.save_path, name, ".png")
            fig.savefig(path, dpi=self._dpi)
            plt.close(fig)
        else:
            self._show(fig)

    def _run_animation(
        self,
        fig: plt.Figure,
        frame_fn,
        frames: int,
        interval: int,
        name: str,
        blit: bool = True,
    ) -> _InlineAnimation | None:
        """Build a ``FuncAnimation`` from ``frame_fn`` and finalize it.

        Short pauses hold the first and last frames, so each loop opens on the
        static setup and settles on the result before restarting. ``blit``
        defaults to ``True`` (2D); the 3D backend passes ``blit=False`` because
        mplot3d artists do not support blitting.
        """
        pause = max(1, round(PAUSE_SECONDS * 1000 / interval))
        last = frames - 1

        def with_pauses(frame: int) -> tuple:
            return frame_fn(min(max(frame - pause, 0), last))

        anim = animation.FuncAnimation(
            fig,
            with_pauses,
            frames=frames + 2 * pause,
            interval=interval,
            blit=blit,
            repeat=True,
        )
        return self._finalize_animation(anim, name, interval)

    def _finalize_animation(
        self,
        anim: animation.FuncAnimation,
        name: str,
        interval: int,
    ) -> _InlineAnimation | None:
        fig = anim._fig
        plt.tight_layout()
        if self.save_path:
            anim.save(
                str(self._output_path(self.save_path, name, ".gif")),
                writer="pillow",
                fps=1000 // interval,
            )
            plt.close(fig)
            return None
        if _in_notebook():
            html = anim.to_jshtml()
            plt.close(fig)
            return _InlineAnimation(html)
        self._show(fig)
        return None
