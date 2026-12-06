from __future__ import annotations

from fractions import Fraction
from pathlib import Path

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

    def _finalize_figure(self, fig: plt.Figure, name: str) -> None:
        plt.tight_layout()
        if self.save_path:
            self.save_path.mkdir(parents=True, exist_ok=True)
            fig.savefig(self.save_path / f"{name}.png", dpi=self._dpi)
            plt.close(fig)
        else:
            plt.show()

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
        plt.tight_layout()
        if self.save_path:
            self.save_path.mkdir(parents=True, exist_ok=True)
            anim.save(
                str(self.save_path / f"{name}.gif"),
                writer="pillow",
                fps=Fraction(1000, interval),  # type: ignore[arg-type]
            )
            plt.close(anim._fig)
            return None
        if _in_notebook():
            html = anim.to_jshtml()
            plt.close(anim._fig)
            return _InlineAnimation(html)
        plt.show()
        return None
