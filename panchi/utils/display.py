"""Display settings that change how results read, never what they compute."""

from __future__ import annotations

_row_label_base = 0


def set_display(*, row_label_base: int) -> None:
    """
    Choose how panchi numbers rows when it writes row operations.

    Python counts rows from 0 and textbooks count them from 1. This setting
    changes only the labels in printed and LaTeX output, such as
    ``R1 -> R1 + (-3) * R0``. Row indices in code stay 0-based, and so does
    ``repr``, because it mirrors the constructor.

    The setting applies to the whole session until it is changed again.

    Parameters
    ----------
    row_label_base : int
        The label of the first row: 0 (the default when panchi is imported)
        or 1 (as in a textbook).

    Raises
    ------
    TypeError
        If row_label_base is not an integer.
    ValueError
        If row_label_base is not 0 or 1.

    Examples
    --------
    >>> from panchi.algorithms import RowAdd
    >>> operation = RowAdd(target=1, source=0, scalar=-3)
    >>> print(operation)
    R1 -> R1 + (-3) * R0
    >>> set_display(row_label_base=1)
    >>> print(operation)
    R2 -> R2 + (-3) * R1
    >>> operation
    RowAdd(target=1, source=0, scalar=-3)
    >>> set_display(row_label_base=0)
    """
    global _row_label_base
    if isinstance(row_label_base, bool) or not isinstance(row_label_base, int):
        raise TypeError(
            f"row_label_base must be an integer. Got {type(row_label_base).__name__}."
        )
    if row_label_base not in (0, 1):
        raise ValueError(
            f"row_label_base must be 0 (count rows like Python) or 1 (count rows "
            f"like a textbook). Got {row_label_base}."
        )
    _row_label_base = row_label_base


def row_label(index: int) -> int:
    """Return the number to display for the row at a 0-based index."""
    return index + _row_label_base
