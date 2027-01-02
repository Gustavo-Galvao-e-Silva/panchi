from __future__ import annotations

from fractions import Fraction

from panchi.symbolic.quadratic_number import QuadraticNumber

Scalar = int | float | Fraction | QuadraticNumber
"""A number the library accepts as a scalar.

An int, a float, a Fraction, or a QuadraticNumber.
"""
SCALAR_TYPES = (int, float, Fraction, QuadraticNumber)


def is_scalar(value: object) -> bool:
    """Return whether a value is a supported scalar number.

    Booleans are rejected because ``bool`` subclasses ``int``.

    Parameters
    ----------
    value : object
        The value to check.

    Returns
    -------
    bool
        True for int, float, Fraction, or QuadraticNumber values, excluding
        bool.

    Examples
    --------
    >>> is_scalar(3)
    True
    >>> is_scalar(True)
    False
    >>> is_scalar("1/3")
    False
    """
    return isinstance(value, SCALAR_TYPES) and not isinstance(value, bool)


def _parse_numeric_string(value: str) -> Scalar:
    """Parse a numeric or fractional string into a scalar.

    Parameters
    ----------
    value : str
        The string to parse.

    Returns
    -------
    Scalar
        The parsed int, float, or Fraction.

    Raises
    ------
    TypeError
        If the string cannot be parsed into an int, float, or Fraction.
    """
    if "/" in value:
        try:
            return Fraction(value)
        except (ValueError, ZeroDivisionError):
            raise TypeError(
                f"Cannot convert string '{value}' to a number. "
                f"Expected a numeric string or a fraction like '1/3'."
            ) from None

    try:
        return int(value)
    except ValueError:
        pass

    try:
        return float(value)
    except ValueError:
        raise TypeError(
            f"Cannot convert string '{value}' to a number. "
            f"Expected a numeric string or a fraction like '1/3'."
        ) from None


def parse_scalar(value: object) -> Scalar:
    """Parse a value into a scalar number.

    Strings like '1/3' become Fraction, integer strings become int,
    and floating-point strings become float.

    Parameters
    ----------
    value : object
        The value to convert into a scalar number.

    Returns
    -------
    Scalar
        The parsed int, float, or Fraction.

    Raises
    ------
    TypeError
        If `value` is a boolean, an invalid numeric string, or an unsupported type.

    Examples
    --------
    >>> parse_scalar(42)
    42
    >>> parse_scalar("1/3")
    Fraction(1, 3)
    >>> parse_scalar("2.5")
    2.5
    """
    if isinstance(value, bool):
        raise TypeError(
            "Cannot convert bool to a number. "
            "Booleans are not valid scalars; use 1 or 0 explicitly."
        )
    if isinstance(value, SCALAR_TYPES):
        return value
    if isinstance(value, str):
        return _parse_numeric_string(value)
    raise TypeError(
        f"Cannot convert {type(value).__name__} to a number. "
        f"Expected int, float, Fraction, QuadraticNumber, or a string like '1/3'."
    )
