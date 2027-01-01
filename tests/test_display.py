import pytest

import panchi as pan
from panchi.algorithms import RowAdd, RowScale, RowSwap, rref


@pytest.fixture(autouse=True)
def _restore_default_labels():
    yield
    pan.set_display(row_label_base=0)


OPERATIONS = [
    (RowSwap(0, 2), "R1 <-> R3", "R_{1} \\leftrightarrow R_{3}"),
    (RowScale(1, 3), "R2 -> 3 * R2", "R_{2} \\to 3\\,R_{2}"),
    (RowAdd(1, 0, -3), "R2 -> R2 + (-3) * R1", "R_{2} \\to R_{2} + (-3)\\,R_{1}"),
]


class TestRowLabelBase:
    """set_display(row_label_base=...) changes labels and nothing else."""

    def test_default_is_zero_based(self):
        assert str(RowAdd(1, 0, -3)) == "R1 -> R1 + (-3) * R0"
        assert RowSwap(0, 2)._latex() == "R_{0} \\leftrightarrow R_{2}"

    @pytest.mark.parametrize(("operation", "text", "latex"), OPERATIONS)
    def test_one_based_labels(self, operation, text, latex):
        before = repr(operation)
        pan.set_display(row_label_base=1)
        assert str(operation) == text
        assert operation._latex() == latex
        assert repr(operation) == before

    def test_can_be_switched_back(self):
        pan.set_display(row_label_base=1)
        pan.set_display(row_label_base=0)
        assert str(RowSwap(0, 1)) == "R0 <-> R1"

    def test_reduction_output_follows_the_setting(self):
        reduction = rref(pan.Matrix([[1, 2], [3, 4]]))
        result, pivots = reduction.result, reduction.pivots
        pan.set_display(row_label_base=1)
        assert "Step 1: R2 -> R2 + (-3.0) * R1" in str(reduction)
        assert "R_{2} \\to R_{2} + (-3.0)\\,R_{1}" in reduction._repr_latex_()
        assert "R0" not in str(reduction)
        assert (reduction.result, reduction.pivots) == (result, pivots)

    @pytest.mark.parametrize("value", [2, -1])
    def test_other_integers_raise_value_error(self, value):
        with pytest.raises(ValueError, match=f"Got {value}"):
            pan.set_display(row_label_base=value)

    @pytest.mark.parametrize("value", [True, 1.0, "1", None])
    def test_non_integers_raise_type_error(self, value):
        with pytest.raises(TypeError, match="must be an integer"):
            pan.set_display(row_label_base=value)
