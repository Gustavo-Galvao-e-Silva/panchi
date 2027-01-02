from fractions import Fraction

import pytest

from panchi import Matrix, Vector, VectorSpace, cofactor_expansion
from panchi.algorithms import RowAdd, RowScale, RowSwap
from panchi.utils.types import parse_scalar


class TestParseScalarValid:
    def test_int_passthrough(self):
        assert parse_scalar(3) == 3
        assert isinstance(parse_scalar(3), int)

    def test_float_passthrough(self):
        assert parse_scalar(2.5) == 2.5
        assert isinstance(parse_scalar(2.5), float)

    def test_fraction_passthrough(self):
        assert parse_scalar(Fraction(1, 3)) == Fraction(1, 3)

    def test_string_int(self):
        assert parse_scalar("42") == 42
        assert isinstance(parse_scalar("42"), int)

    def test_string_float(self):
        assert parse_scalar("2.5") == 2.5
        assert isinstance(parse_scalar("2.5"), float)

    def test_string_fraction(self):
        assert parse_scalar("1/3") == Fraction(1, 3)


class TestParseScalarBoolRejected:
    def test_true_raises(self):
        try:
            parse_scalar(True)
            raise AssertionError("Should have raised")
        except TypeError:
            pass

    def test_false_raises(self):
        try:
            parse_scalar(False)
            raise AssertionError("Should have raised")
        except TypeError:
            pass

    def test_error_is_informative(self):
        try:
            parse_scalar(True)
            raise AssertionError("Should have raised")
        except TypeError as exc:
            assert "bool" in str(exc)
            assert "1 or 0" in str(exc)

    def test_vector_rejects_bools(self):
        try:
            Vector([True, False])
            raise AssertionError("Should have raised")
        except TypeError:
            pass

    def test_matrix_rejects_bools(self):
        try:
            Matrix([[True, False], [False, True]])
            raise AssertionError("Should have raised")
        except TypeError:
            pass


class TestParseScalarInvalidStrings:
    def test_non_numeric_string_raises(self):
        with pytest.raises(TypeError, match="Cannot convert string 'abc' to a number"):
            parse_scalar("abc")

    def test_empty_string_raises(self):
        with pytest.raises(TypeError, match="Cannot convert string '' to a number"):
            parse_scalar("")

    def test_zero_denominator_fraction_raises(self):
        with pytest.raises(TypeError, match="Cannot convert string '1/0' to a number"):
            parse_scalar("1/0")

    def test_malformed_fraction_raises(self):
        with pytest.raises(
            TypeError, match="Cannot convert string '1/2/3' to a number"
        ):
            parse_scalar("1/2/3")

    def test_malformed_float_raises(self):
        with pytest.raises(
            TypeError, match="Cannot convert string '1.2.3' to a number"
        ):
            parse_scalar("1.2.3")


class TestParseScalarInvalidTypes:
    def test_none_raises(self):
        with pytest.raises(TypeError, match="Cannot convert NoneType to a number"):
            parse_scalar(None)

    def test_list_raises(self):
        with pytest.raises(TypeError, match="Cannot convert list to a number"):
            parse_scalar([1, 2])

    def test_dict_raises(self):
        with pytest.raises(TypeError, match="Cannot convert dict to a number"):
            parse_scalar({"a": 1})


class TestBoolIndexRejected:
    """bool is a subclass of int; indices must reject True and False."""

    @pytest.mark.parametrize("flag", [True, False])
    def test_matrix_getitem_row(self, flag):
        m = Matrix([[1, 2], [3, 4]])
        with pytest.raises(TypeError, match="bool"):
            m[flag]

    @pytest.mark.parametrize("flag", [True, False])
    def test_matrix_getitem_element(self, flag):
        m = Matrix([[1, 2], [3, 4]])
        with pytest.raises(TypeError, match="bool"):
            m[flag, 0]
        with pytest.raises(TypeError, match="bool"):
            m[0, flag]

    @pytest.mark.parametrize("flag", [True, False])
    def test_matrix_setitem_row(self, flag):
        m = Matrix([[1, 2], [3, 4]])
        with pytest.raises(TypeError, match="bool"):
            m[flag] = [5, 6]

    @pytest.mark.parametrize("flag", [True, False])
    def test_matrix_setitem_element(self, flag):
        m = Matrix([[1, 2], [3, 4]])
        with pytest.raises(TypeError, match="bool"):
            m[flag, 0] = 5
        with pytest.raises(TypeError, match="bool"):
            m[0, flag] = 5

    @pytest.mark.parametrize("flag", [True, False])
    def test_vector_getitem(self, flag):
        v = Vector([1, 2])
        with pytest.raises(TypeError, match="bool"):
            v[flag]

    @pytest.mark.parametrize("flag", [True, False])
    def test_vector_setitem(self, flag):
        v = Vector([1, 2])
        with pytest.raises(TypeError, match="bool"):
            v[flag] = 5

    @pytest.mark.parametrize("flag", [True, False])
    def test_vector_space_getitem(self, flag):
        vs = VectorSpace([Vector([1, 0]), Vector([0, 1])])
        with pytest.raises(TypeError, match="bool"):
            vs[flag]

    @pytest.mark.parametrize("flag", [True, False])
    def test_vector_space_setitem(self, flag):
        vs = VectorSpace([Vector([1, 0]), Vector([0, 1])])
        with pytest.raises(TypeError, match="bool"):
            vs[flag] = Vector([2, 0])

    @pytest.mark.parametrize("flag", [True, False])
    def test_row_swap_indices(self, flag):
        with pytest.raises(TypeError, match="bool"):
            RowSwap(flag, 0)
        with pytest.raises(TypeError, match="bool"):
            RowSwap(0, flag)

    @pytest.mark.parametrize("flag", [True, False])
    def test_row_scale_index(self, flag):
        with pytest.raises(TypeError, match="bool"):
            RowScale(flag, 2)

    @pytest.mark.parametrize("flag", [True, False])
    def test_row_add_indices(self, flag):
        with pytest.raises(TypeError, match="bool"):
            RowAdd(flag, 0, 1)
        with pytest.raises(TypeError, match="bool"):
            RowAdd(0, flag, 1)

    @pytest.mark.parametrize("flag", [True, False])
    def test_row_operation_matrix_size(self, flag):
        with pytest.raises(TypeError, match="bool"):
            RowSwap(0, 1).elementary_matrix(flag)

    @pytest.mark.parametrize("flag", [True, False])
    def test_cofactor_expansion_index(self, flag):
        m = Matrix([[1, 2], [3, 4]])
        with pytest.raises(TypeError, match="bool"):
            cofactor_expansion(m, index=flag)

    def test_integer_indices_still_work(self):
        m = Matrix([[1, 2], [3, 4]])
        v = Vector([1, 2])
        vs = VectorSpace([v, Vector([3, 4])])
        assert m[1] == [3, 4]
        assert m[1, 0] == 3
        assert v[1] == 2
        assert vs[1].data == [3, 4]
        assert RowSwap(0, 1).elementary_matrix(2).rows == 2
        assert cofactor_expansion(m, index=1).determinant == -2

    def test_other_non_integer_indices_still_raise(self):
        m = Matrix([[1, 2], [3, 4]])
        v = Vector([1, 2])
        for bad in ("0", 1.5, None):
            with pytest.raises(TypeError):
                m[bad]
            with pytest.raises(TypeError):
                m[bad, 0]
            with pytest.raises(TypeError):
                v[bad]
            with pytest.raises(TypeError):
                RowSwap(bad, 0)
            with pytest.raises(TypeError):
                cofactor_expansion(m, index=bad)
