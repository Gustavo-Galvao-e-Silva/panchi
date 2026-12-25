import pytest

from panchi import null_space, nullity, rank
from panchi.algorithms import ref, rref
from panchi.primitives import Vector

LIST_MESSAGE = "Expected a Matrix, but got list. Wrap it as Matrix([[...]])."


class TestReductionsRejectLists:
    """Test that reductions reject a plain list with a helpful error."""

    @pytest.mark.parametrize(
        "operation, argument",
        [
            (ref, [[1, 2]]),
            (rref, [[1]]),
            (rank, [[1, 2]]),
            (nullity, [[1]]),
            (null_space, [[1]]),
        ],
    )
    def test_list_raises_type_error(self, operation, argument):
        with pytest.raises(TypeError) as excinfo:
            operation(argument)
        print(f"\n✓ {operation.__name__}(list) → {excinfo.value}")
        assert str(excinfo.value) == LIST_MESSAGE


class TestRefRejectsVector:
    """Test that ref rejects a Vector with a helpful error."""

    def test_vector_raises_type_error(self):
        with pytest.raises(TypeError) as excinfo:
            ref(Vector([1, 2]))
        print(f"\n✓ ref(Vector([1, 2])) → {excinfo.value}")
        assert "Expected a Matrix, but got Vector." in str(excinfo.value)
        assert "Pass a Matrix instead." in str(excinfo.value)
