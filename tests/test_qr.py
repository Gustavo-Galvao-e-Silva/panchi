import pytest

from panchi import Matrix, qr, qr_decomposition
from panchi.algorithms import DependentVectorsError, QRDecomposition


class TestQRDecompositionProperties:
    """Test the QRDecomposition result object's structure and attributes."""

    def test_returns_qr_decomposition_instance(self):
        m = Matrix([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
        assert isinstance(qr(m), QRDecomposition)

    def test_original_is_preserved(self):
        m = Matrix([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
        assert qr(m).original == m

    def test_step_count_matches_columns(self):
        m = Matrix([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
        assert len(qr(m).steps) == m.cols

    def test_q_and_r_have_correct_shape(self):
        m = Matrix([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
        decomp = qr(m)
        assert decomp.q.shape == (3, 3)
        assert decomp.r.shape == (3, 3)

    def test_deprecated_qr_decomposition(self):
        matrix = Matrix([[1, 1], [0, 1]])
        expected = qr(matrix)

        with pytest.warns(DeprecationWarning, match="qr_decomposition is deprecated"):
            actual = qr_decomposition(matrix)

        assert actual.q == expected.q
        assert actual.r == expected.r


class TestQRDecompositionCorrectness:
    """Test the mathematical correctness of the QR factorisation."""

    def test_reconstruction(self):
        m = Matrix([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
        decomp = qr(m)
        product = decomp.q @ decomp.r
        for i in range(m.rows):
            for j in range(m.cols):
                assert product[i][j] == pytest.approx(m[i][j], abs=1e-9)

    def test_q_has_orthonormal_columns(self):
        m = Matrix([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
        q = qr(m).q
        gram = q.T @ q
        for i in range(q.cols):
            for j in range(q.cols):
                assert gram[i][j] == pytest.approx(1 if i == j else 0, abs=1e-9)

    def test_r_is_upper_triangular(self):
        m = Matrix([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
        r = qr(m).r
        for i in range(1, r.rows):
            for j in range(i):
                assert r[i][j] == pytest.approx(0, abs=1e-9)

    def test_identity_decomposes_to_identity(self):
        decomp = qr(Matrix([[1, 0], [0, 1]]))
        assert decomp.q @ decomp.r == Matrix([[1, 0], [0, 1]])

    def test_linearly_dependent_columns_raise(self):
        with pytest.raises(DependentVectorsError, match="linearly independent"):
            qr(Matrix([[1, 2], [2, 4]]))


class TestQRDecompositionDisplay:
    """Test the string representations of QRDecomposition."""

    def test_repr_is_compact(self):
        decomp = qr(Matrix([[1, 0], [0, 1]]))
        assert repr(decomp) == "QRDecomposition(shape=2×2, steps=2)"

    def test_str_mentions_relationship_and_steps(self):
        text = str(qr(Matrix([[1, 1], [0, 1]])))
        assert "A = Q @ R" in text
        assert "Step 1" in text
        assert "normalize" in text
