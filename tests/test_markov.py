from fractions import Fraction

import pytest

from panchi import (
    Matrix,
    SteadyStateResult,
    Vector,
    exact_matrix,
    exact_vector,
    identity,
    is_stochastic,
    markov_chain,
    steady_state,
)

TWO_STATE = exact_matrix([["6/10", "3/10"], ["4/10", "7/10"]])
# Lay 4.9, Example 3 (and 5.2): steady state (.3, .6, .1).
VOTERS = exact_matrix(
    [["5/10", "2/10", "3/10"], ["3/10", "8/10", "3/10"], ["2/10", "0", "4/10"]]
)


class TestIsStochastic:
    """is_stochastic()."""

    def test_exact_two_state(self):
        assert is_stochastic(TWO_STATE) is True

    def test_lay_three_state(self):
        assert is_stochastic(VOTERS) is True

    def test_identity(self):
        assert is_stochastic(identity(3)) is True

    def test_column_not_summing_to_one(self):
        assert is_stochastic(Matrix([[0.5, 0.5], [0.4, 0.5]])) is False

    def test_rows_summing_to_one_is_not_column_stochastic(self):
        assert is_stochastic(exact_matrix([["1/2", "1/2"], ["1/4", "3/4"]])) is False

    def test_negative_entry(self):
        assert is_stochastic(Matrix([[1.5, 0], [-0.5, 1]])) is False

    def test_non_square_is_false(self):
        assert is_stochastic(Matrix([[1, 0], [0, 1], [0, 0]])) is False

    def test_float_rounding_needs_tolerance(self):
        P = Matrix([[0.7, 0.0, 0.0], [0.2, 1.0, 0.0], [0.1, 0.0, 1.0]])
        assert is_stochastic(P) is False
        assert is_stochastic(P, tolerance=1e-9) is True

    def test_not_a_matrix_raises(self):
        with pytest.raises(TypeError, match="must be a Matrix"):
            is_stochastic([[1, 0], [0, 1]])

    def test_bad_tolerance_raises(self):
        with pytest.raises(ValueError, match="zero or positive"):
            is_stochastic(TWO_STATE, tolerance=-1)
        with pytest.raises(TypeError, match="tolerance must be"):
            is_stochastic(TWO_STATE, tolerance="0")


class TestSteadyState:
    """steady_state()."""

    def test_issue_example_is_exact(self):
        result = steady_state(TWO_STATE)
        assert isinstance(result, SteadyStateResult)
        assert result.vector == Vector([Fraction(3, 7), Fraction(4, 7)])

    def test_lay_example(self):
        q = steady_state(VOTERS).vector
        assert q == exact_vector(["3/10", "6/10", "1/10"])

    @pytest.mark.parametrize("P", [TWO_STATE, VOTERS])
    def test_p_times_q_is_q_exactly(self, P):
        q = steady_state(P).vector
        assert P @ q == q
        assert sum(q[i] for i in range(q.dims)) == 1

    def test_working_is_kept(self):
        result = steady_state(TWO_STATE)
        assert result.difference == TWO_STATE - identity(2)
        assert result.reduction.form == "RREF"
        assert result.null_vector == Vector([Fraction(3, 4), 1])

    def test_absorbing_chain_has_one_steady_state(self):
        P = exact_matrix([["1", "1/2"], ["0", "1/2"]])
        assert steady_state(P).vector == Vector([1, 0])

    def test_non_stochastic_error_names_the_column(self):
        P = exact_matrix([["1/2", "1/2"], ["1/2", "1/4"]])
        with pytest.raises(ValueError, match="Column 1 sums to 3/4, not 1"):
            steady_state(P)

    def test_negative_entry_error_names_the_entry(self):
        with pytest.raises(ValueError, match=r"Entry \[1, 0\] is -1"):
            steady_state(Matrix([[2, 0], [-1, 1]]))

    def test_several_steady_states_raise(self):
        with pytest.raises(ValueError, match="2 independent steady states"):
            steady_state(identity(2))

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="non-square"):
            steady_state(Matrix([[1, 0], [0, 1], [0, 0]]))

    def test_not_a_matrix_raises(self):
        with pytest.raises(TypeError):
            steady_state([[1, 0], [0, 1]])

    def test_str_shows_the_working(self):
        assert str(steady_state(TWO_STATE)) == (
            "Steady state of 2×2 stochastic matrix\n"
            "\n"
            "P - I =\n"
            "[[-2/5, 3/10],\n"
            " [2/5, -3/10]]\n"
            "\n"
            "Null space of P - I: [3/4, 1]\n"
            "Its entries sum to 7/4, so divide by 7/4:\n"
            "q = [3/7, 4/7]"
        )

    def test_repr_and_latex(self):
        result = steady_state(TWO_STATE)
        assert repr(result) == "SteadyStateResult(states=2, vector=[3/7, 4/7])"
        assert result._repr_latex_().startswith("$q = ")
        assert "\\frac{3}{7}" in result._repr_latex_()


class TestMarkovChain:
    """markov_chain()."""

    def test_length_and_values(self):
        states = markov_chain(TWO_STATE, exact_vector([1, 0]), 3)
        assert len(states) == 4
        assert states[0] == exact_vector([1, 0])
        assert states[1] == exact_vector(["3/5", "2/5"])
        assert states[2] == exact_vector(["12/25", "13/25"])
        assert states[3] == TWO_STATE @ states[2]

    def test_zero_steps_returns_only_the_start(self):
        start = exact_vector(["1/2", "1/2"])
        assert markov_chain(TWO_STATE, start, 0) == [start]

    def test_steady_state_does_not_move(self):
        q = steady_state(VOTERS).vector
        assert markov_chain(VOTERS, q, 5) == [q] * 6

    def test_approaches_the_steady_state(self):
        last = markov_chain(TWO_STATE, exact_vector([1, 0]), 30)[-1]
        q = steady_state(TWO_STATE).vector
        assert all(abs(last[i] - q[i]) < Fraction(1, 10**9) for i in range(2))

    def test_float_start_with_tolerance(self):
        P = Matrix([[0.9, 0.5], [0.1, 0.5]])
        states = markov_chain(P, Vector([0.1, 0.2 + 0.7]), 1, tolerance=1e-9)
        assert len(states) == 2

    def test_non_probability_start_raises(self):
        with pytest.raises(ValueError, match="sums to 2, not 1"):
            markov_chain(TWO_STATE, Vector([1, 1]), 1)
        with pytest.raises(ValueError, match=r"start\[0\] is -1"):
            markov_chain(TWO_STATE, Vector([-1, 2]), 1)

    def test_wrong_size_start_raises(self):
        with pytest.raises(ValueError, match="3 entries but P has 2 states"):
            markov_chain(TWO_STATE, Vector([1, 0, 0]), 1)

    def test_bad_steps_raise(self):
        with pytest.raises(ValueError, match="zero or positive"):
            markov_chain(TWO_STATE, Vector([1, 0]), -1)
        with pytest.raises(TypeError, match="steps must be an int"):
            markov_chain(TWO_STATE, Vector([1, 0]), 2.0)
        with pytest.raises(TypeError, match="steps must be an int"):
            markov_chain(TWO_STATE, Vector([1, 0]), True)

    def test_non_vector_start_raises(self):
        with pytest.raises(TypeError, match="start must be a Vector"):
            markov_chain(TWO_STATE, [1, 0], 1)

    def test_non_stochastic_matrix_raises(self):
        with pytest.raises(ValueError, match="not stochastic"):
            markov_chain(Matrix([[1, 1], [1, 1]]), Vector([1, 0]), 1)
