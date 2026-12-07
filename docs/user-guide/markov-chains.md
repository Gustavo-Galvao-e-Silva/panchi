# Markov Chains

A Markov chain moves between states with fixed probabilities. Column $j$ of a **stochastic matrix** $P$ holds the probabilities of going from state $j$ to each state, so every column is non-negative and sums to 1. If $x_k$ is the probability vector after $k$ steps, the next one is $x_{k+1} = P x_k$.

Use `exact_matrix` so the probabilities are fractions and every answer comes out exactly:

```python
import panchi as pan

P = pan.exact_matrix([["6/10", "3/10"],
                      ["4/10", "7/10"]])

print(pan.is_stochastic(P))   # True
```

## Running the chain

`markov_chain` returns the probability vectors $x_0, x_1, \dots, x_k$, starting with the one you pass in:

```python
for x in pan.markov_chain(P, pan.exact_vector([1, 0]), 3):
    print(x)
```

```text
[1, 0]
[3/5, 2/5]
[12/25, 13/25]
[111/250, 139/250]
```

## The steady state

A steady state is a probability vector $q$ that $P$ leaves alone: $Pq = q$. Moving $q$ to one side gives $(P - I)q = 0$, so $q$ is in the null space of $P - I$. `steady_state` row reduces $P - I$, takes the null-space vector and divides it by the sum of its entries so they add up to 1:

```python
result = pan.steady_state(P)
print(result)
```

```text
Steady state of 2×2 stochastic matrix

P - I =
[[-2/5, 3/10],
 [2/5, -3/10]]

Null space of P - I: [3/4, 1]
Its entries sum to 7/4, so divide by 7/4:
q = [3/7, 4/7]
```

Because the arithmetic is exact, the check holds with `==`:

```python
q = result.vector
assert P @ q == q
```

The working is kept on the result as `difference` ($P - I$), `reduction` (its RREF) and `null_vector` (before scaling).

## When something is wrong

`steady_state` and `markov_chain` check $P$ first and say which column or entry is the problem:

```python
pan.steady_state(pan.exact_matrix([["1/2", "1/2"], ["1/2", "1/4"]]))
# ValueError: Cannot compute the steady state: P is not stochastic.
# Column 1 sums to 3/4, not 1; ...
```

A chain that splits into parts that never reach each other, such as the identity matrix, has more than one steady state, and `steady_state` raises an error that says how many.

With float entries, column sums like `0.7 + 0.2 + 0.1` are not exactly 1 in floating point. Pass a small `tolerance` (for example `1e-9`) to `is_stochastic`, `steady_state` or `markov_chain`, or use `exact_matrix` instead.
