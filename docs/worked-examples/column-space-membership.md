# Is b in the Column Space of A?

This worked example decides whether a vector b lies in the column space of a
matrix A, and writes b as a combination of the columns when it does. The
background is in [Solving Linear Systems](../user-guide/solving-systems.md) and
[Vector Spaces](../user-guide/vector-spaces.md).

## Problem

Let

```text
A = [[1, 2, 3],
     [2, 4, 6],
     [1, 1, 1]]
```

Decide whether `b_in = [3, 6, 2]` and `b_out = [1, 0, 0]` lie in `Col(A)`. If a
vector does, write it as a combination of the columns of A.

## Step 1: Set up the matrix and vectors

`exact_matrix` and `exact_vector` store every entry as a `Fraction`, so row
reduction stays exact. See
[Exact Arithmetic](../user-guide/exact-arithmetic.md).

```python
import panchi as pan

A = pan.exact_matrix([[1, 2, 3],
                      [2, 4, 6],
                      [1, 1, 1]])
b_in = pan.exact_vector([3, 6, 2])
b_out = pan.exact_vector([1, 0, 0])
```

## Step 2: Build the augmented matrix for b_in

A combination of the columns of A is a product `A @ x`, so b is in `Col(A)`
exactly when `A @ x = b` has a solution. To find out, append b to A as a fourth
column. `vector_column_matrix` builds a matrix from a list of column vectors.

```python
augmented_in = pan.vector_column_matrix(A.col_vectors + [b_in])
print(augmented_in)
```

```text
[[1, 2, 3, 3],
 [2, 4, 6, 6],
 [1, 1, 1, 2]]
```

## Step 3: Row-reduce the system for b_in

Each pivot is a `(row, column)` pair, counted from 0.

```python
from panchi.algorithms import rref

reduction_in = rref(augmented_in)
print(reduction_in.result)
print(reduction_in.pivots)
```

```text
[[1, 0, -1, 1],
 [0, 1, 2, 1],
 [0, 0, 0, 0]]
[(0, 0), (1, 1)]
```

The last column, which holds b, has no pivot. The system is consistent, so
`b_in` lies in `Col(A)`.

Column 2 has no pivot either, so its variable is free. Setting it to 0 leaves
the last column of the first two rows as the other two weights: `x = [1, 1, 0]`.

## Step 4: Write b_in as a combination of the columns

The weights in x say to take one copy of column 0, one copy of column 1, and
none of column 2.

```python
first, second, third = A.col_vectors
combination = 1 * first + 1 * second + 0 * third
print(combination)
print(combination == b_in)
```

```text
[3, 6, 2]
True
```

## Step 5: Row-reduce the system for b_out

```python
reduction_out = rref(pan.vector_column_matrix(A.col_vectors + [b_out]))
print(reduction_out.result)
print(reduction_out.pivots)
```

```text
[[1, 0, -1, 0],
 [0, 1, 2, 0],
 [0, 0, 0, 1]]
[(0, 0), (1, 1), (2, 3)]
```

This time the last column has a pivot. The bottom row reads `0 = 1`, so the
system is inconsistent and `b_out` is not in `Col(A)`.

## Step 6: Compare with solve

`solve` runs the same test and reports every solution at once.

```python
print(pan.solve(A, b_in))
```

```text
Solution to 3×3 system — infinite

x = [1, 1, 0] + t·[1, -2, 1]
```

```python
print(pan.solve(A, b_out).status)
```

```text
inconsistent
```

## What the output means

The second row of A is twice the first row, so every vector in `Col(A)` has a
second entry that is twice its first entry. `b_in = [3, 6, 2]` fits that
pattern and `b_out = [1, 0, 0]` does not.

The combination for `b_in` is not unique. Each value of t in the output of
`solve` gives another valid set of weights. For example, `t = 1` gives
`[2, -1, 1]`.

## Check your answer

The checks confirm the combination, a second set of weights, and both
memberships.

```python
from panchi.algorithms import column_space, contains

assert A @ pan.Vector([1, 1, 0]) == b_in
assert A @ pan.Vector([2, -1, 1]) == b_in
assert contains(column_space(A), b_in)
assert not contains(column_space(A), b_out)

print("all checks passed")
```

```text
all checks passed
```
