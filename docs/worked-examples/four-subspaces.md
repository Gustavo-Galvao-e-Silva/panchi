# Find the Four Fundamental Subspaces

This worked example finds a basis for each of the four fundamental subspaces
of a 3×4 matrix, then checks the rank-nullity theorem for the matrix and its
transpose. The background is in
[Vector Spaces](../user-guide/vector-spaces.md) and
[Row Reduction](../user-guide/row-reduction.md).

## Problem

Find bases for the column space, the null space, the row space, and the left
null space of

```text
A = [[1, 2, 0, 1],
     [0, 1, 1, 1],
     [1, 3, 1, 2]]
```

and check that `rank(A) + nullity(A) = 4` and `rank(Aᵀ) + nullity(Aᵀ) = 3`.

## Step 1: Set up the matrix

`exact_matrix` stores every entry of A as a `Fraction`, so row reduction stays
exact. See [Exact Arithmetic](../user-guide/exact-arithmetic.md).

```python
import panchi as pan

A = pan.exact_matrix([[1, 2, 0, 1],
                      [0, 1, 1, 1],
                      [1, 3, 1, 2]])
print(A)
```

```text
[[1, 2, 0, 1],
 [0, 1, 1, 1],
 [1, 3, 1, 2]]
```

## Step 2: Find the pivots

Reduce A to reduced row echelon form (RREF). Each pivot is a
`(row, column)` pair, counted from 0.

```python
from panchi.algorithms import rref

reduced = rref(A)
print(reduced.result)
print(reduced.pivots)
```

```text
[[1, 0, -2, -1],
 [0, 1, 1, 1],
 [0, 0, 0, 0]]
[(0, 0), (1, 1)]
```

Two pivots mean the rank is 2. The pivots are in columns 0 and 1, so columns 2
and 3 are free and the nullity is 2.

## Step 3: Basis for the column space

The pivot columns of A form a basis for the column space. `column_space(A)`
builds the span of all four columns, and `basis` keeps the independent ones.

```python
from panchi.algorithms import basis, column_space

column_basis = basis(column_space(A))
for vector in column_basis:
    print(vector)
```

```text
[1, 0, 1]
[2, 1, 3]
```

These are columns 0 and 1 of A itself, not of the RREF. Row operations can
change the column space, so the RREF only tells you which columns of A to take.

## Step 4: Basis for the null space

The null space contains every vector x with `A @ x = 0`. Each free column gives
one basis vector: set that free variable to 1, the other to 0, and solve for
the pivot variables.

```python
from panchi.algorithms import null_space

null_basis = basis(null_space(A))
for vector in null_basis:
    print(vector)
```

```text
[2, -1, 1, 0]
[1, -1, 0, 1]
```

## Step 5: Basis for the row space

`row_space(A)` builds the span of the three rows, and `basis` keeps the
independent ones.

```python
from panchi.algorithms import row_space

row_basis = basis(row_space(A))
for vector in row_basis:
    print(vector)
```

```text
[1, 2, 0, 1]
[0, 1, 1, 1]
```

Row operations keep the row space the same, so the two nonzero rows of the RREF
are another basis for it.

## Step 6: Basis for the left null space

The left null space is the null space of Aᵀ. Its vectors hold the weights that
combine the rows of A into the zero vector.

```python
left_null_basis = basis(null_space(A.T))
for vector in left_null_basis:
    print(vector)
```

```text
[-1, -1, 1]
```

The weights say that `-row 0 - row 1 + row 2 = 0`, so row 2 is the sum of the
other two rows.

## Step 7: Check rank-nullity

```python
print(f"A:  {pan.rank(A)} + {pan.nullity(A)} = {A.cols}")
print(f"Aᵀ: {pan.rank(A.T)} + {pan.nullity(A.T)} = {A.rows}")
```

```text
A:  2 + 2 = 4
Aᵀ: 2 + 1 = 3
```

## What the output means

A maps vectors with 4 components to vectors with 3 components. The row space
and the null space hold vectors with 4 components, and their dimensions add up
to 4. The column space and the left null space hold vectors with 3 components,
and their dimensions add up to 3. The row space and the column space both have
dimension 2, which is the rank.

## Check your answer

The checks confirm that each basis is independent, that the null-space vectors
solve their systems, and that the column and row bases span the right spaces.

```python
from panchi.algorithms import same_subspace

for found in [column_basis, null_basis, row_basis, left_null_basis]:
    assert pan.rank(pan.VectorSpace(found)) == len(found)

for vector in null_basis:
    assert A @ vector == pan.zero_vector(3)

for vector in left_null_basis:
    assert A.T @ vector == pan.zero_vector(4)

assert same_subspace(pan.VectorSpace(column_basis), column_space(A))
assert same_subspace(pan.VectorSpace(row_basis), row_space(A))
assert len(row_basis) + len(null_basis) == A.cols
assert len(column_basis) + len(left_null_basis) == A.rows

print("all checks passed")
```

```text
all checks passed
```
