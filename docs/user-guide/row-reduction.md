# Row Reduction

Row reduction is the process of applying elementary row operations to bring a matrix into a standard simplified form. It is the foundation of most of linear algebra: solving systems, computing rank, finding inverses, and performing decompositions all rely on it.

panchi implements two forms — REF and RREF — and returns a result object that records every step.

## Row Echelon Form (REF)

A matrix is in Row Echelon Form when every row's leading entry (pivot) is to the right of the pivot in the row above, and all rows of zeros are at the bottom. This is the result of forward elimination — Gaussian elimination.

```python
import panchi as pan
from panchi.algorithms import ref

A = pan.Matrix([[2, 1, -1],
                [-3, -1, 2],
                [-2, 1, 2]])

reduction = ref(A)
print(reduction.result)
```

## Reduced Row Echelon Form (RREF)

RREF goes further: each pivot is scaled to 1, and all other entries in the pivot column are eliminated. This is Gauss-Jordan elimination, and the result is unique for any given matrix.

```python
from panchi.algorithms import rref

reduction = rref(A)
print(reduction.result)
```

## The Reduction object

Both `ref()` and `rref()` return a `Reduction` object. This object carries more than just the answer:

```python
reduction = rref(A)

print(reduction.result)   # the reduced matrix
print(reduction.rank)     # number of pivot columns
print(reduction.nullity)  # cols - rank (dimension of null space)
print(reduction.pivots)   # list of (row, col) pivot positions
print(reduction.steps)    # ordered list of RowOperation objects
```

Printing the `Reduction` object produces a full step-by-step walkthrough:

```python
print(reduction)
# RREF of 3×3 matrix — 9 steps, rank 3
#
# Step 1: R1 -> R1 + (1.5) * R0
# [[2, 1, -1],
#  [0.0, 0.5, 0.5],
#  [-2, 1, 2]]
# ...
```

This is the primary educational feature of row reduction in panchi. Rather than just returning the answer, it shows the sequence of operations that produced it — the same sequence a student would write out by hand.

## Integer matrices can pick up floats

Clearing an entry below a pivot divides it by the pivot, and RREF divides again to scale pivots that are not already 1. In Python, dividing two `int`s gives a `float`, so the steps and the result can hold floats even when every value is a whole number:

```python
reduction = ref(A)

print(repr(reduction.steps[1]))
# RowAdd(target=2, source=0, scalar=1.0)
print(reduction.result)
# [[2.0, 1.0, -1.0],
#  [0.0, 0.5, 0.5],
#  [0.0, 0.0, -1.0]]
```

Build the matrix with `exact_matrix` to keep every entry a `Fraction`:

```python
exact = pan.exact_matrix([[2, 1, -1],
                          [-3, -1, 2],
                          [-2, 1, 2]])
reduction = ref(exact)

print(repr(reduction.steps[1]))
# RowAdd(target=2, source=0, scalar=1)
print(reduction.result)
# [[2, 1, -1],
#  [0, 1/2, 1/2],
#  [0, 0, -1]]
```

[Exact Arithmetic](exact-arithmetic.md) covers the other ways to write exact fractions.

## Rank and nullity

Rank is the number of pivot columns found during reduction. Nullity is the dimension of the null space, given by the rank-nullity theorem:

$$\text{rank} + \text{nullity} = \text{number of columns}$$

```python
A = pan.Matrix([[1, 2, 3], [2, 4, 6]])  # rank-deficient

reduction = rref(A)
print(reduction.rank)     # 1
print(reduction.nullity)  # 2
```

## Using reduction steps directly

The `steps` attribute is a list of `RowOperation` objects. You can replay them, inspect them, or apply them to other matrices:

```python
for step in reduction.steps:
    print(step)  # prints in standard row operation notation
```

## Inverses by row reduction

When $A$ is square and invertible, Gauss-Jordan elimination reduces it to $I$. The same row operations turn $I$ into $A^{-1}$. On paper you do both at once by reducing the augmented matrix $[A \mid I]$ to $[I \mid A^{-1}]$.

`inverse(A)` reduces $A$, records the row operations, and replays them on $I$. It returns an `InverseResult`. Its `inverse` attribute is the answer and `steps` holds the row operations in order:

```python
A = pan.Matrix([[1, 2], [3, 4]])

result = pan.inverse(A)
print(result.inverse)
# [[-2.0, 1.0],
#  [1.5, -0.5]]

for step in result.steps:
    print(step)
# R1 -> R1 + (-3.0) * R0
# R1 -> -0.5 * R1
# R0 -> R0 + (-2.0) * R1
```

To see the construction yourself, replay the steps on `identity(n)`:

```python
replayed = pan.identity(2)
for step in result.steps:
    replayed = step.apply(replayed)

print(replayed)
# [[-2.0, 1.0],
#  [1.5, -0.5]]
assert replayed == result.inverse
```

`inverse` raises `ValueError` when no inverse exists. For a singular matrix:

```python
pan.inverse(pan.Matrix([[1, 2], [2, 4]]))
# ValueError: Cannot compute the inverse of a singular matrix. Your matrix has rank 1, but must have rank 2. Only matrices with full rank are invertible.
```

For a non-square matrix:

```python
pan.inverse(pan.Matrix([[1, 2, 3], [4, 5, 6]]))
# ValueError: Cannot compute the inverse of a non-square matrix. Your matrix is 2×3; it must be square (n×n).
```

Call `is_invertible(A)` first when you only need to know whether the inverse exists. It returns `True` or `False` instead of raising:

```python
print(pan.is_invertible(A))                             # True
print(pan.is_invertible(pan.Matrix([[1, 2], [2, 4]])))  # False
```

When $\det(A) \neq 0$, the adjugate divided by the determinant gives the same inverse. Here the printed results agree:

```python
print(pan.adjugate(A) * (1 / pan.determinant(A)))
# [[-2.0, 1.0],
#  [1.5, -0.5]]
```

That is $A^{-1} = \operatorname{adj}(A)/\det(A)$. For other matrices, the two methods' float results can differ in the last digit. Row reduction avoids forming cofactors and scales to larger matrices. [Determinants](determinants.md) covers the adjugate and the determinant itself.

`InverseResult` renders as typeset math in Jupyter; see [Rich Display](rich-display.md).

The inverse of an integer matrix can have float entries. Use `exact_matrix` if you need exact fractions, as shown in [Exact Arithmetic](exact-arithmetic.md).
