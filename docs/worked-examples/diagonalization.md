# Diagonalize a 3×3 Matrix

This worked example diagonalizes a matrix with three distinct integer
eigenvalues, then uses the factorization to compute a matrix power. The
background is in [Eigenvalues and Eigenvectors](../user-guide/eigenvalues.md)
and [Exact Arithmetic](../user-guide/exact-arithmetic.md).

## Problem

Diagonalize

```text
A = [[3, 2, 0],
     [1, 4, 0],
     [0, 0, 1]]
```

and use `A = P D P⁻¹` to compute `A⁵`.

## Step 1: Set up the matrix

`exact_matrix` stores every entry of A as a `Fraction`. The eigenvectors come
back as integers either way, so Step 4 converts P before it inverts it.

```python
import panchi as pan

A = pan.exact_matrix([[3, 2, 0],
                      [1, 4, 0],
                      [0, 0, 1]])
print(A)
```

```text
[[3, 2, 0],
 [1, 4, 0],
 [0, 0, 1]]
```

## Step 2: Find the eigenvalues and eigenvectors

`eigen` builds the characteristic polynomial, solves it exactly, and returns
one eigenspace per eigenvalue.

```python
result = pan.eigen(A)
print(result)
```

```text
Eigenvalues of 3×3 matrix
det(A - λI) = -λ³ + 8λ² - 17λ + 10 = -(λ - 1)(λ - 2)(λ - 5)

λ = 1  (algebraic multiplicity 1, geometric multiplicity 1)
  v = [0, 0, 1]
λ = 2  (algebraic multiplicity 1, geometric multiplicity 1)
  v = [-2, 1, 0]
λ = 5  (algebraic multiplicity 1, geometric multiplicity 1)
  v = [1, 1, 0]

Diagonalizable: yes
```

```python
print(result.eigenvalues)
print(result.is_diagonalizable)
```

```text
[1, 2, 5]
True
```

The eigenvalues are distinct, so the three eigenvectors are independent and
the matrix is diagonalizable.

## Step 3: Build P and D

`diagonalization()` returns P with the eigenvectors as columns and D with the
matching eigenvalues on its diagonal.

```python
P, D = result.diagonalization()
print(P)
```

```text
[[0, -2, 1],
 [0, 1, 1],
 [1, 0, 0]]
```

```python
print(D)
```

```text
[[1, 0, 0],
 [0, 2, 0],
 [0, 0, 5]]
```

## Step 4: Invert P exactly

`inverse(P)` divides during row reduction, so convert P to an exact matrix
first. Then `P_inverse` keeps fractions instead of rounding them.

```python
from panchi.algorithms import inverse

P_exact = pan.exact_matrix(P.data)
P_inverse = inverse(P_exact).inverse
print(P_inverse)
```

```text
[[0, 0, 1],
 [-1/3, 1/3, 0],
 [1/3, 2/3, 0]]
```

## Step 5: Check the factorization

```python
print(P_exact @ D @ P_inverse)
```

```text
[[3, 2, 0],
 [1, 4, 0],
 [0, 0, 1]]
```

```python
print(P_exact @ D @ P_inverse == A)
```

```text
True
```

## Step 6: Compute A⁵

Since `A = P D P⁻¹`, powers become `Aᵏ = P Dᵏ P⁻¹`. The matrix D is diagonal,
so `D ** 5` raises each diagonal entry to the fifth power.

```python
power = 5
A_from_diagonalization = P_exact @ (D ** power) @ P_inverse
print(A_from_diagonalization)
```

```text
[[1063, 2062, 0],
 [1031, 2094, 0],
 [0, 0, 1]]
```

```python
print(A ** power)
print(A_from_diagonalization == A ** power)
```

```text
[[1063, 2062, 0],
 [1031, 2094, 0],
 [0, 0, 1]]
True
```

## What the output means

The columns of P are eigenvectors and the diagonal entries of D are their
eigenvalues, in the same order. That makes `A = P D P⁻¹`, and the factorization
turns a matrix power into three easy operations: multiply by P, raise each
eigenvalue to the power, and multiply by P⁻¹. Both routes produce the same
integer matrix, entry for entry, with no rounding.

## Check your answer

The checks confirm the factorization, the matrix power, and the eigenvector
equations.

```python
assert P_exact @ D @ P_inverse == A
assert A_from_diagonalization == A ** power

for value, vector in result.pairs:
    assert A @ vector == value * vector

print("all checks passed")
```

```text
all checks passed
```
