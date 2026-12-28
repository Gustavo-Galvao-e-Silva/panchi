# Change of Basis

A vector like `[3, 1]` means three steps along the x-axis and one along the y-axis. That description uses the standard basis. Pick two other independent vectors and the same arrow's coordinates can change. This page shows how to convert between the two descriptions, and what happens to a matrix when you do.

## Coordinates relative to a basis

Take a basis of the plane: `b1 = [1, 1]` and `b2 = [1, -1]`. A basis is a set of independent vectors that spans the space, so every vector is a unique combination of them. Put the basis vectors in the columns of a matrix:

```python
import panchi as pan

b1 = pan.Vector([1, 1])
b2 = pan.Vector([1, -1])
B = pan.vector_column_matrix([b1, b2])

print(B)
# [[1, 1],
#  [1, -1]]
```

<figure class="viz" markdown="span">
  <video class="viz-light" src="../../assets/viz/change_of_basis_light.mp4" aria-label="A coordinate grid deforming so the standard basis vectors land on the columns of the basis matrix" autoplay loop muted playsinline></video>
  <video class="viz-dark" src="../../assets/viz/change_of_basis_dark.mp4" aria-label="A coordinate grid deforming so the standard basis vectors land on the columns of the basis matrix" autoplay loop muted playsinline></video>
  <figcaption><code>animate_transform(B)</code>, the basis matrix <code>B</code> acting on the plane. Its columns are the new basis vectors, so the grid shows what the coordinates mean.</figcaption>
</figure>

The columns of `B` are where the standard basis vectors land, so multiplying by `B` converts coordinates in the new basis into standard coordinates. To go the other way, write `[v]_B` for the coordinates of `v` in the new basis and solve `B @ [v]_B == v`:

```python
v = pan.Vector([3, 1])
print(pan.solve(B, v).solution)  # [2.0, 1.0]
```

[`solve()`](solving-systems.md) divides while it eliminates, so integer input gives float coordinates here. Swap in [`exact_matrix`](exact-arithmetic.md#factory-functions) when you want `Fraction`s:

```python
B_exact = pan.exact_matrix([[1, 1], [1, -1]])
coords = pan.solve(B_exact, v).solution

print(coords)            # [2, 1]
print(B_exact @ coords)  # [3, 1]
assert B_exact @ coords == v
```

So `[3, 1]` is `2·b1 + 1·b2`. Both bases describe the same vector: multiplication by `B` takes new coordinates back to standard ones, and `solve()` takes a standard vector to new coordinates.

## The matrix of a transformation in a new basis

A matrix `A` acts on standard coordinates. To apply the same transformation to coordinates in the B basis, move the vector to standard coordinates with `B`, apply `A`, and move the result back with `B⁻¹`:

`A_in_B = B⁻¹ A B`

The result is similar to `A`: same eigenvalues, same determinant, same trace, but usually different entries.

```python
A = pan.Matrix([[1, 2],
                [2, 1]])

A_in_B = pan.inverse(B_exact).inverse @ A @ B_exact

print(A_in_B)
# [[3, 0],
#  [0, -1]]
```

`inverse()` divides too, so the exact basis keeps this product exact. For this basis the new matrix is diagonal: it scales `b1` by 3 and flips `b2`. Most bases give a matrix that is not diagonal. Check that on the basis vectors themselves:

```python
print(A @ b1)  # [3, 3]
print(A @ b2)  # [-1, 1]
```

The first result is `3·b1` and the second is `-1·b2`, which is where the diagonal entries come from. In the B basis the transformation is two independent stretches, while in the standard basis it mixes x and y.

Apply it directly to coordinates, then convert back to check:

```python
print(A_in_B @ coords)              # [6, -1]
print(B_exact @ (A_in_B @ coords))  # [5, 7]
print(A @ v)                        # [5, 7]
assert B_exact @ A_in_B == A @ B_exact
```

The two routes agree because `B_exact @ A_in_B == A @ B_exact`, which is what the last line checks.

## Eigenvectors as a basis

When a 2×2 matrix `A` has two independent eigenvectors, they form a basis of their own. In that basis the matrix of `A` is diagonal, with the eigenvalues on the diagonal. This is the change-of-basis formula with `B = P`:

```python
P, D = pan.eigen(A).diagonalization()
print(D)
# [[-1, 0],
#  [0, 3]]
assert A @ P == P @ D
```

The columns of `P` point along `b2` and `b1`, in that order, because panchi lists real eigenvalues in ascending order and the diagonal of `D` follows the columns of `P`. So `D` is `A_in_B` with its diagonal reversed. [Eigenvalues](eigenvalues.md#multiplicities-and-diagonalization) covers how panchi finds `P` and `D`, and the matrices where no such basis exists.
