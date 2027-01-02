# Least Squares

Data points rarely lie on one line. Least squares finds the line that comes closest to them. This page fits `y = c0 + c1*x` to the points `(0, 1)`, `(1, 0)` and `(2, 3)`, using tools you have already met: `solve`, `column_space` and `qr`.

## A system with no solution

Each point gives one equation `c0 + c1*x = y`. Put the coefficients of `c0` and `c1` in the columns of `X`, and the three equations become `X @ c = y`:

```python
import panchi as pan

X = pan.exact_matrix([[1, 0],
                      [1, 1],
                      [1, 2]])
y = pan.exact_vector([1, 0, 3])

print(pan.solve(X, y).status)
```

```text
inconsistent
```

The line through the first two points is `y = 1 - x`. At `x = 2` it gives `-1`, not `3`, so no line passes through all three points.

## The closest point

Every `X @ c` is a combination of the columns of `X`, so it lies in the column space of `X`. Here that is a plane in R³, and `y` is not in it. The best you can do is the point `p = X @ c` of the plane that is closest to `y`.

Call the gap `r = y - p` the residual. Its entries are how far the line misses each point, and its squared length is the sum of those squared misses. Making that sum as small as possible gives the method its name.

At the closest point, `r` is orthogonal to every column of `X`. Otherwise, moving `p` along that column would shorten the gap. In matrix form this says `X.T @ (y - X @ c) = 0`, which rearranges to the normal equations:

`X.T @ X @ c = X.T @ y`

When the columns of `X` are independent, `X.T @ X` is invertible, so there is exactly one solution. The columns `[1, 1, 1]` and `[0, 1, 2]` are independent, and [exact entries](exact-arithmetic.md) keep the answer in fractions:

```python
c = pan.solve(X.T @ X, X.T @ y).solution
p = X @ c
r = y - p

print(c)
print(p)
print(r)
```

```text
[1/3, 1]
[1/3, 4/3, 7/3]
[2/3, -4/3, 2/3]
```

The best line is `y = 1/3 + x`. Check that the residual is orthogonal to both columns, and so to the whole [column space](vector-spaces.md#constructing-subspaces):

```python
print(X.T @ r)
print(pan.contains(pan.orthogonal_complement(pan.column_space(X)), r))
```

```text
[0, 0]
True
```

## The picture

`plot_span` draws the plane, and `gaps` joins `y` to `p` with a dashed line:

```python
from panchi.visualizations import Animator3D

Animator3D().plot_span(
    X.col_vectors,
    labels=["1", "x"],
    vectors=[y, p],
    vector_labels=["y", "p"],
    gaps=[(y, p)],
    view="edge",
)
```

<figure class="viz" markdown="span">
  <img src="../../assets/viz/least_squares.png" alt="The plane spanned by the columns of X, with y off the plane, p on it, and a dashed line joining them">
  <figcaption>The columns of <code>X</code> span the plane. The dashed line is the residual <code>r = y - p</code>, and it meets the plane at a right angle.</figcaption>
</figure>

## Check with QR

[`qr`](decompositions.md#qr-decomposition) gives a second route. It factors `X = Q @ R`, where the columns of `Q` are orthonormal and `R` is invertible when the columns of `X` are independent. Put `Q @ R` in place of `X` in the normal equations. Since `Q.T @ Q` is the identity, they become `R.T @ R @ c = R.T @ Q.T @ y`, and cancelling `R.T` leaves:

`R @ c = Q.T @ y`

The columns of `Q` involve √3 and √2, so `qr` returns floats here even though `X` is exact. Compare the two answers with a tolerance:

```python
result = pan.qr(X)
c_qr = pan.solve(result.r, result.q.T @ y).solution

print(all(abs(a - b) < 1e-12 for a, b in zip(c_qr, c)))
```

```text
True
```
