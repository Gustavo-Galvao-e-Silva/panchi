# Orthogonality and Projections

Two vectors are orthogonal when their dot product is zero. This page uses one example in R³, a plane and a point off it, to show projections and Gram-Schmidt.

## Orthogonal vectors

Take `a`, `b` and `n` below. The vectors `a` and `b` are not orthogonal to each other, but `n` is orthogonal to both:

```python
import panchi as pan

a = pan.exact_vector([1, 1, 0])
b = pan.exact_vector([0, 1, 1])
n = pan.exact_vector([1, -1, 1])

print(pan.dot(a, b))
print(pan.dot(a, n))
print(pan.dot(b, n))
```

```text
1
0
0
```

## Projection onto a vector

`vector_projection(b, a)` is the closest point to `b` on the line spanned by `a`. It computes `p = (b·a / a·a) a`, so `a` must not be the zero vector:

```python
p = pan.vector_projection(b, a)
r = b - p

print(p)
print(r)
print(pan.dot(r, a))
```

```text
[1/2, 1/2, 0]
[-1/2, 1/2, 1]
0
```

In exact arithmetic, the residual `r = b - p` is always orthogonal to `a`, because `a·a` cancels:

`r·a = b·a - (b·a / a·a)(a·a) = 0`

## Gram-Schmidt

`gram_schmidt` repeats that step. It takes independent vectors and subtracts from each one its projections onto the orthogonal vectors already built. Here the second output is the residual `r` from above:

```python
g = pan.gram_schmidt([a, b], normalize=False)

print(g[0])
print(g[1])
```

```text
[1, 1, 0]
[-1/2, 1/2, 1]
```

The outputs are orthogonal and span the same plane as `a` and `b`. By default, `gram_schmidt` also divides each output by its length to give unit vectors. Here the lengths are irrational, so normalization produces floats. `normalize=False` returns the vectors before that division, which keeps the fractions.

### Dependent vectors

If a vector depends on the earlier ones, subtracting its projections leaves the zero vector. It has no direction to normalize, so `gram_schmidt` raises an error, even with `normalize=False`. Take a basis of the span first:

```python
vectors = [a, b, a + b]

for vector in pan.basis(pan.span(vectors)):
    print(vector)
```

```text
[1, 1, 0]
[0, 1, 1]
```

Use [exact entries](exact-arithmetic.md) for this. With `int` or float entries, the division gives floats, so rounding can leave a tiny nonzero remainder, and `gram_schmidt` then returns a meaningless direction instead of raising an error.

## Projection onto a plane

Let `W` be the plane spanned by `a` and `b`, and let `y = [2, 2, 3]`, which is not in `W`. To find the closest point to `y` in `W`, add its projections onto the orthogonal vectors `g[0]` and `g[1]`:

```python
y = pan.exact_vector([2, 2, 3])
p = pan.vector_projection(y, g[0]) + pan.vector_projection(y, g[1])

print(p)
print(y - p)
```

```text
[1, 3, 2]
[1, -1, 1]
```

The residual is `n`, which is orthogonal to both `a` and `b`, so it lies in the [orthogonal complement](vector-spaces.md#orthogonal-complement) of `W`:

```python
W = pan.span([a, b])

print(pan.contains(pan.orthogonal_complement(W), y - p))
```

```text
True
```

The sum needs an orthogonal basis. `a` and `b` overlap, so adding the projections onto them gives a different point:

```python
print(pan.vector_projection(y, a) + pan.vector_projection(y, b))
```

```text
[2, 9/2, 5/2]
```

## The same projection with QR

[`qr`](decompositions.md#qr-decomposition) runs Gram-Schmidt on the columns of a matrix, so the columns must be independent. The columns of `q` are then an orthonormal basis of `W`. Each entry of `q.T @ y` is the dot product of `y` with one column, and `q @ (q.T @ y)` adds up the projections. Lengths are 1, so there is nothing to divide by:

```python
A = pan.vector_column_matrix([a, b])
q = pan.qr(A).q
p_qr = q @ (q.T @ y)

print(all(abs(s - t) < 1e-12 for s, t in zip(p_qr, p)))
```

```text
True
```

The comparison uses a tolerance because `q` holds floats here.

## The picture

`plot_span` draws the plane, and `gaps` joins `y` to `p` with a dashed line:

```python
from panchi.visualizations import Animator3D

Animator3D().plot_span(
    [a, b],
    labels=["a", "b"],
    vectors=[y, p],
    vector_labels=["y", "p"],
    gaps=[(y, p)],
    view="edge",
)
```

<figure class="viz" markdown="span">
  <img src="../../assets/viz/orthogonal_projection.png" alt="The plane spanned by a and b, with y off the plane, p on it, and a dashed line joining them">
  <figcaption>The plane <code>W</code> spanned by <code>a</code> and <code>b</code>. The dashed line is the residual <code>y - p</code>, and it meets the plane at a right angle.</figcaption>
</figure>

[Least Squares](least-squares.md) uses this projection to fit a line to data.
