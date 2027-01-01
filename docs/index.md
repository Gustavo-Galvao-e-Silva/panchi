# panchi

**panchi** is a Python-native linear algebra library designed for learning, experimentation, and visual intuition.

The goal is not performance. The goal is **clarity**.

<figure class="viz" markdown="span">
  <video class="viz-light" src="assets/viz/transform_shear_light.mp4" aria-label="A coordinate grid shearing under a 2x2 matrix, with the basis vectors following along" autoplay loop muted playsinline></video>
  <video class="viz-dark" src="assets/viz/transform_shear_dark.mp4" aria-label="A coordinate grid shearing under a 2x2 matrix, with the basis vectors following along" autoplay loop muted playsinline></video>
  <figcaption>A shear, drawn by panchi — the whole plane morphing under <code>Matrix([[1, 1], [0, 1]])</code>. Every visual on this site is generated with panchi's own animators.</figcaption>
</figure>

If you have ever used NumPy or SciPy and wondered *what the library is actually doing*, panchi is for you. Every algorithm is implemented directly in readable Python, every operation returns something you can inspect, and error messages are written to teach rather than just report.

panchi's central philosophy can be summed up in the following points:

* **Built for education:** the project's central aim is to allow for people to learn the beauty of linear algebra.
* **Made for tinkering:** all design decisions - from the name to the code - are made to encourage building and taking things apart.
* **Clarity is queen:** code should be as clear as possible, avoiding terse, overly pythonic notation and obscure algorithms so the central idea is clear-as-day.

---

## Where to start

If you are new to panchi, begin with the [Getting started](quickstart.md) — it covers the core ideas in a few minutes.

If you are looking for a specific function or class, go straight to the [API Reference](api/panchi.md).

If you want to understand the concepts behind the code, the [User Guide](user-guide/vectors.md) walks through each part of the library with worked examples and mathematical context.

---

## What panchi covers

- `Vector` and `Matrix` numeric primitives with natural operator syntax
- Exact fractions that stay exact through every algorithm
- Factory functions: identity and zero matrices, diagonal, rotation matrices, and more
- `VectorSpace` subspaces: span, basis, rank, the fundamental subspaces, and orthogonal complements
- Elementary row operations as first-class objects
- Row reduction to REF and RREF
- LU and QR decomposition (QR via Gram-Schmidt)
- Singular value decomposition (one-sided Jacobi) with rank-k approximation for image compression
- Exact eigenvalues and eigenvectors for 2×2 and 3×3 matrices, including irrational and complex ones, plus a numerical QR algorithm for any size
- Matrix inverse and linear system solving (with an optional numerical tolerance)
- Determinants step by step: cofactor expansion, row reduction, the adjugate, and Cramer's rule
- Rich result formats for algorithms, allowing for step-by-step inspection
- [2D and 3D visualization](user-guide/visualizations.md) of vectors, linear transformations, and spans via Matplotlib, with optional Manim backend

---

## Links

* [**Source code**](https://github.com/Gustavo-Galvao-e-Silva/panchi)
* [**PyPI page**](https://pypi.org/project/panchi/)
