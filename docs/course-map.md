# Course Map

This page follows a typical first course in linear algebra, roughly in the order of Lay, Strang
and Georgia Tech's MATH 1554, and maps each topic to panchi. Each row lists the functions to use,
a guide to read, and one line to try. The snippets assume `import panchi as pan`; the value after
the arrow is what the line returns.

| Course topic | panchi functions and results | Guide | Try it |
| --- | --- | --- | --- |
| Linear systems | `solve`, `Solution.status`, `Solution.solution` | [Solving Systems](user-guide/solving-systems.md) | `pan.solve(pan.Matrix([[2, 1], [1, 1]]), pan.Vector([3, 2])).status` → `'unique'` |
| Row reduction | `ref`, `rref`, `Reduction`, `RowSwap`, `RowScale`, `RowAdd` | [Row Reduction](user-guide/row-reduction.md), [Row Operations](user-guide/row-operations.md) | `pan.algorithms.rref(pan.Matrix([[1, 2], [2, 4]])).rank` → `1` |
| Vectors and span | `Vector`, `span`, `contains` | [Vectors](user-guide/vectors.md), [Vector Spaces](user-guide/vector-spaces.md#constructing-subspaces) | `pan.contains(pan.span([pan.Vector([1, 2]), pan.Vector([2, 4])]), pan.Vector([3, 6]))` → `True` |
| Linear independence | `rank`, `nullity` | [Vector Spaces](user-guide/vector-spaces.md#rank-dimension-of-the-span), [Matrices](user-guide/matrices.md#rank-invertibility-and-symmetry) | `pan.rank(pan.Matrix([[1, 2], [2, 4]]))` → `1` |
| Matrix algebra | `Matrix`, `@`, `.T`, `inverse`, `identity` | [Matrices](user-guide/matrices.md#matrix-multiplication), [Exact Arithmetic](user-guide/exact-arithmetic.md#inverse) | `(pan.Matrix([[1, 2], [3, 4]]) @ pan.Vector([5, 6])).to_list()` → `[17, 39]` |
| Linear transformations | `@`, `rotation_matrix_2d`, `rotation_matrix_3d`, `vector_column_matrix` | [Linear Transformations](user-guide/transformations.md#applying-a-transformation) | `(pan.Matrix([[1, 1], [0, 1]]) @ pan.Vector([2, 3])).to_list()` → `[5, 3]` |
| LU factorization | `lu`, `LUDecomposition` | [Decompositions](user-guide/decompositions.md#lu-decomposition) | `pan.lu(pan.Matrix([[2, 1], [4, 3]])).upper.to_list()` → `[[2, 1], [0.0, 1.0]]` |
| Determinants | `determinant`, `cofactor_expansion`, `determinant_by_reduction`, `cramer`, `adjugate` | [Determinants](user-guide/determinants.md) | `print(pan.determinant_by_reduction(pan.Matrix([[0, 2], [3, 4]])).determinant)` → `-6` |
| Vector spaces and subspaces | `VectorSpace`, `column_space`, `row_space`, `null_space`, `basis`, `is_full_rank` | [Vector Spaces](user-guide/vector-spaces.md) | `pan.rank(pan.null_space(pan.Matrix([[1, 2, 3], [4, 5, 6]])))` → `1` |
| Eigenvalues and eigenvectors | `eigen`, `eigen_qr`, `characteristic_polynomial`, `EigenResult` | [Eigenvalues](user-guide/eigenvalues.md) | `pan.eigen(pan.Matrix([[2, 1], [1, 2]])).eigenvalues` → `[1, 3]` |
| Diagonalization | `EigenResult.diagonalization`, `EigenResult.is_diagonalizable` | [Eigenvalues](user-guide/eigenvalues.md#multiplicities-and-diagonalization) | `pan.eigen(pan.Matrix([[2, 1], [1, 2]])).diagonalization()[1].to_list()` → `[[1, 0], [0, 3]]` |
| Orthogonality | `dot`, `vector_projection`, `gram_schmidt`, `orthogonal_complement` | [Vectors](user-guide/vectors.md#dot-product), [Vector Spaces](user-guide/vector-spaces.md#orthogonal-complement) | `pan.vector_projection(pan.Vector([3, 4]), pan.Vector([1, 0])).to_list()` → `[3.0, 0.0]` |
| QR decomposition | `qr`, `QRDecomposition` | [Decompositions](user-guide/decompositions.md#qr-decomposition) | `pan.qr(pan.Matrix([[1, 0], [1, 1], [0, 1]])).q.shape` → `(3, 2)` |
| Singular value decomposition | `svd`, `SVDResult` | [Decompositions](user-guide/decompositions.md#singular-value-decomposition-svd) | `pan.svd(pan.Matrix([[3, 0], [0, 4]])).sigma` → `[4.0, 3.0]` |

## Gaps

These pieces of a standard course are still missing:

- **Least squares solver.** [Least Squares](user-guide/least-squares.md) shows the method with `solve` and `qr`; there is no dedicated solver yet. Feature: [#179](https://github.com/Gustavo-Galvao-e-Silva/panchi/issues/179).
- **Change of basis and coordinates.** There is no coordinate-vector or transition-matrix helper; [Change of Basis](user-guide/change-of-basis.md) does it with `solve` and `inverse`. Feature: [#183](https://github.com/Gustavo-Galvao-e-Silva/panchi/issues/183).
- **Projection onto a subspace.** `vector_projection` projects onto the line spanned by one vector. There is no helper for projecting onto a subspace spanned by several vectors. Feature: [#180](https://github.com/Gustavo-Galvao-e-Silva/panchi/issues/180).
- **Orthogonality guide.** The functions exist, but there is no user-guide page for them yet. Docs: [#171](https://github.com/Gustavo-Galvao-e-Silva/panchi/issues/171).
