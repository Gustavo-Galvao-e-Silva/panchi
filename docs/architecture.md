# Architecture

This page follows one feature, `cramer`, from the algorithm to the release. Use
it as a checklist when you add your own. The process rules live in
[Contributing](contributing.md).

## 1. Layers

| Layer | Path | Holds |
| --- | --- | --- |
| Primitives | `panchi/primitives/` | `Vector`, `Matrix`, `VectorSpace`, and factory functions |
| Algorithms | `panchi/algorithms/` | Free functions and result classes |
| Symbolic | `panchi/symbolic/` | `QuadraticNumber`, `Polynomial`, exact roots |
| Utils | `panchi/utils/` | `parse_scalar`, LaTeX builders, deprecation, validation |
| Visualizations | `panchi/visualizations/` | `Animator2D`/`Animator3D` facade over backends |

`cramer` lives in `panchi/algorithms/matrix_operations.py`, next to
`determinant`, `cofactor_expansion`, `adjugate`, and `inverse`. Algorithms use
the primitives and `panchi/utils/`; visualizations add a drawing layer.

## 2. The function

`cramer` is a free function, not a method:

```python
def cramer(A: Matrix, b: Vector) -> CramerResult:
```

Start with validation. `cramer` calls `_require_square_matrix`, defined in
`panchi/algorithms/matrix_operations.py`:

```python
_require_square_matrix(A, "Cramer's rule solution")
```

The helper raises `TypeError` for a non-`Matrix` and `ValueError` for a
non-square one, with the shape in the `ValueError`. `cramer` then checks that
`b` is a `Vector`, that its dimension matches, and that the determinant is not zero:

```python
raise ValueError(
    "Cramer's rule needs det(A) ≠ 0, but det(A) = 0. The system has "
    "either no solution or infinitely many; use solve() instead."
)
```

Other shared checks, such as `_require_non_empty_matrix`, live in
`panchi/utils/validation.py`. Name the value, the shape, and the next step.

`determinant` stays exact for `int` and `Fraction` entries. The final division
follows Python arithmetic, so integer input gives `0.8`; use `Fraction` entries
or build both with `exact_matrix`/`exact_vector` to keep `4/5`. See
[Determinants](user-guide/determinants.md).

## 3. The result class

`CramerResult`, in `panchi/algorithms/results.py`, stores the input in
`original` plus `b`, `determinant`, `replaced`, `replaced_determinants`, and `solution`.

The display contract is three methods:

- `__str__` shows each `x_i = det(A_i) / det(A)` and the final vector.
- `__repr__` is one line: `CramerResult(shape=2×2, solution=[0.8, 1.4])`.
- `_repr_latex_` builds the same working for Jupyter, using
  `matrix_to_latex(..., "vmatrix")`, `scalar_to_latex`, and `aligned_to_latex`
  from `panchi/utils/latex.py`.

LaTeX is additive. `__str__` and `__repr__` stay terminal first, and the core
library adds no display dependency. See [Rich Display](user-guide/rich-display.md).

## 4. Exports

A public name appears in the package's `__all__` list and is imported there:

- `panchi/algorithms/__init__.py` imports `cramer` from `matrix_operations`
  and lists both `"cramer"` and `"CramerResult"` in `__all__`.
- `panchi/__init__.py` imports `cramer` and lists `"cramer"` in `__all__`, so
  `pan.cramer(...)` works.

`CramerResult` comes from `panchi.algorithms`, not `panchi`. Users call
`cramer` by name, but they get a `CramerResult` back from `cramer` and rarely
type its name, so only the function goes top level. A few result classes, such
as `SVDResult`, are top level too.

## 5. Docs

Five places carry the documentation:

- **Docstrings**, NumPy style with a runnable `Examples` section, on `cramer`
  in `panchi/algorithms/matrix_operations.py` and on `CramerResult` in
  `panchi/algorithms/results.py`.
- **API page**, `docs/api/algorithms.md`: `::: panchi.algorithms.cramer` under
  "Determinants step by step", and `::: panchi.algorithms.CramerResult` under "Result types".
- **User guide**, `docs/user-guide/determinants.md`: "Cramer's rule" repeats the example and exact-input tip.
- **Nav**, `mkdocs.yml`: `- Determinants: user-guide/determinants.md` under `User Guide`.
- **Course map**, `docs/course-map.md`: one Determinants row names `cramer`,
  links the guide, and gives one line to try.

pytest runs the docstring examples, such as this one from `cramer`:

```python
>>> print(cramer(Matrix([[2, 1], [1, 3]]), Vector([3, 5])).solution)
[0.8, 1.4]
```

`pytest tests/ panchi` runs them, because `pyproject.toml` sets
`--doctest-modules`. It skips `panchi/visualizations` (`--ignore`), so those
examples are not run. Finish with `mkdocs build --strict` (install `.[docs]`
first). It fails on a link to a missing page or a `:::` target that does not
exist, but not on a missing heading anchor or a public name with no `:::`
entry, so check those by hand.

## 6. Tests

Tests live in the file closest to the topic, not one file per function.
Cramer's tests are in `tests/test_determinant_steps.py`, class `TestCramer`:

- Type errors for a list in place of `Matrix` or `Vector`.
- Value errors for a wrong dimension (`match="one component per row"`) and a
  singular matrix (`match="solve"`).
- The numeric contract: `determinant == 5`, `replaced_determinants == [4, 7]`,
  and the first replaced matrix.
- Exact input: `Fraction` entries give `4/5`. The `str` test uses `int`
  entries and checks the `0.8` in the working.
- `str` and `_repr_latex_` content.

Run the fast loop while you work, then the full checks before a PR:

```bash
pytest tests/ -m "not manim"
pytest tests/ panchi
ruff check panchi tests
black --check panchi tests
mypy panchi/path/to/file.py
```

## 7. Deprecating things

`warn_deprecated` lives in `panchi/utils/deprecation.py`:

```python
warnings.warn(
    f"{old} is deprecated and will be removed in panchi 4.0. "
    f"Use {replacement} instead.",
    DeprecationWarning,
    stacklevel=3,
)
```

`stacklevel=3` points the warning at the user's line, so call it directly in
the public function, not in a helper. Call it before validation, so a call
with bad input still warns.

Then document the removal. The `determinant_lu` docstring in
`panchi/algorithms/matrix_operations.py` says "Deprecated since 3.1.0" and
"Removed in 4.0"; `docs/api/algorithms.md` adds a warning admonition above its
`:::` entry.

Add a case to `tests/test_deprecations.py`. The parametrized test checks the
replacement name in the message, and `test_warning_points_at_caller` checks
`record[0].filename == __file__`.

## 8. Visualizations

The shared facade is `_Animator` in `panchi/visualizations/animator.py`, used by
`Animator2D` and `Animator3D`. A method validates its inputs, converts vectors
and spaces to floats where needed, and delegates to `self._backend`.

`panchi/visualizations/backends/base.py` defines the contract. `_BaseBackend`
declares `plot_vectors`, `animate_addition`, `animate_scaling`,
`animate_transform`, and `plot_span` as abstract methods. `animate_reduction`
has a default that raises `NotImplementedError` on backends that cannot record
row operations.

Each backend implements the same names: `matplotlib_2d.py`, `matplotlib_3d.py`,
`manim_2d.py`, and `manim_3d.py`, all in
`panchi/visualizations/backends/`.

For a feature every backend supports, add a facade method and an abstract
method, then implement it in all four backend files, then tests. For a
matplotlib-only feature, follow `animate_reduction`: a base method that raises
`NotImplementedError`, overridden in the two matplotlib files. Real renders in `tests/test_manim_output.py` use `@pytest.mark.manim`;
the marker is registered in `pyproject.toml`, and the fast loop skips it.

## 9. Release scope

Ship one feature per minor release. Anything over about 300 lines needs a design
issue first, before the PR.
