# AGENTS.md

Guidance for AI coding agents (Claude Code, Cursor, Copilot, and others) working in
the panchi repository. Humans should read [CONTRIBUTING.md](CONTRIBUTING.md) and the
full [contributing guide](https://gustavo-galvao-e-silva.github.io/panchi/contributing)
— this file is the short, machine-oriented version of the same rules.

## What panchi is

panchi is a Python-native linear algebra library built for **learning, not
performance**. The goal is clarity: every algorithm is implemented directly in
readable Python so a student can see the math happen. Optimize for understanding,
never for speed or cleverness.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install                 # optional: ruff + black on every commit
```

## Commands

Run all of these from the repository root, inside the virtual environment.

```bash
pytest tests/ -m "not manim"  # fast loop (skips manim rendering tests)
pytest tests/ panchi          # full test suite and docstring examples
pytest tests/ --cov=panchi    # with coverage
pytest panchi                 # docstring examples
ruff check panchi tests       # lint (CI blocks on this)
black panchi tests            # format, line length 88 (CI blocks on this)
mypy panchi/path/to/file.py   # type check the files you touch
mkdocs build --strict         # if docs or docstrings changed (needs .[docs])
```

Config lives in `pyproject.toml`: black and ruff use line length 88; ruff selects
`E, W, F, I, B, C4, UP` (ignoring `E501`, `B008`, `E741`); mypy runs strict, so **every
public function needs full type hints**. The existing codebase still has known mypy
errors, so `mypy panchi` is not clean. Don't introduce new mypy errors in files you touch.

## Project layout

```
panchi/
├── primitives/       # Vector, Matrix, VectorSpace, and factory functions
├── algorithms/       # reductions, decompositions, other algorithms
├── symbolic/         # exact numbers and polynomials (QuadraticNumber, Polynomial)
├── utils/            # shared helpers (LaTeX rendering, deprecation, types)
└── visualizations/   # Animator2D / Animator3D and backends/ (matplotlib, manim)
tests/                # mirrors the package; test_*.py, Test* classes, test_* funcs
docs/                 # mkdocs-material sources
```

This repository holds only the library, its tests, and its docs. Example notebooks, demos, and
rendered sample output belong in
[panchi-examples](https://github.com/Gustavo-Galvao-e-Silva/panchi-examples). Images the docs
pages embed stay in `docs/assets/`.

## Conventions

- **Clarity over cleverness.** A clear implementation beats a terse one. Avoid
  dense comprehensions and lambdas where an explicit loop reads better.
- **Explicit over implicit.** Spell out what an operation does.
- **NumPy-style docstrings** on every public function and class (summary,
  Parameters, Returns, Raises, Examples, See Also as appropriate).
- **Informative errors.** Error messages should explain what went wrong and why,
  including the offending value/type — they are a teaching tool.
- **Type hints and guards** everywhere; validate inputs (`TypeError`/`ValueError`).
- **Rich display is additive.** A new displayable type gets a `_repr_latex_` (reusing the
  builders in `panchi/utils/latex.py`) for Jupyter; `__str__`/`__repr__` stay terminal-first and
  unchanged. The core adds no display dependency — the LaTeX only renders when a notebook asks.
- **Collections of vectors are passed as a single `list[Vector]`**, never varargs —
  `plot_vectors([v1, v2])`, `VectorSpace([v1, v2])`, `gram_schmidt([v1, v2])`. This mirrors
  `Vector([...])` / `Matrix([[...]])` and the numpy/pandas sequence idiom. Don't add `*vectors`
  parameters to new public functions.
- **Minimal comments.** If you need many comments to explain code, refactor it
  instead. No debug `print()` statements.
- **Dependencies:** the core library (primitives + algorithms) uses only the
  Python standard library. Visualizations may use matplotlib; manim is an optional
  extra. Do not add core dependencies.
- **Tests are required** for every public function: normal operation, edge cases,
  error conditions, and type validation.

## Before opening a pull request

- `pytest tests/ panchi` passes.
- `ruff check panchi tests` and `black --check panchi tests` are clean.
- No new mypy errors in the files you touched.
- `mkdocs build --strict` passes if docs or docstrings changed.
- Docstrings added/updated for any changed public API.
- Branch named `feature/…`, `fix/…`, `docs/…`, `refactor/…`, or `chore/…`.
- Commit messages follow Conventional Commits (`feat(scope): …`, `fix: …`, `docs: …`).
- Fill in the pull request template and link any related issue.

The [full contributing guide](https://gustavo-galvao-e-silva.github.io/panchi/contributing)
is the source of truth for anything not covered here.
