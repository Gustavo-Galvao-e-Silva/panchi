# Contributing to panchi

Thank you for your interest in contributing to panchi! This guide will help you understand our development philosophy and contribution process.

---

## Table of Contents

1. [Philosophy and Values](#philosophy-and-values)
2. [Getting Started](#getting-started)
3. [Development Setup](#development-setup)
4. [Code Standards](#code-standards)
5. [Testing Requirements](#testing-requirements)
6. [Documentation Standards](#documentation-standards)
7. [Contribution Workflow](#contribution-workflow)
8. [What We're Looking For](#what-were-looking-for)
9. [Code Review Process](#code-review-process)
10. [Community Guidelines](#community-guidelines)

---

## Philosophy and Values

panchi is built on the following core principles. Every contribution should align with them:

### 1. Clarity Over Optimization
Code should be understandable by someone learning linear algebra. A clear implementation beats a clever one.

**Good:**
```python
def dot(vector_1: Vector, vector_2: Vector) -> float:
    if vector_1.dims != vector_2.dims:
        raise ValueError("Vector dimensions must match for dot product.")
    
    n = vector_1.dims
    return sum(vector_1[i] * vector_2[i] for i in range(n))
```

**Avoid:**
```python
def dot(v1, v2):
    return sum(map(lambda x: x[0] * x[1], zip(v1, v2)))
```

The second version is more concise but less transparent about what's happening.

### 2. Educational Value First
Implementations should focus on teaching linear algebra, instead of simplifying or obscuring calculations.

### 3. Mathematical Correctness
Implementations must match standard mathematical definitions and textbook algorithms.

### 4. Informative Errors
Error messages should explain what went wrong and why, helping users learn.

### 5. Minimal External Dependencies
The core library (i.e. vector and matrix implementations and operations/algorithms) exclusively uses Python's standard library to remain transparent and accessible. 

Additional features such as visualizations should strive to minimize dependencies, especially those that rely on packages that are not solely setup with pip (e.g. Manim, which relies on C libraries, though this case is provided as an optional package for prettier visualizations, and greatly improves learning).

### 6. Break Any of These Principles for Education
Although these are guides, if they are blocking the advancement of this library's purpose: break them. It's that simple!

---

## Getting Started

### Prerequisites
- Python 3.10+
- Git
- pytest (for testing)
- Basic understanding of linear algebra
- Familiarity with type hints

### First Contribution Ideas
- Fix typos in documentation
- Add test cases for edge conditions
- Improve error messages
- Write examples in the docs
- Implement small utility functions

---

## Development Setup

!!! tip "Using an AI coding agent?"
    If you contribute with a coding agent (Claude Code, Cursor, Copilot, …), point
    it at [`AGENTS.md`](https://github.com/Gustavo-Galvao-e-Silva/panchi/blob/main/AGENTS.md)
    in the repository root. It's the agent-oriented summary of this guide, with the
    project layout and the exact `pytest` / `ruff` / `black` / `mypy` commands.

### 1. Fork and Clone
Fork the repository on GitHub, then clone **your fork** and point `upstream` at the main repository:

```bash
git clone https://github.com/<your-username>/panchi.git
cd panchi
git remote add upstream https://github.com/Gustavo-Galvao-e-Silva/panchi.git
```

### 2. Create Virtual Environment
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 3. Install in Development Mode
```bash
pip install -e ".[dev]"
```

### 4. Install the Pre-commit Hooks (Recommended)
```bash
pre-commit install
```

This runs ruff and black on every commit, so formatting problems are fixed before CI sees them.

### 5. Verify Installation
```bash
python -c "from panchi.primitives import Vector; print(Vector([1, 2, 3]))"
pytest tests/ -m "not manim"
```

### 6. Create a Branch
```bash
git checkout -b feature/your-feature-name
```

Use one of these prefixes: `feature/`, `fix/`, `docs/`, `refactor/`, `chore/`.

### 7. Keep Your Branch Up to Date
```bash
git fetch upstream
git rebase upstream/main
```

---

## Code Standards

### File Organization
```
panchi/
├── primitives/        # Core classes (Vector, Matrix, VectorSpace) and factory functions
├── algorithms/        # Reductions, decompositions, and other complex algorithms
├── symbolic/          # Exact numbers and polynomials (QuadraticNumber, Polynomial)
├── utils/             # Shared helpers (LaTeX rendering, deprecation, types)
└── visualizations/    # Animator2D, Animator3D and backends (matplotlib, manim)
```

To see how one feature is wired from algorithm to release, read [Architecture](architecture.md).

This repository holds only the library, its tests, and its docs. Example notebooks, demos, and rendered sample output belong in [panchi-examples](https://github.com/Gustavo-Galvao-e-Silva/panchi-examples). Images that the docs pages embed stay in `docs/assets/`.

### Naming Conventions
- **Classes:** `PascalCase` (e.g., `Vector`, `Matrix`)
- **Functions:** `snake_case` (e.g., `dot`, `cross`, `rotation_matrix_2d`)
- **Constants:** `UPPER_SNAKE_CASE` (if needed)
- **Private/helper methods:** `_leading_underscore` (e.g., `_apply_transformation`)

### Type Hints
Always include type hints and guards. They're documentation and help catch errors.

mypy runs in strict mode. The existing codebase is still being cleaned up and has known mypy errors, so don't expect `mypy panchi` to be clean. The rule is: **don't introduce new mypy errors in the files you touch.** Check a single file with:

```bash
mypy panchi/path/to/file.py
```

```python
def zero_vector(dims: int) -> Vector:
    if not isinstance(dims, int):
        raise TypeError(f"Dimension must be an integer. Got {type(dims).__name__}.")
    if dims <= 0:
        raise ValueError(f"Dimension must be positive. Got {dims}.")
    
    return Vector([0 for _ in range(dims)])
```

### Minimalist Comments (Except Docstrings)
Some comments in more complex implementations are genuinely welcome, but if you find yourself needing many comments to explain what the code does, that's usually a sign to refactor rather than annotate.

**Good:**
```python
def ref(matrix: Matrix) -> Reduction:
    result = matrix.copy()
    operations = []
    pivots = []
    i = 0
    for j in range(min(matrix.cols, matrix.rows)):
        result, swap_operations = _swap_pivot(i, j, result)
        operations += swap_operations
        if result[i][j] == 0:
            continue
        result, addition_operations = _add_below_pivot(i, j, result)
        operations += addition_operations
        pivots.append((i, j))
        i += 1
    return Reduction(matrix, result, operations, pivots, "REF")
```

**Avoid:**
```python
def reduce(m: Matrix):
    r = m.copy()
    ops = []
    pvts = []
    i = 0
    for j in range(min(m.cols, m.rows)):
        # Find a non-zero row below i in column j and swap it into position
        r, s = _sp(i, j, r)
        ops += s
        # No pivot in this column, move on
        if r[i][j] == 0:
            continue
        # Zero out all rows below the pivot row
        r, a = _ab(i, j, r)
        ops += a
        pvts.append((i, j))
        i += 1
    # Return the result along with the recorded operations and pivot positions
    return Reduction(m, r, ops, pvts, "REF")
```

### No Debug/Print Statements
Never commit code with `print()` statements for debugging. Use proper logging if necessary, or remove them entirely.

### Explicit Over Implicit
Be clear about what operations are happening. A simple comprehension is fine; nested comprehensions that build a matrix in one line are not.

**Good:**
```python
row_count = self.rows
col_count = self.cols
result = []
for i in range(row_count):
    new_row = []
    for j in range(col_count):
        new_row.append(self[i][j] + other[i][j])
    result.append(new_row)
```

**Avoid:**
```python
return Matrix([[self[i][j] + other[i][j] for j in range(self.cols)] for i in range(self.rows)])

```
---

## Testing Requirements

### Test Every Public Function
All public functions and methods must have tests covering:
- Normal operation
- Edge cases
- Error conditions
- Type validation

### Test File Organization
```
tests/
├── test_decompositions.py     # Decompositions function tests
├── test_matrix.py             # Matrix class tests
├── test_matrix_algorithms.py  # Matrix algorithm tests
├── test_matrix_operations.py  # Matrix operation tests
├── test_vector.py             # Vector class tests
└── ...                        # One file per topic; add to the closest match
```

### Test Naming Convention
```python
class TestVectorAddition:
    def test_add_same_dimension(self):
        # Test normal case
        
    def test_add_different_dimensions(self):
        # Test error condition
        
    def test_add_zero_vector(self):
        # Test edge case
```

### Writing Good Tests
```python
def test_matrix_multiplication_2x2(self):
    m1 = Matrix([[1, 2], [3, 4]])
    m2 = Matrix([[5, 6], [7, 8]])
    result = m1 @ m2  # @ is matrix multiplication; * is scalar multiplication

    expected = Matrix([[19, 22], [43, 50]])
    assert result == expected
    assert result.shape == (2, 2)
```

### Test Error Messages
```python
def test_add_different_dimensions(self):
    v1 = Vector([1, 2])
    v2 = Vector([1, 2, 3])
    
    with pytest.raises(TypeError) as excinfo:
        result = v1 + v2
    
    assert "dimension" in str(excinfo.value).lower()
```

### Run Tests Before Submitting
```bash
# Everyday loop: skip the slow manim rendering tests
pytest tests/ -m "not manim"

# Run all tests and docstring examples (renders manim videos if manim is installed)
pytest tests/ panchi

# Run specific test file
pytest tests/test_vector.py

# Run with verbose output
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=panchi
```

---

## Documentation Standards

### Docstring Format
Use NumPy/Google style docstrings for all public functions and classes.

```python
def rotation_matrix_2d(angle: int | float, radians: bool = True) -> Matrix:
    """
    Create a 2D rotation matrix.
    
    Constructs a matrix that rotates points in 2D space by the specified
    angle. The rotation is counterclockwise when using standard coordinate
    orientation.
    
    Parameters
    ----------
    angle : int | float
        Rotation angle. Interpreted as radians if radians=True,
        degrees if radians=False.
    radians : bool, optional
        If True (default), angle is in radians. If False, angle is in degrees.
    
    Returns
    -------
    Matrix
        A 2×2 rotation matrix.
    
    Examples
    --------
    >>> from math import pi
    >>> rot90 = rotation_matrix_2d(pi / 2)
    >>> point = Vector([1, 0])
    >>> rotated = rot90 * point
    >>> print(rotated)
    [0, 1]
    
    See Also
    --------
    rotation_matrix_3d : 3D rotation about an arbitrary axis
    """
    angle_radians = angle if radians else (angle * pi / 180)
    cos_angle = cos(angle_radians)
    sin_angle = sin(angle_radians)
    
    return Matrix([[cos_angle, -sin_angle], [sin_angle, cos_angle]])
```

### Docstring Sections
Include these sections as appropriate:
- **Short summary** (one line)
- **Extended description** (optional, for complex functions)
- **Parameters** (all parameters with types and descriptions)
- **Returns** (return type and description)
- **Raises** (exceptions that can be raised)
- **Examples** (working code examples)
- **See Also** (related functions)
- **Notes** (implementation details, algorithms used)

### Parameter Descriptions
Be specific about constraints:

```python
Parameters
----------
dims : int
    Number of components in the vector. Must be positive.
index : int
    Position of the 1 component (0-indexed). Must be in range [0, dims).
```

### Examples in Docstrings
pytest runs these examples, so stale ones fail the build. The public names of
`panchi`, `panchi.algorithms`, and `panchi.symbolic` are available without an import,
and you can run the examples with `pytest panchi`.

- Use actual code that can be copied and run
- Show expected output
- Cover common use cases
- Include edge cases when helpful

---

## Contribution Workflow

### 1. Create an Issue (Optional but Recommended)
Before starting work, create an issue describing:
- What you want to add/fix
- Why it's valuable
- How you plan to implement it

This helps avoid duplicate work and ensures alignment with project goals.

For larger features (roughly 300+ lines), please agree on the design in an issue **before** opening the pull request. Large PRs that arrive without discussion are much slower to review.

### 2. Write Your Code
Follow all code standards and write tests as you go.

### 3. Update Documentation
- Add/update docstrings
- Update API documentation if needed
- Add examples if relevant

### 4. Run Checks
```bash
pytest tests/ panchi
ruff check panchi tests
black --check panchi tests
mkdocs build --strict   # only if you changed docs or docstrings (needs pip install -e ".[docs]")
```

All tests must pass before submitting. CI runs the tests, ruff, and black on every pull request and blocks the merge if any of them fail.

### 5. Commit Your Changes
We use [Conventional Commits](https://www.conventionalcommits.org/): a type, an optional scope, and a clear summary.

```bash
# Good commit messages
git commit -m "feat(determinants): add step-by-step cofactor expansion"
git commit -m "fix: check dimensions in matrix multiplication"
git commit -m "docs: improve the row reduction guide"

# Avoid vague messages
git commit -m "Update code"
git commit -m "Fix bug"
git commit -m "Changes"
```

Common types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`.

### 6. Push and Create Pull Request
```bash
git push origin feature/your-feature-name
```

Then create a pull request on GitHub with:
- Clear title summarizing the change
- Description of what changed and why
- Reference to related issues
- Examples of the new functionality

### 7. Respond to Review Feedback
A maintainer aims to respond to every pull request within about a week. If you haven't heard back after that, feel free to leave a comment on the PR.

Reviewers may request changes. This is normal and helps maintain quality.

---

## What We're Looking For

### High Priority Contributions

#### Visualization Enhancements
The `Animator2D` and `Animator3D` classes (see [Visualizations](user-guide/visualizations.md)) cover vectors, addition, scaling, linear transformations, and spans. Contributions welcome for:

- RREF step-by-step animation
- Additional animation styles or color themes

### Also Welcome

- **Bug fixes** with test cases
- **Documentation improvements**
- **Additional utility functions** (with justification)
- **Performance improvements** that maintain clarity
- **Educational examples**
- **Better error messages**

### Not Currently Seeking

- Alternative implementations of existing features
- Features requiring external dependencies in core library
- Highly optimized but opaque implementations
- Features without clear educational value

---

## Code Review Process

### What Reviewers Check

1. **Correctness:** Does it work? Are there bugs?
2. **Clarity:** Is the code easy to understand?
3. **Tests:** Are there comprehensive tests?
4. **Documentation:** Are docstrings complete and accurate?
5. **Style:** Does it follow project conventions?
6. **Educational value:** Does it help users learn?

### Approval Requirements

Pull requests need:
- ✅ All tests, ruff, and black passing in CI
- ✅ At least one maintainer approval
- ✅ No unresolved conversations
- ✅ Updated documentation

---

## Community Guidelines

All participation in the panchi community is governed by our
[Code of Conduct](https://github.com/Gustavo-Galvao-e-Silva/panchi/blob/main/CODE_OF_CONDUCT.md).
In short:

### Be Respectful
- Treat all contributors with respect
- Assume good intentions
- Provide constructive feedback
- Welcome newcomers
- Be kind to all in spite of such a cruel world :)

### Be Collaborative
- Share knowledge
- Help others learn
- Credit contributions
- Build on each other's work

### Be Patient
- Code review takes time
- Discussions may be lengthy
- Learning happens at different paces

### Ask Questions
- No question is too basic
- Clarify requirements before implementing
- Discuss design decisions
- Seek feedback early

---

## Getting Help

- **Questions about implementation:** Open a GitHub issue
- **Clarifying requirements:** Comment on relevant issue/PR
- **General discussion:** Use GitHub Discussions
- **Private concerns:** Use the contact listed in the [Code of Conduct](https://github.com/Gustavo-Galvao-e-Silva/panchi/blob/main/CODE_OF_CONDUCT.md)

---

## Recognition

All contributors are recognized in:
- CONTRIBUTORS.md file
- Release notes
- Project README (for significant contributions)

---

## License

By contributing to panchi, you agree that your contributions will be licensed under the MIT License.

---

**Thank you for contributing to panchi! Your work helps make linear algebra more accessible and understandable for everyone!**
