import warnings

import pytest

import panchi
import panchi.algorithms
import panchi.symbolic

PUBLIC_MODULES = (panchi, panchi.algorithms, panchi.symbolic)


@pytest.fixture(autouse=True)
def _docstring_namespace(doctest_namespace):
    for module in PUBLIC_MODULES:
        for name in module.__all__:
            doctest_namespace[name] = getattr(module, name)


@pytest.fixture(autouse=True)
def _ignore_docstring_deprecations(request):
    if not isinstance(request.node, pytest.DoctestItem):
        yield
        return
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*is deprecated and will be removed in panchi 4.0.*",
            category=DeprecationWarning,
        )
        yield
