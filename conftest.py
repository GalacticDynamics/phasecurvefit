"""Pytest configuration for phasecurvefit tests."""

import os
from collections.abc import Callable, Generator, Iterable, Sequence
from doctest import ELLIPSIS, NORMALIZE_WHITESPACE
from typing import Any

# Tests never need a GUI: without this, matplotlib picks TkAgg on Windows
# runners, whose Tcl/Tk install is intermittently broken ("Can't find a usable
# tk.tcl"), failing doc examples that only draw a figure.
os.environ.setdefault("MPLBACKEND", "Agg")

import jax.random as jr
import pytest
from jaxtyping import PRNGKeyArray
from sybil import Document, Region, Sybil
from sybil.parsers import myst, rest

import jaxmore.nn
from optional_dependencies import OptionalDependencyEnum, auto

optionflags = ELLIPSIS | NORMALIZE_WHITESPACE

# Shared parsers for both markdown and Python
markdown_parsers: Sequence[Callable[[Document], Iterable[Region]]] = [
    myst.DocTestDirectiveParser(optionflags=optionflags),
    myst.PythonCodeBlockParser(doctest_optionflags=optionflags),
    myst.SkipParser(),
]

# Markdown documentation tests
docs = Sybil(parsers=markdown_parsers, patterns=["*.md"])

# Python source code tests (includes markdown parsers + rest parsers)
python = Sybil(
    parsers=[
        *markdown_parsers,
        rest.PythonCodeBlockParser(),
        rest.DocTestParser(optionflags=optionflags),
        rest.SkipParser(),
    ],
    patterns=["*.py"],
)

# Combine both for pytest collection
pytest_collect_file = (docs + python).pytest()


class OptDeps(OptionalDependencyEnum):  # pylint: disable=invalid-enum-extension
    """Optional dependencies for phasecurvefit."""

    UNXT = auto()
    JAXKD = auto()
    MATPLOTLIB = auto()


collect_ignore_glob = []
if not OptDeps.UNXT.installed:
    collect_ignore_glob.append("tests/unit/test_interop_unxt.py")
if not OptDeps.MATPLOTLIB.installed:
    collect_ignore_glob.append("tests/usage/test_epitrochoid.py")
if not OptDeps.JAXKD.installed:
    collect_ignore_glob.append("tests/unit/test_kdtree.py")


@pytest.fixture
def rng_key() -> PRNGKeyArray:
    """Provide a JAX random key for tests."""
    return jr.key(37)


# ---------------------------------------------------------------------------
# Network training runs on one CI cell.
#
# Training is compile-bound and its numerics do not depend on the platform, so
# CI trains networks only on its reference cell. The other cells set
# PHASECURVEFIT_SKIP_TRAINING=1, and any test (or docs example) that starts
# training a network is skipped at that point. Tests marked
# ``trains_everywhere`` still train, so every cell checks that each training
# entry point runs.

SKIP_TRAINING = os.environ.get("PHASECURVEFIT_SKIP_TRAINING") == "1"
_current: dict[str, pytest.Item | None] = {"item": None}
_skipped_docs: set[str] = set()
_REASON = "trains a network; CI trains on the reference cell only"

if SKIP_TRAINING:
    _run = jaxmore.nn.AbstractScanNNTrainer.run

    def _run_unless_skipped(self: Any, /, *args: Any, **kwargs: Any) -> Any:
        item = _current["item"]
        if item is not None and item.get_closest_marker("trains_everywhere") is None:
            if not isinstance(item, pytest.Function):  # a docs example
                _skipped_docs.add(str(item.path))
            pytest.skip(_REASON)
        return _run(self, *args, **kwargs)

    jaxmore.nn.AbstractScanNNTrainer.run = _run_unless_skipped  # type: ignore[method-assign]


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(
    item: pytest.Item, nextitem: pytest.Item | None
) -> Generator[None, object, object]:
    """Record the running item, for the training skip above."""
    _current["item"] = item
    try:
        return (yield)
    finally:
        _current["item"] = None


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, object, object]:
    """Report a docs example as skipped when doctest caught the training skip."""
    try:
        return (yield)
    except Exception:
        if str(item.path) in _skipped_docs:
            pytest.skip(_REASON)
        raise


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip the rest of a docs page once one of its examples skipped training.

    Later examples on the page use the names the skipped one would have made.
    """
    if str(item.path) in _skipped_docs:
        pytest.skip("an earlier example on this page trains a network")
