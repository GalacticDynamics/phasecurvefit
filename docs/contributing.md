---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
  language: python
---

# Contributing to phasecurvefit

Thank you for your interest in contributing! This guide covers the essentials.

## Setup

1. **Clone the repository:**

   ```bash
   git clone https://github.com/YOUR_USERNAME/phasecurvefit.git
   cd phasecurvefit
   ```

2. **Install dependencies:**

   ```bash
   uv sync --all-extras --all-groups
   uv run pre-commit install
   ```

   `--all-groups` installs the test, lint and docs tools. The pre-commit hooks
   run the formatters and linters on every commit.

## Code Style

- **Type hints**: Complete type annotations on all functions
- **`__all__` first**: Define before imports (except `__future__`)
- **JAX compatible**: Must work with `jit`, `vmap`, `grad`
- **Dict-based phase-space**: Use dicts for position/velocity data

## Testing and Quality

[nox](https://nox.thea.codes) runs each check in its own environment. Run them with
`uv run nox -s <session>`:

```bash
uv run nox -s test      # the test suite, including the README and docs examples
uv run nox -s lint      # pre-commit hooks and mypy
uv run nox -s docs      # build the documentation (executes every page)
```

`nox -s test` runs everything in `testpaths` in `pyproject.toml`: `README.md`, `docs`,
`src` and `tests`. Running `pytest tests/` alone skips the examples in the
documentation, which CI also tests. Without nox, run `uv run pytest` and
`uv run pre-commit run --all-files`.

## The code graph

`graphify-out/graph.json` is a [graphify](https://github.com/Graphify-Labs/graphify)
map of this repository: its symbols and the relationships between them. AI
assistants query it instead of grepping, and you can too. Extraction is local
tree-sitter parsing — no model call, and nothing leaves your machine — and every
edge is marked `EXTRACTED` (explicit in the source) or `INFERRED` (resolved by
graphify).

The graph is committed, and a pre-commit hook rebuilds it. Install the pinned
release and register the merge driver once per clone, so two branches that both
changed the graph merge cleanly (git will not take a merge-driver command from a
tracked file, so the repository cannot do this for you):

```bash
uv tool install "graphifyy==0.9.125"
git config merge.graphify.name "graphify graph.json union merge"
git config merge.graphify.driver "\"$(command -v graphify)\" merge-driver %O %A %B"
```

Then query it:

```bash
graphify query "how is the ordering parameter gamma assigned"
graphify explain "MSTOrderer"            # one symbol and its neighbours
graphify path "order" "PathAutoencoder"  # how two things connect
```

Building the graph also writes `graphify-out/graph.html`, a clickable version;
open it in any browser.

Day to day:

- The rebuild runs with your other pre-commit checks. Like a formatter, it
  rebuilds and stops the commit; `git add graphify-out/graph.json` and commit
  again.
- Commit without rebuilding: `SKIP=graphify-update git commit ...`.
- If a rebuild is refused because the graph would shrink — you deleted code —
  use `GRAPHIFY_FORCE=1 git commit ...`.
- If the graph conflicts in a merge, rebuild rather than edit it:
  `rm graphify-out/graph.json && PYTHONHASHSEED=0 graphify update . --force && git add graphify-out/graph.json`.
- A changed `graph.json` in a pull request is generated output: one line,
  collapsed by GitHub, not reviewed.
- The rebuild may rewrite the graph the first time you commit, and the weekly
  `Refresh code graph` job may rewrite it back. That is expected: graphify's
  output depends on which files are on disk, so a checkout with the generated
  `src/phasecurvefit/_version.py` in it and a fresh clone disagree about
  community numbering even though the symbols are identical.

## Making Changes

1. **Create a feature branch:**

   ```bash
   git checkout -b feature/your-feature-name
   ```

2. **Write code** following the style guide above

3. **Add tests** in `tests/` for your changes

4. **Run tests and linting:**

   ```bash
   uv run nox -s test
   uv run nox -s lint
   ```

5. **Commit and push:**

   ```bash
   git add .
   git commit -m "Brief description"
   git push origin feature/your-feature-name
   ```

6. **Open a Pull Request** with a clear description

## Writing Tests

Tests must:

- **Test something**: Include assertions
- **Be JAX-compatible**: Test with `jit`, `vmap`
- **Have clear names**: `test_ordering_increases_gamma` not `test_1`
- **Be deterministic**: Use fixed seeds

Example:

```{code-cell} python
import jax.numpy as jnp
import phasecurvefit as pcf


def test_basic_ordering():
    """Test basic ordering works."""
    position = {"x": jnp.array([0.0, 1.0, 2.0])}
    velocity = {"x": jnp.array([1.0, 1.0, 1.0])}

    orderer = pcf.orderers.MSTOrderer(orient_by_velocity=True)
    result = pcf.order(position, velocity, orderer)

    assert jnp.array_equal(result.indices, jnp.array([0, 1, 2]))
```

## Documentation

- Use NumPy-style docstrings with Parameters, Returns, Examples sections
- All code examples in docs are tested - keep them executable
- Update guides if you change public APIs

## Performance

For hot-path code:

- Use `jax.lax` primitives instead of Python loops
- Use `jax.vmap` for vectorization
- Avoid Python control flow in JAX-compiled functions

## Reporting Issues

**Bugs**: Include a minimal reproducible example, the expected behavior, the error
message, your operating system and the versions of your dependencies.

**Features**: Explain the use case and the proposed API.

## Pull Requests

Open pull requests against the `main` branch. A pull request includes:

- **Code**: the code you are adding.
- **Tests**: tests for a bug that you fixed, or tests that cover as much as possible
  of the new functionality. The tests run on many platforms and configurations.
- **Documentation**: a description of new functionality in `docs/`. The source of
  a tutorial or an example is its MyST Markdown file in `docs/tutorials/` or
  `docs/examples/`. Edit only the `.md`: a
  pre-commit hook generates the `.ipynb` next to it, with no outputs, for the Colab
  badge, and you commit both.
- **A benchmark** in `tests/benchmarks/`, if the change affects performance.

A reviewer checks the following, and a maintainer will help you meet them.

**Relevance:**

- Is the submission relevant to phasecurvefit, and does the code perform as expected?
- Are references to the original algorithm included, if there is one?
- Has the code been tested against previously existing implementations?

**Code quality:**

- Are the coding guidelines above followed?
- Is the code compatible with the supported versions of Python?
- Does the code use only the run-time dependencies listed in `pyproject.toml`?

**Testing:**

- Are the inputs to the functions sufficiently tested, and the exceptions they raise?
- Are there tests for the expected performance, and are the sources for the tests
  documented?
- Does `uv run nox -s test` pass?

**Documentation:**

- Does each docstring say what the code does, the format of its inputs and outputs,
  the exceptions it raises and the references, with an example?
- Does `uv run nox -s docs` build without errors or warnings?

## Code Review

We look for correctness and tests, JAX compatibility, code quality and performance.
We aim to give feedback within a week.

## Generative AI

Contributions developed with the help of generative AI tools are welcome, and the
use of such tools does not change what we expect of a contribution.

- **Ownership:** You are responsible for everything you submit, and you must be able
  to explain every change during review.
- **Engagement:** The review is collaborative, and we expect you to respond to
  reviewer feedback yourself.
- **Style:** Comments, documentation and code follow the conventions and style
  already in the codebase.

## License

By contributing, you agree your work will be licensed under the project's MIT license.

Thank you for contributing to phasecurvefit!
