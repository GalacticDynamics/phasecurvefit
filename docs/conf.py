"""Configuration file for the Sphinx documentation builder.

This file only contains a selection of the most common options. For a full
list see the documentation:
https://www.sphinx-doc.org/en/master/usage/configuration.html
"""

__all__: tuple[str, ...] = ()

import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import sphinx.ext.autodoc.directive as autodoc_directive
from pygments.lexers.python import PythonLexer
from sphinx.parsers import RSTParser
from sphinx.util.docutils import new_document

# Add the package to the path
_docs_dir = Path(__file__).parent
_repo_root = _docs_dir.parent
sys.path.insert(0, str(_repo_root / "src"))

# Import version
try:
    from phasecurvefit._version import version as __version__
except ImportError:
    __version__ = "0.1.0"

# -- Project information -----------------------------------------------------

author = "phasecurvefit Developers"
project = "phasecurvefit"
copyright = f"{datetime.now(UTC).year}, {author}"
version = __version__

language = "en"

# -- General configuration ---------------------------------------------------

extensions = [
    "myst_nb",  # MyST markdown + Jupyter notebook support
    "sphinx_design",
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx_autodoc_typehints",
    "sphinx_copybutton",
    "sphinxext.opengraph",
    "sphinx_reredirects",
]

python_use_unqualified_type_names = True

# Execute every guide and tutorial on every build, here and in CI. No
# outputs are stored in the sources, so each page shows what the current code
# produces.
nb_execution_mode = "force"
# Except pages whose code cells only assert and display nothing. Each executed
# page costs a kernel start and an `import phasecurvefit`. Sybil still runs these
# cells in the doc tests.
nb_execution_excludepatterns = ["contributing.md", "reference/migration/*"]
# A cell that hangs fails the build, with a traceback that names the page and the
# cell, instead of running until the CI job's own time limit.
nb_execution_timeout = 300
nb_execution_raise_on_error = True
# Share JAX's compiled programs between the pages' kernels, which inherit this
# environment. Most of a small page's run time is compiling, and many pages
# compile the same programs. A minimum compile time of 0 also caches the training
# scans, which each page's kernel would otherwise compile for itself. This took
# about a quarter off the guides' run time.
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_docs_dir / "_build/jax_cache"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "0")
# On Linux, XLA logs a machine-feature mismatch error for every program it loads
# from that cache, and the pages would show them as cell output. Level 3 hides
# XLA's C++ log messages below FATAL; Python errors still fail the cell. It is set
# outright, since a build environment may already set it lower.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
pygments_lexers = {"ipython3": PythonLexer()}

# -- Redirects for pages moved in the Diataxis restructure ------------------

# sphinx-reredirects makes an absolute target relative by prepending ".." per
# directory level of the old page, so a top-level page needs a relative target
# itself. Its redirect page carries the URL fragment across.
redirects: Final[dict[str, str]] = {
    "guides/quickstart": "/start/quickstart.html",
    "guides/algorithm": "/explanation/walk.html",
    "guides/metrics": "/how-to/tune-metric.html",
    "guides/orderers": "/how-to/choose-orderer.html",
    "guides/som": "/how-to/som.html",
    "guides/nn": "/how-to/autoencoder.html",
    "guides/outliers": "/how-to/outliers.html",
    "guides/jax-integration": "/how-to/jax.html",
    "api/index": "/reference/api.html",
    "migration/v0.1-to-v0.2": "/reference/migration/v0.1-to-v0.2.html",
    "migration/v0.2-to-v0.3": "/reference/migration/v0.2-to-v0.3.html",
    "migration/v0.3-to-v0.4": "/reference/migration/v0.3-to-v0.4.html",
    "citation": "reference/citation.html",  # top level: no ".." to prepend
}

exclude_patterns = [
    "superpowers",  # local design notes, git-ignored
    "_build",
    "**.ipynb_checkpoints",
    # The source of each tutorial and example is its MyST Markdown file. The
    # .ipynb is generated from it, only for the Colab badges.
    "tutorials/*.ipynb",
    "examples/*.ipynb",
    "Thumbs.db",
    ".DS_Store",
    ".env",
    ".venv",
]

source_suffix = {
    ".md": "myst-nb",
    ".ipynb": "myst-nb",
    ".rst": "restructuredtext",
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "jax": ("https://jax.readthedocs.io/en/latest/", None),
    "jaxtyping": ("https://docs.kidger.site/jaxtyping/", None),
    "equinox": ("https://docs.kidger.site/equinox/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "numpyro": ("https://num.pyro.ai/en/stable/", None),
}

# -- Napoleon settings ---------------------------------------------------

napoleon_use_math = True
# Render "Attributes" sections as field lists, so dataclass fields documented by
# ``:members:`` are not described twice.
napoleon_use_ivar = True

# -- Autodoc settings ---------------------------------------------------

autodoc_typehints = "description"
autodoc_typehints_format = "short"

autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "inherited-members": True,
    "show-inheritance": True,
    "member-order": "bysource",
}

always_document_param_types = True
typehints_use_signature = True
typehints_fully_qualified = False
simplify_optional_unions = True

# Map unqualified type names to fully qualified names
autodoc_type_aliases = {
    "ndarray": "numpy.ndarray",
    "ArrayLike": "jaxtyping.ArrayLike",
    "Array": "jax.Array",
}

# -- Nitpick ignore patterns -------------------------------------------------

# Match single shape tokens: N (batch), D (dimension), etc.
_SHAPE_NAME_RE: Final[str] = r"^(?:N|D|1|2|3|\.\.\.)$"

# Match space-separated shape tuples like "N D", "N 3"
_SHAPE_TUPLE_RE: Final[str] = r"^(?:N|D|\d+|\.\.\.)(?:\s+(?:N|D|\d+|\.\.\.))*$"

nitpick_ignore_regex: Final[list[tuple[str, str]]] = [
    ("py:class", _SHAPE_TUPLE_RE),
    ("py:data", _SHAPE_TUPLE_RE),
    ("py:class", _SHAPE_NAME_RE),
    ("py:data", _SHAPE_NAME_RE),
    # Array annotations. jaxtyping publishes no Sphinx inventory, and the jax /
    # numpy names are rendered unqualified from the jaxtyping annotations.
    ("py:class", r"^jaxtyping\..*"),
    ("py:class", r"^(?:Array|ndarray|TypedNdArray|PRNGKeyArray|Float|Int)$"),
    # optax's recursive ``OptState`` alias, and ``TrackTrainer.step``'s ``Phase``
    ("py:class", r"^(?:ArrayTree|Phase)$"),
    ("py:class", r"^(?:jax|quax|optax)\._src\..*|^quax\._values\..*"),
    # ``eqx.Module`` as a base class (``Plan``, ``TrainState``): its inventory entry
    # is ``equinox.Module``, and docs.kidger.site is not always reachable
    ("py:class", r"^equinox\._module\..*"),
    # NumPyro's private alias, in the signatures of its distributions
    ("py:class", r"^numpyro\._typing\..*"),
    # unxt / Python typing names missing from their projects' inventories
    ("py:class", r"^(?:unxt\.)?(?:AbstractQuantity|Quantity)$"),
    ("py:data", r"^typing\.Union$"),
    # Private implementation classes (e.g. base classes via :show-inheritance:)
    ("py:class", r"^phasecurvefit\._src\..*"),
    # Type aliases documented with ``.. data::`` but referenced as classes
    ("py:class", r"^(?:ScalarComponents|VectorComponents|FLikeSz0|FSzN|ISzN|Bool)$"),
    ("py:class", r"^AbstractResult$"),
    # Free-text fragments numpydoc "type" fields split into references:
    # "optional", "default=0.5", "shape (N, D)", quoted literals, ...
    ("py:class", r"^(?:optional|keyword-only|callable|scalar|shape|M|2\*n_dims|2D)$"),
    # The first name of a combined "a, b : type" parameter line (renders fine)
    ("py:class", r"^(?:width_size|prototype_positions)$"),
    ("py:class", r"^default=.*"),
    ("py:class", r"""^['"{ ].*"""),
]

# optax's recursive ``OptState`` alias contains an unresolvable ``ArrayTree``.
suppress_warnings = ["sphinx_autodoc_typehints.forward_reference"]

nitpick_ignore = [
    ("py:class", "_io.StringIO"),
    ("py:class", "_io.BytesIO"),
    ("py:class", "NoneType"),
]

# -- MyST Settings -------------------------------------------------

myst_enable_extensions = [
    "amsmath",  # for direct LaTeX math
    "attrs_block",
    "attrs_inline",
    "colon_fence",
    "deflist",
    "dollarmath",  # for $, $$
    "smartquotes",
    "substitution",
]
myst_heading_anchors = 3


# -- HTML output -------------------------------------------------

html_theme = "sphinx_book_theme"
html_title = "phasecurvefit"
html_favicon = "_static/favicon.png"
html_logo = "_static/favicon.png"

html_static_path = ["_static"]

html_theme_options: dict[str, Any] = {
    "home_page_in_toc": True,
    "repository_url": "https://github.com/GalacticDynamics/phasecurvefit",
    "repository_branch": "main",
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_edit_page_button": False,
    "use_issues_button": True,
    "show_toc_level": 2,
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/GalacticDynamics/phasecurvefit",
            "icon": "fa-brands fa-github",
        },
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/phasecurvefit/",
            "icon": "https://img.shields.io/pypi/v/phasecurvefit",
            "type": "url",
        },
    ],
}

# -- Versions on GitHub Pages ----------------------------------------------
# .github/workflows/docs.yml builds each version into its own folder of the
# gh-pages branch ("latest" for main, "v0.3" for v0.3.* tags and the
# versions/v0.3.x branch) and lists the folders in switcher.json at the root.

_pages_url = "https://galacticdynamics.github.io/phasecurvefit/"
_docs_version = os.environ.get("DOCS_VERSION", "latest")
html_baseurl = f"{_pages_url}{_docs_version}/"
html_theme_options["switcher"] = {
    "json_url": f"{_pages_url}switcher.json",
    "version_match": _docs_version,
}
# A local build or a PR's build has no switcher.json to check against.
html_theme_options["check_switcher"] = False
html_sidebars = {
    "**": [
        "navbar-logo.html",
        "version-switcher.html",
        "icon-links.html",
        "search-button-field.html",
        "sbt-sidebar-nav.html",
    ]
}


# -- autodoc inside MyST ---------------------------------------------------


def setup(app: Any) -> None:
    """Let ```{autoclass}``` and friends work in MyST markdown pages.

    autodoc generates reStructuredText, but inside a MyST page it hands that
    text to MyST's markdown state, so it renders as literal text. Parse what
    autodoc generates with the reStructuredText parser instead.
    """

    def parse_generated_content(state: Any, content: Any, documenter: Any) -> list:
        doc = new_document(state.document["source"], state.document.settings)
        parser = RSTParser()
        parser.set_application(app)
        parser.parse("\n".join(content), doc)
        return list(doc.children)

    autodoc_directive.parse_generated_content = parse_generated_content
