"""phasecurvefit.

This library implements algorithms for ordering phase-space observations in
stellar streams. By default, observations are ordered along an MST backbone
refined by a Self-Organizing Map; the velocity-following local-flow walk, which
uses both spatial proximity and velocity momentum to trace coherent structures
through phase-space, is available as an alternative orderer.

Phase-space data is represented as two dictionaries: - `position`: Maps
component names to position arrays (e.g., {"x": array, "y": array}) -
`velocity`: Maps component names to velocity arrays (same keys as position)

Main Components
---------------
order : function
    The primary entry point. With no orderer it runs the default,
    ``MSTOrderer() | SOMOrderer()``, which needs at least 15 tracers; pass
    any ``pcf.orderers`` orderer to choose another algorithm.
TrackPipeline : class
    Order, refine and fit a smooth track, through a State: ``init``, ``run``,
    ``fit``, ``result``, ``params`` and ``restart``.
bootstrap : function
    Fit a track and its uncertainty, by refitting bootstrap resamples.
combine_results : function
    Combine results from forward and backward walks into a single ordering.
WalkLocalFlowResult : class
    Result of the local-flow walk (a subclass of ``OrderingResult``) holding
    the ordered indices and the original data.
WalkConfig : class
    Configuration for neighbor queries, composing a metric and strategy.
AbstractDistanceMetric : class
    Abstract base class for distance metrics.
AlignedMomentumDistanceMetric : class
    Default momentum-based distance metric.
order_w : function
    Extract reordered position and velocity arrays from results.

Submodules
----------
phasecurvefit.w : module
    Low-level phase-space operations (distances, directions, similarities).
phasecurvefit.metrics : module
    Distance metrics used by the local-flow walk.
phasecurvefit.strats : module
    Neighbor-query strategies (e.g., ``KDTree``).
phasecurvefit.neighbors : module
    Neighbor-search utilities.
phasecurvefit.orderers : module
    Ordering algorithms (e.g., ``MSTOrderer``, ``SOMOrderer``,
    ``LocalFlowOrderer``).
phasecurvefit.som : module
    Self-Organizing Map refinement.
phasecurvefit.nn : module
    Neural network for interpolating skipped tracers.
phasecurvefit.tracks : module
    Tracks as values: functions of the ordering parameter, in one frame.
phasecurvefit.numpyro : module
    Streams as NumPyro distributions. Needs the ``numpyro`` extra; import it
    yourself.

Examples
--------
>>> import jax.numpy as jnp
>>> import phasecurvefit as pcf

Create phase-space observations as dictionaries:

>>> pos = {"x": jnp.array([0.0, 1.0, 2.0]), "y": jnp.array([0.0, 0.5, 1.0])}
>>> vel = {"x": jnp.array([1.0, 1.0, 1.0]), "y": jnp.array([0.5, 0.5, 0.5])}

Order the observations. The default, an MST backbone refined by a SOM, needs
at least 15 of them, so here take the MST alone, oriented along the velocity:

>>> mst = pcf.orderers.MSTOrderer(orient_by_velocity=True)
>>> result = pcf.order(pos, vel, mst)
>>> result.indices
Array([0, 1, 2], dtype=int32)

Configure with custom metric and strategy:

>>> config = pcf.WalkConfig(
...     metric=pcf.metrics.AlignedMomentumDistanceMetric(),
...     strategy=pcf.strats.KDTree(k=3),
... )
>>> result = pcf.order(pos, vel, pcf.orderers.LocalFlowOrderer(config=config))

Citation
--------
What to cite depends on the components you use: Starkman et al. (2023) for the
SOM stage (and so the default pipeline); Nibauer et al. (2022) for momentum-
weighted ordering (``LocalFlowOrderer``) or the autoencoder (``PathAutoencoder``);
Hogg, Bovy & Lang (2010) for mixture-model membership. See the Citation page of
the documentation.

"""

__all__: tuple[str, ...] = (
    # Version
    "__version__",
    # Modules
    "nn",
    "w",
    "metrics",
    "som",
    "strats",
    "neighbors",
    "orderers",
    "tracks",
    # Algorithm
    "combine_results",
    "WalkLocalFlowResult",
    "StateMetadata",
    # Orderers
    "order",
    # End-to-end
    "TrackPipeline",
    "FitState",
    "FitParams",
    "FitInfo",
    "Plan",
    "AlreadyDoneError",
    "TrackResult",
    "bootstrap",
    "TrackEnsemble",
    # Query configuration
    "WalkConfig",
    # Result accessor
    "order_w",
)

from . import metrics, neighbors, nn, orderers, som, strats, tracks, w
from ._src.algorithm import (
    StateMetadata,
    WalkLocalFlowResult,
    combine_results,
    order_w,
)
from ._src.nn.plan import Plan
from ._src.nn.result import TrackResult
from ._src.nn.track_trainer import AlreadyDoneError
from ._src.orderers.base import order
from ._src.pipeline import (
    FitInfo,
    FitParams,
    FitState,
    TrackEnsemble,
    TrackPipeline,
    bootstrap,
)
from ._src.query_config import WalkConfig
from ._version import version as __version__

# isort: split
# Optional interop registrations (e.g., unxt)
from . import _interop  # noqa: F401
