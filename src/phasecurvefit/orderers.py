r"""Pluggable ordering algorithms for phasecurvefit.

An *orderer* turns phase-space tracers ``(positions, velocities)`` into an
ordered result the autoencoder consumes. All orderers share the
:class:`AbstractOrderer` interface and return an :class:`OrderingResult`, so they
are interchangeable at call sites::

    import phasecurvefit as pcf

    orderer = pcf.orderers.LocalFlowOrderer(metric_scale=1.0)
    result = pcf.order(qs, ps, orderer)

``pcf.order`` is ``orderer.init``, ``orderer.run`` and ``orderer.project``: an
orderer is static configuration, and what a fit learns lives in a State
(``MSTState``, ``SOMState``, ...) that those methods pass along.

With no orderer, :func:`phasecurvefit.order` runs :func:`default_pipeline`: an
MST backbone refined by a SOM, ``MSTOrderer() | SOMOrderer()``.

Built-in orderers
-----------------
MSTOrderer
    MST longest-path backbone ordering for near-closed-loop / self-overlapping
    streams. kNN via a selectable backend (JAX kd-tree by default); the graph
    algorithms run in pure JAX (all on the host with ``neighbors=SciPy()``).
SOMOrderer
    Self-Organizing Map refinement: trains a 1-D SOM and orders by arc-length
    projection onto its backbone. Cite Starkman et al. (2023).
RidgeOrderer
    Backbone along the ridge of the weighted sample density, for density
    fields (an image's pixels weighted by density) and point clouds alike.
    Seeds a SOM: ``RidgeOrderer(bandwidth=...) | SOMOrderer()``.
LocalFlowOrderer
    Velocity-following greedy walk.
    Momentum-weighted ordering: cite Nibauer et al. (2022).
ChainOrderer
    Runs orderers in sequence, threading each result into the next as
    ``prior``. Also built by ``a | b``.

See Also
--------
phasecurvefit.order : the primary entry point; defaults to ``default_pipeline``.

"""

__all__: tuple[str, ...] = (
    "AbstractOrderer",
    "ChainOrderer",
    "ChainState",
    "LocalFlowOrderer",
    "LocalFlowState",
    "MSTOrderer",
    "MSTState",
    "OrderInfo",
    "OrderingResult",
    "Polyline",
    "RidgeOrderer",
    "RidgeState",
    "SOMOrderer",
    "SOMState",
    "default_pipeline",
)

from ._src.orderers.base import AbstractOrderer, OrderInfo
from ._src.orderers.chain import ChainOrderer, ChainState
from ._src.orderers.default_pipeline import default_pipeline
from ._src.orderers.localflow import LocalFlowOrderer, LocalFlowState
from ._src.orderers.mst import MSTOrderer, MSTState
from ._src.orderers.result import OrderingResult, Polyline
from ._src.orderers.ridge import RidgeOrderer, RidgeState
from ._src.orderers.som import SOMOrderer, SOMState
