"""The library's default orderer: an MST backbone refined by a SOM.

A separate module rather than living in ``base``: this chains
:class:`~phasecurvefit.orderers.MSTOrderer` with
:class:`~phasecurvefit.orderers.SOMOrderer`, both of which import
``AbstractOrderer`` *from* ``base``, so ``base`` importing them back at module
scope would cycle.
"""

__all__: tuple[str, ...] = ("N_PROTOTYPES", "default_orderer")

from phasecurvefit._src.orderers.chain import ChainOrderer
from phasecurvefit._src.orderers.mst import MSTOrderer
from phasecurvefit._src.orderers.som import SOMOrderer
from phasecurvefit._src.som import SOMMixture

N_PROTOTYPES = 15


def default_orderer(*, outlier_mixture: SOMMixture | None = None) -> ChainOrderer:
    """Return ``MSTOrderer(...) | SOMOrderer(n_prototypes=15, ...)``.

    This is what :func:`~phasecurvefit.order` runs with no ``orderer``, and,
    with ``outlier_mixture=SOMMixture()``, the default orderer of
    :class:`~phasecurvefit.TrackPipeline`. The MST needs no progenitor or start
    index and orders a track tip to tip, including near-closed loops whose
    velocity field reverses; the SOM's prototypes then average over many
    tracers, so the final backbone is far less sensitive to local noise than
    the MST's individual graph edges. See :doc:`/explanation/som`.

    The MST stage is configured to work on data of any scale and to lose
    nothing, not to be tuned: ``jump_cap=inf`` (the default ``jump_cap`` is an
    absolute length, which severs every edge of a sparse or large-scale
    dataset), ``velocity_factor=30`` (an edge between tracers moving in
    different directions costs up to 60 median kNN edge lengths more, so where
    a path crosses itself the tree crosses straight over instead of turning
    onto the other branch), ``orient_by_velocity=True`` (so ``gamma`` increases
    along the flow rather than in an arbitrary tip-to-tip direction), and
    ``on_disconnected="connect"`` (a gap in the track splits the neighbour
    graph; the pieces are joined along their shortest links instead of keeping
    only the largest). Both stages take ``nan_policy="omit"``, so a catalogue
    is not rejected for lacking some radial velocities. Because the MST used
    velocities, the SOM does too.

    The SOM needs at least 15 tracers; with fewer, ordering raises a
    ``ValueError``. Pass ``MSTOrderer()`` for small data.
    """
    mst = MSTOrderer(
        jump_cap=float("inf"),
        velocity_factor=30.0,
        orient_by_velocity=True,
        on_disconnected="connect",
        nan_policy="omit",
    )
    som = SOMOrderer(
        n_prototypes=N_PROTOTYPES, outlier_mixture=outlier_mixture, nan_policy="omit"
    )
    return ChainOrderer(mst, som)
