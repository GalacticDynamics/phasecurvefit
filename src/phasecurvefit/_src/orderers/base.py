"""The pluggable orderer abstraction.

An *orderer* consumes phase-space tracers ``(positions, velocities)`` and returns
an :class:`~phasecurvefit._src.abstract_result.AbstractResult` (in practice an
:class:`~phasecurvefit._src.orderers.result.OrderingResult`) that the
autoencoder consumes unchanged.

Contract
--------
``order()`` is a one-shot preprocessing step: it is *not* required to be
jit/vmap-traceable (e.g. ``MSTOrderer(neighbors=SciPy())`` runs on the host; the
default ``MSTOrderer`` does trace). It
returns arrays the AE consumes directly: plain ``jnp`` arrays for array inputs,
or unit-aware ``unxt`` Quantities when given Quantity inputs (via the ``unxt``
interop). ``indices`` stores visited observation indices in visit order as a
prefix of length ``n_visited``, with all remaining entries set to ``-1``;
``gamma_range`` is static.
"""

__all__: tuple[str, ...] = (
    "AbstractOrderer",
    "chord_along_ordering",
    "order",
)

import abc
import os
from pathlib import Path
from typing import TypedDict

import equinox as eqx
import jax.numpy as jnp
import plum
from jaxtyping import Array, Float, Int

from phasecurvefit._src._repr import ReprMixin
from phasecurvefit._src.abstract_result import AbstractResult
from phasecurvefit._src.algorithm import StateMetadata
from phasecurvefit._src.custom_types import VectorComponents


class _OrderKwargs(TypedDict, total=False):
    """Optional keywords forwarded to ``AbstractOrderer.order``.

    Built up and splatted so unset ones are omitted, for orderers predating them.
    """

    init: AbstractResult
    weights: Float[Array, " n_obs"]
    position_errors: VectorComponents
    velocity_errors: VectorComponents


def _set_kwargs(
    *,
    init: AbstractResult | None = None,
    weights: Float[Array, " n_obs"] | None = None,
    position_errors: VectorComponents | None = None,
    velocity_errors: VectorComponents | None = None,
) -> _OrderKwargs:
    """Collect the optional ``order`` keywords that are set, omitting the rest.

    An orderer written before a keyword existed still works, as long as that
    keyword is not given.
    """
    kw: _OrderKwargs = {}
    if init is not None:
        kw["init"] = init
    if weights is not None:
        kw["weights"] = weights
    if position_errors is not None:
        kw["position_errors"] = position_errors
    if velocity_errors is not None:
        kw["velocity_errors"] = velocity_errors
    return kw


# Frames a warning should skip to land on the user's line: this package, and the
# plum dispatch and equinox bound-method wrappers between it and the caller. A
# fixed ``stacklevel`` can't be right for every entry point (``orderer.order``,
# ``pcf.order``, a ``ChainOrderer`` stage). Pass as ``skip_file_prefixes``.
_NOT_CALLER: tuple[str, ...] = tuple(
    str(d) + os.sep
    for d in (
        Path(__file__).parents[2],  # src/phasecurvefit
        Path(plum.__file__).parent,
        Path(eqx.__file__).parent,
    )
)


def chord_along_ordering(
    positions: VectorComponents, indices: Int[Array, " n_obs"]
) -> Float[Array, " n_obs"]:
    """Arc length along the ordered observations, in input order.

    The chord contract is "distance travelled along the curve this result
    represents". For an orderer whose curve *is* the path through the visited
    observations -- the local-flow walk -- that is the cumulative distance
    between consecutive ordered points, which is what this computes.

    An orderer that projects onto a curve should not use this: projecting is not
    the same as summing along the ordering, and such an orderer has already paid
    for the projection. The SOM and ridge orderers project onto a smooth
    backbone, and the MST onto its longest path, where summing along the
    ordering would count the scatter across the curve as length.

    Parameters
    ----------
    positions
        Phase-space positions, full arrays in input order.
    indices
        The result's ``indices``: visited observations in order, ``-1``-padded.

    Returns
    -------
    Array, shape (n_obs,)
        Arc length per observation in **input order**. Unvisited observations
        carry ``nan``, matching the ``chord`` field's contract.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from phasecurvefit._src.orderers.base import chord_along_ordering

    >>> pos = {"x": jnp.array([0.0, 1.0, 2.0, 9.0]), "y": jnp.zeros(4)}
    >>> chord_along_ordering(pos, jnp.array([0, 1, 2, -1]))
    Array([ 0.,  1.,  2., nan], dtype=float32)

    """
    indices = jnp.asarray(indices)
    n_obs = indices.shape[0]
    valid = indices >= 0
    # Gather with the padding parked on index 0 rather than compacting: a
    # boolean mask is not traceable, and `order()` is called under `jit`.
    gather = jnp.where(valid, indices, 0)
    comps = sorted(positions)
    q = jnp.stack([jnp.asarray(positions[c])[gather] for c in comps], axis=-1)
    step = jnp.linalg.norm(jnp.diff(q, axis=0), axis=-1)
    # A step counts only between two genuinely visited observations, so the
    # parked padding contributes nothing to the cumulative length.
    step = jnp.where(valid[1:] & valid[:-1], step, 0.0)
    s = jnp.concat([jnp.zeros(1, dtype=step.dtype), jnp.cumsum(step)])
    # Scatter back to input order. Unvisited entries are sent to a scratch slot
    # past the end, which is then dropped, so they cannot clobber index 0.
    scatter = jnp.where(valid, indices, n_obs)
    out = jnp.full(n_obs + 1, jnp.nan, dtype=s.dtype).at[scatter].set(s)
    return out[:n_obs]


class AbstractOrderer(ReprMixin, eqx.Module):
    """Base class for ordering algorithms.

    Subclasses carry their own hyperparameters and implement :meth:`order`.
    """

    @abc.abstractmethod
    def order(
        self,
        positions: VectorComponents,
        velocities: VectorComponents,
        *,
        metadata: StateMetadata | None = None,
        init: AbstractResult | None = None,
        weights: Float[Array, " n_obs"] | None = None,
        position_errors: VectorComponents | None = None,
        velocity_errors: VectorComponents | None = None,
    ) -> AbstractResult:
        """Order the tracers and return a result the autoencoder can consume.

        ``position_errors`` are optional per-tracer 1-sigma errors, a dict with
        the positions' keys. No built-in orderer uses them yet; each validates
        them and carries them through on the result's ``position_errors``, so
        :func:`~phasecurvefit.nn.train_autoencoder` sees them too.
        An orderer that does not take the keyword still works until errors are
        given; then it raises ``TypeError``, so add the keyword to take part.
        ``velocity_errors`` are the same for the velocities: validated, carried
        on the result's ``velocity_errors``, and used only by a phase-space
        decoder in the autoencoder.

        ``weights`` are optional per-observation weights, shape ``(n_obs,)``,
        finite and non-negative. An orderer that can use them (``SOMOrderer``)
        does; one that cannot (``MSTOrderer``, ``LocalFlowOrderer``) orders as
        if they were absent. Every built-in orderer carries them through on the
        result's ``weights``, so a later chain stage and
        :func:`~phasecurvefit.nn.train_autoencoder` see them too.

        ``init`` is an optional result from a previous ordering stage. An
        orderer that can refine a prior ordering uses it --
        :class:`~phasecurvefit.orderers.LocalFlowOrderer` takes its start index
        from it -- and one that cannot should still accept and ignore it, since
        accepting ``init`` is what makes an orderer usable anywhere but the head
        of a chain.

        An orderer that restricts itself to a subset of ``init`` (e.g. one that
        works only on ``init.indices``, the visited observations) must not
        reintroduce observations the prior stage rejected as outliers -- points
        left unvisited (``-1`` in ``indices``) stay unvisited. There is nothing
        in :class:`ChainOrderer` that enforces this; it is a convention every
        implementation is responsible for keeping.
        """
        ...

    def __or__(self, other: "AbstractOrderer") -> "AbstractOrderer":
        """Compose two orderers into a :class:`ChainOrderer`."""
        # Lazy import: chain imports AbstractOrderer from this module.
        from phasecurvefit._src.orderers.chain import ChainOrderer  # noqa: PLC0415

        return ChainOrderer(self, other)


def order(
    positions: VectorComponents,
    velocities: VectorComponents,
    orderer: AbstractOrderer | None = None,
    *,
    metadata: StateMetadata | None = None,
    init: AbstractResult | None = None,
    weights: Float[Array, " n_obs"] | None = None,
    position_errors: VectorComponents | None = None,
    velocity_errors: VectorComponents | None = None,
) -> AbstractResult:
    """Order tracers with ``orderer`` -- the primary ordering entry point.

    With no ``orderer``, ``order(positions, velocities)`` runs
    :func:`~phasecurvefit.orderers.default_pipeline`: an MST backbone ordering
    refined by a SOM (``MSTOrderer() | SOMOrderer()``), falling back to the MST
    alone when there are too few tracers for the SOM, and bridging any gap in the
    path rather than dropping a side of it. It takes no ``init`` (a
    ``ValueError`` says so). Pass any
    :class:`~phasecurvefit.orderers.AbstractOrderer` -- e.g.
    ``LocalFlowOrderer()`` for the velocity-following walk -- to select a
    different algorithm.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import phasecurvefit as pcf
    >>> q = {"x": jnp.array([0.0, 1.0, 2.0])}
    >>> p = {"x": jnp.array([1.0, 1.0, 1.0])}

    The default is an MST backbone refined by a SOM. Three tracers are too few
    for the SOM, so here it is the MST alone, oriented along the velocity:

    >>> pcf.order(q, p).indices
    Array([0, 1, 2], dtype=int32)
    >>> pcf.order(q, p).gamma_range  # the walk's would be (0.0, 1.0)
    (-1.0, 1.0)

    Or pass an orderer explicitly, e.g. the velocity-following walk:

    >>> res = pcf.order(q, p, pcf.orderers.LocalFlowOrderer(metric_scale=1.0))
    >>> res.indices
    Array([0, 1, 2], dtype=int32)

    ``weights`` gives each tracer a weight, e.g. the density at each pixel of a
    density field. Orderers that can use them do (see
    :meth:`~phasecurvefit.orderers.AbstractOrderer.order`), and the result
    carries them on to :func:`~phasecurvefit.nn.train_autoencoder`:

    >>> pcf.order(q, p, weights=jnp.array([1.0, 2.0, 1.0])).weights
    Array([1., 2., 1.], dtype=float32)

    """
    msg = "positions and velocities cannot both be empty; there is nothing to order."
    if (isinstance(positions, dict) and not positions) and (
        isinstance(velocities, dict) and not velocities
    ):
        # An empty dict satisfies both the plain-array and Quantity dispatch
        # signatures equally, so plum cannot pick one and raises before any
        # orderer's own body runs -- naming its own internals rather than the
        # caller's mistake. Every partially-empty case already errors clearly
        # from inside the orderer (mismatched component keys); this is the
        # one case worth catching here instead of downstream. Restricted to
        # dicts specifically -- ``not positions`` alone is also true for e.g.
        # ``None``, which is a different mistake and deserves its own error
        # rather than this one's misleading "both empty" message.
        raise ValueError(msg)
    if orderer is None:
        # Lazy import: default_pipeline imports the orderers, which import
        # AbstractOrderer from this module.
        from phasecurvefit._src.orderers.default_pipeline import (  # noqa: PLC0415
            default_pipeline,
        )

        if init is not None:
            # The default is MST | SOM: the MST cannot refine a prior ordering,
            # and the SOM is fed the MST's. Dropping ``init`` silently would
            # change the answer without telling the caller (the old walk default
            # took its start index from it).
            msg = (
                "`init` is not used by the default ordering pipeline (MST | SOM); "
                "pass an explicit orderer that takes it, e.g. "
                "`pcf.orderers.LocalFlowOrderer()`."
            )
            raise ValueError(msg)
        return default_pipeline(
            positions,
            velocities,
            metadata=metadata,
            weights=weights,
            position_errors=position_errors,
            velocity_errors=velocity_errors,
        )
    kw = _set_kwargs(
        init=init,
        weights=weights,
        position_errors=position_errors,
        velocity_errors=velocity_errors,
    )
    return orderer.order(positions, velocities, metadata=metadata, **kw)
