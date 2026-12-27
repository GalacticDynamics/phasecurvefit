"""The local-flow orderer: a backward-compatible wrapper around the walk."""

__all__: tuple[str, ...] = ("LocalFlowOrderer",)

import dataclasses

import equinox as eqx
import jax.numpy as jnp
import plum
from jaxtyping import Array, Float, Int

from .base import AbstractOrderer, chord_along_ordering
from phasecurvefit._src.abstract_result import AbstractResult
from phasecurvefit._src.algorithm import (
    Direction,
    NanPolicy,
    StateMetadata,
    WalkLocalFlowResult,
    _local_flow_walk,
)
from phasecurvefit._src.checks import (
    check_direction,
    check_metric_scale,
    check_nan_policy,
    check_position_errors,
    check_velocity_errors,
    check_weights,
)
from phasecurvefit._src.custom_types import VectorComponents
from phasecurvefit._src.query_config import WalkConfig


def _resolve_start_idx(
    start_idx: int | None, init: AbstractResult | None, /
) -> int | Int[Array, ""]:
    """Pick where the walk starts, taking it from ``init`` when unset.

    An explicit index always wins. Otherwise the first observation of the prior
    stage's ordering is used: an ``MSTOrderer`` orders tip to tip along the
    graph diameter, so its first observation is an endpoint of the curve --
    which is what the walk needs and what the caller would otherwise have to
    work out by hand.

    Falls back to ``0`` with no prior stage, matching the old default.
    """
    if start_idx is not None:
        return start_idx
    if init is None:
        return 0
    indices = jnp.asarray(init.indices)
    visited = indices >= 0
    # Reductions rather than `indices[visited]`: the mask would materialize a
    # variable-length array and pull it to host just to read element 0.
    # ``argmax`` on a boolean gives the first True, and is meaningless when
    # there is none, so the fallback is selected on device and only the answer
    # crosses to host -- one synchronization rather than two.
    first = indices[jnp.argmax(visited)]
    # Left as a JAX scalar rather than `int(...)`: under `jit` the prior stage's
    # indices are traced, and concretizing here would make a chain unjittable.
    # The walk accepts a traced start index.
    return jnp.where(jnp.any(visited), first, 0)


def _finalize(
    result: WalkLocalFlowResult, positions: VectorComponents, /
) -> WalkLocalFlowResult:
    """Attach the arc length along the walk path.

    The walk has no separate backbone -- its curve is the path through the
    visited observations -- so the chord is the cumulative distance along that
    path. Attached here rather than inside ``_local_flow_walk`` because
    ``chord_along_ordering`` lives in ``orderers.base``, which imports from
    ``algorithm`` -- the walk cannot call it without a cycle.

    ``positions`` is a parameter, not ``result.positions``, so the Quantity
    dispatch in ``interop_unxt`` can call this too: on unit-stripped positions,
    before reattaching the unit to the ``chord`` it returns. This is the single
    place any future per-result postprocessing belongs -- a step added only to
    the plain dispatch's call site, and not here, is exactly the silent drift
    between the two paths that cost #56, #67 and #70 (see #71).
    """
    return dataclasses.replace(
        result, chord=chord_along_ordering(positions, result.indices)
    )


class LocalFlowOrderer(AbstractOrderer):
    """Order tracers with the velocity-following local-flow walk.

    This is the primary way to run the walk, via the uniform orderer interface:
    ``pcf.order(positions, velocities, pcf.orderers.LocalFlowOrderer())``. It is
    *not* what ``pcf.order`` runs with no orderer -- that is the MST | SOM
    default pipeline. ``order()`` handles ``direction="both"`` internally via
    ``combine_results``.

    The walk, with its momentum-weighted metric, is the algorithm of Nibauer et
    al. (2022); if you use it in published work, please cite that paper (see
    :doc:`/reference/citation`).

    Parameters
    ----------
    metric_scale
        Metric-dependent scale parameter.
    config
        Neighbor-query configuration (metric + strategy).
    start_idx
        Index of the starting observation. ``None`` (the default) takes the
        start from ``init`` when the walk is chained after another orderer, and
        falls back to ``0`` when it is not.

        The walk has to be told where a curve *ends*, and picking that index by
        hand means knowing the answer in advance. An
        :class:`~phasecurvefit.orderers.MSTOrderer` finds the two tips itself --
        its ordering is the graph diameter, tip to tip -- so its first ordered
        observation is a genuine endpoint::

            (
                pcf.orderers.MSTOrderer(k=16, jump_cap=3.0)
                | pcf.orderers.LocalFlowOrderer()
            )

        An explicit ``start_idx`` always wins, chained or not.
    direction
        ``"forward"``, ``"backward"``, or ``"both"``. Under ``"both"`` the
        first step of each half goes only to a tracer on its own side of
        ``start_idx``, by the sign of the position along the start velocity.
        The forward half takes tracers on or ahead of the start and the
        backward half those behind it. After that a half must not double back
        over the other one. A metric that reads velocity stops at a tracer
        nearer the start than the current one. A metric that ignores velocity,
        such as :class:`~phasecurvefit.metrics.SpatialDistanceMetric`, walks
        the same way in both directions, so the first-step rule is what sends
        the halves apart, and after it the half skips such tracers and stops
        when none is left.
    max_dist
        Maximum allowed neighbor distance.
    terminate_indices
        Indices that terminate the walk when reached.
    n_max
        Maximum number of iterations.
    nan_policy
        What to do with a NaN velocity when the metric reads velocities (the
        default :class:`~phasecurvefit.metrics.AlignedMomentumDistanceMetric`
        does). A position-only metric never reads them, so never raises.

        ``"raise"`` (default) raises :class:`ValueError` (under ``jit``, at run
        time, a JAX runtime error carrying the same message). ``"omit"``
        treats NaN as a missing measurement (catalogues often lack radial
        velocities): any step whose metric
        distance is not finite is scored by position alone, so from a tracer
        without a velocity the walk takes its nearest unvisited neighbour.

        A zero velocity is data (a stationary tracer), not missing: under the
        default metric that step is plain nearest-neighbour. An infinite one
        is neither, so it raises under either policy.

    """

    metric_scale: float = 1.0
    config: WalkConfig = eqx.field(default_factory=WalkConfig)
    start_idx: int | None = eqx.field(static=True, default=None)
    direction: Direction = eqx.field(static=True, default="forward")
    max_dist: float = jnp.inf
    terminate_indices: frozenset[int] | None = eqx.field(static=True, default=None)
    n_max: int | None = eqx.field(static=True, default=None)
    nan_policy: NanPolicy = eqx.field(static=True, default="raise")

    def __check_init__(self) -> None:
        """Reject an unknown ``direction`` or ``nan_policy`` at construction."""
        check_direction(self.direction)
        check_nan_policy(self.nan_policy)
        check_metric_scale(self.metric_scale)

    @plum.dispatch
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
    ) -> WalkLocalFlowResult:
        """Run the local-flow walk and return its result.

        ``weights`` and ``position_errors`` do not change the walk; they are
        validated and carried through on the result.
        """
        position_errors = check_position_errors(position_errors, positions)
        velocity_errors = check_velocity_errors(velocity_errors, velocities)
        if weights is not None:
            weights = check_weights(
                weights, jnp.shape(next(iter(positions.values())))[0]
            )
        result = _local_flow_walk(
            positions,
            velocities,
            start_idx=_resolve_start_idx(self.start_idx, init),
            metric_scale=self.metric_scale,
            max_dist=self.max_dist,
            terminate_indices=self.terminate_indices,
            n_max=self.n_max,
            config=self.config,
            direction=self.direction,
            nan_policy=self.nan_policy,
            metadata=metadata,
        )
        return dataclasses.replace(
            _finalize(result, result.positions),
            weights=weights,
            position_errors=position_errors,
            velocity_errors=velocity_errors,
        )
