"""Local Flow Walk algorithm implementation.

This is particularly useful for tracing stellar streams where stars follow
coherent trajectories through phase-space.

Examples
--------
>>> import jax.numpy as jnp
>>> import phasecurvefit as pcf

Create some example phase-space data:

>>> pos = {"x": jnp.array([0.0, 1.0, 2.0, 3.0]), "y": jnp.array([0.0, 0.5, 0.8, 1.2])}
>>> vel = {"x": jnp.array([1.0, 1.0, 1.0, 1.0]), "y": jnp.array([0.2, 0.2, 0.2, 0.2])}

Run the algorithm:

>>> result = pcf.order(pos, vel, pcf.orderers.LocalFlowOrderer(metric_scale=0.5))
>>> result.ordering
Array([0, 1, 2, 3], dtype=int32)

"""

__all__: tuple[str, ...] = (
    "WalkLocalFlowResult",
    "StateMetadata",
    "combine_results",
)

from collections.abc import Iterator, KeysView, Set
from typing import Literal, TypeAlias, TypedDict

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree as jtu
import plum
import quax
import wadler_lindig as wl
from jaxtyping import Array, Bool, Int

from jaxmore import bounded_while_loop
from zeroth import zeroth

from .custom_types import ArrayComponents, ISz0, RLikeSz0, VectorComponents
from .orderers.result import OrderingResult
from .phasespace import euclidean_distance
from .query_config import WalkConfig
from phasecurvefit._src._repr import ReprMixin, attrs_pdoc
from phasecurvefit._src.checks import (
    check_velocities as _check_velocities,
    value_error_if,
)

vec_euclidean_distance = jax.jit(jax.vmap(euclidean_distance, in_axes=(None, 0)))


class StateMetadata(ReprMixin, quax.Value):
    """Metadata container for the local-flow walk's state.

    This holds optional context like unit systems that need to be passed
    through the algorithm state without participating in computation.

    StateMetadata is registered as a JAX PyTree LEAF (not a node), which means
    JAX treats it as an atomic, non-flattened object. This prevents JAX from:
    - Attempting to flatten the metadata dict
    - Trying to convert the unit system object to an array
    - Losing the metadata during tree operations like scan

    Examples
    --------
    >>> metadata = StateMetadata(usys="SI")
    >>> metadata["usys"]
    'SI'
    >>> "usys" in metadata
    True

    """

    _data: dict[str, object] = eqx.field(static=True)

    def __init__(self, **kwargs: object) -> None:
        """Initialize StateMetadata with keyword arguments as data dict."""
        object.__setattr__(self, "_data", kwargs)

    def __getitem__(self, key: str) -> object:
        """Allow dict-like access to metadata."""
        return self._data[key]  # pylint: disable=unsubscriptable-object

    def __contains__(self, key: str) -> bool:
        """Allow 'in' checks for keys."""
        return key in self._data  # pylint: disable=unsupported-membership-test

    def __getattribute__(self, name: str) -> object:
        """Bypass Equinox method wrapping for metadata access."""
        return object.__getattribute__(self, name)

    def get(self, key: str, default: object = None) -> object:
        """Get with default value."""
        return self._data.get(key, default)  # pylint: disable=no-member

    def __pdoc__(self, **kw: object) -> wl.AbstractDoc:
        """Return the constructor form, ``StateMetadata(key=value, ...)``."""
        return attrs_pdoc(self, self._data.items(), **kw)

    def __iter__(self) -> Iterator:
        return iter(self._data)

    def keys(self) -> KeysView[str]:
        """Return the metadata keys.

        Required for ``dict(metadata)`` and ``**metadata`` to work. Without
        it neither raises a missing-method error: ``dict`` falls back to the
        iterable-of-pairs protocol, iterates the *keys*, and tries to unpack
        each one as a 2-element pair. A key of any length but two raises an
        opaque "dictionary update sequence element #0 has length 4", and a
        two-character key silently unpacks into its own characters --
        ``StateMetadata(ab=1)`` became ``{"a": "b"}``.
        """
        return self._data.keys()  # pylint: disable=no-member

    def aval(self) -> jax.core.ShapedArray:
        """Return a placeholder abstract value so JAX tracing is satisfied."""
        return jax.core.ShapedArray((), jnp.dtype(bool))

    def materialise(self) -> Array:
        """Return placeholder value."""
        return jnp.array(True)


class WalkLocalFlowResult(OrderingResult):
    r"""Result of the local-flow walk (`LocalFlowOrderer`).

    An `OrderingResult` with no extra fields; see it for the attributes, the
    layout of ``indices``, the accessors and interpolation. The subclass exists
    as a type marker, so code can tell a walk's result from other orderers':

    - `combine_results` dispatches on it: only two walk results (a forward and
      a backward walk, as ``direction="both"`` produces) can be merged.
    - ``isinstance(result, WalkLocalFlowResult)`` distinguishes a walk from,
      e.g., the default MST | SOM pipeline, which returns a plain
      `OrderingResult`.

    What is specific to the walk:

    - It follows the local flow of the velocity field from a start tracer, one
      step at a time, and can stop before visiting every tracer (e.g. when no
      unvisited tracer is within ``max_dist``). Skipped tracers leave ``-1``
      slots at the end of ``indices``; see `skipped_indices` and `n_skipped`.
    - It has no ``backbone``, so ``result(gamma)`` interpolates linearly
      between the visited tracers in walk order, over
      ``gamma_range == (0.0, 1.0)``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import phasecurvefit as pcf
    >>> t = jnp.linspace(0, 2 * jnp.pi, 20)
    >>> pos = {"x": jnp.linspace(0, 10, 20), "y": jnp.sin(t)}
    >>> vel = {"x": jnp.ones(20), "y": jnp.cos(t)}

    >>> walk = pcf.order(pos, vel, pcf.orderers.LocalFlowOrderer())
    >>> isinstance(walk, pcf.WalkLocalFlowResult)
    True
    >>> walk.gamma_range
    (0.0, 1.0)
    >>> walk.n_visited, walk.n_skipped
    (Array(20, dtype=int32), Array(0, dtype=int32))
    >>> walk(0.5)["x"]
    Array(5., dtype=float32)

    The default pipeline is not a walk:

    >>> isinstance(pcf.order(pos, vel), pcf.WalkLocalFlowResult)
    False

    """


Direction: TypeAlias = Literal["forward", "backward", "both"]  # noqa: UP040
NanPolicy: TypeAlias = Literal["raise", "omit"]  # noqa: UP040


class _HalfWalkKwargs(TypedDict):
    """Keywords both halves of a ``direction="both"`` walk share."""

    start_idx: int | ISz0
    metric_scale: RLikeSz0
    max_dist: float
    terminate_indices: Set[int] | None
    n_max: int | None
    config: WalkConfig
    metadata: StateMetadata
    nan_policy: NanPolicy


State: TypeAlias = tuple[  # noqa: UP040
    Int[Array, " n_obs"],  # indices in walk order (-1 for skipped)
    Array,  # visited_mask: float array of shape (n_obs,)
    ISz0,  # cur_idx: scalar index
    ISz0,  # step: scalar iteration counter
    Bool[Array, ""],  # stop: scalar flag
    StateMetadata,  # metadata: contains dummy array so JAX preserves it
]


def check_velocities(vs: VectorComponents, nan_policy: str, /) -> VectorComponents:
    """`checks.check_velocities` for the walk; only when the metric reads them.

    A NaN velocity is not just noise to the walk: ``argmin`` returns the first
    NaN -- the lowest-index unvisited tracer, wherever it is. One NaN on a
    shuffled line sent the walk back and forth 4 times (103 times under
    ``FullPhaseSpaceDistanceMetric``).
    """
    return _check_velocities(
        vs,
        nan_policy,
        name="LocalFlowOrderer",
        nan_msg="LocalFlowOrderer's metric reads velocities and found a NaN. To "
        "treat NaN as a missing velocity pass nan_policy='omit'; or drop those "
        "tracers; or walk on position alone "
        "(WalkConfig(metric=SpatialDistanceMetric())).",
    )


def _turned_back(
    start_x: VectorComponents,
    next_x: VectorComponents,
    step_length: Array,
    /,
) -> Array:
    """Whether the next tracer is nearer the walk's start than the current one.

    Strict, so the first step -- from the start itself -- is never "nearer".
    """
    return jnp.asarray(euclidean_distance(start_x, next_x) < step_length)


def _half_candidates(
    cand_xs: VectorComponents,
    cur_x: VectorComponents,
    start_x: VectorComponents,
    start_v: VectorComponents,
    first_step: Bool[Array, ""],
    /,
    *,
    forward: bool,
    active: bool,
    skip_nearer: bool,
) -> Bool[Array, " M"]:
    """Which candidates a half of ``direction="both"`` may step to.

    The first step goes only to the half's own side of the start, by the sign of
    the position along the start velocity (``start_v`` is already negated for a
    backward walk). The forward half keeps the start's plane, and a NaN
    heading, so a start with no usable velocity puts every tracer ahead; the
    backward half keeps neither, so no tracer is on both sides. With
    ``skip_nearer``, later steps also skip any tracer nearer the start than the
    current one, which would double back over the other half. With ``active``
    false every candidate is allowed.
    """
    if not active:
        return jnp.ones(jnp.shape(cand_xs[zeroth(cand_xs)]), dtype=bool)
    heading = jnp.asarray(
        sum((cand_xs[k] - start_x[k]) * start_v[k] for k in start_x)  # type: ignore[operator, misc]  # ArrayLike arithmetic
    )
    on_side = ~(heading < 0) if forward else heading > 0
    nearer_start = vec_euclidean_distance(start_x, cand_xs) < vec_euclidean_distance(
        cur_x, cand_xs
    )
    return (on_side | ~first_step) & (~nearer_start | (not skip_nearer))


@plum.dispatch
def _local_flow_walk(
    xs: VectorComponents,
    vs: VectorComponents,
    /,
    *,
    start_idx: int | ISz0 = 0,
    metric_scale: RLikeSz0 = 1.0,
    max_dist: float = jnp.inf,
    terminate_indices: Set[int] | None = None,
    n_max: int | None = None,
    config: WalkConfig = WalkConfig(),  # noqa: B008
    metadata: StateMetadata | None = None,
    direction: Direction = "forward",
    nan_policy: NanPolicy = "raise",
    _stop_at_start: bool = False,
) -> WalkLocalFlowResult:
    r"""Find an ordered path through phase-space using the local flow.

    The implementation behind `LocalFlowOrderer`. Call sites should use
    ``pcf.order(positions, velocities, pcf.orderers.LocalFlowOrderer())``.

    Parameters
    ----------
    xs
        Position dictionary with 1D array values of shape (N,).
    vs
        Velocity dictionary with 1D array values of shape (N,).
    start_idx : int, optional
        The index of the starting observation (default: 0).
    metric_scale
        Metric-dependent scale parameter. Interpretation depends on the metric:
        - AlignedMomentumDistanceMetric: Momentum weight (distance units)
        - FullPhaseSpaceDistanceMetric: Time scale for velocity-to-position conversion
        - SpatialDistanceMetric: Ignored
        Default: 1.0.
    max_dist
        Maximum allowable distance between neighbors. If the minimum distance
        exceeds this value, the algorithm terminates, leaving remaining points
        unvisited. This is key to the algorithm's ability to skip outliers.
        Default: jnp.inf (no limit).
    terminate_indices
        Set of indices at which to terminate the algorithm if reached.
        Default: None.
    n_max
        Maximum number of iterations. Default: None (process all points).
    config : WalkConfig
        Configuration for neighbor queries, containing both the distance metric
        and the query strategy. Use ``WalkConfig(metric=..., strategy=...)`` to
        customize. Defaults to ``WalkConfig()`` which uses
        ``AlignedMomentumDistanceMetric`` with ``BruteForce``.

    metadata
        Optional metadata to pass through the algorithm state without
        participating in computation. Useful for unit systems or other context.
    direction
        Direction to walk the local flow. 'forward' walks along the velocity
        field, 'backward' walks against the velocity field, and 'both' walks in
        both directions.  Default is 'forward'. Under 'both', the first step of
        each half goes only to a tracer on its own side of ``start_idx``, by
        the sign of the position along the start velocity: the forward half
        takes tracers on or ahead of the start, the backward half those behind
        it. After the first step a half must not double back over the other one. A
        metric that reads velocity stops at a tracer nearer the start than the
        current one. A metric that ignores velocity, such as
        ``SpatialDistanceMetric``, walks the same way in both directions, so the
        first-step rule is what sends the halves apart, and after it the half
        skips such tracers and stops when none is left.
    nan_policy
        See :class:`~phasecurvefit.orderers.LocalFlowOrderer`.

    Returns
    -------
    WalkLocalFlowResult
        NamedTuple with fields:

        - "indices": ordered indices array with -1 for unvisited observations.
        - "visited": boolean array indicating visited observations.
        - "xs": original xs dict
        - "vs": original vs dict

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import phasecurvefit as pcf

    Create phase-space data for a simple stream:

    >>> pos = {
    ...     "x": jnp.array([0.0, 1.0, 2.0, 3.0, 4.0]),
    ...     "y": jnp.array([0.0, 0.1, 0.2, 0.3, 0.4]),
    ... }
    >>> vel = {
    ...     "x": jnp.array([1.0, 1.0, 1.0, 1.0, 1.0]),
    ...     "y": jnp.array([0.1, 0.1, 0.1, 0.1, 0.1]),
    ... }

    Run the algorithm starting from index 0:

    >>> result = pcf.order(pos, vel, pcf.orderers.LocalFlowOrderer(metric_scale=0.5))
    >>> result.ordering
    Array([0, 1, 2, 3, 4], dtype=int32)

    Walk in the backward direction:

    >>> result_backward = pcf.order(
    ...     pos,
    ...     vel,
    ...     pcf.orderers.LocalFlowOrderer(
    ...         start_idx=4, metric_scale=0.5, direction="backward"
    ...     ),
    ... )
    >>> result_backward.indices
    Array([4, 3, 2, 1, 0], dtype=int32)

    """
    # ``None`` rather than a shared ``StateMetadata()``: the default would be
    # a single instance created at definition time. Its *attributes* are
    # frozen -- the declared base is ``quax.Value``, which subclasses
    # ``equinox.Module`` -- but ``_data`` is an ordinary dict, so a mutation
    # reaching through that attribute would leak into every later call.
    metadata = StateMetadata() if metadata is None else metadata

    if direction == "both":
        kwargs: _HalfWalkKwargs = {
            "start_idx": start_idx,
            "metric_scale": metric_scale,
            "max_dist": max_dist,
            "terminate_indices": terminate_indices,
            "n_max": n_max,
            "config": config,
            "metadata": metadata,
            "nan_policy": nan_policy,
        }
        # The first step of each half goes to its own side of the start, and a
        # half does not double back toward it. Left to run out, each walk
        # reaches its end and doubles back over the other's half: on a line
        # 0..10 started at 5, the combined ordering came out
        # [10 9 8 7 6 0 1 2 3 4 5].
        result_forward = _local_flow_walk(
            xs, vs, **kwargs, direction="forward", _stop_at_start=True
        )
        result_backward = _local_flow_walk(
            xs, vs, **kwargs, direction="backward", _stop_at_start=True
        )
        return combine_results(result_forward, result_backward)

    # ---------------------------------------------------------------

    # Get number of observations from first xs array
    key0 = zeroth(xs)
    n_obs = jnp.shape(xs[key0])[0]

    # Validate start_idx. A concrete index is checked in Python so the error
    # arrives immediately; a traced one -- which is what a chained orderer
    # supplies under `jit` -- is checked on device instead, since `if` on a
    # tracer raises before it can report anything useful.
    msg = f"start_idx {start_idx} out of bounds for data with {n_obs} observations."
    if isinstance(start_idx, int):
        if start_idx < 0 or start_idx >= n_obs:
            raise ValueError(msg)
    else:
        start_idx = eqx.error_if(start_idx, (start_idx < 0) | (start_idx >= n_obs), msg)

    # Set n_max to n_obs if not provided
    n_max = n_obs if n_max is None else n_max

    # Initialize terminate_indices as empty set if None
    terminate_indices = set() if terminate_indices is None else terminate_indices

    if config.metric.uses_velocity:
        vs = check_velocities(vs, nan_policy)

    # Store original velocities for the result and optionally negate velocities
    # for backward walk (internal use only).
    vs_original = vs
    if direction == "backward":
        vs = jtu.map(jnp.negative, vs)

    # Where the walk began, and which way it set off (``vs`` is already negated
    # for a backward walk), for ``_stop_at_start``.
    start_x = jtu.map(lambda x: x[start_idx], xs)
    start_v = jtu.map(lambda v: v[start_idx], vs)

    # Extract metric and strategy from config
    query_state = config.strategy.init(xs, metadata=metadata)

    # Create ordered_idxs array (-1 for unused slots)
    ordered_arr = -jnp.ones(n_obs, dtype=int)
    ordered_arr = ordered_arr.at[0].set(start_idx)

    # Create visited mask (0.0 for visited, 1.0 for available)
    unvisited = jnp.ones(n_obs, dtype=bool)
    unvisited = unvisited.at[start_idx].set(False)

    # Convert terminate_indices to array outside the loop
    terminate_arr = (
        jnp.array(list(terminate_indices))
        if terminate_indices
        else jnp.array([], dtype=int)
    )

    # Pack the state tuple
    state: State = (ordered_arr, unvisited, start_idx, 1, False, metadata)  # type: ignore[assignment]  # Python scalars; the loop carries them as arrays

    def cond_fn(state: State, /) -> Bool[Array, ""]:
        """Continue looping if there are remaining points and iterations left."""
        # Partially unpack state for info related to stopping
        _, _, cur_idx, step, stop, *_ = state

        # Check if current index should terminate
        should_not_terminate = jnp.where(
            terminate_arr.size > 0, jnp.all(cur_idx != terminate_arr), jnp.array(True)
        )

        # Continue if we haven't reached max steps, not signaled to stop, and
        # haven't hit a terminate index
        return jnp.logical_and(
            jnp.logical_and(step < n_max, jnp.logical_not(stop)), should_not_terminate
        )

    # NOTE: body_fn stays un-jitted; when the walk is wrapped in jax.jit,
    # equinox.internal.while_loop traces this body once per iteration, so a
    # local jit would be redundant. The bounded while_loop is scan-based and
    # more efficient.
    def body_fn(state: State, /) -> State:
        """Process one iteration using dict-based phase-space operations."""
        # Unpack carry: path indices
        path, unvisited, cur_idx, step, _, metadata = state

        # Query the strategy at the current point. With candidate indices
        # (e.g. KDTree), every quantity below is computed over the candidates
        # only, so a step costs O(k) rather than O(n).
        query_result = config.strategy.query_at(
            query_state, cur_idx, xs, vs, config.metric, metric_scale
        )
        ds = query_result.distances
        candidate_idxs = query_result.indices
        if candidate_idxs is None:
            cand_unvisited, cand_xs = unvisited, xs
        else:
            if ds.shape != candidate_idxs.shape:
                msg = (
                    "QueryResult.distances must be aligned with "
                    f"QueryResult.indices; got shapes {ds.shape} and "
                    f"{candidate_idxs.shape}."
                )
                raise ValueError(msg)
            cand_unvisited = unvisited[candidate_idxs]
            cand_xs = jtu.map(lambda x: x[candidate_idxs], xs)

        cur_x = jtu.map(lambda x: x[cur_idx], xs)
        spatial_ds = vec_euclidean_distance(cur_x, cand_xs)

        # Under ``direction="both"`` a half keeps off the other's tracers. Its
        # first step goes to its own side of the start. After that a metric that
        # ignores velocity skips any tracer nearer the start than the current
        # one, and a metric that reads velocity stops at such a tracer, below.
        cand_unvisited = cand_unvisited & _half_candidates(
            cand_xs,
            cur_x,
            start_x,
            start_v,
            cur_idx == start_idx,
            forward=direction == "forward",
            active=_stop_at_start,
            skip_nearer=not config.metric.uses_velocity,
        )

        # A candidate whose metric distance is not finite -- a missing (NaN)
        # velocity under ``nan_policy="omit"``, at either end -- is scored by
        # position alone. Left NaN, ``argmin`` would return the first NaN.
        ds = jnp.where(jnp.isfinite(ds), ds, spatial_ds)

        # Nearest unvisited candidate under the metric.
        ds_masked = jnp.where(cand_unvisited, ds, jnp.inf)
        best = jnp.argmin(ds_masked)
        best_dist = ds_masked[best]
        best_idx = best if candidate_idxs is None else candidate_idxs[best]

        # Check termination BEFORE adding the point. Stop if:
        # 1. All unvisited points exceed max distance (min_dist > max_dist), OR
        # 2. No unvisited candidates remain (isinf best_dist), OR
        # 3. Selected point itself exceeds max spatial distance (forced to
        #    backtrack)
        # For KDTree, (1) is computed over the candidates only. Whenever some
        # candidate is unvisited this equals (1) over all points: the
        # candidates are the nearest points in space, so the nearest unvisited
        # point is among them. When every candidate is visited, min_dist is
        # inf rather than the global value, but (2) stops the walk regardless.
        min_dist = jnp.min(jnp.where(cand_unvisited, spatial_ds, jnp.inf))
        new_stop = jnp.logical_or(
            jnp.logical_or(min_dist > max_dist, jnp.isinf(best_dist)),
            spatial_ds[best] > max_dist,
        )
        # A half stops where its next tracer is nearer the start than the
        # current one. A metric that ignores velocity has already skipped such
        # tracers above, so for it this never fires. Always evaluated (a few
        # scalar ops) and masked, rather than branched.
        turned_back = _turned_back(
            start_x, jtu.map(lambda x: x[best], cand_xs), spatial_ds[best]
        )
        new_stop = jnp.logical_or(new_stop, _stop_at_start & turned_back)

        # Conditional update: only add if not terminating. Written as
        # single-element updates so a step doesn't touch all n entries.
        new_path = path.at[step].set(jnp.where(new_stop, path[step], best_idx))
        new_unvisited = unvisited.at[best_idx].set(
            jnp.logical_and(new_stop, unvisited[best_idx])
        )
        new_step = jnp.where(new_stop, step, step + 1)
        new_cur_idx = jnp.where(new_stop, cur_idx, best_idx)

        return (new_path, new_unvisited, new_cur_idx, new_step, new_stop, metadata)

    # Use custom bounded_while_loop for efficient scan-based implementation that
    # skips iterations once condition is met.  The parent walk
    # wrapper handles quaxification, so we don't quaxify here.
    final_state = bounded_while_loop(cond_fn, body_fn, state, max_steps=n_max)

    # Extract results - return arrays directly
    final_ordered, *_ = final_state

    # Set gamma_range based on direction
    gamma_range = (-1.0, 0.0) if direction == "backward" else (0.0, 1.0)

    # Package results into WalkLocalFlowResult. This is a NamedTuple, so can be
    # unpacked easily.
    # Velocity-awareness is a property of the metric, not of ``metric_scale``: a
    # zero scale makes a phase-space metric numerically position-only, but the
    # walk is still configured to follow the flow. Set here rather than in
    # `LocalFlowOrderer.order` so direct callers report it too.
    return WalkLocalFlowResult(
        positions=dict(xs),
        velocities=dict(vs_original),
        indices=final_ordered,
        gamma_range=gamma_range,
        velocity_aware=config.metric.uses_velocity,
    )


def order_w(res: WalkLocalFlowResult, /) -> tuple[ArrayComponents, ArrayComponents]:
    """Get xs and vs in the ordered sequence from a WalkLocalFlowResult.

    Filters out unvisited indices (marked as -1) and returns only the visited
    observations in the order they were traversed.

    Parameters
    ----------
    res
        The result from the local-flow walk.

    Returns
    -------
    xs : dict[str, Array]
        Position arrays reordered according to the algorithm's output,
        with unvisited observations removed.
    vs : dict[str, Array]
        Velocity arrays reordered according to the algorithm's output,
        with unvisited observations removed.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import phasecurvefit as pcf
    >>> pos = {"x": jnp.array([3.0, 1.0, 2.0])}
    >>> vel = {"x": jnp.array([1.0, 1.0, 1.0])}
    >>> lfo = pcf.orderers.LocalFlowOrderer(start_idx=1, metric_scale=0.0)
    >>> result = pcf.order(pos, vel, lfo)
    >>> ordered_pos, ordered_vel = pcf.order_w(result)

    """
    # Filter out -1 (unvisited) indices
    ordering = res.ordering  # pre-computed ordering of visited indices
    order = lambda x: x[ordering]  # noqa: E731
    return jtu.map(order, res.positions), jtu.map(order, res.velocities)


# ===================================================================


@plum.dispatch
def combine_results(
    result_fwd: WalkLocalFlowResult, result_bwd: WalkLocalFlowResult, /
) -> WalkLocalFlowResult:
    r"""Combine forward and reverse flow walk results into a single result.

    Takes the results from two separate local-flow walks (one forward, one
    reverse) and combines them into a single coherent ordering. This is useful
    for tracing complete stellar streams that extend in both directions from a
    starting point.

    The combination strategy assumes both walks started from the same index:

    1. Forward walk: [start_idx, idx1_fwd, idx2_fwd, ...]
    2. Backward walk: [start_idx, idx1_bwd, idx2_bwd, ...]
    3. Combined: [idx2_bwd, idx1_bwd, start_idx, idx1_fwd, idx2_fwd, ...]

    Duplicate indices are removed while preserving order, ensuring each point
    appears only once in the final ordering.

    Parameters
    ----------
    result_fwd : WalkLocalFlowResult
        Result from a forward walk (direction='forward').
    result_bwd : WalkLocalFlowResult
        Result from a backward walk (direction='backward'), typically starting
        from the same index as the forward walk.

    Returns
    -------
    WalkLocalFlowResult
        {class}`~typing.NamedTuple` with combined ordering that includes both
        forward and backward traversals. Indices are ordered from the backward
        tail through the starting point to the forward tail. The gamma_range
        is stitched together: if result_bwd has gamma_range [min_bwd, 0] and
        result_fwd has gamma_range [0, max_fwd], the combined result has
        gamma_range [min_bwd, max_fwd].

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import phasecurvefit as pcf

    Create phase-space data for a stream extending in both directions:

    >>> pos = {
    ...     "x": jnp.array([0.0, 1.0, 2.0, 3.0, 4.0]),
    ...     "y": jnp.array([0.0, 0.1, 0.2, 0.3, 0.4]),
    ... }
    >>> vel = {
    ...     "x": jnp.array([1.0, 1.0, 1.0, 1.0, 1.0]),
    ...     "y": jnp.array([0.1, 0.1, 0.1, 0.1, 0.1]),
    ... }

    Run forward and backward walks from the middle:

    >>> fwd = pcf.orderers.LocalFlowOrderer(start_idx=2, metric_scale=0.5)
    >>> bwd = pcf.orderers.LocalFlowOrderer(
    ...     start_idx=2, metric_scale=0.5, direction="backward"
    ... )
    >>> result_fwd = pcf.order(pos, vel, fwd)
    >>> result_bwd = pcf.order(pos, vel, bwd)

    Combine the results:

    >>> result = pcf.combine_results(result_fwd, result_bwd)
    >>> result.indices
    Array([4, 3, 0, 1, 2], dtype=int32)

    This combines the forward walk (2→3→4) and backward walk (2→1→0) into a
    single ordering (0, 1, 2, 3, 4).

    Notes
    -----
    The combined ordering places the starting point near the center, with the
    backward walk indices on the left and forward walk indices on the right.
    This is useful for:

    - Tracing complete stellar streams from a central progenitor
    - Exploring both tidal tails of a disrupting stream
    - Verifying stream connectivity in both directions
    - Handling bifurcated or complex stream geometries

    """
    # Full equality check using efficient tree operations
    # Use tuples to combine positions and velocities for one map/reduce pass
    # (tuples compile more efficiently than dicts)
    # ``equal_nan``: a missing (NaN) velocity, allowed under
    # ``nan_policy="omit"``, is still the same data in both walks.
    matches = jtu.map(
        lambda a, b: jnp.array_equal(a, b, equal_nan=True),
        (result_fwd.positions, result_fwd.velocities),
        (result_bwd.positions, result_bwd.velocities),
    )
    all_match = jtu.reduce(jnp.logical_and, matches)

    # Error if they don't match
    _ = value_error_if(
        all_match,
        jnp.logical_not(all_match),
        "result_fwd and result_bwd must have the same positions and velocities",
    )

    # Get start_idx (first element in both, should be the same)
    start_idx = result_fwd.indices[0]

    # Skip start_idx from each walk and backward the backward walk
    forward_tail = result_fwd.indices[1:]
    backward_tail = jnp.flip(result_bwd.indices[1:])

    # Concatenate: backward_tail + start_idx + forward_tail
    combined_raw = jnp.concat([backward_tail, jnp.array([start_idx]), forward_tail])

    # Deduplicate while preserving order (ignore -1 and repeats): keep each
    # index's first occurrence, then move the kept entries to the front.
    n_obs = len(result_fwd.indices)
    pos = jnp.arange(combined_raw.size)
    valid = combined_raw >= 0
    first = (
        jnp.full(n_obs, combined_raw.size)
        .at[jnp.where(valid, combined_raw, n_obs)]
        .min(pos, mode="drop")
    )
    is_new = valid & (first[jnp.where(valid, combined_raw, 0)] == pos)
    order = jnp.argsort(~is_new, stable=True)
    indices = jnp.where(is_new[order], combined_raw[order], -1)[:n_obs].astype(int)

    # Combine gamma ranges: backward [-1, 0] + forward [0, 1] → [-1, 1]
    min_gamma_bwd, _ = result_bwd.gamma_range
    _, max_gamma_fwd = result_fwd.gamma_range
    combined_gamma_range = (min_gamma_bwd, max_gamma_fwd)

    return WalkLocalFlowResult(
        positions=result_fwd.positions,
        velocities=result_fwd.velocities,
        indices=indices,
        gamma_range=combined_gamma_range,
        # Either walk having used velocity makes the combined ordering
        # velocity-informed; taking only the forward result's flag would report
        # a false negative on results built with different configs.
        velocity_aware=result_fwd.velocity_aware or result_bwd.velocity_aware,
    )
