"""The local-flow orderer: the velocity-following walk, one step at a time."""

__all__: tuple[str, ...] = ("LocalFlowOrderer", "LocalFlowState")

import dataclasses
import functools
import operator

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxknn import far_rows
from jaxtyping import Array, Float, Int, PRNGKeyArray

from jaxmore import bounded_while_loop

from .base import (
    AbstractOrderer,
    OrderInfo,
    check_fitted_size,
    chord_along_ordering,
    order_by_chord,
    ustrip_scalar,
)
from .result import Polyline
from phasecurvefit._src.abstract_result import AbstractResult
from phasecurvefit._src.algorithm import (
    Direction,
    NanPolicy,
    StateMetadata,
    WalkHalf,
    WalkLocalFlowResult,
    WalkOptions,
    _walk_body,
    check_velocities,
    combine_results,
    walk_continues,
    walk_result,
    walk_start,
    walk_step,
)
from phasecurvefit._src.checks import (
    check_direction,
    check_matching_keys,
    check_metric_scale,
    check_nan_policy,
    drop_absent,
    value_error_if,
)
from phasecurvefit._src.neighbors import BucketKDTree, _as_float
from phasecurvefit._src.phasespace import safe_norm
from phasecurvefit._src.query_config import WalkConfig


def _resolve_start_idx(
    start_idx: int | None,
    prior: AbstractResult | None,
    weights: Float[Array, " N"] | None,
    /,
) -> int | Int[Array, ""]:
    """Pick where the walk starts, taking it from ``prior`` when unset.

    An explicit index always wins. Otherwise the first observation of the prior
    stage's ordering is used: an ``MSTOrderer`` orders tip to tip along the
    graph diameter, so its first observation is an endpoint of the curve --
    which is what the walk needs and what the caller would otherwise have to
    work out by hand.

    Falls back to the first tracer with a positive weight (``0`` without
    weights) when there is no prior stage, or it visited no present tracer.
    """
    if start_idx is not None:
        return start_idx
    fallback = 0 if weights is None else jnp.argmax(weights > 0)
    if prior is None:
        return fallback
    indices = jnp.asarray(prior.indices)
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
    return jnp.where(jnp.any(visited), first, fallback)


class LocalFlowOrderer(AbstractOrderer):
    """Order tracers with the velocity-following local-flow walk.

    This is the primary way to run the walk, via the uniform orderer interface:
    ``pcf.order(positions, velocities, pcf.orderers.LocalFlowOrderer())``. It is
    *not* what ``pcf.order`` runs with no orderer -- that is the MST | SOM
    default pipeline. Each ``step`` moves the walk to one more tracer;
    ``direction="both"`` steps both halves and combines them with
    ``combine_results``. With a :class:`~phasecurvefit.strats.KDTree` strategy
    each ``step`` rebuilds the tree, so for many steps call ``run``, which
    builds it once. A State projected onto other data (through ``params``) keys
    each tracer by the arc length at its nearest backbone vertex, so tracers
    past either end of the backbone, or nearest the same vertex, tie and keep
    their input order.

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
        start from ``prior`` when the walk is chained after another orderer, and
        uses the first tracer with a positive weight (``0`` without weights)
        when it is not.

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
        Maximum number of iterations, non-negative. ``None`` walks until every
        tracer is visited.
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

    Notes
    -----
    ``weights``: the walk never steps onto a tracer with weight 0, so it ends
    as a ``-1`` slot, and its velocity is not checked. A positive weight does
    not change which tracer is nearest, so any positive weights give the same
    walk as none. With ``start_idx=None`` and no prior stage the walk starts on
    the first tracer with a positive weight. Starting on a zero-weight tracer
    raises :class:`ValueError`; under ``jit`` or ``vmap`` the check runs on
    the device and fails with a JAX runtime error carrying the same message.
    Weights given only to ``step`` or ``run`` leave out tracers the walk has not
    reached yet; weight 0 on one it has already visited raises in the same way.
    ``project`` on ``params(state)`` leaves zero-weight tracers unvisited too.

    ``position_errors`` and ``velocity_errors`` are validated and carried on
    the result; the walk does not use them.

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
        """Reject an unknown ``direction``, ``nan_policy`` or ``n_max``."""
        check_direction(self.direction)
        if self.n_max is not None and self.n_max < 0:
            msg = f"n_max must be non-negative or None, got {self.n_max}."
            raise ValueError(msg)
        check_nan_policy(self.nan_policy)
        check_metric_scale(self.metric_scale)

    def _with_usys(self, usys: object, /) -> "LocalFlowOrderer":
        # Lengths: a Quantity is stripped into ``usys``; a bare number is taken
        # to be in it already.
        return dataclasses.replace(
            self,
            metric_scale=ustrip_scalar(self.metric_scale, usys),  # type: ignore[arg-type]
            max_dist=ustrip_scalar(self.max_dist, usys),  # type: ignore[arg-type]
        )

    def num_steps(self, n_obs: int, /) -> int:
        """Return the walk's maximum length: ``n_max``, or ``n_obs``."""
        return n_obs if self.n_max is None else self.n_max

    def _options(self, n_obs: int, backward: bool, /) -> WalkOptions:  # noqa: FBT001
        return WalkOptions(
            config=self.config,
            metric_scale=self.metric_scale,
            max_dist=self.max_dist,
            terminate_indices=self.terminate_indices,
            n_max=self.num_steps(n_obs),
            backward=backward,
            stop_at_start=self.direction == "both",
        )

    @property
    def _backward(self) -> tuple[bool, ...]:
        """Whether each half walks backward."""
        return {"forward": (False,), "backward": (True,), "both": (False, True)}[
            self.direction
        ]

    def _init(
        self,
        key: PRNGKeyArray,  # noqa: ARG002
        q: dict[str, Array],
        p: dict[str, Array],
        prior: AbstractResult | None,
        weights: Float[Array, " N"] | None,
        /,
    ) -> "LocalFlowState":
        """Start the walk (each half, for ``"both"``) at its start index."""
        start = _resolve_start_idx(self.start_idx, prior, weights)
        halves = tuple(walk_start(q, start) for _ in self._backward)
        if weights is not None:  # after walk_start has checked the bounds
            halves = value_error_if(
                halves,
                weights[halves[0].start] <= 0,
                "The walk cannot start on a tracer with weight 0, which is "
                "absent; pick a start_idx with a positive weight.",
            )
        halves = _absent_visited(halves, weights)
        return LocalFlowState(halves=halves, backbone=self._backbone(halves, q, p))

    def _checked(self, p: dict[str, Array], /) -> dict[str, Array]:
        if not self.config.metric.uses_velocity:
            return p
        return dict(check_velocities(p, self.nan_policy))  # type: ignore[arg-type]

    def _step(
        self,
        state: "LocalFlowState",
        q: dict[str, Array],
        p: dict[str, Array],
        weights: Float[Array, " N"] | None,
        /,
    ) -> tuple["LocalFlowState", OrderInfo]:
        """Move each half to one more tracer, unless it has stopped."""
        halves = _require_halves(state, q, weights)
        p = self._checked(p)
        n = int(next(iter(q.values())).shape[0])
        q_walk = _absent_far(q, weights)
        query_state = self.config.strategy.init(q_walk, metadata=StateMetadata())
        halves = tuple(
            walk_step(h, q_walk, p, query_state, self._options(n, b))
            for h, b in zip(halves, self._backward, strict=True)
        )
        new = LocalFlowState(halves=halves, backbone=self._backbone(halves, q, p))
        return new, OrderInfo(step=_total_steps(halves))

    def _run(
        self,
        state: "LocalFlowState",
        q: dict[str, Array],
        p: dict[str, Array],
        num_steps: int,
        weights: Float[Array, " N"] | None,
        /,
    ) -> tuple["LocalFlowState", OrderInfo]:
        """Take ``num_steps`` steps in a bounded while loop.

        Equal to ``num_steps`` calls of ``step``: a stopped half stays put.
        """
        halves = _require_halves(state, q, weights)
        p = self._checked(p)  # validated even for 0 steps, as for any other count
        if num_steps == 0:
            return state, OrderInfo(step=jnp.zeros((0,), jnp.int32))
        n = int(next(iter(q.values())).shape[0])
        q_walk = _absent_far(q, weights)
        query_state = self.config.strategy.init(q_walk, metadata=StateMetadata())
        out, counts = [], []
        for h, b in zip(halves, self._backward, strict=True):
            opts = self._options(n, b)
            end = bounded_while_loop(
                functools.partial(_continues, opts=opts),
                functools.partial(
                    _body, q=q_walk, p=p, query_state=query_state, opts=opts
                ),
                h,
                max_steps=num_steps,
                # A run may stop short of the walk's end: the next run
                # carries on from there.
                check_termination=False,
            )
            out.append(end)
            # A half takes one step per iteration until it stops for good, so
            # its counter after iteration i is min(start + i, end).
            ahead = h.step + jnp.arange(1, num_steps + 1, dtype=jnp.int32)
            counts.append(jnp.minimum(ahead, end.step))
        halves = tuple(out)
        new = LocalFlowState(halves=halves, backbone=self._backbone(halves, q, p))
        total = functools.reduce(operator.add, counts) - (len(halves) - 1)
        return new, OrderInfo(step=total)

    def _combined(
        self, halves: tuple[WalkHalf, ...], q: dict[str, Array], p: dict[str, Array], /
    ) -> WalkLocalFlowResult:
        """Combine the halves into the walk's ordering so far, without a chord."""
        dirs: tuple[Direction, ...] = (
            ("backward",) if self._backward == (True,) else ("forward", "backward")
        )
        results = [
            walk_result(h.path, q, p, d, self.config)
            for h, d in zip(halves, dirs, strict=False)
        ]
        if len(results) == 1:
            return results[0]
        both = combine_results(*results)  # int64 indices under x64: match one half
        return dataclasses.replace(both, indices=both.indices.astype(jnp.int32))

    def _backbone(
        self, halves: tuple[WalkHalf, ...], q: dict[str, Array], p: dict[str, Array], /
    ) -> Polyline:
        """Gather the visited tracers' positions in walk order, padded with the last."""
        idx = self._combined(halves, q, p).indices
        size = jnp.sum(idx >= 0).astype(jnp.int32)
        gather = jnp.where(idx >= 0, idx, idx[jnp.maximum(size - 1, 0)])
        return Polyline(vertices={k: v[gather] for k, v in q.items()}, size=size)

    def _project(
        self,
        state: "LocalFlowState",
        q: dict[str, Array],
        p: dict[str, Array],
        prior: AbstractResult | None,  # noqa: ARG002
        weights: Float[Array, " N"] | None,
        /,
    ) -> WalkLocalFlowResult:
        """Order the walk's own tracers, or other tracers along its path.

        With the State: the tracers in walk order, without those of weight 0,
        with the arc length along the path through them as ``chord``. With
        ``params(state)``: every tracer, ordered by the arc length along that
        path at its nearest vertex, except those with weight 0, which stay
        unvisited.
        """
        check_matching_keys(backbone=state.backbone.vertices, positions=q)
        if state.halves is not None:
            check_fitted_size(
                state.halves[0].path, int(next(iter(q.values())).shape[0])
            )
            result = self._combined(state.halves, q, p)
            # Weights given only here: leave out tracers the walk has visited.
            idx = drop_absent(result.indices, weights)
            idx = idx[jnp.argsort(idx < 0, stable=True)]  # visited ones first
            return dataclasses.replace(
                result, indices=idx, chord=chord_along_ordering(q, idx)
            )
        comps = sorted(q)
        # Integer tracers (pixel indices) are promoted: the float backbone must
        # not be truncated to their dtype.
        pts = _as_float(jnp.stack([q[c] for c in comps], 1))
        bb = state.backbone.stacked().astype(pts.dtype)
        # The padded tail repeats the last vertex, a zero-length segment;
        # ``safe_norm`` has a finite gradient there and does not overflow
        # float32 at 1e19. A NaN vertex or tracer never gets here: the kNN query
        # below refuses non-finite points with an error.
        seg = safe_norm(bb[1:] - bb[:-1])
        s_bb = jnp.concat([jnp.zeros(1, seg.dtype), jnp.cumsum(seg)])
        near = BucketKDTree().knn(
            jax.lax.stop_gradient(bb), 1, queries=jax.lax.stop_gradient(pts)
        )[0][:, 0]
        indices, chord = order_by_chord(s_bb[near], weights)
        return WalkLocalFlowResult(
            positions=q,
            velocities=p,
            indices=indices,
            gamma_range={"forward": (0.0, 1.0), "backward": (-1.0, 0.0)}.get(
                self.direction, (-1.0, 1.0)
            ),
            backbone={c: bb[:, i] for i, c in enumerate(comps)},
            backbone_size=state.backbone.size,
            chord=chord,
            velocity_aware=self.config.metric.uses_velocity,
        )

    def params(self, state: "LocalFlowState", /) -> "LocalFlowState":
        """Keep the walk's path as a polyline, dropping its own tracers' indices."""
        return dataclasses.replace(state, halves=None)


class LocalFlowState(eqx.Module):
    """A :class:`LocalFlowOrderer` walk in progress.

    Attributes
    ----------
    halves
        The walk, one per half (two for ``direction="both"``): the visit order,
        which tracers are free, where it is and whether it stopped. Fit-only.
    backbone
        The visited tracers' positions in walk order.

    """

    halves: tuple[WalkHalf, ...] | None
    backbone: Polyline


def _total_steps(halves: tuple[WalkHalf, ...], /) -> Int[Array, ""]:
    # Each half counts the shared start, so count it once.
    steps = jnp.stack([h.step for h in halves]).astype(jnp.int32)
    return jnp.sum(steps, dtype=jnp.int32) - (len(halves) - 1)


def _continues(half: WalkHalf, /, *, opts: WalkOptions) -> Array:
    return walk_continues(half, opts)


def _body(
    half: WalkHalf,
    /,
    *,
    q: dict[str, Array],
    p: dict[str, Array],
    query_state: object,
    opts: WalkOptions,
) -> WalkHalf:
    return _walk_body(half, q, p, query_state, opts)


def _absent_far(
    q: dict[str, Array], weights: Float[Array, " N"] | None, /
) -> dict[str, Array]:
    """Move the zero-weight tracers farther away than any present one.

    A query strategy that searches for the ``k`` nearest tracers (``KDTree``)
    then finds present ones, and absent ones only once those have run out.
    `_absent_visited` keeps the walk off them either way. ``q`` is finite there:
    the base class has filled the absent rows.
    """
    if weights is None:
        return q
    comps = sorted(q)
    pts = jax.lax.stop_gradient(_as_float(jnp.stack([q[c] for c in comps], 1)))
    far = far_rows(pts, pts.shape[0])
    return {c: jnp.where(weights > 0, q[c], far[:, i]) for i, c in enumerate(comps)}


def _absent_visited(
    halves: tuple[WalkHalf, ...], weights: Float[Array, " N"] | None, /
) -> tuple[WalkHalf, ...]:
    """Take the zero-weight tracers out of each half's unvisited set.

    The walk only steps onto an unvisited tracer, so an absent one is never
    chosen and never enters the path: it ends as a ``-1`` slot. A positive
    weight changes nothing.
    """
    if weights is None:
        return halves
    return tuple(
        dataclasses.replace(h, unvisited=h.unvisited & (weights > 0)) for h in halves
    )


def _require_halves(
    state: LocalFlowState, q: dict[str, Array], weights: Float[Array, " N"] | None, /
) -> tuple[WalkHalf, ...]:
    if state.halves is None:
        msg = (
            "This state holds only the walk's path (from params), so it cannot "
            "take more steps; start a new walk with orderer.init."
        )
        raise ValueError(msg)
    check_fitted_size(state.halves[0].path, int(next(iter(q.values())).shape[0]))
    if weights is None:
        return state.halves
    # An absent row's position has been replaced, so the walk cannot go on from
    # it, and its place on the path is lost.
    paths = jnp.stack([h.path for h in state.halves])
    halves = value_error_if(
        state.halves,
        jnp.any(drop_absent(paths, weights) != paths),
        "The walk has already visited a tracer that now has weight 0. Give the "
        "weights to init too, so that the walk leaves it out from the start.",
    )
    return _absent_visited(halves, weights)
