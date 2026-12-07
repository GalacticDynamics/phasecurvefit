"""Interop with unxt Quantity for phasespace functions.

This module registers plum dispatch overloads for phasespace functions to work
with unxt Quantity-valued component dictionaries. This enables seamless use of
physical units throughout phase-space calculations.

When unxt is installed, these dispatches automatically handle:
- Distance calculations preserving units
- Direction vectors (unitless by nature)
- Velocity norms with proper unit handling
- Cosine similarity normalized correctly

Examples
--------
>>> import jax.numpy as jnp
>>> import unxt as u
>>> from phasecurvefit._src.phasespace import euclidean_distance

With Quantity-valued components:

>>> q_a = {"x": u.Q(0.0, "m"), "y": u.Q(0.0, "m")}
>>> q_b = {"x": u.Q(3.0, "m"), "y": u.Q(4.0, "m")}
>>> result = euclidean_distance(q_a, q_b)
>>> float(result.to("m").value)
5.0

"""

__all__: tuple[str, ...] = ()

import dataclasses
from collections.abc import Mapping
from typing import Any, TypeAlias

import jax.numpy as jnp
import plum
import quax
from jax import lax
from jaxtyping import Array, ArrayLike, Float, Real

import quaxed.numpy as qnp
import unxt as u
from unxt import AbstractQuantity as AbcQ
from unxt.quantity import AllowValue

from phasecurvefit._src import algorithm, phasespace
from phasecurvefit._src.abstract_result import AbstractResult
from phasecurvefit._src.algorithm import (
    Direction,
    NanPolicy,
    StateMetadata,
    WalkLocalFlowResult,
)
from phasecurvefit._src.checks import (
    check_position_errors,
    check_velocity_errors,
    check_weights,
)
from phasecurvefit._src.custom_types import VectorComponents
from phasecurvefit._src.nn.normalize import StandardScalerNormalizer
from phasecurvefit._src.nn.order_net import _chord_values
from phasecurvefit._src.orderers.localflow import (
    LocalFlowOrderer,
    _finalize,
    _resolve_start_idx,
)
from phasecurvefit._src.orderers.mst import MSTOrderer
from phasecurvefit._src.orderers.result import OrderingResult
from phasecurvefit._src.orderers.ridge import RidgeOrderer
from phasecurvefit._src.orderers.som import SOMOrderer
from phasecurvefit._src.query_config import WalkConfig

RQSz0: TypeAlias = Real[AbcQ, " "]  # noqa: UP040
ScalarQComponents: TypeAlias = Mapping[str, RQSz0]  # noqa: UP040
VectorQComponents: TypeAlias = Mapping[str, Real[AbcQ, " N"]]  # noqa: UP040


# ==============================================================================
# JAX primitives dispatch for Quantity handling
# ==============================================================================


@quax.register(lax.scan_p)
def scan_p_statemetadata_quantity(
    metadata: StateMetadata, terminate_arr: ArrayLike, /, *args: Any, **kw: Any
) -> tuple[Array, Array, Array, Array, Array, StateMetadata]:
    """Handle ``lax.scan`` when StateMetadata is the leading carry element.

    Quax flattens the bounded_while_loop carry into positional args, with the
    metadata first. The remaining args (positions, velocities, consts, state)
    vary in number with dimensionality and query strategy, so strip units from
    all of them, call the primitive, and re-attach the metadata.
    """
    usys = metadata.get("usys")
    if usys is None:
        msg = "No unit system found in StateMetadata"
        raise RuntimeError(msg)

    *out, _ = lax.scan_p.bind(  # type: ignore[no-untyped-call]
        jnp.array(True),  # noqa: FBT003
        terminate_arr,
        *[u.ustrip(AllowValue, usys, arg) for arg in args],
        **kw,
    )
    return (*out, metadata)


@quax.register(lax.scatter_p)
def scatter_p_quantity(
    operand: AbcQ, scatter_indices: Array, updates: AbcQ, /, **kw: Any
) -> AbcQ:
    """Handle ``lax.scatter`` when both operand and updates are Quantities.

    Strips units, applies the scatter, then rebuilds the Quantity with the
    original unit.
    """
    unit = operand.unit
    operand_ = u.ustrip(operand)
    updates_ = u.ustrip(unit, updates)
    out = lax.scatter_p.impl(operand_, scatter_indices, updates_, **kw)
    return operand.__class__(out, unit)


@quax.register(lax.scatter_p)
def scatter_p_array_quantity(
    operand: Array, scatter_indices: Array, updates: AbcQ, /, **kw: Any
) -> Array:
    """Handle ``lax.scatter`` when operand is array and updates are Quantities."""
    unit = updates.unit
    updates_ = u.ustrip(unit, updates)
    return lax.scatter_p.impl(operand, scatter_indices, updates_, **kw)


@plum.dispatch
def euclidean_distance(q_a: ScalarQComponents, q_b: ScalarQComponents, /) -> RQSz0:
    """Compute the distance between Quantity-valued positions, in their unit.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> q_a = {"x": u.Q(0.0, "m"), "y": u.Q(0.0, "m")}
    >>> q_b = {"x": u.Q(3.0, "m"), "y": u.Q(4.0, "m")}
    >>> euclidean_distance(q_a, q_b)
    Quantity(Array(5., dtype=float32, weak_type=True), unit='m')

    """
    return quax.quaxify(phasespace.euclidean_distance)(q_a, q_b)  # type: ignore[return-value]  # quaxify keeps the array signature


@plum.dispatch
def unit_direction(
    q_a: ScalarQComponents, q_b: ScalarQComponents, /
) -> ScalarQComponents:
    """Compute the unit direction from ``q_a`` to ``q_b`` (dimensionless).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> q_a = {"x": u.Q(0.0, "m"), "y": u.Q(0.0, "m")}
    >>> q_b = {"x": u.Q(3.0, "m"), "y": u.Q(4.0, "m")}
    >>> unit_direction(q_a, q_b)
    {'x': Quantity(Array(0.6, dtype=float32, weak_type=True), unit=''),
     'y': Quantity(Array(0.8, dtype=float32, weak_type=True), unit='')}

    """
    return quax.quaxify(phasespace.unit_direction)(q_a, q_b)  # type: ignore[return-value]  # quaxify keeps the array signature


@plum.dispatch
def velocity_norm(velocity: ScalarQComponents, /) -> RQSz0:
    """Compute the norm of a Quantity-valued velocity, in its unit.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> vel = {"x": u.Q(3.0, "m/s"), "y": u.Q(4.0, "m/s")}
    >>> result = velocity_norm(vel)
    >>> result.to("m/s").value
    Array(5., dtype=float32, weak_type=True)

    """
    return quax.quaxify(phasespace.velocity_norm)(velocity)  # type: ignore[return-value]  # quaxify keeps the array signature


@plum.dispatch
def unit_velocity(velocity: ScalarQComponents, /) -> ScalarQComponents:
    """Compute the unit velocity vector (dimensionless).

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> vel = {"x": u.Q(3.0, "m/s"), "y": u.Q(4.0, "m/s")}
    >>> unit_velocity(vel)
    {'x': Quantity(Array(0.6, dtype=float32, ...), unit=''),
     'y': Quantity(Array(0.8, dtype=float32, ...), unit='')}

    """
    return quax.quaxify(phasespace.unit_velocity)(velocity)  # type: ignore[return-value]  # quaxify keeps the array signature


@plum.dispatch
def cosine_similarity(vel_a: ScalarQComponents, vel_b: ScalarQComponents, /) -> RQSz0:
    """Compute the cosine similarity of two Quantity-valued vectors.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> vel_a = {"x": u.Q(1.0, "m/s"), "y": u.Q(0.0, "m/s")}
    >>> vel_b = {"x": u.Q(0.0, "m/s"), "y": u.Q(1.0, "m/s")}
    >>> cosine_similarity(vel_a, vel_b)
    Quantity(Array(0., dtype=float32, ...), unit='')

    """
    return quax.quaxify(phasespace.cosine_similarity)(vel_a, vel_b)  # type: ignore[return-value]  # quaxify keeps the array signature


_local_flow_walk_plain = algorithm._local_flow_walk.invoke(  # type: ignore[attr-defined]  # noqa: SLF001  # plum Function, typed as the def
    VectorComponents, VectorComponents
)


@plum.dispatch
def _local_flow_walk(
    positions: VectorQComponents,
    velocities: VectorQComponents,
    /,
    *,
    start_idx: int,
    metric_scale: RQSz0,
    max_dist: RQSz0 = u.Q(jnp.inf, "m"),  # noqa: B008
    terminate_indices: set[int] | None = None,
    n_max: int | None = None,
    config: WalkConfig = WalkConfig(),  # noqa: B008
    direction: Direction = "forward",
    metadata: StateMetadata | None = None,
    usys: u.AbstractUnitSystem | None = None,
    nan_policy: NanPolicy = "raise",
) -> WalkLocalFlowResult:
    """Implement for Quantity-valued phase-space data.

    Parameters
    ----------
    positions : Mapping[str, unxt.AbstractQuantity]
        Position dictionary with Quantity-valued components. All values must
        have compatible length dimensions.
    velocities : Mapping[str, unxt.AbstractQuantity]
        Velocity dictionary with Quantity-valued components. All values must
        have compatible velocity dimensions (length/time).
    start_idx
        Index of the starting observation.
    metric_scale
        Metric-dependent scale parameter.
    max_dist
        Maximum allowed distance for neighbor selection. Observations beyond
        this distance are not considered. Default is infinity.
    terminate_indices : set[int], optional
        Set of observation indices that, when reached, terminate the ordering.
    n_max : int, optional
        Maximum number of observations to include in the ordering. If None,
        all observations are included.
    config : WalkConfig
        Configuration for neighbor queries, containing both the distance metric
        and the query strategy. Use ``WalkConfig(metric=..., strategy=...)`` to
        customize. Defaults to ``WalkConfig()`` which uses
        ``AlignedMomentumDistanceMetric`` with ``BruteForce``.
    direction : ['forward', 'backward', 'both'], optional
        Direction to walk the local flow. 'forward' walks along the velocity
        field, 'backward' walks against the velocity field, and 'both' walks in
        both directions.  Default is 'forward'.

    metadata
        Optional metadata to pass through the algorithm state without
        participating in computation. Useful for unit systems or other context.
    usys : unxt.AbstractUnitSystem, optional
        Unit system to use for consistent unit stripping of Quantities. Default
        is SI units.
    nan_policy
        See :class:`~phasecurvefit.orderers.LocalFlowOrderer`.

    Returns
    -------
    WalkLocalFlowResult
        Result container with ordered indices and original data.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import unxt as u
    >>> import phasecurvefit as pcf
    >>> q = {
    ...     "x": u.Q(jnp.array([0.0, 1.0, 2.0]), "m"),
    ...     "y": u.Q(jnp.array([0.0, 0.5, 1.0]), "m"),
    ... }
    >>> p = {
    ...     "x": u.Q(jnp.array([1.0, 1.0, 1.0]), "m/s"),
    ...     "y": u.Q(jnp.array([0.5, 0.5, 0.5]), "m/s"),
    ... }
    >>> result = pcf.order(
    ...     q,
    ...     p,
    ...     pcf.orderers.LocalFlowOrderer(metric_scale=u.Q(1.0, "m")),
    ...     metadata=pcf.StateMetadata(usys=u.unitsystems.si),
    ... )
    >>> result
    WalkLocalFlowResult(
      positions={'x': Quantity(f32[3], unit='m'), 'y': Quantity(f32[3], unit='m')},
      velocities={
        'x': Quantity(f32[3], unit='m / s'), 'y': Quantity(f32[3], unit='m / s')
      },
      indices=i32[3],
      gamma_range=(0.0, 1.0),
      velocity_aware=True,
      chord=Quantity(f32[3], unit='m')
    )

    """
    # Process the metadata. ``metadata`` is None whenever the caller omitted
    # it -- a shared ``StateMetadata()`` default would be one instance created
    # at definition time, and its ``_data`` is a plain dict, so a mutation
    # reaching through that attribute would leak into every later call.
    if usys is not None:
        carried = dict(metadata) if metadata is not None else {}
        metadata = StateMetadata(**(carried | {"usys": usys}))

    usys = _require_usys(metadata)

    if not isinstance(metric_scale, u.AbstractQuantity):
        msg = "`metric_scale` must be an `unxt.AbstractQuantity`."  # type: ignore[unreachable]
        raise TypeError(msg)
    metric_scale_value = u.ustrip(usys, metric_scale)
    if not isinstance(max_dist, u.AbstractQuantity):
        msg = "`max_dist` must be an `unxt.AbstractQuantity`."  # type: ignore[unreachable]
        raise TypeError(msg)
    max_dist_value = u.ustrip(usys, max_dist)

    q_values = {k: u.ustrip(usys, v) for k, v in positions.items()}
    p_values: Mapping[str, object] = {
        k: u.ustrip(usys, v) for k, v in velocities.items()
    }
    # Check before quaxify: inside it even concrete arrays are quax tracers, so
    # the check could only defer (an EquinoxRuntimeError, not ValueError).
    if config.metric.uses_velocity:
        p_values = algorithm.check_velocities(p_values, nan_policy)

    # Quaxify the walk so Quantities are handled properly
    # by custom dispatches in the quax context. StateMetadata is part of init
    # so the scan_p handler can dispatch on it directly.
    result: WalkLocalFlowResult = quax.quaxify(_local_flow_walk_plain)(
        q_values,
        p_values,
        start_idx=start_idx,
        metric_scale=metric_scale_value,
        max_dist=max_dist_value,
        terminate_indices=terminate_indices,
        n_max=n_max,
        config=config,
        metadata=metadata,
        direction=direction,
        nan_policy=nan_policy,
    )
    return dataclasses.replace(result, positions=positions, velocities=velocities)


@StandardScalerNormalizer.__init__.dispatch  # type: ignore[attr-defined, untyped-decorator]  # plum method, typed as the def
def init(
    self: "StandardScalerNormalizer",
    qs: VectorQComponents,
    ps: VectorQComponents,
    /,
    **kwargs: object,
) -> None:
    # Explicit two-arg form: this overload is defined outside the class body.
    super(StandardScalerNormalizer, self).__init__(qs, ps)  # type: ignore[safe-super]  # no-op abstract init

    self.q_comps = list(qs.keys())
    xs = qnp.stack(list(qs.values()), axis=1)
    self.q_mean = qnp.mean(xs, axis=0)
    self.q_std = qnp.std(xs, axis=0) + qnp.ones_like(self.q_mean) * 1e-8

    self.p_comps = list(ps.keys())
    vs = qnp.stack(list(ps.values()), axis=1)
    self.p_mean = qnp.mean(vs, axis=0)
    self.p_std = qnp.std(vs, axis=0) + qnp.ones_like(self.p_mean) * 1e-8


@StandardScalerNormalizer.transform.dispatch  # type: ignore[attr-defined, untyped-decorator]  # plum method, typed as the def
def transform(
    self: "StandardScalerNormalizer",
    qs: VectorQComponents,
    ps: VectorQComponents,
) -> tuple[Float[Array, "N D"], Float[Array, "N D"]]:
    xs = qnp.stack([qs[k] for k in self.q_comps], axis=1)  # type: ignore[misc]  # quaxed takes Quantities
    norm_qs = (xs - self.q_mean) / self.q_std
    vs = qnp.stack([ps[k] for k in self.p_comps], axis=1)  # type: ignore[misc]  # quaxed takes Quantities
    norm_ps = (vs - self.p_mean) / self.p_std
    return norm_qs.ustrip(""), norm_ps.ustrip("")  # type: ignore[attr-defined]  # quaxed returns Quantities


@StandardScalerNormalizer.transform_position_errors.dispatch  # type: ignore[attr-defined, untyped-decorator]  # plum method, typed as the def
def transform_position_errors(
    self: "StandardScalerNormalizer", errors: VectorQComponents
) -> Float[Array, "N D"]:
    es = qnp.stack([errors[k] for k in self.q_comps], axis=1)  # type: ignore[misc]  # quaxed takes Quantities
    return (es / self.q_std).ustrip("")  # type: ignore[attr-defined]  # quaxed returns Quantities


@StandardScalerNormalizer.transform_velocity_errors.dispatch  # type: ignore[attr-defined, untyped-decorator]  # plum method, typed as the def
def transform_velocity_errors(
    self: "StandardScalerNormalizer", errors: VectorQComponents
) -> Float[Array, "N D"]:
    es = qnp.stack([errors[k] for k in self.p_comps], axis=1)  # type: ignore[misc]  # quaxed takes Quantities
    return (es / self.p_std).ustrip("")  # type: ignore[attr-defined]  # quaxed returns Quantities


@_chord_values.dispatch  # type: ignore[attr-defined, untyped-decorator]  # plum Function, typed as the def
def _chord_values_quantity(chord: AbcQ, /) -> Float[Array, " N"]:
    # Training uses only ratios of the chord (s / s_total), so any one length
    # unit gives the same target. unxt 2 refuses ``jnp.asarray`` on a Quantity.
    return u.ustrip(chord.unit, chord)  # type: ignore[return-value]  # unxt.ustrip returns an Array here


# ==============================================================================
# Orderers (Quantity-valued inputs)
# ==============================================================================


_USYS_VIA_ORDER = "order(q, p, metadata=StateMetadata(usys=...))"


def _require_usys(metadata: StateMetadata | None, /) -> u.AbstractUnitSystem:
    # ``metadata`` is None whenever the caller omitted it: both the ``order``
    # facade and ChainOrderer forward it unconditionally.
    usys = metadata.get("usys") if metadata is not None else None
    if not isinstance(usys, u.AbstractUnitSystem):
        msg = f"`usys` must be provided for Quantity inputs, e.g. {_USYS_VIA_ORDER}."
        raise TypeError(msg)
    return usys


def _chord_unit(
    positions: VectorQComponents, usys: u.AbstractUnitSystem, /
) -> u.AbstractUnit:
    """Pick the unit for ``chord``, which is one length for all components.

    ``backbone`` is per-component and keeps each component's own unit, but the
    chord is a single distance along the track, so there is no component to
    take the unit from. When every component agrees, that shared unit is the
    least surprising answer; when they differ there is no defensible choice
    among them, so fall back to the unit system the walk ran in.
    """
    units = {v.unit for v in positions.values()}
    return units.pop() if len(units) == 1 else usys["length"]


def _order_with_backbone_and_chord(
    orderer: MSTOrderer | SOMOrderer | RidgeOrderer,
    positions: VectorQComponents,
    velocities: VectorQComponents,
    /,
    *,
    metadata: StateMetadata | None,
    init: AbstractResult | None,
    weights: Float[Array, " n_obs"] | None,
    position_errors: VectorQComponents | None = None,
    velocity_errors: VectorQComponents | None = None,
) -> OrderingResult:
    """Shared body for orderers whose Quantity dispatch returns a backbone and chord.

    Currently ``MSTOrderer``, ``SOMOrderer`` and ``RidgeOrderer``. Strips units
    into ``usys`` (host-side), runs the orderer's plain-array pipeline, and
    reattaches units: ``positions``/``velocities`` keep their input units, and
    ``backbone`` keeps each component's own unit. ``chord`` is a single length for all
    components, so it comes back in the shared position unit when the
    components agree, and in ``usys["length"]`` when they do not.
    """
    usys = _require_usys(metadata)
    position_errors = check_position_errors(position_errors, positions)
    velocity_errors = check_velocity_errors(velocity_errors, velocities)
    q_plain = {k: u.ustrip(usys, v) for k, v in positions.items()}
    p_plain = {k: u.ustrip(usys, v) for k, v in velocities.items()}

    result = orderer.order(
        q_plain, p_plain, metadata=metadata, init=init, weights=weights
    )

    length_unit = usys["length"]
    chord_unit = _chord_unit(positions, usys)
    # These orderers always set a backbone.
    assert result.backbone is not None  # noqa: S101
    backbone = {
        k: u.uconvert(positions[k].unit, u.Q(v, length_unit))
        for k, v in result.backbone.items()
    }
    return dataclasses.replace(
        result,
        positions=dict(positions),
        velocities=dict(velocities),
        backbone=backbone,
        chord=u.uconvert(chord_unit, u.Q(result.chord, length_unit)),
        position_errors=position_errors,
        velocity_errors=velocity_errors,
    )


@MSTOrderer.order.dispatch
def order(
    self: MSTOrderer,
    positions: VectorQComponents,
    velocities: VectorQComponents,
    *,
    metadata: StateMetadata | None = None,
    init: AbstractResult | None = None,
    weights: Float[Array, " n_obs"] | None = None,
    position_errors: VectorQComponents | None = None,
    velocity_errors: VectorQComponents | None = None,
) -> OrderingResult:
    """Order Quantity-valued tracers with the MST backbone.

    See ``_order_with_backbone_and_chord`` for the strip/run/reattach body
    shared with :class:`SOMOrderer`'s dispatch below.
    """
    return _order_with_backbone_and_chord(
        self,
        positions,
        velocities,
        metadata=metadata,
        init=init,
        weights=weights,
        position_errors=position_errors,
        velocity_errors=velocity_errors,
    )


@SOMOrderer.order.dispatch
def order(
    self: SOMOrderer,
    positions: VectorQComponents,
    velocities: VectorQComponents,
    *,
    metadata: StateMetadata | None = None,
    init: AbstractResult | None = None,
    weights: Float[Array, " n_obs"] | None = None,
    position_errors: VectorQComponents | None = None,
    velocity_errors: VectorQComponents | None = None,
) -> OrderingResult:
    """Order Quantity-valued tracers with the SOM.

    See ``_order_with_backbone_and_chord`` for the strip/run/reattach body
    shared with :class:`MSTOrderer`'s dispatch above.

    ``metric_scale``, unlike ``positions``/``velocities``, is not stripped by
    that shared body: it is a field on ``self``, not a call argument, and the
    SOM core is plain-array math with no ``quax`` awareness, so a Quantity
    left on it reaches ``metric_scale * d_vel`` (e.g. inside
    ``FullPhaseSpaceDistanceMetric``'s ``(metric_scale * d_vel) ** 2``) still
    unit-ful, while ``d_vel`` is already a bare number -- raising deep inside
    the metric rather than here.
    """
    if isinstance(self.metric_scale, u.AbstractQuantity):
        usys = _require_usys(metadata)
        # Dimension-inferred from the Quantity's own unit -- unlike a bare
        # number, there is nothing to guess: whatever unit the caller
        # attached is stripped into ``usys``'s unit of that same dimension.
        stripped = u.ustrip(usys, self.metric_scale)
        self = dataclasses.replace(self, metric_scale=stripped)
    return _order_with_backbone_and_chord(
        self,
        positions,
        velocities,
        metadata=metadata,
        init=init,
        weights=weights,
        position_errors=position_errors,
        velocity_errors=velocity_errors,
    )


@RidgeOrderer.order.dispatch
def order(
    self: RidgeOrderer,
    positions: VectorQComponents,
    velocities: VectorQComponents,
    *,
    metadata: StateMetadata | None = None,
    init: AbstractResult | None = None,
    weights: Float[Array, " n_obs"] | None = None,
    position_errors: VectorQComponents | None = None,
    velocity_errors: VectorQComponents | None = None,
) -> OrderingResult:
    """Order Quantity-valued samples along the ridge of their density.

    ``bandwidth`` is a length. A Quantity is stripped into ``usys``'s length
    unit, the unit the positions are stripped into; a bare number is taken to
    be in that unit already.
    """
    if isinstance(self.bandwidth, u.AbstractQuantity):
        usys = _require_usys(metadata)
        self = dataclasses.replace(
            self, bandwidth=u.ustrip(usys["length"], self.bandwidth)
        )
    return _order_with_backbone_and_chord(
        self,
        positions,
        velocities,
        metadata=metadata,
        init=init,
        weights=weights,
        position_errors=position_errors,
        velocity_errors=velocity_errors,
    )


@LocalFlowOrderer.order.dispatch
def order(
    self: LocalFlowOrderer,
    positions: VectorQComponents,
    velocities: VectorQComponents,
    *,
    metadata: StateMetadata | None = None,
    init: AbstractResult | None = None,
    weights: Float[Array, " n_obs"] | None = None,
    position_errors: VectorQComponents | None = None,
    velocity_errors: VectorQComponents | None = None,
) -> WalkLocalFlowResult:
    """Order Quantity-valued tracers with the local-flow walk.

    Delegates to the local-flow walk's Quantity dispatch. Scalar
    hyperparameters (``metric_scale``, ``max_dist``) that are plain numbers are
    interpreted in the ``usys`` length unit.

    A plain ``metric_scale`` being labelled a length regardless of the
    configured metric looks like the same bug as #85's ``SOMOrderer`` one at
    first glance, but it is not: whatever unit it is wrapped in here is
    immediately stripped back out by ``_local_flow_walk``'s own Quantity
    dispatch (via ``u.ustrip(usys, metric_scale)``), and stripping a bare
    number's wrapper back out through the *same* ``usys`` it was wrapped with
    is a no-op regardless of which dimension was chosen -- verified: a bare
    ``50.0`` and both ``u.Q(50.0, "kpc")`` and ``u.Q(50.0, "Myr")`` produce
    identical orderings here. ``SOMOrderer`` differs because its
    ``metric_scale`` was never stripped at all before reaching its
    non-``quax`` plain-array core.
    """
    usys = _require_usys(metadata)
    if weights is not None:
        weights = check_weights(weights, next(iter(positions.values())).shape[0])
    position_errors = check_position_errors(position_errors, positions)
    velocity_errors = check_velocity_errors(velocity_errors, velocities)

    def _as_length_q(val: object, /) -> AbcQ:
        return val if isinstance(val, u.AbstractQuantity) else u.Q(val, usys["length"])

    result = algorithm._local_flow_walk(  # type: ignore[call-arg]  # noqa: SLF001  # usys: Quantity dispatch
        positions,
        velocities,
        start_idx=_resolve_start_idx(self.start_idx, init),
        metric_scale=_as_length_q(self.metric_scale),
        max_dist=_as_length_q(self.max_dist),
        terminate_indices=self.terminate_indices,
        n_max=self.n_max,
        config=self.config,
        direction=self.direction,
        usys=usys,
        nan_policy=self.nan_policy,
    )
    # Calls the same ``_finalize`` the plain dispatch calls, on unit-stripped
    # positions, rather than re-deriving the chord computation here: a step
    # added to ``_finalize`` in the future needs no second edit in this
    # dispatch to keep applying to unit-ful callers too (see #71).
    plain_positions = {k: u.ustrip(usys, v) for k, v in result.positions.items()}
    result = _finalize(result, plain_positions)
    chord_unit = _chord_unit(positions, usys)
    # ``velocity_aware`` is not set here: ``_local_flow_walk`` already derives
    # it from the same ``config``, so overriding would only restate it.
    return dataclasses.replace(
        result,
        chord=u.uconvert(chord_unit, u.Q(result.chord, usys["length"])),
        weights=weights,
        position_errors=position_errors,
        velocity_errors=velocity_errors,
    )
