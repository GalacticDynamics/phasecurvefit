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

import plum
import quax
from jax import lax
from jaxtyping import Array, Bool, Float, Real

import quaxed.numpy as qnp
import unxt as u
from unxt import AbstractQuantity as AbcQ

from phasecurvefit._src import phasespace
from phasecurvefit._src.abstract_result import AbstractResult
from phasecurvefit._src.algorithm import (
    StateMetadata,
)
from phasecurvefit._src.checks import check_matching_keys
from phasecurvefit._src.nn.normalize import StandardScalerNormalizer
from phasecurvefit._src.nn.order_net import _chord_values
from phasecurvefit._src.orderers import base as _base
from phasecurvefit._src.tracks import frame as _frame

RQSz0: TypeAlias = Real[AbcQ, " "]  # noqa: UP040
ScalarQComponents: TypeAlias = Mapping[str, RQSz0]  # noqa: UP040
VectorQComponents: TypeAlias = Mapping[str, Real[AbcQ, " N"]]  # noqa: UP040


# ==============================================================================
# JAX primitives dispatch for Quantity handling
# ==============================================================================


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


@StandardScalerNormalizer.__init__.dispatch  # type: ignore[attr-defined, untyped-decorator]  # plum method, typed as the def
def init(
    self: "StandardScalerNormalizer",
    qs: VectorQComponents,
    ps: VectorQComponents,
    /,
    *,
    where: Bool[Array, " N"] | None = None,
    **kwargs: object,
) -> None:
    # Explicit two-arg form: this overload is defined outside the class body.
    super(StandardScalerNormalizer, self).__init__(qs, ps)  # type: ignore[safe-super]  # no-op abstract init

    rows = None if where is None else where[:, None]
    self.q_comps = list(qs.keys())
    xs = qnp.stack(list(qs.values()), axis=1)
    self.q_mean = qnp.mean(xs, axis=0, where=rows)
    self.q_std = qnp.std(xs, axis=0, where=rows) + qnp.ones_like(self.q_mean) * 1e-8

    self.p_comps = list(ps.keys())
    vs = qnp.stack(list(ps.values()), axis=1)
    self.p_mean = qnp.mean(vs, axis=0, where=rows)
    self.p_std = qnp.std(vs, axis=0, where=rows) + qnp.ones_like(self.p_mean) * 1e-8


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
    return u.ustrip(chord.unit, chord)


# ==============================================================================
# Orderers (Quantity-valued inputs)
# ==============================================================================


_USYS_VIA_ORDER = "order(q, p, metadata=StateMetadata(usys=...))"


def _require_usys(
    metadata: StateMetadata | Mapping[str, Any] | None, /
) -> u.AbstractUnitSystem:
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
    among them, so fall back to the unit system the fit ran in.
    """
    units = {v.unit for v in positions.values()}
    return units.pop() if len(units) == 1 else usys["length"]


@_base.strip_units.dispatch  # type: ignore[attr-defined, untyped-decorator]  # plum Function, typed as the def
def strip_units(
    positions: VectorQComponents,
    velocities: VectorQComponents,
    metadata: StateMetadata | Mapping[str, Any] | None,
    /,
) -> tuple[dict[str, Array], dict[str, Array], u.AbstractUnitSystem]:
    """Strip Quantity tracers into ``metadata``'s unit system.

    The orderers run on bare numbers in that system; ``project`` gives its
    result the inputs' units back (``attach_units``).
    """
    check_matching_keys(positions=positions, velocities=velocities)
    usys = _require_usys(metadata)
    q = {k: u.ustrip(usys, v) for k, v in positions.items()}
    p = {k: u.ustrip(usys, v) for k, v in velocities.items()}
    return q, p, usys  # type: ignore[return-value]  # unxt.ustrip returns Arrays here


@_base.ustrip_scalar.dispatch
def ustrip_scalar(
    x: AbcQ, usys: u.AbstractUnitSystem, /, *, dimension: str | None = None
) -> object:
    """Strip a Quantity hyperparameter into ``usys``.

    With ``dimension``, into that dimension's unit of ``usys``, which raises for
    a Quantity of another dimension.
    """
    return u.ustrip(usys if dimension is None else usys[dimension], x)


@_base.ustrip_scalar.dispatch
def ustrip_scalar(
    x: AbcQ,
    usys: None,
    /,
    *,
    dimension: str | None = None,
) -> object:
    """Reject a Quantity hyperparameter with plain-array tracers (no unit system)."""
    msg = (
        "A hyperparameter is a Quantity but the tracers are plain arrays; pass "
        "Quantity tracers with metadata=StateMetadata(usys=...), or a bare number."
    )
    raise TypeError(msg)


@_base.attach_units.dispatch  # type: ignore[attr-defined, untyped-decorator]  # plum Function, typed as the def
def attach_units(
    result: AbstractResult,
    positions: VectorQComponents,
    velocities: VectorQComponents,
    usys: u.AbstractUnitSystem,
    /,
) -> AbstractResult:
    """Give a result the Quantity inputs' units back.

    ``positions`` and ``velocities`` are the inputs themselves; ``backbone``
    keeps each component's own unit. ``chord`` is a single length for all
    components, so it comes back in the shared position unit when the
    components agree, and in ``usys["length"]`` when they do not.
    """
    length_unit = usys["length"]
    changes: dict[str, Any] = {
        "positions": dict(positions),
        "velocities": dict(velocities),
    }
    backbone = getattr(result, "backbone", None)
    if backbone is not None:
        changes["backbone"] = {
            k: u.uconvert(positions[k].unit, u.Q(v, length_unit))
            for k, v in backbone.items()
        }
    chord = getattr(result, "chord", None)
    if chord is not None:
        changes["chord"] = u.uconvert(
            _chord_unit(positions, usys), u.Q(chord, length_unit)
        )
    return dataclasses.replace(result, **changes)


# ==============================================================================
# Track frames
# ==============================================================================

_NO_USYS = (
    "the data are Quantities and the frame has no unit system; pass usys=, or fit "
    "with metadata=StateMetadata(usys=...)."
)


@_frame.component_unit.dispatch  # type: ignore[attr-defined, untyped-decorator]  # plum Function, typed as the def
def component_unit(x: AbcQ, usys: u.AbstractUnitSystem, /) -> object:
    """Return the unit of ``usys`` with the dimension of ``x``."""
    return usys[u.dimension_of(x)]


@_frame.strip_unit.dispatch
def strip_unit(x: AbcQ, unit: u.AbstractUnit, /) -> object:
    """Convert to ``unit``; a Quantity of another dimension raises."""
    return u.ustrip(unit, x)


@_frame.strip_unit.dispatch
def strip_unit(x: AbcQ, unit: None, /) -> object:
    raise TypeError(_NO_USYS)


@_frame.attach_unit.dispatch  # type: ignore[attr-defined, untyped-decorator]  # plum Function, typed as the def
def attach_unit(x: object, unit: u.AbstractUnit, /) -> object:
    """Return ``x`` as a Quantity in ``unit``."""
    return u.Q(x, unit)
