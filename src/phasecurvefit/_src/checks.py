"""Input checks: ``ValueError`` on concrete inputs, ``eqx.error_if`` when traced."""

__all__: tuple[str, ...] = (
    "check_direction",
    "check_matching_keys",
    "check_metric_scale",
    "check_nan_policy",
    "check_position_errors",
    "check_velocity_errors",
    "check_velocities",
    "check_weights",
    "drop_absent",
    "fill_absent",
    "fill_rows",
    "value_error_if",
)

from collections.abc import Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


def value_error_if[T](x: T, pred: object, msg: str, /) -> T:
    """Raise ``ValueError(msg)`` if ``pred``; return ``x`` unchanged otherwise.

    ``eqx.error_if`` raises ``EquinoxRuntimeError`` (a ``RuntimeError``) even
    on concrete inputs, so the orderers' input checks raised different types
    for the same mistake (``MSTOrderer``: ``ValueError``). On a concrete
    ``pred`` this raises ``ValueError``; under ``jit``/``vmap``/``grad`` it
    defers to ``eqx.error_if``, which fails at run time with a JAX runtime
    error carrying the same ``msg``.
    """
    if isinstance(pred, jax.core.Tracer):
        return eqx.error_if(x, pred, msg)
    if bool(pred):
        raise ValueError(msg)
    return x


def fill_rows[T](tree: T, keep: jax.Array, /) -> T:
    """Replace the rows not in ``keep`` by the first kept one, leaf by leaf.

    The shapes stay fixed, so it traces, and no gradient reaches the replaced
    rows. A Quantity is a pytree with its value as the leaf, so it keeps its unit.
    """
    i = jnp.argmax(keep)

    def fill(v: jax.Array, /) -> jax.Array:
        v = jnp.asarray(v)  # a NumPy array can't take a traced index
        return jnp.where(keep.reshape((-1,) + (1,) * (jnp.ndim(v) - 1)), v, v[i])

    return jax.tree.map(fill, tree)


def fill_absent[T](tree: T, weights: jax.Array | None, /) -> T:
    """Give each tracer of weight 0 the values of a present one.

    An absent tracer's own values, which may be NaN or inf, then reach no
    computation. Its weight must still keep it out of the fit.
    """
    return tree if weights is None else fill_rows(tree, jnp.asarray(weights) > 0)


def drop_absent(indices: jax.Array, weights: jax.Array | None, /) -> jax.Array:
    """Set the entries of ``indices`` that name a tracer of weight 0 to -1.

    An index past the end is kept, so the check that refuses it still sees it.
    """
    indices = jnp.asarray(indices)
    if weights is None:
        return indices
    absent = weights.at[indices].get(mode="fill", fill_value=1.0) <= 0
    return jnp.where((indices >= 0) & absent, -1, indices)


def check_matching_keys(**components: Mapping) -> None:
    """Reject component dicts that do not all carry the same keys.

    Every dict here is stacked against one shared key tuple, so a mismatch is
    either a `KeyError` from deep inside a jitted region or -- when the odd dict
    has *extra* keys -- a silent drop of a component. Both are worse than
    failing here with the names.

    Empty dicts are rejected too, with a `ValueError` that names the dict.
    Without this check there would be nothing to stack, and the failure would
    surface later as a bare `StopIteration` from the first `zeroth` call, with
    no message at all.
    """
    (ref_name, ref), *rest = components.items()
    for name, comps in rest:
        if set(comps) != set(ref):
            msg = (
                f"{name} and {ref_name} must have the same component keys; "
                f"{name}={sorted(comps)}, {ref_name}={sorted(ref)}."
            )
            raise ValueError(msg)
    # After the loop, so a mismatch is reported as a mismatch rather than as
    # emptiness; the keys are equal by here, so one empty means all empty.
    if not ref:
        msg = f"{ref_name} has no components; expected at least one, e.g. {{'x': ...}}."
        raise ValueError(msg)


def check_nan_policy(nan_policy: object, /) -> None:
    """Raise ``ValueError`` unless ``nan_policy`` is ``"raise"`` or ``"omit"``."""
    if nan_policy not in ("raise", "omit"):
        msg = f"nan_policy must be 'raise' or 'omit', got {nan_policy!r}."
        raise ValueError(msg)


def check_direction(direction: object, /) -> None:
    """Raise ``ValueError`` unless ``direction`` is a walk direction."""
    if direction not in ("forward", "backward", "both"):
        msg = f"direction must be 'forward', 'backward' or 'both', got {direction!r}."
        raise ValueError(msg)


def check_metric_scale(metric_scale: Any, /) -> None:
    """Raise ``ValueError`` unless ``metric_scale`` is a non-negative scalar.

    The scale converts a velocity term into position units, so a negative one
    flips that term's sign, and NaN would turn every distance into NaN. Zero is
    the documented position-only limit. A ``Quantity`` is checked by its value.
    ``None`` means "unset". The sign is only checked when the value is known
    here: a scale with no value yet (an abstract ``jit`` tracer, or one mapped by
    ``vmap``) is left alone, since concretising it would fail. The shape is
    static, so it is always checked.
    """
    if metric_scale is None:
        return
    if jnp.ndim(metric_scale) != 0:
        msg = (
            f"metric_scale must be a scalar; got shape "
            f"{jnp.shape(metric_scale)}. It is one time converting "
            f"velocity differences into position units, not a per-"
            f"observation array."
        )
        raise ValueError(msg)
    value = getattr(metric_scale, "value", metric_scale)
    if isinstance(value, jax.core.Tracer):
        value = value.to_concrete_value()  # type: ignore[no-untyped-call]  # untyped jax internal
    if value is None:
        return
    # NumPy, not ``jnp``: inside a trace a ``jnp`` comparison stages an op and
    # returns a tracer even when its operand is a plain constant, and ``if`` on
    # that fails on older JAX.
    if not np.all(np.asarray(value) >= 0):
        msg = f"metric_scale must be non-negative, got {metric_scale!r}."
        raise ValueError(msg)


def check_velocities[T: Mapping](
    velocities: T, nan_policy: str, /, *, name: str, nan_msg: str
) -> T:
    """Raise on an infinite velocity, and on NaN unless ``nan_policy="omit"``.

    For orderers that read velocities. Left alone, a non-finite velocity makes
    every distance it touches non-finite. ``name`` is the orderer, for the inf
    message; ``nan_msg`` says how to handle a NaN in that orderer. Uses
    `value_error_if`: a ``ValueError`` on concrete input, and it survives
    ``jit`` and ``vmap``.
    """
    # Per component, then reduced: no (N * D) copy just to validate.
    comps = [jnp.asarray(v) for v in velocities.values()]
    velocities = value_error_if(
        velocities,
        jnp.any(jnp.stack([jnp.any(jnp.isinf(v)) for v in comps])),
        f"{name} found an infinite velocity. inf is not a measurement -- it "
        "comes from an overflow or a bug upstream -- so it raises under either "
        "nan_policy. Fix or drop those tracers.",
    )
    if nan_policy == "omit":
        return velocities
    return value_error_if(
        velocities, jnp.any(jnp.stack([jnp.any(jnp.isnan(v)) for v in comps])), nan_msg
    )


def check_weights(
    weights: object, n_obs: int, /, dtype: jax.typing.DTypeLike | None = None
) -> jax.Array:
    """Validate per-observation weights and return them as a float array.

    ``weights`` must have shape ``(n_obs,)``, be finite and non-negative, and
    have at least one positive entry. A zero weight is allowed: it switches an
    observation off without changing any array's shape. With ``dtype`` the
    validated weights are cast to it, so float64 weights need not upcast float32
    training.
    """
    w = jnp.asarray(weights)
    if w.shape != (n_obs,):
        msg = f"weights must have shape ({n_obs},), one per observation; got {w.shape}."
        raise ValueError(msg)
    w = w.astype(jnp.result_type(w.dtype, float))
    w = value_error_if(
        w,
        ~jnp.all(jnp.isfinite(w) & (w >= 0)),
        "weights must be finite and non-negative.",
    )
    w = value_error_if(
        w, ~jnp.any(w > 0), "weights must have at least one positive entry."
    )
    return w if dtype is None else w.astype(dtype)


def check_position_errors(
    errors: Mapping[str, object] | None, positions: Mapping[str, object], /
) -> dict[str, Any] | None:
    """Validate raw per-tracer position errors against the positions.

    ``None`` (no errors given) is returned as ``None``, so a caller needs no
    ``if``.

    ``errors`` must have the positions' keys, one entry per tracer, and be
    finite and strictly positive. The values may be arrays or Quantities and are
    returned as given (in the caller's units), so every consumer converts them in
    its own frame. Quantity positions need Quantity errors, and plain positions
    plain errors. An error must be finite, so a tracer whose position is NaN
    (for ``nan_policy="omit"``) still needs a placeholder error. Under ``jit`` the
    positivity check is a run-time check on the returned values, so use what this
    returns.
    """
    return _check_errors(errors, positions, "position_errors")


def check_velocity_errors(
    errors: Mapping[str, object] | None, velocities: Mapping[str, object], /
) -> dict[str, Any] | None:
    """Validate raw per-tracer velocity errors against the velocities.

    The same checks as `check_position_errors`, against the velocities' keys,
    shapes and units.
    """
    return _check_errors(errors, velocities, "velocity_errors")


def _check_errors(
    errors: Mapping[str, object] | None, ref: Mapping[str, object], name: str, /
) -> dict[str, Any] | None:
    """Validate per-tracer errors ``name`` against the data ``ref`` they belong to."""
    if errors is None:
        return None
    if set(errors) != set(ref):
        msg = (
            f"{name} needs the same keys as the {_DATA_NAME[name]}: "
            f"{sorted(ref)}, got {sorted(errors)}."
        )
        raise ValueError(msg)
    checked: dict[str, Any] = {}
    for key, err in errors.items():
        if hasattr(ref[key], "unit") != hasattr(err, "unit"):
            msg = (
                f"{name}[{key!r}] must be a Quantity exactly when the "
                f"{_DATA_NAME[name]} are, so that its units are known."
            )
            raise ValueError(msg)
        leaves = jax.tree.leaves(err)
        if len(leaves) != 1:
            msg = (
                f"{name}[{key!r}] must be one array (or Quantity) with "
                "an error per tracer."
            )
            raise ValueError(msg)
        (leaf,) = leaves
        n = jnp.shape(jax.tree.leaves(ref[key])[0])
        if jnp.shape(leaf) != n:
            msg = (
                f"{name}[{key!r}] must have shape {n}, one error per "
                f"tracer; got {jnp.shape(leaf)}."
            )
            raise ValueError(msg)
        leaf = _require_positive(leaf, name)
        checked[key] = jax.tree.map(lambda _, new=leaf: new, err)
    return checked


_DATA_NAME = {"position_errors": "positions", "velocity_errors": "velocities"}


def _require_positive[T](errors: T, name: str = "position_errors", /) -> T:
    """Raise unless every error is finite and positive (run-time check under jit)."""
    e = jnp.asarray(errors)
    return value_error_if(
        errors,
        ~jnp.all(jnp.isfinite(e) & (e > 0)),
        f"{name} must be finite and positive.",
    )


def _check_error_array(
    errors: object, shape: tuple[int, int], name: str = "position_errors", /
) -> jax.Array:
    """Validate per-observation errors ``name`` and return them as a float array.

    ``errors`` must have shape ``(n_obs, n_dims)`` and be finite and strictly
    positive: they are 1-sigma measurement errors, and a zero would make the
    inverse-variance weighting infinite.
    """
    e = jnp.asarray(errors)
    if e.shape != shape:
        msg = (
            f"{name} must have shape {shape}, one error per observation "
            f"and component; got {e.shape}."
        )
        raise ValueError(msg)
    return _require_positive(e.astype(jnp.result_type(e.dtype, float)), name)
