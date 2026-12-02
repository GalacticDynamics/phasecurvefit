"""Input checks: ``ValueError`` on concrete inputs, ``eqx.error_if`` when traced."""

__all__: tuple[str, ...] = (
    "check_errors",
    "check_nan_policy",
    "check_velocities",
    "check_weights",
    "value_error_if",
)

from collections.abc import Mapping

import equinox as eqx
import jax
import jax.numpy as jnp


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


def check_nan_policy(nan_policy: object, /) -> None:
    """Raise ``ValueError`` unless ``nan_policy`` is ``"raise"`` or ``"omit"``."""
    if nan_policy not in ("raise", "omit"):
        msg = f"nan_policy must be 'raise' or 'omit', got {nan_policy!r}."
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


def check_weights(weights: object, n_obs: int, /) -> jax.Array:
    """Validate per-observation weights and return them as a float array.

    ``weights`` must have shape ``(n_obs,)``, be finite and non-negative, and
    have at least one positive entry. A zero weight is allowed: it switches an
    observation off without changing any array's shape.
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
    return value_error_if(
        w, ~jnp.any(w > 0), "weights must have at least one positive entry."
    )


def check_errors(errors: object, shape: tuple[int, int], /) -> jax.Array:
    """Validate per-observation position errors and return them as a float array.

    ``errors`` must have shape ``(n_obs, n_dims)`` and be finite and strictly
    positive: they are 1-sigma measurement errors, and a zero would make the
    inverse-variance weighting infinite.
    """
    e = jnp.asarray(errors)
    if e.shape != shape:
        msg = (
            f"position_errors must have shape {shape}, one error per observation "
            f"and position component; got {e.shape}."
        )
        raise ValueError(msg)
    e = e.astype(jnp.result_type(e.dtype, float))
    return value_error_if(
        e,
        ~jnp.all(jnp.isfinite(e) & (e > 0)),
        "position_errors must be finite and positive.",
    )
