r"""Directions measured in physical Cartesian space.

The networks see standardized coordinates, in which each axis has its own scale.
An angle between the velocity and the track tangent is only meaningful in the
physical frame, so these helpers map the standardized outputs back through the
(affine) normalizer before taking directions.
"""

__all__: tuple[str, ...] = ()

from collections.abc import Mapping, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from .normalize import AbstractNormalizer
from .phase_space_track_net import AbstractPhaseSpaceTrackNet
from phasecurvefit._src.custom_types import RSz0


def _safe_unit(x: Float[Array, " D"], /) -> Float[Array, " D"]:
    """Normalise a vector to unit length; zero stays zero, value and gradient."""
    sq = jnp.sum(jnp.square(x))
    nonzero = sq > 0
    # Take the root of a safe value so a zero vector never forms 0 / 0 (NaN),
    # in the forward pass or in the gradient.
    return jnp.where(
        nonzero, x / jnp.sqrt(jnp.where(nonzero, sq, 1)), jnp.zeros_like(x)
    )


class PhysicalScales(eqx.Module):
    """Affine map from standardized to physical coordinates, per component.

    ``q = q_scale * q_norm + q_mean`` and ``p = p_scale * p_norm + p_shift``.
    Only the scales matter for the tangent ``dq/dgamma``; ``p_shift`` is needed for
    the velocity itself.
    """

    q_scale: Float[Array, " D"]
    p_scale: Float[Array, " D"]
    p_shift: Float[Array, " D"]


def _check_key_order(q_keys: Sequence[str], p_keys: Sequence[str], /) -> None:
    """Raise if the velocity keys name the position axes in a different order.

    Components are stacked in dict order, so ``{"x", "y"}`` with ``{"vy", "vx"}``
    would pair ``x`` with ``vy``. Velocity keys are related to position keys
    when they are the same names, or the same names each with a leading ``"v"``.
    Unrelated names are not checked.
    """
    q, p = list(q_keys), list(p_keys)
    stripped = [k[1:] for k in p] if all(k.startswith("v") for k in p) else p
    for cand in (p, stripped):
        if set(cand) == set(q) and cand != q:
            msg = (
                f"the velocity components {p} are not in the order of the "
                f"position components {q}. Components are paired by position, "
                "so put the velocity keys in the same order as the position keys."
            )
            raise ValueError(msg)


def physical_scales(normalizer: AbstractNormalizer, n_dims: int, /) -> PhysicalScales:
    """Read the affine scales off ``normalizer.inverse_transform``.

    The map is evaluated at zeros and at ones, so any affine normalizer works.
    It runs the same under ``jit``: the scales are arrays computed from constants.

    Raises
    ------
    ValueError
        If the velocity keys name the position axes in a different order.

    """

    def stack(comps: Mapping[str, Array], /) -> Float[Array, " D"]:
        # A Quantity-built normalizer returns Quantities. Each component is read in
        # its own unit, which is the same at zero and at one.
        return jnp.concat(
            [jnp.atleast_1d(getattr(c, "value", c)) for c in comps.values()]
        )

    zeros = jnp.zeros((1, n_dims))
    q0d, p0d = normalizer.inverse_transform(zeros, zeros)
    _check_key_order(list(q0d), list(p0d))
    q0, p0 = stack(q0d), stack(p0d)
    q1, p1 = (stack(c) for c in normalizer.inverse_transform(zeros + 1, zeros + 1))
    return PhysicalScales(q_scale=q1 - q0, p_scale=p1 - p0, p_shift=p0)


def physical_unit_vectors(
    decoder: AbstractPhaseSpaceTrackNet,
    gamma: RSz0,
    scales: PhysicalScales,
    /,
) -> tuple[Float[Array, " D"], Float[Array, " D"]]:
    r"""Return the unit velocity and unit track tangent in physical directions.

    ``gamma`` is gradient-stopped; the decoder parameters are not. Zero vectors
    stay zero, so the result and its gradient are finite.
    """
    gamma = jax.lax.stop_gradient(gamma)
    dq = jax.jvp(decoder, (gamma,), (jnp.ones_like(gamma),))[1]
    v_phys = scales.p_scale * decoder.velocity(gamma) + scales.p_shift
    t_hat = _safe_unit(scales.q_scale * dq)
    v_hat = _safe_unit(v_phys)
    return v_hat, t_hat
