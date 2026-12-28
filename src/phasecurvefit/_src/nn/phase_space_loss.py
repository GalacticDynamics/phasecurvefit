r"""Per-sample Phase-3 terms of a phase-space decoder.

`compute_decoder_loss` and its mixture-membership variant aggregate these terms
differently (a member-masked mean, or a responsibility-weighted mean), so only
the per-sample values live here.
"""

__all__: tuple[str, ...] = ()

import warnings
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from .normalize import AbstractNormalizer
from .phase_space_track_net import AbstractPhaseSpaceTrackNet
from .physical import PhysicalScales, physical_scales, physical_unit_vectors
from .track_net import AbstractTrackNet
from phasecurvefit._src.custom_types import FLikeSz0
from phasecurvefit._src.orderers.base import _NOT_CALLER


def _error_variance(errors: Float[Array, "B D"], /) -> Float[Array, "B D"]:
    """Square of normalized errors, capped so that it cannot overflow float32.

    An error of 1e9 already leaves nothing of the measurement.
    """
    return jnp.square(jnp.minimum(errors, 1e9))


def _velocity_log_density(
    decoder: AbstractPhaseSpaceTrackNet,
    ws: Float[Array, "B TwoF"],
    gamma: Float[Array, " B"],
    key: PRNGKeyArray | None,
    /,
    *,
    velocity_errors: Float[Array, "B D"] | None = None,
    lambda_v: FLikeSz0 = 1.0,
) -> Float[Array, " B"]:
    r"""Log density of each sample's velocity about the track velocity.

    A Gaussian on each component, with variance $\sigma_v^2 + e^2$ for a velocity
    error $e$ (``velocity_errors``, normalized units). $\sigma_v$ is the fitted
    width of the decoder's ``v_width``, or the constant $1 / \sqrt{2 \lambda_v}$
    without one. For a fitted width it is minus the velocity term of
    `_phase_space_sample_terms`.
    """
    D = ws.shape[1] // 2
    resid = ws[:, D:] - jax.vmap(decoder.velocity, (0, None))(gamma, key)
    if decoder.v_width is None:
        var = jnp.broadcast_to(1.0 / (2.0 * lambda_v), resid.shape)
    else:
        var = jnp.square(jax.vmap(decoder.v_width, (0, None))(gamma, key))
    if velocity_errors is not None:
        var = var + _error_variance(velocity_errors)
    return -jnp.sum(
        0.5 * jnp.square(resid) / var + 0.5 * jnp.log(var), axis=1
    ) - 0.5 * D * jnp.log(2 * jnp.pi)


def _velocity_log_ratio(
    decoder: AbstractPhaseSpaceTrackNet,
    ws: Float[Array, "B TwoF"],
    gamma: Float[Array, " B"],
    key: PRNGKeyArray | None,
    /,
    *,
    log_bg_velocity: Float[Array, " D"],
    velocity_errors: Float[Array, "B D"] | None = None,
    lambda_v: FLikeSz0 = 1.0,
) -> Float[Array, " B"]:
    r"""Log ratio of the track's to the background's density at each velocity.

    This is the factor the velocity adds to the mixture membership. The track's
    density is `_velocity_log_density`. The background's is flat, with density
    $1 / L_d$ on axis $d$ for tracers without errors (``log_bg_velocity`` is its
    log on each axis). An error spreads it as it spreads the track's Gaussian, to
    $1 / \sqrt{L_d^2 + 2 \pi e_d^2}$, the peak of a density of that width. So the
    ratio on an axis goes to 1 as its error grows, and a velocity component that
    was hardly measured says nothing about membership.
    """
    log_fg = _velocity_log_density(
        decoder, ws, gamma, key, velocity_errors=velocity_errors, lambda_v=lambda_v
    )
    if velocity_errors is None:
        return log_fg - jnp.sum(log_bg_velocity)
    extent2 = jnp.exp(-2.0 * log_bg_velocity)
    return log_fg + 0.5 * jnp.sum(
        jnp.log(extent2 + 2 * jnp.pi * _error_variance(velocity_errors)), axis=1
    )


def _phase_space_sample_terms(
    decoder: AbstractPhaseSpaceTrackNet,
    ws: Float[Array, "B TwoF"],
    gamma: Float[Array, " B"],
    scales: PhysicalScales | None,
    key: PRNGKeyArray,
    /,
    *,
    velocity_errors: Float[Array, "B D"] | None = None,
    lambda_v: FLikeSz0 = 1.0,
) -> tuple[Float[Array, " B"], Float[Array, " B"] | None]:
    r"""Velocity loss term and coupling negative log prior, per sample.

    The velocity term is built from the residual $v_{\rm meas} - v(\gamma)$ in
    normalized units, so the encoder gets gradient through $\gamma$ as it does
    from the position residual. The coupling is evaluated at a
    gradient-stopped $\gamma$: it trains the ``q`` and ``v`` networks (through
    $\mathrm{d}q/\mathrm{d}\gamma$ and $v(\gamma)$) and never the encoder,
    which could otherwise slide samples to where the prior is flattered. It is
    ``None`` for a decoder without a coupling.

    The velocity weight $\lambda_v$ stands for an intrinsic velocity width,
    $\sigma_v^2 = 1 / (2 \lambda_v)$: the term $\lambda_v \lVert\Delta v\rVert^2$
    is a Gaussian with that variance on each component. With ``velocity_errors``
    (per-axis, normalized units) the variance of a component becomes
    $\sigma_v^2 + e^2$, so its squared residual is divided by
    $1 + 2 \lambda_v e^2$. Zero error leaves the term alone, and an error well
    above $\sigma_v$ discounts the sample. $\sigma_v$ is fixed, so the log of the
    variance is a constant and drops out.

    A decoder with a ``v_width`` replaces that constant width with the fitted
    $\sigma_v(\gamma)$ (see `VelocityWidthNet`), at the sample's own $\gamma$,
    and the term is the full Gaussian negative log likelihood in nats, with
    variance $\sigma_v^2 + e^2$. ``lambda_v`` is not used then, and the
    logarithm stays because the width is fitted.

    Raises
    ------
    ValueError
        If the decoder has a coupling and ``scales`` is ``None``.

    """
    D = ws.shape[1] // 2
    if decoder.v_width is None:
        resid_v = ws[:, D:] - jax.vmap(decoder.velocity, (0, None))(gamma, key)
        if velocity_errors is not None:
            resid_v = resid_v / jnp.sqrt(
                1.0 + 2.0 * lambda_v * _error_variance(velocity_errors)
            )
        vel_term = lambda_v * jnp.sum(jnp.square(resid_v), axis=1)
    else:
        vel_term = -_velocity_log_density(
            decoder, ws, gamma, key, velocity_errors=velocity_errors
        )

    coupling = decoder.coupling
    if coupling is None:
        return jnp.asarray(vel_term), None
    if scales is None:
        msg = (
            "a phase-space decoder with a coupling needs `scales` (the physical "
            "scales of the normalizer, from `physical_scales`) to measure the "
            "angle between velocity and tangent in physical directions."
        )
        raise ValueError(msg)

    def nlp(g: Float[Array, ""], /) -> Float[Array, ""]:
        v_hat, t_hat = physical_unit_vectors(decoder, g, scales)
        return coupling.neg_log_prior(v_hat, t_hat, g)

    return jnp.asarray(vel_term), jax.vmap(nlp)(jax.lax.stop_gradient(gamma))


def _phase_space_train_kw(
    decoder: AbstractTrackNet,
    normalizer: AbstractNormalizer,
    n_dims: int,
    lambda_v: float,
    /,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extra Phase-3 step and trainer keywords for a phase-space decoder.

    Returns ``(step_kw, trainer_kw)``: ``lambda_v`` and the physical ``scales``
    for the loss, and the coupling's warm-up fraction for the trainer. Both are
    empty for a q-only decoder, so its training step is unchanged. Call it
    while the model still has its normalizer.
    """
    if not isinstance(decoder, AbstractPhaseSpaceTrackNet):
        return {}, {}
    step_kw = {"lambda_v": lambda_v, "scales": physical_scales(normalizer, n_dims)}
    trainer_kw = (
        {}
        if decoder.coupling is None
        else {"coupling_warmup_frac": decoder.coupling.warmup_frac}
    )
    return step_kw, trainer_kw


def _warn_default_weights(
    decoder: AbstractTrackNet,
    lambda_q: float,
    lambda_v: float,
    /,
    *,
    mixture: bool = False,
) -> None:
    """Warn when default weights let a log-density term outweigh the data.

    Those terms are a coupling and the likelihood of a fitted velocity width.
    With a fitted width and ``mixture`` membership every term is in nats and
    ``lambda_q`` is not used, so there is nothing to warn about.

    Call it before training starts, so the warning comes before any time is
    spent. It points at the first caller outside this package.
    """
    if not isinstance(decoder, AbstractPhaseSpaceTrackNet):
        return
    if decoder.v_width is not None:
        if lambda_q != 1.0 or mixture:
            return
        msg = (
            "the phase-space decoder has a fitted velocity width, and lambda_q is "
            "at its default of 1.0. The velocity term (and any coupling) is a log "
            "density and the position term is a mean squared error, so at this "
            "weight the velocities can outweigh the positions. Set lambda_q to "
            "about 1 / (2 sigma**2) for the expected position scatter sigma in "
            "normalized units (sigma = 0.07 gives about 100)."
        )
        warnings.warn(msg, UserWarning, skip_file_prefixes=_NOT_CALLER)
        return
    if decoder.coupling is None or lambda_q != 1.0 or lambda_v != 1.0:
        return
    msg = (
        "the phase-space decoder has a coupling, and lambda_q and lambda_v are at "
        "their defaults of 1.0. The coupling is a log prior and the data terms "
        "are mean squared errors, so at these weights the coupling outweighs the "
        "data and can bend the track to hide a real misalignment. Set lambda_v "
        "(and lambda_q, unless you use mixture membership, which ignores it) to "
        "about 1 / (2 sigma**2) for the expected scatter sigma in normalized "
        "units (sigma = 0.07 gives about 100), or give the decoder a "
        "`VelocityWidthNet` to fit the velocity width."
    )
    warnings.warn(msg, UserWarning, skip_file_prefixes=_NOT_CALLER)
