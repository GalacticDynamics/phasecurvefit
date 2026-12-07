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
from phasecurvefit._src.orderers.base import _NOT_CALLER


def _phase_space_sample_terms(
    decoder: AbstractPhaseSpaceTrackNet,
    ws: Float[Array, "B TwoF"],
    gamma: Float[Array, " B"],
    scales: PhysicalScales | None,
    key: PRNGKeyArray,
    /,
    *,
    velocity_errors: Float[Array, "B D"] | None = None,
) -> tuple[Float[Array, " B"], Float[Array, " B"] | None]:
    r"""Squared velocity residual and coupling negative log prior, per sample.

    The velocity residual is $\lVert v_{\rm meas} - v(\gamma) \rVert^2$ in
    normalized units, so the encoder gets gradient through $\gamma$ as it does
    from the position residual. The coupling is evaluated at a
    gradient-stopped $\gamma$: it trains the ``q`` and ``v`` networks (through
    $\mathrm{d}q/\mathrm{d}\gamma$ and $v(\gamma)$) and never the encoder,
    which could otherwise slide samples to where the prior is flattered. It is
    ``None`` for a decoder without a coupling.

    With ``velocity_errors`` (per-axis, normalized units) each component of the
    residual is divided by its error, so a sample with a large velocity error
    counts for less. The caller rescales them to mean precision 1, which keeps
    the loss scale (see `_resolve_velocity_errors`).

    Raises
    ------
    ValueError
        If the decoder has a coupling and ``scales`` is ``None``.

    """
    D = ws.shape[1] // 2
    vs_pred = jax.vmap(decoder.velocity, (0, None))(gamma, key)
    resid_v = ws[:, D:] - vs_pred
    if velocity_errors is not None:
        resid_v = resid_v / velocity_errors
    sq_v = jnp.sum(jnp.square(resid_v), axis=1)

    coupling = decoder.coupling
    if coupling is None:
        return sq_v, None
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

    return sq_v, jax.vmap(nlp)(jax.lax.stop_gradient(gamma))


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
    eagerly, while the model still has its normalizer.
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


def _warn_default_weights_with_coupling(
    decoder: AbstractTrackNet, lambda_q: float, lambda_v: float, /
) -> None:
    """Warn when a coupled phase-space decoder is trained at the default weights.

    Call it before training starts, so the warning comes before any time is
    spent. It points at the first caller outside this package.
    """
    if not isinstance(decoder, AbstractPhaseSpaceTrackNet) or decoder.coupling is None:
        return
    if lambda_q != 1.0 or lambda_v != 1.0:
        return
    msg = (
        "the phase-space decoder has a coupling, and lambda_q and lambda_v are at "
        "their defaults of 1.0. The coupling is a log prior and the data terms "
        "are mean squared errors, so at these weights the coupling outweighs the "
        "data and can bend the track to hide a real misalignment. Set lambda_v "
        "(and lambda_q, unless you use mixture membership, which ignores it) to "
        "about 1 / (2 sigma**2) for the expected scatter sigma in normalized "
        "units (sigma = 0.07 gives about 100)."
    )
    warnings.warn(msg, UserWarning, skip_file_prefixes=_NOT_CALLER)
