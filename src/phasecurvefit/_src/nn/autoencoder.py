"""Autoencoder."""

__all__: tuple[str, ...] = (
    "PathAutoencoder",
    "posterior_membership",
    "train_autoencoder",
    "TrainingConfig",
)

import functools as ft
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass
from typing import Any, ClassVar, Literal, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree as jtu
import optax
import plum
import quax
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray, PyTree

from jaxmore.nn import masked_mean

from .abstractautoencoder import AbstractAutoencoder
from .externaldecoder import RunningMeanDecoder
from .membership import (
    _EPS,
    MixtureMembershipConfig,
    WidthNet,
    _log_foreground_density_obs,
    _schedule_fraction,
    membership_rampup,
    membership_responsibility,
    mixture_membership_loss,
    sigma_ceiling,
    uniform_background_density,
)
from .normalize import AbstractNormalizer
from .order_net import (
    OrderingNet,
    OrderingTrainingConfig,
    _cumulative_weight_gamma,
)
from .phase_space_loss import (
    _phase_space_sample_terms,
    _phase_space_train_kw,
)
from .phase_space_track_net import AbstractPhaseSpaceTrackNet
from .physical import PhysicalScales
from .plan import Plan
from .result import AutoencoderResult, _encode_to_result
from .track_net import (
    AbstractTrackNet,
    TrackNet,
    TrackTrainingConfig,
    decoder_loss,
)
from .trainer import EqxScanTrainer, PhaseConfig, eqx_step
from phasecurvefit._src.checks import (
    _check_error_array,
    check_position_errors,
    check_velocity_errors,
    check_weights,
    value_error_if,
)
from phasecurvefit._src.custom_types import FLikeSz0, FSz0, FSzN, VectorComponents
from phasecurvefit._src.orderers.result import OrderingResult, _visited_mask


class PathAutoencoder(AbstractAutoencoder):
    r"""Autoencoder combining OrderingNet and TrackNet.

    This autoencoder is trained to assign $\gamma$ values to tracers
    that were skipped by the phase-flow walk algorithm. It consists of two
    parts:

    1. **Interpolation Network**: Maps phase-space coordinates $(x, v) \to (\gamma,
       p)$ where $\gamma \in [0, 1]$ is the ordering parameter and $p \in [0, 1]$
       is the membership probability.
    2. **Param-Net (Decoder)**: Maps $\gamma \to x$, reconstructing the position
       from the ordering parameter.

    """

    encoder: OrderingNet
    decoder: AbstractTrackNet
    normalizer: AbstractNormalizer

    width: WidthNet | None = None
    r"""Foreground half-width $\sigma(\gamma)$ (e.g. a track's), or None.

    Present only when the autoencoder was trained with mixture-model membership
    (see `MixtureMembershipConfig`). It is kept on the model because it is needed
    at *inference* to turn the encoder's prior membership $\pi$ into a calibrated
    posterior; see `posterior_membership`.
    """

    __citation__: ClassVar[str] = (
        "https://ui.adsabs.harvard.edu/abs/2022ApJ...940...22N/abstract"
    )

    @classmethod
    def make(
        cls,
        normalizer: AbstractNormalizer,
        *,
        gamma_range: tuple[float, float],
        ordering_width_size: int = 100,
        ordering_depth: int = 2,
        track_width_size: int = 128,
        track_depth: int = 3,
        decoder: AbstractTrackNet | None = None,
        key: PRNGKeyArray,
    ) -> "PathAutoencoder":
        key_encode, key_decode = jr.split(key)
        encoder = OrderingNet(
            in_size=2 * normalizer.n_spatial_dims,
            width_size=ordering_width_size,
            depth=ordering_depth,
            gamma_range=gamma_range,
            key=key_encode,
        )
        if decoder is None:
            decoder = TrackNet(
                out_size=normalizer.n_spatial_dims,
                width_size=track_width_size,
                depth=track_depth,
                key=key_decode,
            )
        elif decoder.out_size != normalizer.n_spatial_dims:
            msg = (
                f"decoder.out_size ({decoder.out_size}) must match "
                f"normalizer.n_spatial_dims ({normalizer.n_spatial_dims})."
            )
            raise ValueError(msg)
        return cls(encoder=encoder, decoder=decoder, normalizer=normalizer)


# ============================================================


@eqx.filter_jit
def compute_weights(
    model: OrderingNet,
    ws: Float[Array, "N TwoF"],
    *,
    bandwidth: float = 0.02,
    key: PRNGKeyArray | None = None,
) -> Float[Array, " N"]:
    r"""Compute inverse density weights for phase-space samples.

    Uses Gaussian kernel density estimation (KDE) on predicted $\gamma$ values
    to compute sample weights inversely proportional to density. This provides
    importance weighting that upweights rare regions of the track.

    The algorithm:
    1. Predict $\gamma$ values for all samples using the OrderingNet
    2. Compute KDE density at each $\gamma$ value
    3. Return inverse density as weights: $w_i = 1 / \text{density}(\gamma_i)$

    This matches the PyTorch implementation where samples in sparse regions
    of $\gamma$-space receive higher weights.

    Parameters
    ----------
    model : OrderingNet
        Trained interpolation network for predicting gamma values.
    ws : Array, shape (N, 2*n_dims)
        Phase-space coordinates (position + velocity).
    bandwidth : float, optional
        Gaussian kernel bandwidth for KDE. Default: 0.02.
    key : PRNGKeyArray, optional
        Random key for any stochastic operations (not used here, but included
        for signature consistency).

    Returns
    -------
    weights : Array, shape (N,)
        Inverse density weights for each sample.

    Notes
    -----
    The KDE density at point $\gamma_i$ is:

    $$ \hat{f}(\gamma_i) = \frac{1}{Nh} \sum_{j=1}^N
        K\left(\frac{\gamma_i - \gamma_j}{h}\right) $$

    where $K$ is the Gaussian kernel and $h$ is the bandwidth.

    """
    # Predict gamma values (only need gamma, not probability)
    gamma_predict, _ = jax.vmap(model, (0, None))(ws, key)

    # Compute pairwise distances in gamma space
    # Shape: (N, N) where entry (i, j) is |gamma_i - gamma_j|
    diff = gamma_predict[:, None] - gamma_predict[None, :]

    # Gaussian kernel: K(u) = exp(-0.5 * u^2) / sqrt(2π)
    # Normalization constant cancels when computing inverse weights
    kernel_vals = jnp.exp(-0.5 * (diff / bandwidth) ** 2)

    # KDE density estimate: mean of kernel evaluations
    density = jnp.mean(kernel_vals, axis=1)  # Shape: (N,)

    # Inverse density weights
    weights = 1.0 / density

    return weights  # noqa: RET504


@dataclass(kw_only=True)
class EncoderDecoderTrainingConfig(PhaseConfig):
    r"""Configuration for Phase 3: joint encoder + decoder training."""

    n_epochs: int = 200
    """Number of epochs for training."""

    lambda_q: float = 1.0
    """Weight for spatial reconstruction loss."""

    lambda_p: tuple[float, float] = (0.1, 0.5)
    """Weight schedule (start, stop) for velocity alignment loss."""

    lambda_v: float = 1.0
    """Weight of the velocity reconstruction loss of a phase-space decoder."""

    member_threshold: float = 0.5
    """Membership p > threshold for identifying track members.

    Only used by the legacy (classifier) membership loss. The mixture model
    replaces this arbitrary cut with a calibrated posterior; see
    `MixtureMembershipConfig`.
    """

    membership: MixtureMembershipConfig | None = None
    r"""Opt in to mixture-model membership (outlier rejection).

    ``None`` (the default) keeps the existing classifier-style membership loss.
    Its velocity term changed in v0.5 (see the v0.4 to v0.5 migration guide).
    Supply a `MixtureMembershipConfig` to model the data as a
    foreground + background mixture in the sense of Hogg, Bovy & Lang (2010), §3, so
    that membership becomes a *posterior* driven by the reconstruction residual
    rather than a label inherited from the orderer.

    Use this if outliers survive as "members".
    """

    freeze_encoder: bool | None = None
    r"""Whether to freeze the encoder during Phase 3 (joint) training.

    ``None`` (the default) freezes it when ``membership`` is set and trains it
    otherwise. With mixture membership, an encoder trained jointly can move
    $\gamma$ while the width and membership are still being fitted, which wrecks
    the track and lets the fit declare every sample background. With
    ``membership`` set, freezing fixes $\gamma$ and leaves the membership head
    training, so the prior can still learn which samples to reject.
    """

    weight_by_density: bool | Mapping[str, object] = False
    """Whether to inverse density weight the samples. USE WITH CARE."""


@dataclass
class TrainingConfig:
    r"""Configuration for three-phase autoencoder training."""

    _: KW_ONLY

    # -------------------------------
    # Common configurations

    optimizer: optax.GradientTransformation = PhaseConfig.optimizer
    """Optax optimizer for training."""

    batch_size: int = PhaseConfig.batch_size
    """Batch size for training."""

    show_pbar: bool | None = PhaseConfig.show_pbar
    """Show an epoch progress bar via `tqdm`; see `PhaseConfig.show_pbar`."""

    member_threshold: float = EncoderDecoderTrainingConfig.member_threshold
    """Membership p > threshold for identifying track members."""

    # -------------------------------
    # Encoder-only training

    n_epochs_encoder: int = OrderingTrainingConfig.n_epochs
    """Number of epochs for Phase 1 training (OrderingNet)"""

    lambda_prob: float = OrderingTrainingConfig.lambda_prob
    """Weight for probability loss terms."""

    # -------------------------------
    # Decoder-only training

    n_epochs_decoder: int = TrackTrainingConfig.n_epochs
    """Number of epochs for Phase 2 training (TrackNet)"""

    lambda_v: float = TrackTrainingConfig.lambda_v
    """Weight of the velocity loss of a phase-space decoder (Phase 2)."""

    # -------------------------------
    # Encoder + Decoder training

    n_epochs_both: int = EncoderDecoderTrainingConfig.n_epochs
    """Number of epochs for Phase 3 training (encoder + decoder)"""

    lambda_q: float = EncoderDecoderTrainingConfig.lambda_q
    """Weight for Phase 3 (joint) spatial reconstruction."""

    lambda_p: tuple[float, float] = EncoderDecoderTrainingConfig.lambda_p
    """Weight range ``(start, stop)`` for Phase 3 (joint) velocity alignment."""

    weight_by_density: bool | Mapping[str, object] = (
        EncoderDecoderTrainingConfig.weight_by_density
    )
    """Whether to inverse density weight the samples. USE WITH CARE."""

    freeze_encoder_final_training: bool | None = (
        EncoderDecoderTrainingConfig.freeze_encoder
    )
    """Whether to freeze the encoder during phase 3 training.

    ``None`` (the default) freezes it when ``membership`` is set and trains it
    otherwise; see `EncoderDecoderTrainingConfig.freeze_encoder`.
    """

    membership: MixtureMembershipConfig | None = None
    r"""Opt in to mixture-model membership (outlier rejection).

    ``None`` (the default) keeps the classifier-style membership path, whose
    velocity term changed in v0.5 (see the v0.4 to v0.5 migration guide). Supply a
    `MixtureMembershipConfig` to model the field as a foreground + background mixture
    (Hogg, Bovy & Lang 2010, §3) so that membership is a calibrated posterior
    driven by the distance from the fitted track.

    Applies to phase 3 (joint encoder+decoder training), which is where the
    decoder -- and therefore the residual -- exists.
    """

    track_ends: Literal["half_max", "mask"] = "half_max"
    """How the trained result's ``track_range`` finds the ends of the curve.

    ``"half_max"`` (default) cuts where the weighted number of samples per unit
    length falls to half its value just inside, which is the true end of a
    curve blurred by any symmetric kernel. ``"mask"`` reads each end from the
    cap of a mask made by thickening a curve: the farthest any sample reaches
    along the track, minus the mask's half-width there. Use it for segmentation
    maps and other images with a definite edge, not for point clouds.
    """

    # =================================

    @property
    def n_epochs(self) -> int:
        """Return the total number of epochs."""
        return self.n_epochs_encoder + self.n_epochs_decoder + self.n_epochs_both

    @property
    def plan(self) -> Plan:
        """The epoch counts as a `Plan`, for `init_train_state`."""
        return Plan(
            encoder=self.n_epochs_encoder,
            decoder=self.n_epochs_decoder,
            joint=self.n_epochs_both,
        )

    def encoderonly_config(self) -> OrderingTrainingConfig:
        """Construct the OrderingNet config."""
        return OrderingTrainingConfig(
            optimizer=self.optimizer,
            n_epochs=self.n_epochs_encoder,
            batch_size=self.batch_size,
            lambda_prob=self.lambda_prob,
            show_pbar=self.show_pbar,
        )

    def decoderonly_config(self) -> TrackTrainingConfig:
        """Construct the TrackNet config."""
        return TrackTrainingConfig(
            optimizer=self.optimizer,
            n_epochs=self.n_epochs_decoder,
            batch_size=self.batch_size,
            show_pbar=self.show_pbar,
            lambda_v=self.lambda_v,
        )

    def autoencoder_config(self) -> EncoderDecoderTrainingConfig:
        """Construct the Autoencoder config."""
        return EncoderDecoderTrainingConfig(
            optimizer=self.optimizer,
            n_epochs=self.n_epochs_both,
            batch_size=self.batch_size,
            show_pbar=self.show_pbar,
            lambda_q=self.lambda_q,
            lambda_p=self.lambda_p,
            lambda_v=self.lambda_v,
            member_threshold=self.member_threshold,
            membership=self.membership,
            freeze_encoder=self.freeze_encoder_final_training,
            weight_by_density=self.weight_by_density,
        )


@eqx.filter_jit
def posterior_membership(
    model: PathAutoencoder,
    ws: Float[Array, "N TwoF"],
    /,
    *,
    background_density: float | None = None,
    position_errors: Float[Array, "N D"] | None = None,
    key: PRNGKeyArray | None = None,
) -> FSzN:
    r"""Posterior probability that each point belongs to the foreground component.

    The foreground is whatever the model fits a track through -- a track is the
    running example. This is the number you want when deciding which points are
    members. It is
    **not** the encoder's raw ``prob`` output: that is only the *prior* $\pi_n$,
    formed from the star's phase-space coordinates before the model has looked at
    how far the star actually landed from the fitted track. This function folds
    in the residual, giving the posterior of Hogg, Bovy & Lang (2010), §3:

    .. math::

        \hat{q}_n = \frac{\pi_n \, \mathcal{N}(r_n; 0, \sigma^2(\gamma_n))}
                         {\pi_n \, \mathcal{N}(r_n; 0, \sigma^2(\gamma_n))
                          + (1 - \pi_n) \, \rho_{\mathrm{bg}}}

    Here $\sigma(\gamma_n)$ is the fitted width, capped at the ceiling training
    ended with (``sigma_ceiling`` at the last epoch: its ``stop`` when the joint
    plan is more than one epoch, its ``start`` when the plan is one epoch or none,
    and the
    value at the last epoch done for a model taken from a `TrainState` part of the
    way through the joint phase), so the posterior uses the same width as the last
    epoch of training.

    Requires a model trained with `MixtureMembershipConfig` (so that
    ``model.width`` exists).

    Parameters
    ----------
    model : PathAutoencoder
        A model trained with mixture membership.
    ws : Array, shape (N, 2D)
        Phase-space coordinates, in the same normalised frame used for training.
    background_density : float | None
        $\rho_{\mathrm{bg}}$. If None, recomputed from the extent of ``ws``.
        **Pass the same value used at training time** if you are scoring a
        different field from the one you trained on -- otherwise the posterior is
        calibrated against the wrong background.
    position_errors : Array, shape (N, D) | None
        Position errors in the same normalised frame, as given to training
        (`StandardScalerNormalizer.transform_position_errors` makes them). Each
        axis then has variance $\sigma^2(\gamma_n) + \sigma_{\mathrm{obs},n,d}^2$.
        ``None`` means no measurement error.
    key : PRNGKeyArray | None
        Optional key for the (deterministic) networks.

    Returns
    -------
    responsibility : Array, shape (N,)
        Posterior membership in [0, 1]. Threshold at 0.5 for a hard cut, or keep
        it as a weight -- Hogg et al. recommend the latter.

    Raises
    ------
    ValueError
        If the model was not trained with mixture membership.

    """
    if model.width is None:
        msg = (
            "posterior_membership requires a model trained with mixture membership "
            "(TrainingConfig(membership=MixtureMembershipConfig(...))). "
            "Without it there is no fitted track width, and the encoder's `prob` "
            "output is an uncalibrated classifier score, not a posterior."
        )
        raise ValueError(msg)

    D = ws.shape[1] // 2
    qs = ws[:, :D]

    gamma, prob = jax.vmap(model.encoder, (0, None))(ws, key)
    qs_pred = jax.vmap(model.decoder, (0, None))(gamma, key)
    sigma = jax.vmap(model.width)(gamma)

    r2 = jnp.sum(jnp.square(qs - qs_pred), axis=-1)

    rho_bg = (
        background_density
        if background_density is not None
        else uniform_background_density(qs)
    )
    if position_errors is None:
        return membership_responsibility(
            prob, r2, sigma, log_bg_density=jnp.log(rho_bg), n_dims=D
        )
    prob = jnp.clip(prob, _EPS, 1.0 - _EPS)
    log_fg = jnp.log(prob) + _log_foreground_density_obs(
        qs - qs_pred, sigma, position_errors
    )
    return jax.nn.sigmoid(log_fg - (jnp.log1p(-prob) + jnp.log(rho_bg)))


def _unit_rows(x: Float[Array, "N D"], /) -> Float[Array, "N D"]:
    """Normalise each row to unit length; zero rows stay zero and NaN rows stay NaN."""
    # The norm is built by hand because `jnp.linalg.norm` has a NaN gradient at
    # zero. The inner `where` keeps `sqrt` and the division away from 0 in the
    # backward pass too, which matters now that the tangent carries gradient.
    # An unguarded quotient by `optax.safe_norm` does not do this either: its
    # forward-mode derivative at a zero row is NaN or very large, depending on
    # `min_norm`.
    sq = jnp.sum(jnp.square(x), axis=1, keepdims=True)
    nonzero = sq != 0  # not `> 0`, which would turn a NaN row into a zero direction
    return jnp.where(
        nonzero, x / jnp.sqrt(jnp.where(nonzero, sq, 1)), jnp.zeros_like(x)
    )


# Relative tolerance of the affinity check, in machine epsilons of the probe dtype:
# about 8e-6 in float32 and 1.4e-14 in float64.
_AFFINE_RTOL = 64


# The message of the affinity check; `{name}` is "positions" or "velocities" and
# `{where}` is empty or names the failing components.
_NOT_AFFINE_MSG = (
    "the normalizer is not affine per component in the {name}: the Jacobian of "
    "`inverse_transform` is not diagonal and constant{where}. The velocity-alignment "
    "loss reads the map from standardized to physical coordinates as one scale and "
    "offset per component, as `StandardScalerNormalizer` is. Pass `frame=` to "
    "`compute_decoder_loss` instead."
)


def _affine_probe_points(n_dim: int, /) -> Float[Array, "3 D"]:
    """Three standardized points to read the map's Jacobian at.

    The origin, and two points whose components differ and are not integers, so a
    nonlinearity that vanishes on the integer diagonal is still seen.
    """
    v = 0.6 + 0.37 * jnp.arange(n_dim, dtype=float)
    return jnp.stack([jnp.zeros(n_dim), v, -2.3 * v])


def _check_affine(name: str, jac: Float[Array, "3 D D"], /) -> Float[Array, "3 D D"]:
    """Return ``jac``, raising if the map is not a per-component scale and offset.

    ``jac[k]`` is the Jacobian of the physical coordinates with respect to the
    standardized ones, at the k-th probe point. The frame assumes that each
    physical component depends on its own standardized component only, with the
    same slope everywhere, so ``jac`` must be diagonal and the same at every point.
    Each row is compared with its own largest entry, so the check does not depend
    on the units.

    A `ValueError` on concrete input; under ``jit``/``vmap`` it defers to
    `eqx.error_if` (via `value_error_if`), so the check is not skipped. Use the
    returned array, not the argument: that keeps the traced check alive.
    """
    eps = jnp.finfo(jac.dtype).eps  # type: ignore[no-untyped-call]  # untyped in jax
    tol = _AFFINE_RTOL * eps * jnp.max(jnp.abs(jac[0]), axis=1)  # one per row
    off_diag = jac[0] - jnp.diag(jnp.diag(jac[0]))
    not_diagonal = ~(jnp.max(jnp.abs(off_diag), axis=1) <= tol)
    not_constant = ~(jnp.max(jnp.abs(jac[1:] - jac[0]), axis=(0, 2)) <= tol)
    # NaN or Inf fails both comparisons above: it is not affine either.
    bad = not_diagonal | not_constant
    # The offending components are named only when concrete; a traced message
    # cannot hold data.
    where = (
        ""
        if isinstance(bad, jax.core.Tracer)
        else (f" in component(s) {[int(i) for i in jnp.flatnonzero(bad)]}")
    )
    msg = _NOT_AFFINE_MSG.format(name=name, where=where)
    return value_error_if(jac, jnp.any(bad), msg)


class _PhysicalFrame(eqx.Module):
    r"""The part of the standardization map the velocity-alignment loss needs.

    Standardized and physical values are related, per component, by
    $q = q_{\rm scale}\,\tilde q + q_{\rm loc}$ and $p = p_{\rm scale}\,\tilde p +
    p_{\rm loc}$. The loss uses $p$ itself, so it needs both ``p_scale`` and
    ``p_loc``. It uses $q$ only through the tangent $\partial q/\partial\gamma$,
    where the offset $q_{\rm loc}$ drops out, so only ``q_scale`` is stored.

    The fields are plain arrays, so the frame can cross the ``jit`` boundary of
    the training loop. The normalizer object is stripped from the model there:
    its statistics are not trainable, and a normalizer that is not a pytree
    compares by identity, so a new one for each call would miss the jit cache.

    `from_normalizer` assumes that the normalizer is affine in each component, and
    checks it on a third probe row. A normalizer that is not affine raises a
    ``ValueError`` there. When the normalizer outputs are traced, the check runs at
    run time instead and raises through `eqx.error_if`.
    """

    q_scale: Float[Array, " D"]
    p_loc: Float[Array, " D"]
    p_scale: Float[Array, " D"]

    @classmethod
    def from_normalizer(
        cls, normalizer: AbstractNormalizer | None, /
    ) -> "_PhysicalFrame":
        """Read the frame off a normalizer that is affine in each component.

        This holds for `StandardScalerNormalizer`. The frame is the Jacobian of
        ``normalizer.inverse_transform``, found by forward-mode autodiff, so the
        scales are exact and do not depend on a probe spacing. The Jacobian is read
        at three standardized points, and the assumption is checked on it: it must
        be diagonal, one scale per component, and the same at every point, to
        within `_AFFINE_RTOL` machine epsilons of its largest entry in each row.
        Otherwise this raises a ``ValueError``. Under a trace the check still runs,
        at run time, and raises through `eqx.error_if`.
        """
        if normalizer is None:
            msg = (
                "the velocity-alignment loss needs `model.normalizer` to compare "
                "physical directions, and it is None. Give the model a normalizer; "
                "`compute_decoder_loss` also accepts `frame=`."
            )
            raise ValueError(msg)
        D = normalizer.n_spatial_dims
        pts = _affine_probe_points(D)
        zero = jnp.zeros((1, D))

        # Stacking converts every component to the first one's unit, so the frame
        # is a vector in one common unit. Only its direction is used, and that does
        # not depend on which common unit it is. (Components of different dimensions,
        # such as kpc and deg, cannot be standardized together in the first place.)
        # A `Quantity` keeps its unit as a static field, so its only leaf is the
        # value in that unit, and a bare array is its own only leaf.
        stack = quax.quaxify(jnp.stack)

        def physical(z: Float[Array, " D"], which: int, /) -> Float[Array, " D"]:
            out = normalizer.inverse_transform(
                *((z[None], zero) if which == 0 else (zero, z[None]))
            )[which]
            return jtu.leaves(stack(list(out.values()), axis=1))[0][0]

        def jacobians(which: int, /) -> Float[Array, "3 D D"]:
            return jax.vmap(jax.jacfwd(lambda z: physical(z, which)))(pts)

        jac_q = _check_affine("positions", jacobians(0))
        jac_p = _check_affine("velocities", jacobians(1))
        return cls(
            q_scale=jnp.diagonal(jac_q[0]),
            p_loc=physical(jnp.zeros(D), 1),
            p_scale=jnp.diagonal(jac_p[0]),
        )


def _velocity_and_tangent_hats(
    model: PathAutoencoder,
    ws: Float[Array, "N TwoF"],
    gamma: Float[Array, " N"],
    frame: _PhysicalFrame,
    /,
) -> tuple[Float[Array, "N D"], Float[Array, "N D"]]:
    r"""Return the unit velocity $\hat{p}$ and unit decoder tangent $\hat{t}$.

    Both are directions in physical coordinates: standardizing rescales each
    component differently, which changes a direction. $\gamma$ is held fixed, so
    the alignment term moves the decoder and gives the encoder no gradient.

    The sign of $\hat{p}$ is chosen per star to agree with $\hat{t}$, so the term
    measures how parallel the two are. The direction in which $\gamma$ runs is
    arbitrary for many orderings, and a track that runs against the velocities
    is as good a fit as one that runs along them.
    """
    D = ws.shape[1] // 2

    def tangent(g: FSz0) -> Float[Array, " D"]:
        return jax.jvp(model.decoder, (g,), (jnp.ones_like(g),))[1]

    dq_dgamma = jax.vmap(tangent)(jax.lax.stop_gradient(gamma)) * frame.q_scale
    ps = ws[:, D:] * frame.p_scale + frame.p_loc
    p_hat, t_hat = _unit_rows(ps), _unit_rows(dq_dgamma)
    sign = jnp.where(jnp.sum(p_hat * t_hat, axis=1, keepdims=True) < 0, -1.0, 1.0)
    return sign * p_hat, t_hat


def _mixture_decoder_loss(
    model: PathAutoencoder,
    ws: Float[Array, " B TwoF"],
    weights: Float[Array, " B"],
    position_errors: Float[Array, " B D"],
    mask: Bool[Array, " B"],
    /,
    *,
    lambda_p: FLikeSz0,
    lambda_velocity: float,
    log_bg_density: FSz0 | float,
    sigma_ceil: FSz0,
    rampup: FSz0,
    frame: _PhysicalFrame,
    key: PRNGKeyArray,
    lambda_v: FLikeSz0 = 1.0,
    scales: PhysicalScales | None = None,
    coupling_rampup: FSz0 | float = 1.0,
    velocity_errors: Float[Array, " B D"] | None = None,
) -> FSz0:
    r"""Mixture-model loss: reconstruction, membership, and width, jointly.

    This is the opt-in alternative to the classifier-style membership of
    `compute_decoder_loss`. It implements the "mixture" model of Hogg, Bovy &
    Lang (2010), §3 -- see `phasecurvefit._src.nn.membership` for the full
    argument.

    Three things happen here that do not happen in the default loss:

    1. **The membership probability is driven by the residual.** A star far from
       the decoded track is explained by the background component, and its
       $\pi$ is pushed down. In the default loss no gradient connects "far from
       the track" to "not a member" at all.
    2. **The track width is fitted**, as a function of $\gamma$, under an
       annealing ceiling that stops it inflating to absorb outliers.
    3. **The velocity-alignment term is weighted by the posterior
       responsibility**, so that a star the model has decided is background
       cannot drag the track's tangent around. This is the M-step of EM: fit the
       track using each star in proportion to how much it currently looks like a
       member.

    ``weights`` scale each star's terms, as if it were that many coincident
    stars, and leave the responsibilities alone. ``position_errors`` are the stars'
    position errors, so the fitted width is the intrinsic one.

    For a phase-space decoder the velocity-alignment term is replaced by the
    velocity residual (times ``lambda_v``) and the coupling's negative log prior
    (times ``coupling_rampup``), each weighted by the same responsibilities.

    """
    if model.width is None:  # pragma: no cover - guarded by the caller
        msg = "mixture membership requires `model.width` to be a WidthNet."
        raise ValueError(msg)

    D = ws.shape[1] // 2
    qs = ws[:, :D]

    key, skey1, skey2 = jr.split(key, 3)
    gamma, prob = jax.vmap(model.encoder, (0, None))(ws, skey1)
    qs_pred = jax.vmap(model.decoder, (0, None))(gamma, skey2)

    # Track half-width at each star's gamma, capped by the annealing ceiling.
    sigma = jax.vmap(ft.partial(model.width, ceiling=sigma_ceil))(gamma)

    nll, responsibility = mixture_membership_loss(
        qs,
        qs_pred,
        prob,
        sigma,
        mask,
        log_bg_density=log_bg_density,
        rampup=rampup,
        weights=weights,
        position_errors=position_errors,
    )

    # A phase-space decoder replaces the tangent term below with its velocity
    # and coupling terms, averaged with the same gradient-stopped member mass.
    if isinstance(model.decoder, AbstractPhaseSpaceTrackNet):
        sq_v, nlp = _phase_space_sample_terms(
            model.decoder,
            ws,
            gamma,
            scales,
            skey2,
            velocity_errors=velocity_errors,
            lambda_v=lambda_v,
        )
        ps_resp = jax.lax.stop_gradient(responsibility) * weights * mask
        ps_denom = jnp.sum(ps_resp)

        def resp_mean(x: Float[Array, " B"], /) -> FSz0:
            return jnp.asarray(
                jnp.where(
                    ps_denom > 0,
                    jnp.sum(ps_resp * x) / jnp.maximum(ps_denom, 1e-12),
                    0.0,
                )
            )

        loss = nll + lambda_v * resp_mean(sq_v)
        if nlp is not None:
            loss = loss + coupling_rampup * resp_mean(nlp)
        return loss

    if lambda_velocity == 0:
        return nll

    # ---- velocity alignment, weighted by posterior membership ----
    ps_hat, t_hat = _velocity_and_tangent_hats(model, ws, gamma, frame)

    sq_tangent = jnp.sum(jnp.square(t_hat - ps_hat), axis=1)

    # Responsibilities are the E-step; treat them as fixed weights in the M-step.
    # Times the per-star weight, this is the expected member mass at each star.
    resp = jax.lax.stop_gradient(responsibility) * weights * mask
    denom = jnp.sum(resp)
    tangent_l2 = jnp.where(
        denom > 0, jnp.sum(resp * sq_tangent) / jnp.maximum(denom, 1e-12), 0.0
    )

    return nll + lambda_velocity * lambda_p * tangent_l2


def compute_decoder_loss(
    model: PathAutoencoder,
    ws: Float[Array, " B TwoF"],
    weights: Float[Array, " B"],
    position_errors: Float[Array, " B D"],
    mask: Bool[Array, " B"],
    *,
    lambda_q: FLikeSz0,
    lambda_p: FLikeSz0,
    member_threshold: float,
    key: PRNGKeyArray,
    membership: MixtureMembershipConfig | None = None,
    log_bg_density: FSz0 | float = 0.0,
    sigma_ceil: FSz0 | float = 1.0,
    rampup: FSz0 | float = 1.0,
    frame: _PhysicalFrame | None = None,
    lambda_v: FLikeSz0 = 1.0,
    scales: PhysicalScales | None = None,
    coupling_rampup: FSz0 | float = 1.0,
    velocity_errors: Float[Array, " B D"] | None = None,
) -> FSz0:
    r"""Compute the Phase 3 (joint encoder + decoder) loss.

    This function computes the combined loss for spatial reconstruction and
    velocity alignment in the joint training phase.

    The loss combines two terms:

    1. Spatial reconstruction: L2 distance between measured and predicted positions
    2. Velocity alignment: Alignment (up to sign) between velocity direction and
       decoder tangent, both as directions in physical coordinates (see
       `_velocity_and_tangent_hats`). Gradient reaches the decoder through the
       tangent; $\gamma$ is held fixed there, so the encoder gets none from this
       term.

    The decoder tangent $\hat{t}$ is computed from $\frac{\partial q}{\partial
    \gamma}$, the Jacobian of the decoder output with respect to $\gamma$,
    normalized to unit length. This represents the predicted direction of the
    track at each point.

    The ``frame`` keyword maps the standardized data back to physical coordinates for
    the alignment term. When omitted it is read off ``model.normalizer``, so a model
    whose normalizer has been stripped, as inside the training loop, needs it passed.

    Position errors
    ---------------
    ``position_errors`` are per-axis position errors in the normalised frame. With
    ``membership`` they enter the mixture likelihood and ``sigma`` is the
    intrinsic width. Without it they weight the position residual by the inverse
    variance, as a relative weighting (`train_ordering_and_track_net` rescales
    them so the loss scale holds); pass ones for none.

    Membership
    ----------
    By default membership is handled by `loss_mismember`, which penalises the
    encoder for disagreeing with the `mask` it was given. Note that this `mask`
    is itself derived from the encoder's own phase-1 predictions, so the term is
    a *fixed point*: it hardens existing beliefs and cannot discover that a star
    it called a member is in fact an outlier. See the module docstring of
    `phasecurvefit._src.nn.membership` for why that matters.

    Passing ``membership=MixtureMembershipConfig(...)`` swaps this for the
    generative mixture model of Hogg, Bovy & Lang (2010) §3, in which membership
    is a *posterior* driven by the reconstruction residual. That is the path you
    want if outliers are a problem.

    Phase-space decoders
    --------------------
    For an `AbstractPhaseSpaceTrackNet` the path loss is instead

    .. math::

        \lambda_q L_q + \lambda_v L_v + s\,L_{\rm couple},

    the member-masked, weighted means of the squared position residual, the
    squared velocity residual (normalized units), and the coupling's negative
    log prior of the angle between the decoded velocity and the track tangent,
    measured in physical directions using ``scales`` (see `physical_scales`).
    $s$ is ``coupling_rampup``, the warm-up ramp of the coupling. The
    velocity-alignment term and ``lambda_p`` are not used. The coupling sees a
    gradient-stopped $\gamma$, so it trains both the position and velocity
    networks but never the encoder. A decoder whose ``coupling`` is ``None``
    has no $L_{\rm couple}$; one with a coupling requires ``scales``.

    With ``membership=`` the position term is instead the mixture likelihood, and
    ``lambda_q`` does not apply.

    Velocity errors
    ---------------
    ``velocity_errors`` are per-axis velocity errors in the normalised frame, for
    a phase-space decoder only. ``lambda_v`` stands for an intrinsic velocity
    width $\sigma_v^2 = 1 / (2 \lambda_v)$, and the errors add to it in
    quadrature: each squared velocity residual is divided by
    $1 + 2 \lambda_v e^2$ (see `_phase_space_sample_terms`). So zero error leaves
    the loss as it was, and a poorly measured velocity weighs less, in both the
    default and the mixture loss.

    """
    # Get phase-space q,p separation index
    if ws.shape[1] % 2 != 0:
        msg = (
            "ws must have an even number of columns (positions + velocities), "
            f"got shape {ws.shape}"
        )
        raise ValueError(msg)
    D = ws.shape[1] // 2

    # In training the normalizer is stripped from the model, so the frame is passed in.
    if frame is None:
        frame = _PhysicalFrame.from_normalizer(model.normalizer)

    # ---- opt-in: generative mixture membership (Hogg, Bovy & Lang 2010, §3) ----
    if membership is not None:
        return _mixture_decoder_loss(
            model,
            ws,
            weights,
            position_errors,
            mask,
            lambda_p=lambda_p,
            lambda_velocity=membership.lambda_velocity,
            log_bg_density=log_bg_density,
            sigma_ceil=jnp.asarray(sigma_ceil, dtype=float),
            rampup=jnp.asarray(rampup, dtype=float),
            frame=frame,
            key=key,
            lambda_v=lambda_v,
            scales=scales,
            coupling_rampup=jnp.asarray(coupling_rampup, dtype=float),
            velocity_errors=velocity_errors,
        )

    # Compute q_predict by w -encoder-> gamma -decoder-> q
    key, skey1, skey2 = jr.split(key, 3)
    gamma_predict, member_prob = jax.vmap(model.encoder, (0, None))(ws, skey1)
    q_predict = jax.vmap(model.decoder, (0, None))(gamma_predict, skey2)

    # Penalize mislabeling encoder members.
    is_member = member_prob > member_threshold
    # This drives member_prob to be > member_threshold for encoder members.
    false_negatives = mask & ~is_member
    loss_falseneg = jnp.mean(jnp.where(false_negatives, 1 - member_prob, 0.0))
    # This drives member_prob to be < member_threshold for encoder non-members.
    false_positives = ~mask & is_member
    loss_falsepos = jnp.mean(jnp.where(false_positives, member_prob, 0.0))
    # Total mismembership loss
    loss_mismember = loss_falseneg + loss_falsepos

    # Modify the mask to avoid training on non-members. This actually can't add
    # members (that would be an 'or' operation) and we penalize false positives
    # and negatives above, so this has a smaller effect.
    #
    # It can, however, empty the mask entirely: the trainer only guarantees that
    # the *batch* mask has a usable sample (it skips batches where it does not),
    # and `is_member` is re-evaluated from the live encoder every step. If the
    # encoder transiently drops every star in this batch below the threshold,
    # `member_mask` is all-False, and `masked_mean` is documented to return NaN
    # on an empty mask -- which would poison the epoch loss. See `_path_loss`.
    member_mask = mask & is_member

    # A phase-space decoder has its own path loss. The empty-mask guard is the
    # same `lax.cond` as for the q-only path below; see the comment there.
    if isinstance(model.decoder, AbstractPhaseSpaceTrackNet):
        decoder = model.decoder

        def _ps_path_loss() -> FSz0:
            sq_q = jnp.sum(
                jnp.square((ws[:, :D] - q_predict) / position_errors), axis=1
            )
            sq_v, nlp = _phase_space_sample_terms(
                decoder,
                ws,
                gamma_predict,
                scales,
                skey2,
                velocity_errors=velocity_errors,
                lambda_v=lambda_v,
            )
            loss = lambda_q * masked_mean(weights * sq_q, member_mask)
            loss = loss + lambda_v * masked_mean(weights * sq_v, member_mask)
            if nlp is not None:
                loss = loss + coupling_rampup * masked_mean(weights * nlp, member_mask)
            return jnp.asarray(loss)

        ps_loss_path = jax.lax.cond(
            jnp.any(member_mask), _ps_path_loss, lambda: jnp.zeros_like(loss_mismember)
        )
        return loss_mismember + ps_loss_path

    ps_hat, t_hat = _velocity_and_tangent_hats(model, ws, gamma_predict, frame)

    def _path_loss() -> FSz0:
        # The other branch is zeros of `loss_mismember`'s dtype; a schedule value
        # from a wider default dtype (x64 mode, float32 model) must not widen this.
        return decoder_loss(
            qs_meas=ws[:, :D],
            weights=weights,
            qs_pred=q_predict,
            t_hat=t_hat,
            p_hat=ps_hat,
            mask=member_mask,
            lambda_q=lambda_q,
            lambda_p=lambda_p,
            position_errors=position_errors,
        ).astype(loss_mismember.dtype)

    # If the encoder currently claims no member in this batch, there is no track
    # constraint to impose, so the path loss is zero and only `loss_mismember`
    # supplies gradient (pushing the probabilities back up). `lax.cond` -- not
    # `jnp.where` -- because `where` would evaluate the NaN branch anyway and
    # its VJP would multiply that NaN by zero, giving a NaN gradient.
    loss_path = jax.lax.cond(
        jnp.any(member_mask), _path_loss, lambda: jnp.zeros_like(loss_mismember)
    )

    return loss_mismember + loss_path


# ===================================================================


def _pad_to_multiple(
    mask: Bool[Array, " N"],
    /,
    *args: Float[Array, "N ..."],
    batch_size: int,
    pad_value: float,
) -> tuple[Bool[Array, " M"], tuple[Float[Array, "M ..."], ...]]:
    """Pad the dataset up to a whole number of batches, with `pad_value`.

    Why this exists
    ---------------
    `jaxmore.nn.AbstractScanNNTrainer.run` calls `shuffle_and_batch` with the
    default ``pad_value=0``; it does not (yet) expose the parameter. For this
    loss that is *not* a neutral choice: `compute_decoder_loss` penalises
    ``~mask`` rows as membership false-positives, and padding rows are ``~mask``.
    Padding with zeros would therefore plant fabricated "non-member" points at
    the origin of the normalised phase space -- i.e. right where the track is --
    and actively train the encoder to reject its own centre.

    By padding here to an exact multiple of `batch_size`, `shuffle_and_batch`
    finds nothing left to pad and `pad_value` is never consulted. The rows we add
    carry the original ``pad_value=1`` and ``mask=False``, exactly as before.

    Delete this once `run()` accepts `pad_value`.

    """
    n = len(mask)
    n_batches = -(-n // batch_size)  # ceiling division
    pad_amount = n_batches * batch_size - n
    if pad_amount == 0:
        return mask, args

    padded_mask = jnp.pad(mask, (0, pad_amount), constant_values=False)
    padded_args = tuple(
        jnp.pad(
            arr,
            [(0, pad_amount)] + [(0, 0)] * (arr.ndim - 1),
            constant_values=pad_value,
        )
        for arr in args
    )
    return padded_mask, padded_args


@dataclass(frozen=True)
class PathAutoencoderTrainer(EqxScanTrainer):
    r"""Scan trainer for joint encoder + decoder training.

    Owns the epoch-dependent schedules, all of which are computed in
    `prepare_step_kw` and forwarded to the step function:

    - $\lambda_p$, the velocity-alignment weight, ramped linearly from
      ``lambda_p_range[0]`` to ``lambda_p_range[1]``. Early epochs prioritise
      spatial reconstruction; later ones increasingly enforce alignment with the
      velocity field.
    - (mixture membership only) the **track-width ceiling**, annealed
      geometrically downward, and the **membership ramp**, raised from 0 to 1.
      These two schedules bracket the mixture likelihood's two degenerate
      optima -- width inflation and membership collapse. See
      `phasecurvefit._src.nn.membership`.
    - (phase-space decoder with a coupling only) the **coupling ramp**, raised
      from 0 to 1 over ``coupling_warmup_frac`` of training, with the shape of
      `membership_rampup`.

    """

    lambda_p_range: tuple[float, float] = EncoderDecoderTrainingConfig.lambda_p
    """``(start, stop)`` for the $\\lambda_p$ ramp."""

    membership: MixtureMembershipConfig | None = None
    """Mixture-model membership config, or None for the legacy classifier loss."""

    coupling_warmup_frac: float | None = None
    """Warm-up fraction of a phase-space decoder's coupling, or None (no ramp)."""

    def prepare_step_kw(
        self,
        /,
        *,
        epoch_idx: Int[Array, ""],
        num_epochs: int,
        epoch_key: PRNGKeyArray,
        **kw: Any,
    ) -> Mapping[str, Any]:
        r"""Compute this epoch's schedules: $\lambda_p$, and the mixture ramps.

        Every schedule is a clipped function of ``(epoch_idx, total_epochs)``:
        the global epoch and the planned length of the whole phase, which a run
        in pieces takes from its `EpochWindow`. Without a window ``total_epochs``
        is this call's ``num_epochs``.
        """
        total = kw.get("total_epochs", num_epochs)
        out: dict[str, Any] = dict(
            super().prepare_step_kw(
                epoch_idx=epoch_idx,
                num_epochs=num_epochs,
                epoch_key=epoch_key,
                **kw,
            )
        )
        lambda_p_min, lambda_p_max = self.lambda_p_range
        frac = _schedule_fraction(epoch_idx, total)
        out["lambda_p"] = lambda_p_min + (lambda_p_max - lambda_p_min) * frac

        if self.membership is not None:
            start, stop = self.membership.sigma_ceiling
            out["sigma_ceil"] = sigma_ceiling(epoch_idx, total, start=start, stop=stop)
            out["rampup"] = membership_rampup(
                epoch_idx, total, warmup_frac=self.membership.warmup_frac
            )

        if self.coupling_warmup_frac is not None:
            out["coupling_rampup"] = membership_rampup(
                epoch_idx, total, warmup_frac=self.coupling_warmup_frac
            )

        return out


def _resolve_position_errors(
    position_errors: Float[Array, "N D"] | None,
    all_ws: Float[Array, "N TwoF"],
    mask: Bool[Array, " N"],
    /,
    *,
    mixture: bool,
) -> Float[Array, "N D"]:
    """Position errors as the joint loss wants them.

    No errors is zero error in the mixture likelihood, and unit precision in the
    weighted residual. Given errors, the weighted residual is rescaled to the
    masked mean precision 1, so it only reweights and the loss scale holds.
    """
    if position_errors is None:
        fill = jnp.zeros if mixture else jnp.ones
        return fill((all_ws.shape[0], all_ws.shape[1] // 2), dtype=all_ws.dtype)
    position_errors = jnp.asarray(position_errors).astype(all_ws.dtype)
    if mixture:
        return position_errors
    mean_prec = masked_mean(jnp.mean(1.0 / jnp.square(position_errors), axis=1), mask)
    return position_errors * jnp.sqrt(jnp.where(mean_prec > 0, mean_prec, 1.0))


def _decoder_loss_with_velocity_errors(
    model: PathAutoencoder,
    ws: Float[Array, " B TwoF"],
    weights: Float[Array, " B"],
    position_errors: Float[Array, " B D"],
    velocity_errors: Float[Array, " B D"],
    mask: Bool[Array, " B"],
    /,
    **kw: Any,
) -> FSz0:
    """`compute_decoder_loss` for a batch that carries velocity errors.

    The trainer hands each batch's arrays to the loss positionally, so the
    velocity errors travel with the batch and this puts them back by keyword.
    """
    return compute_decoder_loss(
        model, ws, weights, position_errors, mask, velocity_errors=velocity_errors, **kw
    )


def train_ordering_and_track_net(
    model: PathAutoencoder,
    all_ws: Float[Array, "N TwoF"],
    /,
    mask: Bool[Array, " N"],
    config: EncoderDecoderTrainingConfig,
    *,
    weights: Float[Array, " N"] | None = None,
    position_errors: Float[Array, "N D"] | None = None,
    velocity_errors: Float[Array, "N D"] | None = None,
    key: PRNGKeyArray,
) -> tuple[PathAutoencoder, optax.OptState, Float[Array, " {config.n_epochs}"]]:
    r"""Train encoder and decoder jointly: Phase 3 of autoencoder training.

    This phase trains the decoder to reconstruct spatial positions from $\gamma$
    values while aligning with velocity directions. It updates the encoder too,
    unless ``config.freeze_encoder`` is ``True``, or is ``None`` with
    ``config.membership`` set.

    The training uses lax.scan for efficient batching and supports:
    - Linear ramping of lambda_p from min to max over epochs
    - Optional KDE-based importance weighting
    - Membership probability filtering via member_threshold
    - Optional encoder freezing

    Parameters
    ----------
    model : PathAutoencoder
        The autoencoder model to train (encoder should already be trained).
    all_ws : Array, shape (N, 2*n_dims)
        All phase-space coordinates (positions + velocities).
    mask : Array, shape (N,)
        Binary mask where True = use for training (track members).
    config : EncoderDecoderTrainingConfig
        Phase 3 configuration: epochs, batch size, loss weights, etc. Build it
        from the full config with `TrainingConfig.autoencoder_config`.
    weights : Array, shape (N,), optional
        Per-tracer weights, e.g. the density at each pixel of a density field.
        Multiplied into each tracer's loss term, on top of any
        ``config.weight_by_density`` weights, and the product is rescaled to
        the masked mean those weights have alone (1 without them), so adding
        per-tracer weights never changes the loss scale. With
        ``config.membership`` they scale each tracer's mixture terms but not
        its responsibility. ``None`` (default) weighs tracers equally.
    position_errors : Array, shape (N, D), optional
        1-sigma position errors per axis, in the normalised frame. With
        ``config.membership`` they join the width in the mixture likelihood, so
        the fitted width is the intrinsic one. Without it they weight the
        position residual by inverse variance, rescaled to the masked mean
        precision 1 so the loss scale holds: a relative weighting, not a
        likelihood. ``None`` (default) means no measurement error.
    velocity_errors : Array, shape (N, D), optional
        1-sigma velocity errors per axis, in the normalised frame, for a
        phase-space decoder only. ``config.lambda_v`` stands for an intrinsic
        velocity width $\sigma_v^2 = 1 / (2 \lambda_v)$ and the errors add to it
        in quadrature, so each squared velocity residual is divided by
        $1 + 2 \lambda_v e^2$: zero error changes nothing and a poorly measured
        velocity weighs less, with or without ``config.membership``. ``None``
        (default) means no measurement error.
    key : PRNGKeyArray
        Random key for shuffling and batching.

    Raises
    ------
    ValueError
        If ``velocity_errors`` is given for a decoder that has no velocity.

    Returns
    -------
    model : PathAutoencoder
        Trained autoencoder with updated decoder (and encoder if not frozen).
    opt_state : optax.OptState
        Final optimizer state.
    losses : Array, shape (n_epochs,)
        Training loss per epoch.

    """
    # The key is split either way, so seeded runs draw the same data as before.
    key, subkey = jr.split(key)
    # Mixture-model membership is opt-in. When enabled the model must carry a
    # `WidthNet`, and the background density is fixed once, from the field.
    membership = config.membership
    log_bg_density = jnp.zeros((), dtype=all_ws.dtype)
    if membership is not None:
        if model.width is None:
            key, wkey = jr.split(key)
            model = eqx.tree_at(
                lambda m: m.width,
                model,
                membership.make_width_net(key=wkey),
                is_leaf=lambda x: x is None,
            )
        log_bg_density = _log_bg_density(membership, all_ws)
    trainer, data, padded_mask, normalizer = _joint_problem(
        model,
        model.encoder,
        all_ws,
        mask,
        config,
        weights=weights,
        position_errors=position_errors,
        velocity_errors=velocity_errors,
        log_bg_density=log_bg_density,
        density_key=subkey,
    )
    model = eqx.tree_at(lambda m: m.normalizer, model, None)
    model, opt_state, epoch_losses = trainer.fit(
        model, data, padded_mask, config, key=key
    )
    model = eqx.tree_at(
        lambda m: m.normalizer, model, normalizer, is_leaf=lambda x: x is None
    )

    if membership is not None:
        # Keep the width training ended with: above the ceiling the width net gets
        # no gradient, so its raw output can be wider than any width the fit
        # used, and `posterior_membership` must not see that.
        model = _with_final_sigma_max(
            model, membership, config.n_epochs, config.n_epochs
        )

    return model, opt_state, epoch_losses


def _log_bg_density(membership: MixtureMembershipConfig, all_ws: Array, /) -> FSz0:
    """Return the log membership background, as a 0-d array in the data's dtype."""
    D = all_ws.shape[1] // 2
    density = membership.resolve_background_density(all_ws[:, :D])
    return jnp.log(jnp.asarray(density, dtype=all_ws.dtype))


def _joint_filter_spec(
    model: PathAutoencoder,
    membership: MixtureMembershipConfig | None,
    freeze: bool | None,  # noqa: FBT001
    /,
) -> PyTree:
    """Which leaves of the (normalizer-free) model the joint phase trains.

    ``freeze=None`` freezes the encoder exactly when ``membership`` is set. The
    width's ``sigma_max`` is never trained: it is a cap that the loss ignores
    (training passes the ceiling instead), and an infinite one would turn the
    optimizer's weight decay into NaN.
    """
    if freeze is None:
        freeze = membership is not None
    spec = jtu.map(eqx.is_array, model)
    if freeze:
        # True for arrays, but one False in place of each frozen subtree (a
        # prefix tree), so that those receive no gradient updates in this phase.
        # With membership, gamma comes from the trunk and gamma head, which stay
        # frozen. The membership head keeps training on the frozen features, so
        # the prior can still learn from the residual which samples to reject.
        spec = eqx.tree_at(
            lambda m: (
                (m.encoder,)
                if membership is None
                else (m.encoder.mlp, m.encoder.gamma_head)
            ),
            spec,
            replace_fn=lambda _: False,
        )
    if model.width is not None and model.width.sigma_max is not None:
        spec = eqx.tree_at(
            lambda m: m.width.sigma_max, spec, replace_fn=lambda _: False
        )
    return spec


def _joint_problem(
    model: PathAutoencoder,
    encoder: OrderingNet,
    all_ws: Float[Array, "N TwoF"],
    mask: Bool[Array, " N"],
    config: EncoderDecoderTrainingConfig,
    /,
    *,
    weights: Float[Array, " N"] | None,
    position_errors: Float[Array, "N D"] | None,
    velocity_errors: Float[Array, "N D"] | None,
    log_bg_density: FSz0,
    density_key: PRNGKeyArray,
) -> tuple[
    "PathAutoencoderTrainer",
    tuple[Array, ...],
    Bool[Array, " M"],
    AbstractNormalizer,
]:
    """Build the joint phase: trainer, padded epoch data and mask, normalizer.

    A pure function of the data and ``encoder``, the encoder the phase starts
    from (it only sets the optional density weights), so each piece of a
    training run in pieces rebuilds the same problem. ``model`` supplies the
    structure and the normalizer; the caller strips the normalizer before the
    loop and puts the returned one back after it.
    """
    # Uniform weights unless inverse-density weighting is requested.
    if config.weight_by_density:
        kde_kw = config.weight_by_density
        kde_kw = kde_kw if isinstance(kde_kw, Mapping) else {}
        # User-supplied KDE options (e.g. ``bandwidth``), checked by compute_weights.
        density_w = compute_weights(encoder, all_ws, key=density_key, **kde_kw)  # type: ignore[arg-type]
    else:
        density_w = jnp.ones(all_ws.shape[0], dtype=all_ws.dtype)
    if weights is None:
        weights = density_w
    else:
        w = check_weights(weights, all_ws.shape[0], all_ws.dtype)
        combined = density_w * w
        # Rescale *after* combining, to the masked mean the density weights
        # have alone: correlated weights must not shift the loss scale.
        c_mean = masked_mean(combined, mask)
        weights = combined * (
            masked_mean(density_w, mask) / jnp.where(c_mean > 0, c_mean, 1.0)
        )

    membership = config.membership
    position_errors = _resolve_position_errors(
        position_errors, all_ws, mask, mixture=membership is not None
    )
    if velocity_errors is not None:
        if not isinstance(model.decoder, AbstractPhaseSpaceTrackNet):
            msg = (
                "velocity_errors need a phase-space decoder "
                "(`PhaseSpaceTrackNet`): the decoder must predict a velocity."
            )
            raise ValueError(msg)
        velocity_errors = jnp.asarray(velocity_errors).astype(all_ws.dtype)

    # A phase-space decoder also fits velocities and, with a coupling, measures
    # angles in physical directions. Those need the normalizer's scales, read
    # here because the normalizer is removed from the model for the loop. q-only
    # decoders get none of these keywords, so their training step is unchanged.
    step_kw, trainer_kw = _phase_space_train_kw(
        model.decoder, model.normalizer, all_ws.shape[1] // 2, config.lambda_v
    )

    # The normalizer is held out of the jitted training loop, where its
    # statistics would be extra arrays to train or to hash. Training
    # works on normalized data, and the loss needs only the `frame` of arrays
    # built from the normalizer; the normalizer itself is put back afterwards.
    normalizer = model.normalizer
    frame = _PhysicalFrame.from_normalizer(normalizer)
    bare = eqx.tree_at(lambda m: m.normalizer, model, None)
    filter_spec = _joint_filter_spec(bare, membership, config.freeze_encoder)

    # Preserve the original ``pad_value=1``; see `_pad_to_multiple`.
    padded_mask, padded_data = _pad_to_multiple(
        mask,
        all_ws,
        weights,
        position_errors,
        *(() if velocity_errors is None else (velocity_errors,)),
        batch_size=config.batch_size,
        pad_value=1,
    )

    trainer = PathAutoencoderTrainer(
        make_step=eqx.Partial(
            eqx_step,
            loss_fn=(
                compute_decoder_loss
                if velocity_errors is None
                else _decoder_loss_with_velocity_errors
            ),
            optimizer=config.optimizer,
            lambda_q=config.lambda_q,
            member_threshold=config.member_threshold,
            membership=membership,
            log_bg_density=log_bg_density,
            frame=frame,
            **step_kw,
        ),
        loss_agg_fn=masked_mean,
        filter_spec=filter_spec,
        lambda_p_range=config.lambda_p,
        membership=membership,
        **trainer_kw,
    )
    return trainer, padded_data, padded_mask, normalizer


@eqx.filter_jit
def _encode_all(
    encoder: OrderingNet, ws: Float[Array, "N TwoF"], key: PRNGKeyArray, /
) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
    """Run the encoder on every row of `ws`, compiled once per shape."""
    return jax.vmap(encoder, in_axes=(0, None))(ws, key)


def _with_final_sigma_max(
    model: PathAutoencoder,
    membership: MixtureMembershipConfig,
    done: int | Int[Array, ""],
    planned: int | Int[Array, ""],
    /,
) -> PathAutoencoder:
    """Set the width's ``sigma_max`` to the last `sigma_ceiling` the fit used.

    That is the width a fit that has run ``done`` epochs of a ``planned`` schedule
    ended with. Both may be traced.
    """
    start, stop = membership.sigma_ceiling
    last = jnp.maximum(jnp.asarray(done) - 1, 0)
    width = cast("WidthNet", model.width)
    ceiling = sigma_ceiling(last, planned, start=start, stop=stop)
    # The ends are exact: `start` for one epoch or none, and for a plan of one epoch
    # or none (the schedule never leaves `start`); `stop` once a longer plan is done.
    ceiling = jnp.where(
        (jnp.asarray(done) <= 1) | (jnp.asarray(planned) <= 1),
        start,
        jnp.where(jnp.asarray(done) >= planned, stop, ceiling),
    )
    # Keep the width's own float type (the ceiling is float64 under x64).
    ceiling = ceiling.astype(width.mlp.layers[-1].weight.dtype)
    width = eqx.tree_at(
        lambda w: w.sigma_max, width, ceiling, is_leaf=lambda x: x is None
    )
    return eqx.tree_at(lambda m: m.width, model, width)


def _decoder_targets(
    encoder: OrderingNet,
    all_ws: Float[Array, "N TwoF"],
    ordering_indices: Int[Array, " N"],
    weights: Float[Array, " N"] | None,
    /,
    *,
    member_threshold: float,
    is_phase_space: bool,
    encode_key: PRNGKeyArray,
    mean_key: PRNGKeyArray,
) -> tuple[
    Float[Array, " N"],
    Float[Array, "N D"],
    Float[Array, "N D"] | None,
    Bool[Array, " N"],
]:
    """Build the decoder phase's targets from the encoder the first phase ended with.

    Returns ``(gamma_ord, mean_qs, mean_ps, decoder_mask)``: the ordering's own
    gamma of each tracer, the running-mean positions (and velocities, for a
    phase-space decoder) the decoder fits there, and the tracers that train it.
    The encoder is not trained in the decoder phase, so every piece of it gets the
    same targets.
    """
    # Use the trained encoder to compute membership for all samples.
    # TODO: add an optional exclusion for the progenitor
    _, prob = _encode_all(encoder, all_ws, encode_key)
    is_member = prob > member_threshold

    # Denoise the decoder target over the ORDERING coordinate, not the (locally
    # noisy) encoder gamma. The encoder gamma is globally monotone but jittery
    # at the running-mean window scale, so a window in encoder-gamma averages
    # spatially-scattered points and blurs the target off the track. The
    # ordering gamma (rank along the walk) is exact, so its running mean is a
    # clean centerline. The decoder is therefore trained in the ordering's own
    # gamma; at inference the encoder maps points into (approximately) that same
    # coordinate.
    gmin, gmax = encoder.gamma_range
    visited = ordering_indices >= 0
    n_vis = jnp.sum(visited)
    n_obs = ordering_indices.shape[0]
    # Visited tracers go to the front, in visit order; the tail is padding that
    # `in_order` hides. Nothing is boolean-indexed, so shapes are static and this
    # is the same code eager or traced (as in `train_ordering_net`).
    front = jnp.argsort(~visited, stable=True)
    sel = ordering_indices[front]  # point indices in visit order; -1 on padding
    in_order = jnp.arange(n_obs) < n_vis
    gamma_ord = jnp.full(ordering_indices.shape, gmin, dtype=prob.dtype)
    if weights is None:
        # == linspace(gmin, gmax, n_vis) on the visited rows, clamped on padding.
        frac = jnp.minimum(
            jnp.arange(n_obs, dtype=prob.dtype) / jnp.maximum(n_vis - 1, 1), 1.0
        )
        gamma_seq = gmin + (gmax - gmin) * frac
    else:
        # In the data's dtype, so float64 weights don't upcast float32 training.
        weights = check_weights(weights, all_ws.shape[0], all_ws.dtype)
        w_seq = jnp.where(in_order, weights[sel], 0.0)
        gamma_seq = _cumulative_weight_gamma(w_seq, (gmin, gmax), n_vis)
    # Padding rows are sent out of range and dropped.
    gamma_ord = gamma_ord.at[jnp.where(in_order, sel, n_obs)].set(
        gamma_seq.astype(prob.dtype), mode="drop"
    )
    # Only ordered members train the decoder; unvisited tracers are gaps to fill.
    # `visited` is per ordering slot and `is_member` per tracer, so the tracers the
    # slots name are scattered into a per-tracer mask; ANDing the two would agree
    # only on a full ordering.
    is_ordered = _visited_mask(ordering_indices)
    decoder_mask = is_member & is_ordered

    D = all_ws.shape[1] // 2
    all_qs = all_ws[:, :D]
    mean_fn = RunningMeanDecoder(
        window_size=0.05,
        gamma_train=gamma_ord,
        positions_train=all_qs,
        member_train=decoder_mask,
        weights_train=weights,
        velocities_train=all_ws[:, D:] if is_phase_space else None,
    )
    mean_ps = None
    if is_phase_space:
        # One pass gives both running means (each pass is O(N^2)).
        mean_qs, mean_ps = jax.vmap(mean_fn.phase_space, (0, None))(gamma_ord, mean_key)
        mean_ps = jnp.where(decoder_mask[:, None], mean_ps, 0.0)
    else:
        mean_qs = jax.vmap(mean_fn, (0, None))(gamma_ord, mean_key)
    # Masked-out points can have empty windows (NaN targets). They don't enter
    # the loss, but NaN * 0 is still NaN, so zero them explicitly.
    mean_qs = jnp.where(decoder_mask[:, None], mean_qs, 0.0)
    return gamma_ord, mean_qs, mean_ps, decoder_mask


# ===================================================================


@plum.dispatch
def train_autoencoder(
    model: PathAutoencoder,
    all_ws: Float[Array, " N TwoF"],
    ordering_indices: Int[Array, " N"],
    /,
    *,
    config: TrainingConfig | None = None,
    chord: Float[Array, " N"] | None = None,
    weights: Float[Array, " N"] | None = None,
    position_errors: Float[Array, "N D"] | None = None,
    velocity_errors: Float[Array, "N D"] | None = None,
    key: PRNGKeyArray,
) -> tuple[AutoencoderResult, dict[str, PyTree], Float[Array, " {config.n_epochs}"]]:
    r"""Train the PathAutoencoder in three phases.

    This function orchestrates the complete three-phase training procedure:

    **Phase 1 (OrderingNet/Encoder)**: Trains the encoder to predict $\gamma$
    (ordering parameter) and $p$ (membership probability) from phase-space
    coordinates. Uses the ordering from the walk algorithm as supervision.

    **Phase 2 (TrackNet/Decoder)**: Trains the decoder, with the encoder
    frozen, to reproduce a running mean of member positions as a function of
    $\gamma$. Uses the trained encoder to filter track members based on the
    membership probability threshold.

    **Phase 3 (joint)**: Trains encoder and decoder together on spatial
    reconstruction plus velocity alignment, with the velocity weight ramped
    over ``config.lambda_p``. Skipped when ``config.n_epochs_both == 0``.

    Each phase optimizes a different objective, so the concatenated ``losses``
    are not comparable across phase boundaries. The returned model holds the
    weights from the final epoch of the last phase that ran; no best-epoch
    checkpoint is kept.

    Parameters
    ----------
    model : PathAutoencoder
        Untrained or partially trained autoencoder model.
    all_ws : Array, shape (N, 2*n_dims)
        All phase-space coordinates (positions + velocities).
    ordering_indices : Int[Array, " N"]
        Ordering indices from walk algorithm: one entry per ordering slot, holding
        the index of the tracer visited there (valid indices are >= 0). Unused
        slots, which come last, are -1; they are not tracers.
    chord : Array or Quantity, shape (N,) | None, keyword-only
        The orderer's arc-length parameter (``OrderingResult.chord``), passed
        through to the encoder's arclength target. The ``OrderingResult``
        overload supplies this automatically.
    weights : Array, shape (N,) | None, keyword-only
        Per-tracer weights, in input order, e.g. the density at each pixel of
        a density field; the ``OrderingResult`` overload takes them from the
        result's ``weights``. All three phases use them: the encoder's
        $\gamma$ targets spread tracers by cumulative weight and its loss is
        weighted (see `train_ordering_net`), the decoder is trained on a
        weighted running mean with a weighted loss, and the joint loss is
        weighted. A tracer of weight 2 then counts like two coincident tracers
        of weight 1. ``None`` (default) weighs every tracer equally.
    position_errors : Array, shape (N, D) | None, keyword-only
        1-sigma measurement error of each tracer's position, per axis, in the
        same normalised frame as ``all_ws`` (see
        `StandardScalerNormalizer.transform_position_errors`); the ``OrderingResult``
        overload takes a dict in the data's own units. Only the joint phase
        uses them, and the ordering ignores them. With
        ``config.membership`` they join the foreground width in the mixture
        likelihood, so the fitted width is the intrinsic one. Without it they
        weight the position residual by inverse variance, as a relative
        weighting and not a likelihood. ``None`` (default) means no
        measurement error.
    velocity_errors : Array, shape (N, D) | None, keyword-only
        1-sigma measurement error of each tracer's velocity, per axis, in the
        same normalised frame as ``all_ws`` (see
        `StandardScalerNormalizer.transform_velocity_errors`); the ``OrderingResult``
        overload takes a dict in the data's own units. Needs a phase-space
        decoder (`PhaseSpaceTrackNet`), and only the joint phase uses them.
        ``lambda_v`` stands for an intrinsic velocity width
        $\sigma_v^2 = 1 / (2 \lambda_v)$ and the errors add to it in quadrature,
        so a tracer with a poorly measured velocity weighs less and zero error
        changes nothing. ``None`` (default) means no measurement error.
    config : TrainingConfig | None, optional
        Complete training configuration for all three phases.
        If `None` (default), uses default configuration.
    key : PRNGKeyArray
        Random key for training. The step (shuffle) key of phase ``p`` and
        epoch ``e`` is ``fold_in(fold_in(key, p), e)``; the other keys (each
        phase's optimizer carry, the encode and running-mean keys, the density
        key, the width-net key) are derived from ``key`` by ``fold_in`` and
        ``split``.

    Returns
    -------
    result : AutoencoderResult
        Result containing the fully trained autoencoder and ordering data. Its
        ``indices`` hold the members by increasing gamma, padded with ``-1`` to
        one entry per tracer.
    opt_states : dict[str, optax.OptState]
        Dictionary with 'encoder', 'decoder' and 'both' optimizer states.
    losses : Array, shape (n_epochs_encoder + n_epochs_decoder + n_epochs_both,)
        Per-epoch training losses of the three phases, concatenated in order.

    """
    # Build default config if none provided
    if config is None:
        config = TrainingConfig()
    if position_errors is not None:
        position_errors = _check_error_array(
            position_errors, (all_ws.shape[0], all_ws.shape[1] // 2)
        )
    if velocity_errors is not None:
        velocity_errors = _check_error_array(
            velocity_errors,
            (all_ws.shape[0], all_ws.shape[1] // 2),
            "velocity_errors",
        )

    # The phases are `run_phase`'s: a state that runs each to its plan in turn.
    # Imported here: `train_state` builds on this module.
    from .train_state import (  # noqa: PLC0415
        _PHASES,
        _joint_opt,
        init_train_state,
        run_phase,
    )

    plan = config.plan
    state = init_train_state(model, all_ws, config=config, key=key)
    losses_by_phase = []
    for phase, n in zip(_PHASES, plan.counts, strict=True):
        state, phase_losses = run_phase(
            state,
            all_ws,
            ordering_indices,
            config=config,
            phase=phase,
            num_epochs=n,
            chord=chord,
            weights=weights,
            position_errors=position_errors,
            velocity_errors=velocity_errors,
        )
        losses_by_phase.append(phase_losses)
    if plan.joint == 0:
        # No joint epoch ran, so its optimizer state is the one of the trained model.
        state = eqx.tree_at(
            lambda s: s.opt, state, (*state.opt[:2], _joint_opt(state, config))
        )
    model = state.model

    # ===========================================
    # Return

    opt_states = dict(zip(("encoder", "decoder", "both"), state.opt, strict=True))
    losses = jnp.concat(losses_by_phase)

    positions, velocities = model.normalizer.inverse_transform(
        *jnp.split(all_ws, 2, axis=1)
    )
    result = _encode_to_result(
        model,
        positions,
        velocities,
        prob_threshold=config.member_threshold,
        gamma_range=model.gamma_range,
        weights=weights,
        track_ends=config.track_ends,
    )

    return result, opt_states, losses


@plum.dispatch
def train_autoencoder(
    model: AbstractAutoencoder,
    walk_results: OrderingResult,
    /,
    *,
    config: TrainingConfig | None = None,
    weights: Float[Array, " N"] | None = None,
    position_errors: VectorComponents | None = None,
    velocity_errors: VectorComponents | None = None,
    key: PRNGKeyArray,
) -> tuple[AutoencoderResult, dict[str, PyTree], Float[Array, " {config.n_epochs}"]]:
    # ``weights``, ``position_errors`` and ``velocity_errors`` override the
    # result's own; see the array overloads. The errors are dicts with the
    # positions' (velocities') keys, in their units.
    if weights is None:
        weights = walk_results.weights
    if position_errors is None:
        position_errors = walk_results.position_errors
    if velocity_errors is None:
        velocity_errors = walk_results.velocity_errors
    # Transform walk results using the model's normalizer
    qs, ps = model.normalizer.transform(walk_results.positions, walk_results.velocities)
    ws = jnp.concat([qs, ps], axis=1)

    # Omit unset, so models without error support (external decoders) still work.
    kw: dict[str, Array] = {}
    if position_errors is not None:
        check_position_errors(position_errors, walk_results.positions)
        kw["position_errors"] = model.normalizer.transform_position_errors(
            position_errors
        )
    if velocity_errors is not None:
        check_velocity_errors(velocity_errors, walk_results.velocities)
        kw["velocity_errors"] = model.normalizer.transform_velocity_errors(
            velocity_errors
        )

    # Train the model
    result, opt_states, losses = train_autoencoder(
        model,
        ws,
        walk_results.indices,
        config=config,
        chord=walk_results.chord,
        weights=weights,
        key=key,
        **kw,
    )

    return result, opt_states, losses
