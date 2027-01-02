r"""Interpolation Network for interpolating skipped tracers."""

__all__: tuple[str, ...] = (
    "AbstractTrackNet",
    "TrackNet",
    "FourierTrackNet",
)

import abc
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Bool, Float, PRNGKeyArray, Real

from jaxmore.nn import masked_mean

from .order_net import _mean_one
from .trainer import EqxScanTrainer, PhaseConfig, eqx_step
from phasecurvefit._src._repr import ReprMixin
from phasecurvefit._src.checks import check_weights, fill_absent
from phasecurvefit._src.custom_types import FLikeSz0, FSz0, RSz0, RSzN

if TYPE_CHECKING:
    from collections.abc import Callable

    from .phase_space_track_net import AbstractPhaseSpaceTrackNet


class AbstractTrackNet(ReprMixin, eqx.Module):
    r"""Interface for a trainable decoder mapping $\gamma \to$ position.

    A track net is the second half of the autoencoder: it reconstructs the
    spatial track position from the scalar ordering parameter $\gamma$.

    Subclasses must:

    - expose ``out_size`` (the number of spatial dimensions), and
    - implement ``__call__(gamma, /, key=None) -> position`` of shape
      ``(out_size,)``, **differentiable in** ``gamma`` (Phase-2 training takes a
      ``jvp`` of the decoder w.r.t. $\gamma$ for the velocity/tangent loss).

    Concrete variants (all interchangeable via ``PathAutoencoder.make(decoder=...)``):

    - :class:`TrackNet` — a plain MLP on $\gamma$ (default).
    - :class:`FourierTrackNet` — Fourier features on $\gamma$, for sharp /
      self-intersecting tracks a plain MLP over-smooths.
    """

    out_size: eqx.AbstractVar[int]

    @abc.abstractmethod
    def __call__(
        self, gamma: RSz0, /, key: PRNGKeyArray | None = None
    ) -> Float[Array, " {self.out_size}"]:
        """Reconstruct the position at ordering parameter ``gamma``."""
        ...


@runtime_checkable
class DecoderFactory(Protocol):
    """A callable that builds a track net from a key, passed by name."""

    def __call__(self, *, key: PRNGKeyArray) -> AbstractTrackNet: ...


# What the ``decoder`` argument of the trainer and the pipeline accepts.
Decoder = AbstractTrackNet | DecoderFactory | None


class TrackNet(AbstractTrackNet):
    r"""Param-Net (decoder): maps $\gamma \to$ position (x, y, z).

    This network reconstructs the track position from the ordering
    parameter $\gamma$. It serves as the second half of the autoencoder.

    The architecture follows Appendix B.1 of Nibauer et al. (2022).

    Uses scan-over-layers for improved compilation speed. See:
    https://docs.kidger.site/equinox/tricks/#improve-compilation-speed-with-scan-over-layers

    Parameters
    ----------
    key : PRNGKeyArray
        JAX random key for initialization.
    out_size : int
        Number of spatial dimensions (2 for 2D, 3 for 3D) for the track
        speed.
    hidden_size : int, optional
        Size of hidden layers. Default: 100.
    n_hidden : int, optional
        Number of hidden layers. Default: 3.

    """

    mlp: eqx.nn.MLP

    out_size: int = eqx.field(static=True)
    width_size: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)

    def __init__(
        self,
        out_size: int = 3,
        width_size: int = 100,
        depth: int = 3,
        *,
        key: PRNGKeyArray,
    ) -> None:
        # Store static information
        self.out_size = out_size
        self.width_size = width_size
        self.depth = depth

        self.mlp = eqx.nn.MLP(
            in_size="scalar",
            out_size=out_size,
            width_size=width_size,
            depth=depth,
            activation=jax.nn.tanh,
            scan=True,
            key=key,
        )

    @eqx.filter_jit
    def __call__(
        self, gamma: RSz0, /, key: PRNGKeyArray | None = None
    ) -> Float[Array, " {self.out_size}"]:
        """Forward pass through Param-Net.

        Parameters
        ----------
        gamma : RSz0
            Ordering parameter in [0, 1], shape (...).
        key : PRNGKeyArray | None
            Optional key.

        Returns
        -------
        position : Array
            Reconstructed position of shape (..., out_size).

        """
        return self.mlp(gamma, key=key)


class FourierTrackNet(AbstractTrackNet):
    r"""Decoder with Fourier features on $\gamma$ before the MLP.

    Maps $\gamma$ to ``[gamma, sin(pi k gamma), cos(pi k gamma)]`` for
    ``k = 1 .. n_frequencies`` and feeds those ``1 + 2*n_frequencies`` features
    to an MLP. The Fourier features give the network the high-frequency capacity
    to represent sharp or self-intersecting tracks (e.g. multi-petal curves)
    that a plain :class:`TrackNet` tends to over-smooth. ``sin/cos(pi k gamma)``
    complete one period over a unit-width $\gamma$-range, so ``n_frequencies``
    controls how sharp a curve the decoder can render.

    Parameters
    ----------
    out_size : int
        Number of spatial dimensions.
    n_frequencies : int
        Number of Fourier modes ``k``. Higher captures sharper structure.
    width_size, depth : int
        MLP hidden-layer size and number of hidden layers.
    key : PRNGKeyArray
        JAX random key for initialization.

    Examples
    --------
    Create a Fourier decoder for 2D tracks:

    >>> import jax.random as jr
    >>> import jax.numpy as jnp
    >>> import phasecurvefit as pcf

    >>> # Create a decoder mapping gamma to 2D positions
    >>> decoder = pcf.nn.FourierTrackNet(
    ...     out_size=2, n_frequencies=8, width_size=128, depth=3, key=jr.key(0)
    ... )
    >>> decoder.out_size
    2

    Decode a single position from the ordering parameter:

    >>> # Evaluate decoder at gamma=0.5 (middle of track)
    >>> gamma_val = jnp.array(0.5)
    >>> position = decoder(gamma_val)
    >>> position.shape
    (2,)

    The Fourier embedding converts ``gamma`` to higher-dimensional features
    before the MLP, allowing sharp / multi-petal structure:

    >>> # Inspect the Fourier features
    >>> features = decoder.features(jnp.array(0.3))
    >>> features.shape  # (1 + 2 * 8,)
    (17,)

    Compute the tangent vector (velocity) for the tangent/momentum loss:

    >>> import jax
    >>> gamma = jnp.array(0.5)
    >>> position, tangent = jax.jvp(decoder, (gamma,), (jnp.array(1.0),))
    >>> tangent.shape  # Tangent vector in position space
    (2,)

    Use with ``PathAutoencoder.make()`` to build a complete autoencoder
    with Fourier decoding instead of the default plain MLP:

    >>> positions = {"x": jnp.linspace(0, 1, 20), "y": jnp.linspace(0, 1, 20)}
    >>> velocities = {"x": jnp.ones(20), "y": jnp.ones(20)}
    >>> normalizer = pcf.nn.StandardScalerNormalizer(positions, velocities)

    >>> # Create decoder with specific parameters for sharp tracks
    >>> decoder_sharp = pcf.nn.FourierTrackNet(
    ...     out_size=2, n_frequencies=16, width_size=256, depth=4, key=jr.key(1)
    ... )
    >>> autoencoder = pcf.nn.PathAutoencoder.make(
    ...     normalizer, gamma_range=(0.0, 1.0), decoder=decoder_sharp, key=jr.key(2)
    ... )
    >>> isinstance(autoencoder.decoder, pcf.nn.FourierTrackNet)
    True

    """

    mlp: eqx.nn.MLP

    out_size: int = eqx.field(static=True)
    n_frequencies: int = eqx.field(static=True)
    width_size: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)

    def __init__(
        self,
        out_size: int = 3,
        n_frequencies: int = 8,
        width_size: int = 128,
        depth: int = 3,
        *,
        key: PRNGKeyArray,
    ) -> None:
        self.out_size = out_size
        self.n_frequencies = n_frequencies
        self.width_size = width_size
        self.depth = depth
        self.mlp = eqx.nn.MLP(
            in_size=1 + 2 * n_frequencies,
            out_size=out_size,
            width_size=width_size,
            depth=depth,
            activation=jax.nn.tanh,
            scan=depth > 1,  # scan-over-layers needs >1 hidden layer
            key=key,
        )

    def features(self, gamma: RSz0, /) -> Float[Array, " {1 + 2 * self.n_frequencies}"]:
        """Fourier-feature embedding of the scalar ordering parameter."""
        gamma = jnp.asarray(gamma)
        ks = jnp.arange(1, self.n_frequencies + 1, dtype=gamma.dtype)
        ang = jnp.pi * ks * gamma
        return jnp.concat([jnp.atleast_1d(gamma), jnp.sin(ang), jnp.cos(ang)])

    @eqx.filter_jit
    def __call__(
        self, gamma: RSz0, /, key: PRNGKeyArray | None = None
    ) -> Float[Array, " {self.out_size}"]:
        """Forward pass: Fourier-embed ``gamma``, then MLP to a position."""
        return self.mlp(self.features(gamma), key=key)


# ===================================================================


@eqx.filter_jit
def decoder_loss(
    qs_meas: Real[Array, "N D"],
    weights: RSzN,
    qs_pred: Real[Array, "N D"],
    t_hat: RSzN,
    p_hat: RSzN,
    mask: Bool[Array, " N"],
    *,
    lambda_q: FLikeSz0 = 100,
    lambda_p: FLikeSz0 = 100,
    position_errors: Real[Array, "N D"] | None = None,
) -> RSz0:
    r"""Loss for Param-Net decoder: position + momentum direction matching.

    Computes the reconstruction loss as defined in Appendix A.3 of Nibauer
    et al. (2022). The decoder reconstructs the track position and
    momentum direction (tangent vectors) from the ordering parameter $gamma$.

    The loss has two components:

    1. **Position MSE**: Squared error between true and predicted phase-space
       coordinates (position + velocity).
    2. **Momentum direction**: Squared error between true and predicted
       momentum direction (tangent vectors T and T_θ).

    The loss is weighted by element-wise weights to handle variable batch
    sizes with padding (only real data contributes).

    Parameters
    ----------
    qs_meas : Array, shape (N, D)
        True coordinate samples for the batch.
    weights : Array, shape (N,)
        Binary or continuous weights for each sample. Real data receives
        weight 1, padded samples receive weight 0.
    qs_pred : Array, shape (N, D)
        Predicted coordinates from Param-Net decoder.
    t_hat : Array, shape (N,)
        True momentum direction unit vectors (tangent vectors) for each sample.
    p_hat : Array, shape (N,)
        Predicted momentum direction unit vectors from Param-Net decoder.
    mask : Array, shape (N,)
        Mask for which values should be used, and which should be ignored.
    lambda_q : float, optional
        Weight for position reconstruction loss. Default: 1.0.
    lambda_p : float, optional
        Weight for momentum direction loss. Default: 100.0.
    position_errors : Array, shape (N, D), optional
        Per-axis position errors. Each axis of the position residual is divided
        by its error, so a poorly measured tracer pulls on the track less. The
        caller rescales them so the mean inverse variance is 1 and the loss
        scale does not change. ``None`` (default) leaves the residual as it is.

    Returns
    -------
    loss : Array, shape ()
        Scalar loss value.

    Notes
    -----
    The mathematical form is:

    $$ \\ell_{\\theta}(\\theta) = \\sum_{n=1}^N w_n \\left[
        \\lambda_q \\|x_n - x_{\\theta}(\\gamma_{\\theta}(x_n, v_n))\\|^2
        + \\lambda_p \\|T_n - T_{\\theta}(\\gamma_{\\theta}(x_n, v_n))\\|^2
    \\right] $$

    where:
    - $w_n$ are the sample weights
    - $x_n$ are true coordinates, $x_{\\theta}$ are predicted
    - $T_n$ are true tangent vectors, $T_{\\theta}$ are predicted
    - $\\lambda_q$ and $\\lambda_p$ control relative importance

    References
    ----------
    Nibauer et al. (2022), Appendix A.3: Decoder loss formulation for
    reconstructing track position and momentum direction.

    """
    # Spatial component
    resid = qs_meas - qs_pred
    if position_errors is not None:
        resid = resid / position_errors
    sq_spatial_dist = jnp.sum(jnp.square(resid), axis=1)
    spatial_l2 = masked_mean(weights * sq_spatial_dist, mask)

    # Velocity alignment. For unit vectors ||t - p||^2 = 2 (1 - cos(theta)), twice
    # the alignment term of `AlignedMomentumDistanceMetric` (d0 + lambda (1 - cos)),
    # so the decoder is pulled along the direction of travel by the same quantity
    # the orderer's metric scores. A zero vector (no direction) contributes
    # ||t||^2 or ||p||^2 rather than a spurious 2.
    sq_tangent_dist = jnp.sum(jnp.square(t_hat - p_hat), axis=1)
    tangent_l2 = masked_mean(weights * sq_tangent_dist, mask)

    # Full loss
    prefactor = 1 / (lambda_q + lambda_p)
    # lambda_* are ArrayLike, so numpy stubs widen the result; it is a JAX Array.
    return prefactor * (lambda_q * spatial_l2 + lambda_p * tangent_l2)  # type: ignore[return-value]


def compute_loss(
    model: TrackNet,
    gamma: Float[Array, " B"],
    qs_mean: Real[Array, " B D"],
    weights: RSzN,
    mask: Bool[Array, " B"],
    *,
    key: PRNGKeyArray | None = None,
) -> FSz0:
    """Compute the loss for a batch of data.

    ``weights`` are per-tracer weights, normalized to mean 1 over the training
    set (all ones for an unweighted fit).
    """
    # Predict positions from model
    qs_pred = jax.vmap(model, (0, None))(gamma, key)

    return decoder_loss(
        qs_meas=qs_mean,
        weights=weights,
        qs_pred=qs_pred,
        t_hat=jnp.zeros_like(qs_pred),  # Not used in current loss
        p_hat=jnp.zeros_like(qs_pred),  # Not used in current loss
        mask=mask,
        lambda_q=1,
        lambda_p=0.1,  # set to small value in loss
    )


def compute_phase_space_loss(
    model: "AbstractPhaseSpaceTrackNet",
    gamma: Float[Array, " B"],
    qs_mean: Real[Array, " B D"],
    ps_mean: Real[Array, " B D"],
    weights: RSzN,
    mask: Bool[Array, " B"],
    *,
    lambda_v: float = 1.0,
    key: PRNGKeyArray | None = None,
) -> FSz0:
    r"""Phase-2 loss of a phase-space decoder: $L_q + \lambda_v L_v$.

    $L_q$ is the position loss of `compute_loss`, which carries that loss's
    $1/(\lambda_q + \lambda_p)$ prefactor (about 0.91), so in this warm-up phase
    the velocity term weighs about 1.1 times ``lambda_v`` against it. $L_v$ is the
    weighted mean squared error between the decoded velocity and ``ps_mean`` in
    normalized units, summed over components and masked like $L_q$.
    """
    qs_pred, ps_pred = jax.vmap(model.phase_space, (0, None))(gamma, key)

    loss_q = decoder_loss(
        qs_meas=qs_mean,
        weights=weights,
        qs_pred=qs_pred,
        t_hat=jnp.zeros_like(qs_pred),  # Not used in current loss
        p_hat=jnp.zeros_like(qs_pred),  # Not used in current loss
        mask=mask,
        lambda_q=1,
        lambda_p=0.1,  # set to small value in loss
    )
    sq_vel = jnp.sum(jnp.square(ps_mean - ps_pred), axis=1)
    loss_v = masked_mean(weights * sq_vel, mask)
    return loss_q + lambda_v * loss_v


@dataclass(kw_only=True)
class TrackTrainingConfig(PhaseConfig):
    """Configuration for training the TrackNet decoder."""

    n_epochs: int = 100
    """Number of epochs for training."""

    lambda_v: float = 1.0
    """Weight of the velocity loss; only used by phase-space decoders."""


def train_track_net(
    model: "TrackNet | AbstractPhaseSpaceTrackNet",
    gamma: Float[Array, " N"],
    qs_mean: Real[Array, " N D"],
    mask: Bool[Array, " N"],
    *,
    config: TrackTrainingConfig | None = None,
    weights: Float[Array, " N"] | None = None,
    ps_mean: Real[Array, " N D"] | None = None,
    key: PRNGKeyArray,
) -> tuple[
    "TrackNet | AbstractPhaseSpaceTrackNet",
    optax.OptState,
    Float[Array, " n_epochs"],
]:
    """Train the TrackNet decoder using the provided data.

    ``weights`` are optional per-tracer weights, in the same order as
    ``gamma``. They are scaled to mean 1 over the masked tracers and weight
    each tracer's term in the loss. ``None`` (default) weighs them equally.

    ``ps_mean`` holds the running-mean velocity targets (normalized). A
    phase-space decoder (`AbstractPhaseSpaceTrackNet`) requires it and
    minimizes ``L_q + config.lambda_v * L_v``; for any other decoder it is
    ignored and the position-only loss runs.

    Notes
    -----
    `mask` is typically sparse here -- only ordered track members train the
    decoder. Because `shuffle_and_batch` sorts usable samples first, the
    ignorable ones cluster into whole batches that contain no usable data at
    all. Those batches are skipped, and (via `masked_mean`) excluded from the
    epoch loss rather than being averaged in as zeros.

    """
    if config is None:
        config = TrackTrainingConfig()
    if weights is not None:
        # A tracer of weight 0 is absent, and its targets may be NaN.
        weights = check_weights(weights, gamma.shape[0], qs_mean.dtype)
        mask = mask & (weights > 0)
        gamma, qs_mean, ps_mean = fill_absent((gamma, qs_mean, ps_mean), weights)
    trainer, data = _track_problem(
        model, gamma, qs_mean, mask, config, weights=weights, ps_mean=ps_mean
    )
    return trainer.fit(model, data, mask, config, key=key)


def _track_problem(
    model: "TrackNet | AbstractPhaseSpaceTrackNet",
    gamma: Float[Array, " N"],
    qs_mean: Real[Array, " N D"],
    mask: Bool[Array, " N"],
    config: TrackTrainingConfig,
    /,
    *,
    weights: Float[Array, " N"] | None,
    ps_mean: Real[Array, " N D"] | None,
) -> tuple[EqxScanTrainer, tuple[Array, ...]]:
    """Build the decoder phase: its trainer and epoch data (the mask is given)."""
    optimizer = config.optimizer

    if weights is None:
        w = jnp.ones_like(gamma)
    else:
        # Mean 1 over the tracers that train, so the loss keeps its scale.
        w = _mean_one(check_weights(weights, gamma.shape[0], qs_mean.dtype), mask)

    # Imported here: phase_space_track_net imports this module.
    from .phase_space_track_net import AbstractPhaseSpaceTrackNet  # noqa: PLC0415

    loss_fn: Callable[..., Array]
    data: tuple[Array, ...]
    if isinstance(model, AbstractPhaseSpaceTrackNet):
        if ps_mean is None:
            msg = "A phase-space decoder needs the velocity targets `ps_mean`."
            raise ValueError(msg)
        loss_fn = eqx.Partial(compute_phase_space_loss, lambda_v=config.lambda_v)
        data = (gamma, qs_mean, ps_mean, w)
    else:
        loss_fn = compute_loss
        data = (gamma, qs_mean, w)

    trainer = EqxScanTrainer(
        make_step=eqx.Partial(eqx_step, loss_fn=loss_fn, optimizer=optimizer),
        loss_agg_fn=masked_mean,
    )
    return trainer, data
