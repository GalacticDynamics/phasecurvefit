"""Simple autoencoder with user-provided decoder function."""

import abc

__all__: tuple[str, ...] = ("AbstractExternalDecoder", "RunningMeanDecoder")

from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from .normalize import AbstractNormalizer
from .order_net import OrderingNet
from phasecurvefit._src._repr import ReprMixin
from phasecurvefit._src.checks import check_weights, fill_absent
from phasecurvefit._src.custom_types import FSz0, RSz0

if TYPE_CHECKING:
    import phasecurvefit  # noqa: ICN001


class AbstractExternalDecoder(ReprMixin, eqx.Module):
    """Abstract base class for external decoders."""

    def __call__(self, gamma: RSz0) -> Float[Array, " D"]:
        """Decode a single gamma value to position.

        Parameters
        ----------
        gamma : Array, shape ()
            Single gamma value to decode.

        Returns
        -------
        position : Array, shape (D,)
            Reconstructed position.

        """
        raise NotImplementedError

    @abc.abstractmethod
    def update(
        self,
        model: "phasecurvefit.nn.EncoderExternalDecoder",
        all_ws: Float[Array, " N TwoF"],
        *,
        weights: Float[Array, " N"] | None = None,
    ) -> "AbstractExternalDecoder":
        """Update decoder parameters.

        This method should return a new instance of the decoder with updated
        parameters based on the provided keyword arguments.

        Parameters
        ----------
        model : EncoderExternalDecoder
            The encoder-external decoder model instance.
        all_ws : Float[Array, " N TwoF"]
            Normalized phase-space coordinates of the training tracers.
        weights : Float[Array, " N"] | None
            Optional per-tracer weights, in the same order as ``all_ws``.

        Returns
        -------
        AbstractExternalDecoder
            A new instance of the decoder with updated parameters.

        """


class RunningMeanDecoder(AbstractExternalDecoder):
    """Running-mean decoder for non-parametric position reconstruction.

    This decoder stores the training data and reconstructs positions
    from gamma values using a windowed running mean.

    Attributes
    ----------
    gamma_train : Array
        Precomputed gamma values for all training samples.
    positions_train : Array
        Training positions (normalized).
    window_size : float
        Window size in gamma-space.
    empty_window : {"nan", "nearest"}
        What to return when no member star lies within ``window_size / 2`` of
        the query gamma. ``"nan"`` (default) returns NaN in every coordinate,
        so plots show a gap and downstream code can detect the missing value.
        ``"nearest"`` returns the mean position of the member star(s) whose
        gamma is closest to the query. If there are no members at all, NaN is
        returned in either mode.
    weights_train : Array | None
        Per-sample weights in the running mean. ``None`` (default) weighs
        every member equally.
    velocities_train : Array | None
        Training velocities (normalized), averaged over the same window as the
        positions by `phase_space`. ``None`` (default) means the decoder has no
        velocity targets; `make` and `update` always set it.

    """

    window_size: float
    gamma_train: Float[Array, " N"] | None = None
    positions_train: Float[Array, " N D"] | None = None
    member_train: Bool[Array, " N"] | None = None
    weights_train: Float[Array, " N"] | None = None
    empty_window: Literal["nan", "nearest"] = eqx.field(default="nan", static=True)
    velocities_train: Float[Array, " N D"] | None = None

    def _window_weights(
        self, gamma: RSz0, /
    ) -> tuple[Float[Array, " N"], Float[Array, " N D"]]:
        """Weights of each training sample in the running mean at ``gamma``.

        Returns the weights (member mask, window, per-sample weights and the
        ``empty_window`` fallback applied) and the training positions.
        """
        (gamma_train, q_train, member_train) = eqx.error_if(
            (self.gamma_train, self.positions_train, self.member_train),
            self.gamma_train is None
            or self.positions_train is None
            or self.member_train is None,
            "Decoder not initialized with training data.",
        )

        # Error if gamma is outside the training data bounds. The bounds carry a
        # few ulps of slack: a gamma at the edge of the range (e.g. the range's
        # own end) can differ from the training value by rounding alone.
        g_lo, g_hi = jnp.min(gamma_train), jnp.max(gamma_train)
        eps = jnp.finfo(gamma_train.dtype).eps  # type: ignore[no-untyped-call]  # untyped in jax
        slack = 16 * eps * jnp.maximum(1.0, jnp.maximum(jnp.abs(g_lo), jnp.abs(g_hi)))
        gamma = eqx.error_if(
            gamma, gamma < g_lo - slack, "gamma is below minimum training gamma value"
        )
        gamma = eqx.error_if(
            gamma, gamma > g_hi + slack, "gamma is above maximum training gamma value"
        )

        # Find samples within the window
        in_window = jnp.abs(gamma_train - gamma) < (self.window_size / 2)

        # Uniform weights for member stars within the window
        weights = (in_window & member_train).astype(q_train.dtype)
        if self.weights_train is not None:
            weights = weights * self.weights_train

        if self.empty_window == "nearest":
            # For an empty window, fall back to the member(s) nearest in gamma.
            dist = jnp.where(member_train, jnp.abs(gamma_train - gamma), jnp.inf)
            nearest = (dist == jnp.min(dist)) & member_train
            weights = jnp.where(
                jnp.any(weights > 0), weights, nearest.astype(q_train.dtype)
            )
        return weights, q_train

    @staticmethod
    def _weighted_mean(
        x: Float[Array, " N D"], weights: Float[Array, " N"], /
    ) -> Float[Array, " D"]:
        """Weighted mean of ``x``; NaN where there is no weight at all."""
        total_weight = jnp.sum(weights)
        weighted = jnp.sum(x * weights[:, None], axis=0)
        safe_total = jnp.where(total_weight > 0, total_weight, 1.0)
        return jnp.where(total_weight > 0, weighted / safe_total, jnp.nan)

    def __call__(self, gamma: RSz0, /, key: PRNGKeyArray | None = None) -> FSz0:
        """Decode a single gamma value to position using running mean.

        Parameters
        ----------
        gamma : Array, shape ()
            Single gamma value to decode.
        key : PRNGKeyArray, optional
            Random key for any stochastic operations (not used here, but
            included for consistency).

        Returns
        -------
        position : Array, shape (D,)
            Reconstructed position (normalized). If no member star lies within
            ``window_size / 2`` of ``gamma``, this is NaN when
            ``empty_window="nan"``, or the mean of the nearest member(s) in
            gamma when ``empty_window="nearest"``.

        """
        del key  # Not used, but included for signature consistency
        weights, q_train = self._window_weights(gamma)
        return self._weighted_mean(q_train, weights)

    def phase_space(
        self, gamma: RSz0, /, key: PRNGKeyArray | None = None
    ) -> tuple[FSz0, FSz0]:
        """Decode a single gamma value to ``(position, velocity)``.

        The window, weights, member mask and ``empty_window`` behaviour are
        those of ``__call__``; the velocity is the same weighted mean applied
        to ``velocities_train``.

        Raises
        ------
        ValueError
            If the decoder has no ``velocities_train``.

        """
        del key  # Not used, but included for signature consistency
        if self.velocities_train is None:
            msg = "Decoder has no velocities_train; build it with velocities."
            raise ValueError(msg)
        weights, q_train = self._window_weights(gamma)
        return (
            self._weighted_mean(q_train, weights),
            self._weighted_mean(self.velocities_train, weights),
        )

    @classmethod
    def make(
        cls,
        encoder: OrderingNet,
        normalizer: AbstractNormalizer,
        positions: Mapping[str, Array] | Float[Array, "N D"],
        velocities: Mapping[str, Array] | Float[Array, "N D"],
        /,
        *,
        key: PRNGKeyArray | None = None,
        window_size: float = 0.05,
        member_threshold: float = 0.5,
        empty_window: Literal["nan", "nearest"] = "nan",
        weights: Float[Array, " N"] | None = None,
    ) -> "RunningMeanDecoder":
        r"""Create a running-mean decoder for non-parametric position reconstruction.

        This classmethod constructs a decoder that reconstructs positions from
        $\gamma$ values using a windowed running mean in $\gamma$-space. For each
        query $\gamma$, the decoder:

        1. Predicts $\gamma$ values for all training samples using the encoder
        2. Finds member samples whose $\gamma$ is within
           [$\gamma$ - window_size/2, $\gamma$ + window_size/2]
        3. Returns the mean position of those samples

        If the window contains no member samples, the result is controlled by
        ``empty_window``: NaN (default) or the mean of the nearest member(s)
        in $\gamma$.

        This provides a simple, non-parametric alternative to training a neural
        network decoder. It works well when the track is smooth and well-sampled.

        Parameters
        ----------
        encoder : OrderingNet
            Trained encoder network that predicts $\gamma$ from phase-space.
        normalizer : AbstractNormalizer
            Normalizer used to preprocess the phase-space data.
        positions : Mapping[str, Array] or Array, shape (N, D)
            Training positions. If Mapping, will be transformed by normalizer.
            If Array, assumed to be already normalized.
        velocities : Mapping[str, Array] or Array, shape (N, D)
            Training velocities. Same format as positions.
        key : PRNGKeyArray, optional
            Random key for any stochastic operations (not used here, but
            included for consistency).
        window_size : float, default=0.05
            Window size in $\gamma$-space for computing running mean.  Smaller
            values give more localized (less smooth) reconstruction.
        member_threshold : float, default=0.5
            Membership probability threshold for including samples in the
            running mean.
        empty_window : {"nan", "nearest"}, default="nan"
            Behaviour when no member sample falls in the window. ``"nan"``
            returns NaN (so plots show gaps and downstream code can detect
            them); ``"nearest"`` returns the mean position of the member(s)
            closest in $\gamma$.
        weights : Array, shape (N,), optional
            Per-sample weights, e.g. the density at each pixel of a density
            field. The running mean becomes a weighted mean, and a sample of
            weight 0 is never a member, so its position and velocity may be
            NaN. ``None`` (default) weighs every member equally.

        Returns
        -------
        decoder : RunningMeanDecoder
            Decoder module mapping $\gamma$ to positions.
            The returned decoder is JIT-compatible and vmappable.

        Notes
        -----
        The running mean is computed using a uniform (rectangular) kernel:

        .. math::

            \hat{x}(\gamma)
                = \frac{\sum_i x_i \cdot \mathbb{1}_{|\gamma_i - \gamma| < w/2}}
                        {\sum_i \mathbb{1}_{|\gamma_i - \gamma| < w/2}}

        where $w$ is the window size and the sums run over member samples.
        When the denominator is zero (an empty window), see ``empty_window``.

        The decoder stores the encoder and training data, so it can be used
        independently after creation.

        Examples
        --------
        >>> import jax
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import phasecurvefit as pcf

        Create sample stream data

        >>> key = jr.key(0)
        >>> N = 100
        >>> t = jnp.linspace(0, 2 * jnp.pi, N)
        >>> positions = {"x": jnp.cos(t), "y": jnp.sin(t)}
        >>> velocities = {"x": -jnp.sin(t), "y": jnp.cos(t)}

        Create and train encoder

        >>> key, key1, key2 = jr.split(key, 3)
        >>> normalizer = pcf.nn.StandardScalerNormalizer(positions, velocities)
        >>> encoder = pcf.nn.OrderingNet(
        ...     in_size=4, width_size=32, depth=2, gamma_range=(0.0, 1.0), key=key1
        ... )

        >>> # Prepare training data: concatenate normalized positions and velocities
        >>> qs_norm, ps_norm = normalizer.transform(positions, velocities)
        >>> all_ws = jnp.concat([qs_norm, ps_norm], axis=1)
        >>> # For this synthetic example, the ordering is just 0, 1, 2, ..., N-1
        >>> ordering_indices = jnp.arange(N)

        >>> # Train the encoder on the ordered stream data
        >>> config = pcf.nn.OrderingTrainingConfig(n_epochs=10, show_pbar=False)
        >>> trained_encoder, _, _ = pcf.nn.train_ordering_net(
        ...     encoder, all_ws, ordering_indices, config, key=key2
        ... )

        >>> # Create decoder using trained encoder
        >>> decoder = pcf.nn.RunningMeanDecoder.make(
        ...     trained_encoder, normalizer, positions, velocities, window_size=0.05
        ... )
        >>> # Reconstruct positions for gamma values within the training range.
        >>> # The decoder can only interpolate gamma values that are within the
        >>> # range of gamma predictions from the encoder on its training data.
        >>> gamma_test = jnp.array([0.4, 0.5, 0.6])
        >>> reconstructed = jax.vmap(decoder)(gamma_test)
        >>> reconstructed.shape
        (3, 2)

        """
        if weights is not None:
            n = jax.tree.leaves(positions)[0].shape[0]
            weights = check_weights(weights, n)
            positions, velocities = fill_absent((positions, velocities), weights)

        # Preprocess the data
        # positions and velocities come in the same form; mypy narrows only one.
        if isinstance(positions, Mapping):
            qs_norm, ps_norm = normalizer.transform(positions, velocities)  # type: ignore[arg-type]
        else:
            # Assume already normalized array form
            qs_norm = positions
            ps_norm = velocities  # type: ignore[assignment]

        # Predict gamma for all training samples (only need gamma, not prob)
        ws_norm = jnp.concat([qs_norm, ps_norm], axis=1)
        gamma, prob = jax.vmap(encoder, in_axes=(0, None))(ws_norm, key)
        is_member = prob >= member_threshold
        if weights is not None:
            is_member = is_member & (weights > 0)

        # Create the decoder module
        return cls(
            gamma_train=gamma,
            positions_train=qs_norm,
            velocities_train=ps_norm,
            member_train=is_member,
            weights_train=None if weights is None else weights.astype(qs_norm.dtype),
            window_size=window_size,
            empty_window=empty_window,
        )

    def update(
        self,
        model: "phasecurvefit.nn.EncoderExternalDecoder",
        all_ws: Float[Array, " N TwoF"],
        *,
        weights: Float[Array, " N"] | None = None,
    ) -> "RunningMeanDecoder":
        """Update decoder parameters.

        This method returns a new instance of the decoder with updated
        parameters based on the provided keyword arguments.

        Parameters
        ----------
        model : EncoderExternalDecoder
            The encoder-external decoder model instance.
        all_ws : Float[Array, " N TwoF"]
            Normalized phase-space coordinates of the training tracers.
        weights : Float[Array, " N"] | None
            Optional per-tracer weights for the running mean; see `make`.

        Returns
        -------
        new_decoder : RunningMeanDecoder
            New instance of RunningMeanDecoder with updated parameters.

        """
        # Recreate decoder with trained encoder
        # Extract positions and velocities from ws
        D = all_ws.shape[1] // 2
        qs_norm = all_ws[:, :D]
        ps_norm = all_ws[:, D:]

        # Update decoder with trained encoder
        decoder = self.make(
            model.encoder,
            model.normalizer,
            qs_norm,
            ps_norm,
            window_size=self.window_size,
            empty_window=self.empty_window,
            weights=weights,
        )
        return decoder  # noqa: RET504
