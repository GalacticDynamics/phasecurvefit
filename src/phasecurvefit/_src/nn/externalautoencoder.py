"""Simple autoencoder with user-provided decoder function."""

__all__: tuple[str, ...] = ("EncoderExternalDecoder",)


from .abstractautoencoder import AbstractAutoencoder
from .externaldecoder import AbstractExternalDecoder
from .normalize import AbstractNormalizer
from .order_net import OrderingNet


class EncoderExternalDecoder(AbstractAutoencoder):
    r"""Autoencoder with trained encoder and user-provided decoder function.

    This class provides a flexible alternative to `PathAutoencoder` where the
    decoder is a user-provided function rather than a trained neural network.
    The most common use case is with a running-mean decoder that performs
    non-parametric interpolation in $\gamma$-space.

    The encoder (OrderingNet) is trained to predict $\gamma$ and membership
    probability $p$ from phase-space coordinates. The decoder function maps
    $\gamma$ values back to positions.

    Attributes
    ----------
    encoder : OrderingNet
        Neural network mapping $(x, v) \to (\gamma, p)$.
    decoder : Callable[[Array], Array]
        Function mapping $\gamma \to x$. Should be vmappable and JIT-compatible.
    normalizer : AbstractNormalizer
        Data normalizer for preprocessing phase-space coordinates.

    See Also
    --------
    PathAutoencoder : Full autoencoder with trainable decoder network.
    RunningMeanDecoder.make : Create a running-mean decoder.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import jax.random as jr
    >>> import phasecurvefit as pcf
    >>> # Create sample data
    >>> key = jr.key(0)
    >>> positions = {"x": jnp.array([0.0, 1.0, 2.0]), "y": jnp.array([0.0, 0.0, 0.0])}
    >>> velocities = {"x": jnp.array([1.0, 1.0, 1.0]), "y": jnp.array([0.0, 0.0, 0.0])}
    >>> ordering = jnp.array([0, 1, 2])
    >>> # Create normalizer and encoder
    >>> normalizer = pcf.nn.StandardScalerNormalizer(positions, velocities)
    >>> encoder = pcf.nn.OrderingNet(in_size=4, width_size=32, depth=2, key=jr.key(1))
    >>> decoder = pcf.nn.RunningMeanDecoder(window_size=0.05)
    >>> # Create model
    >>> model = pcf.nn.EncoderExternalDecoder(
    ...     encoder=encoder, decoder=decoder, normalizer=normalizer
    ... )

    """

    encoder: OrderingNet
    decoder: AbstractExternalDecoder
    normalizer: AbstractNormalizer
