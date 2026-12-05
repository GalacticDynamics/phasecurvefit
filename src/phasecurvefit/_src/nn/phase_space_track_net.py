r"""Phase-space decoders mapping $\gamma \to (q, v)$."""

__all__: tuple[str, ...] = (
    "AbstractPhaseSpaceTrackNet",
    "PhaseSpaceTrackNet",
)

import abc

import equinox as eqx
from jaxtyping import Array, Float, PRNGKeyArray

from .coupling import AbstractCoupling
from .track_net import AbstractTrackNet
from phasecurvefit._src.custom_types import RSz0


class AbstractPhaseSpaceTrackNet(AbstractTrackNet):
    r"""Interface for a decoder mapping $\gamma \to$ (position, velocity).

    ``__call__`` is inherited from :class:`AbstractTrackNet` and returns the
    *position* only, so every consumer of a track net (the autoencoder, the
    gap filling, the position loss) works unchanged. The velocity is reached
    through :meth:`velocity` and :meth:`phase_space`.

    Subclasses must implement ``__call__`` (position) and :meth:`velocity`.
    """

    coupling: eqx.AbstractVar[AbstractCoupling | None]
    """Optional prior tying the velocity direction to the track tangent."""

    @abc.abstractmethod
    def velocity(
        self, gamma: RSz0, /, key: PRNGKeyArray | None = None
    ) -> Float[Array, " {self.out_size}"]:
        """Reconstruct the velocity at ordering parameter ``gamma``."""
        ...

    def phase_space(
        self, gamma: RSz0, /, key: PRNGKeyArray | None = None
    ) -> tuple[Float[Array, " {self.out_size}"], Float[Array, " {self.out_size}"]]:
        """Reconstruct ``(position, velocity)`` at ``gamma``."""
        return self(gamma, key), self.velocity(gamma, key)


class PhaseSpaceTrackNet(AbstractPhaseSpaceTrackNet):
    r"""A position net and a velocity net sharing the ordering parameter.

    Parameters
    ----------
    q : AbstractTrackNet
        Position decoder $\gamma \to q$.
    v : AbstractTrackNet
        Velocity decoder $\gamma \to v$; must have the same ``out_size`` as
        ``q``.
    coupling : AbstractCoupling | None
        Optional prior on the angle between the velocity and the tangent
        $\mathrm{d}q/\mathrm{d}\gamma$. Default: ``None`` (no coupling).

    Raises
    ------
    ValueError
        If ``v.out_size != q.out_size``, or if there is a coupling and
        ``out_size`` is not 2 or 3.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import jax.random as jr
    >>> import phasecurvefit as pcf

    >>> kq, kv = jr.split(jr.key(0))
    >>> q = pcf.nn.TrackNet(out_size=2, key=kq)
    >>> v = pcf.nn.TrackNet(out_size=2, key=kv)
    >>> decoder = pcf.nn.PhaseSpaceTrackNet(q, v)
    >>> decoder.out_size
    2

    Calling the decoder returns the position, like any other track net:

    >>> decoder(jnp.array(0.5)).shape
    (2,)

    ``phase_space`` returns the position and the velocity together:

    >>> pos, vel = decoder.phase_space(jnp.array(0.5))
    >>> pos.shape, vel.shape
    ((2,), (2,))

    """

    q: AbstractTrackNet
    v: AbstractTrackNet
    coupling: AbstractCoupling | None
    out_size: int = eqx.field(static=True)

    def __init__(
        self,
        q: AbstractTrackNet,
        v: AbstractTrackNet,
        coupling: AbstractCoupling | None = None,
    ) -> None:
        if v.out_size != q.out_size:
            msg = f"v.out_size ({v.out_size}) must match q.out_size ({q.out_size})."
            raise ValueError(msg)
        if coupling is not None and q.out_size not in (2, 3):
            msg = (
                f"a coupling needs out_size 2 or 3, got {q.out_size}: its "
                "normalizing constant is only implemented in 2 and 3 dimensions."
            )
            raise ValueError(msg)
        self.q = q
        self.v = v
        self.coupling = coupling
        self.out_size = q.out_size

    def __call__(
        self, gamma: RSz0, /, key: PRNGKeyArray | None = None
    ) -> Float[Array, " {self.out_size}"]:
        """Position at ``gamma``."""
        return self.q(gamma, key)

    def velocity(
        self, gamma: RSz0, /, key: PRNGKeyArray | None = None
    ) -> Float[Array, " {self.out_size}"]:
        """Velocity at ``gamma``."""
        return self.v(gamma, key)
