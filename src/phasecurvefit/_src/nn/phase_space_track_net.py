r"""Phase-space decoders mapping $\gamma \to (q, v)$."""

__all__: tuple[str, ...] = (
    "AbstractPhaseSpaceTrackNet",
    "PhaseSpaceTrackNet",
    "SharedPhaseSpaceTrackNet",
    "VelocityWidthNet",
)

import abc

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

from .coupling import AbstractCoupling
from .membership import _LOG_SIGMA_MAX, _LOG_SIGMA_MIN
from .track_net import AbstractTrackNet
from phasecurvefit._src._repr import ReprMixin
from phasecurvefit._src.custom_types import RSz0


class VelocityWidthNet(ReprMixin, eqx.Module):
    r"""Intrinsic velocity dispersion $\sigma_v(\gamma)$ along the track.

    A small MLP $\gamma \mapsto \sigma_v \in \mathbb{R}^D_{>0}$, one width per
    velocity component, in the normalized units of the velocity net. It is the
    scatter of the *tracers'* velocities about the track velocity $v(\gamma)$,
    which a phase-space fit reports as a result. Give it to a
    phase-space decoder as ``v_width`` and the velocity term of the loss becomes
    the Gaussian negative log likelihood

    .. math::

        \sum_d \left[\frac{(v_d - v_d(\gamma))^2}{2 (\sigma_{v,d}^2 + e_d^2)}
        + \tfrac12 \log(\sigma_{v,d}^2 + e_d^2)\right] + \tfrac{D}{2}\log 2\pi,

    with $e_d$ the tracer's velocity error, if any. Without ``v_width`` the
    weight ``lambda_v`` stands for one constant width,
    $\sigma_v^2 = 1 / (2\lambda_v)$.

    The width is $\sigma_{\min} + \exp(\text{net})$, so it is positive and at
    least ``sigma_min``, which keeps it from collapsing onto single tracers
    (the likelihood diverges as a width goes to zero).

    Parameters
    ----------
    out_size : int
        Number of velocity components.
    width_size, depth : int
        Hidden-layer size and number of hidden layers of the MLP.
    sigma_init : float
        Width the network predicts everywhere at initialisation, in normalized
        units. It only sets the starting point.
    sigma_min : float
        Hard floor on the width, in normalized units.
    key : PRNGKeyArray
        JAX random key for initialisation.

    Examples
    --------
    >>> import jax
    >>> import jax.numpy as jnp
    >>> import jax.random as jr
    >>> import phasecurvefit as pcf

    >>> width = pcf.nn.VelocityWidthNet(2, sigma_init=0.2, key=jr.key(0))
    >>> width(jnp.array(0.3)).shape
    (2,)

    It starts near ``sigma_init`` and is positive everywhere:

    >>> sigma = jax.vmap(width)(jnp.linspace(-1.0, 1.0, 5))
    >>> bool(jnp.all(sigma > 0.19)) and bool(jnp.all(sigma < 0.21))
    True

    """

    mlp: eqx.nn.MLP
    out_size: int = eqx.field(static=True)
    sigma_min: float = eqx.field(static=True)
    width_size: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)

    def __init__(
        self,
        out_size: int,
        width_size: int = 16,
        depth: int = 1,
        *,
        sigma_init: float = 0.1,
        sigma_min: float = 1e-3,
        key: PRNGKeyArray,
    ) -> None:
        if sigma_init <= 0:
            msg = f"sigma_init must be positive, got {sigma_init}."
            raise ValueError(msg)
        if sigma_min <= 0:
            msg = f"sigma_min must be positive, got {sigma_min}."
            raise ValueError(msg)
        if sigma_init <= sigma_min:
            msg = f"sigma_init ({sigma_init}) must exceed sigma_min ({sigma_min})."
            raise ValueError(msg)
        self.out_size = out_size
        self.sigma_min = sigma_min
        self.width_size = width_size
        self.depth = depth
        mlp = eqx.nn.MLP(
            in_size="scalar",
            out_size=out_size,
            width_size=width_size,
            depth=depth,
            activation=jax.nn.tanh,
            key=key,
        )
        # Predict ``sigma_init`` everywhere at the start: zero the last layer's
        # weights and set its bias, as `WidthNet` does.
        final = mlp.layers[-1]
        self.mlp = eqx.tree_at(
            lambda m: (m.layers[-1].weight, m.layers[-1].bias),
            mlp,
            (
                jnp.zeros_like(final.weight),
                jnp.full_like(final.bias, jnp.log(sigma_init - sigma_min)),  # type: ignore[arg-type]
            ),
        )

    def __call__(
        self, gamma: RSz0, /, key: PRNGKeyArray | None = None
    ) -> Float[Array, " {self.out_size}"]:
        """Return the width of each velocity component at ``gamma``."""
        del key
        # Clamped before the exponential, which overflows float32 above ~88.
        log_sigma = jnp.clip(self.mlp(gamma), _LOG_SIGMA_MIN, _LOG_SIGMA_MAX)
        return self.sigma_min + jnp.exp(log_sigma)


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

    v_width: eqx.AbstractVar["VelocityWidthNet | None"]
    """Optional fitted velocity dispersion $\\sigma_v(\\gamma)$."""

    @abc.abstractmethod
    def velocity(
        self, gamma: RSz0, /, key: PRNGKeyArray | None = None
    ) -> Float[Array, " {self.out_size}"]:
        """Reconstruct the velocity at ordering parameter ``gamma``."""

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
    v_width : VelocityWidthNet | None
        Optional fitted velocity dispersion $\sigma_v(\gamma)$. With it the
        velocity term of the joint loss is a Gaussian likelihood with that width
        and ``lambda_v`` is not used there. Default: ``None`` (the constant width
        ``lambda_v`` stands for).

    Raises
    ------
    ValueError
        If ``v.out_size != q.out_size``, if ``v_width.out_size`` differs, or if
        there is a coupling and ``out_size`` is not 2 or 3.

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
    v_width: VelocityWidthNet | None
    out_size: int = eqx.field(static=True)

    def __init__(
        self,
        q: AbstractTrackNet,
        v: AbstractTrackNet,
        coupling: AbstractCoupling | None = None,
        v_width: VelocityWidthNet | None = None,
    ) -> None:
        if v.out_size != q.out_size:
            msg = f"v.out_size ({v.out_size}) must match q.out_size ({q.out_size})."
            raise ValueError(msg)
        if v_width is not None and v_width.out_size != q.out_size:
            msg = (
                f"v_width.out_size ({v_width.out_size}) must match q.out_size "
                f"({q.out_size})."
            )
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
        self.v_width = v_width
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


class SharedPhaseSpaceTrackNet(AbstractPhaseSpaceTrackNet):
    r"""A phase-space decoder whose position and velocity share one trunk.

    One MLP maps $\gamma$ to a feature vector, and two linear heads read the
    position $q(\gamma)$ and the velocity $v(\gamma)$ from it. The two share what
    the trunk learns about the track's shape along $\gamma$, such as where it
    bends, instead of finding it twice. With two or more hidden layers they have
    about half the parameters of a `PhaseSpaceTrackNet` with two networks of the
    same ``width_size`` and ``depth``. The trade is
    coupling: a feature that serves one head also moves the other, which can
    help when the two curves have the same structure and hurt when they do not.

    It is a drop-in for `PhaseSpaceTrackNet`: the coupling and the fitted
    velocity width are the same options.

    Parameters
    ----------
    out_size : int
        Number of position (and velocity) components.
    width_size : int
        Width of the trunk's hidden layers. The last one is the feature vector.
    depth : int
        Number of hidden layers of the trunk, at least 1.
    coupling : AbstractCoupling | None
        Optional prior on the angle between the velocity and the tangent
        $\mathrm{d}q/\mathrm{d}\gamma$. Default: ``None``.
    v_width : VelocityWidthNet | None
        Optional fitted velocity dispersion $\sigma_v(\gamma)$. With it the
        velocity term of the joint loss is a Gaussian likelihood with that width
        and ``lambda_v`` is not used there. Default: ``None`` (the constant width
        ``lambda_v`` stands for).
    key : PRNGKeyArray
        Random key for the initialisation.

    Raises
    ------
    ValueError
        If ``depth`` is less than 1, if ``v_width.out_size`` differs from
        ``out_size``, or if there is a coupling and ``out_size`` is not 2 or 3.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import jax.random as jr
    >>> import phasecurvefit as pcf

    >>> decoder = pcf.nn.SharedPhaseSpaceTrackNet(2, width_size=16, key=jr.key(0))
    >>> pos, vel = decoder.phase_space(jnp.array(0.5))
    >>> pos.shape, vel.shape
    ((2,), (2,))

    """

    trunk: eqx.nn.MLP
    q_head: eqx.nn.Linear
    v_head: eqx.nn.Linear
    coupling: AbstractCoupling | None
    v_width: VelocityWidthNet | None
    out_size: int = eqx.field(static=True)
    width_size: int = eqx.field(static=True)
    depth: int = eqx.field(static=True)

    def __init__(
        self,
        out_size: int = 3,
        width_size: int = 100,
        depth: int = 3,
        coupling: AbstractCoupling | None = None,
        v_width: VelocityWidthNet | None = None,
        *,
        key: PRNGKeyArray,
    ) -> None:
        if depth < 1:
            msg = f"depth must be at least 1, got {depth}: the heads need a trunk."
            raise ValueError(msg)
        if v_width is not None and v_width.out_size != out_size:
            msg = (
                f"v_width.out_size ({v_width.out_size}) must match out_size "
                f"({out_size})."
            )
            raise ValueError(msg)
        if coupling is not None and out_size not in (2, 3):
            msg = (
                f"a coupling needs out_size 2 or 3, got {out_size}: its "
                "normalizing constant is only implemented in 2 and 3 dimensions."
            )
            raise ValueError(msg)
        k_trunk, k_q, k_v = jr.split(key, 3)
        # The features are the last hidden layer, so the MLP has one fewer; its
        # activation is applied in `_features`, as an MLP of depth 0 skips it.
        self.trunk = eqx.nn.MLP(
            in_size="scalar",
            out_size=width_size,
            width_size=width_size,
            depth=depth - 1,
            activation=jax.nn.tanh,
            key=k_trunk,
        )
        self.q_head = eqx.nn.Linear(width_size, out_size, key=k_q)
        self.v_head = eqx.nn.Linear(width_size, out_size, key=k_v)
        self.coupling = coupling
        self.v_width = v_width
        self.out_size = out_size
        self.width_size = width_size
        self.depth = depth

    def _features(
        self, gamma: RSz0, key: PRNGKeyArray | None, /
    ) -> Float[Array, " {self.width_size}"]:
        """Return the shared features at ``gamma``."""
        return jax.nn.tanh(self.trunk(gamma, key=key))

    def __call__(
        self, gamma: RSz0, /, key: PRNGKeyArray | None = None
    ) -> Float[Array, " {self.out_size}"]:
        """Position at ``gamma``."""
        return self.q_head(self._features(gamma, key))

    def velocity(
        self, gamma: RSz0, /, key: PRNGKeyArray | None = None
    ) -> Float[Array, " {self.out_size}"]:
        """Velocity at ``gamma``."""
        return self.v_head(self._features(gamma, key))

    def phase_space(
        self, gamma: RSz0, /, key: PRNGKeyArray | None = None
    ) -> tuple[Float[Array, " {self.out_size}"], Float[Array, " {self.out_size}"]]:
        """Reconstruct ``(position, velocity)`` at ``gamma``, running the trunk once."""
        features = self._features(gamma, key)
        return self.q_head(features), self.v_head(features)
