"""Autoencoder."""

__all__: tuple[str, ...] = ("AbstractAutoencoder",)

from typing import TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from .normalize import AbstractNormalizer
from .phase_space_track_net import AbstractPhaseSpaceTrackNet
from .physical import physical_scales, physical_unit_vectors
from phasecurvefit._src._repr import ReprMixin
from phasecurvefit._src.custom_types import ArrayComponents, FSzN, VectorComponents

Gamma: TypeAlias = FSzN  # noqa: UP040


class AbstractAutoencoder(ReprMixin, eqx.Module):
    encoder: eqx.Module
    decoder: eqx.Module
    normalizer: AbstractNormalizer

    @property
    def gamma_range(self) -> tuple[float, float]:
        """Return the gamma range from the encoder."""
        return self.encoder.gamma_range  # type: ignore[attr-defined]  # encoder is typed as eqx.Module

    def encode(
        self,
        qs: VectorComponents,
        ps: VectorComponents,
        /,
        *,
        key: PRNGKeyArray | None = None,
    ) -> tuple[Gamma, FSzN]:
        r"""Encode phase-space coordinates to ($\gamma$, $p$).

        Parameters
        ----------
        qs, ps : VectorComponents
            Spatial / velocity coordinates of shape (N, n_dims).
        key : PRNGKeyArray, optional
            JAX random key for stochastic encoding (if applicable).

        Returns
        -------
        gamma : Array
            Ordering parameter in [0, 1], shape (N,).
        prob : Array
            Membership probability in [0, 1], shape (N,).

        """
        qs_norm, ps_norm = self.normalizer.transform(qs, ps)
        ws_norm = jnp.concat([qs_norm, ps_norm], axis=1)
        # encoder/decoder are typed as eqx.Module, which mypy does not see as callable.
        return jax.vmap(self.encoder, (0, None))(ws_norm, key)  # type: ignore[type-var,operator]

    def decode(
        self, gamma: Gamma, /, *, key: PRNGKeyArray | None = None
    ) -> ArrayComponents:
        r"""Decode $\gamma$ to reconstructed position.

        Parameters
        ----------
        gamma : Array
            Ordering parameter, typically in the range defined by gamma_range,
            shape (N,).  Some decoders may support extrapolation beyond this
            range.
        key : PRNGKeyArray, optional
            JAX random key for stochastic decoding (if applicable).

        Returns
        -------
        position : VectorComponents
            Reconstructed dict of positions.

        """
        qs_norm = jax.vmap(self.decoder, (0, None))(jnp.atleast_1d(gamma), key)  # type: ignore[type-var,operator]  # eqx.Module
        qs_norm = qs_norm.squeeze() if gamma.ndim == 0 else qs_norm
        qs, _ = self.normalizer.inverse_transform(qs_norm, jnp.zeros_like(qs_norm))
        return qs

    def decode_phase_space(
        self, gamma: Gamma, /, *, key: PRNGKeyArray | None = None
    ) -> tuple[ArrayComponents, ArrayComponents]:
        r"""Decode $\gamma$ to the reconstructed position *and* velocity.

        Like :meth:`decode`, but also returns the velocity, in physical units
        (un-centered and un-scaled by the normalizer). A running mean built
        without velocities has no velocity to decode and raises `ValueError`.

        Parameters
        ----------
        gamma : Array
            Ordering parameter, shape (N,) or a scalar.
        key : PRNGKeyArray, optional
            JAX random key for stochastic decoding (if applicable).

        Returns
        -------
        positions, velocities : VectorComponents
            Reconstructed dicts of positions and velocities.

        Raises
        ------
        TypeError
            If the decoder is position-only (has no ``phase_space`` method).

        Examples
        --------
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import phasecurvefit as pcf

        >>> t = jnp.linspace(0.0, 1.0, 20)
        >>> qs, ps = {"x": t, "y": t**2}, {"vx": 1 + t, "vy": 2 * t}
        >>> norm = pcf.nn.StandardScalerNormalizer(qs, ps)
        >>> kq, kv, ka = jr.split(jr.key(0), 3)
        >>> decoder = pcf.nn.PhaseSpaceTrackNet(
        ...     pcf.nn.TrackNet(out_size=2, key=kq), pcf.nn.TrackNet(out_size=2, key=kv)
        ... )
        >>> ae = pcf.nn.PathAutoencoder.make(
        ...     norm, gamma_range=(0.0, 1.0), decoder=decoder, key=ka
        ... )
        >>> q, p = ae.decode_phase_space(jnp.linspace(0.0, 1.0, 5))
        >>> q["x"].shape, p["vx"].shape
        ((5,), (5,))

        """
        self._require_phase_space("decode_phase_space")
        qs_norm, ps_norm = jax.vmap(self.decoder.phase_space, (0, None))(  # type: ignore[attr-defined]
            jnp.atleast_1d(gamma), key
        )
        if gamma.ndim == 0:
            qs_norm, ps_norm = qs_norm.squeeze(), ps_norm.squeeze()
        return self.normalizer.inverse_transform(qs_norm, ps_norm)

    def velocity_width(self, gamma: Gamma, /) -> ArrayComponents:
        r"""Fitted velocity dispersion $\sigma_v(\gamma)$, in physical units.

        The scatter of the tracers' velocities about the track velocity, one
        width per velocity component, in the units of the velocities (the
        normalized width times the normalizer's scale).

        Parameters
        ----------
        gamma : Array
            Ordering parameter, shape (N,) or a scalar.

        Returns
        -------
        sigma_v : dict of Array
            Width of each velocity component, shape (N,) (a scalar for scalar
            ``gamma``), with the keys of the velocities.

        Raises
        ------
        ValueError
            If the decoder has no ``v_width``.

        Examples
        --------
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import phasecurvefit as pcf

        >>> t = jnp.linspace(0.0, 1.0, 20)
        >>> qs, ps = {"x": t, "y": t**2}, {"vx": 1 + t, "vy": 2 * t}
        >>> norm = pcf.nn.StandardScalerNormalizer(qs, ps)
        >>> kq, kv, kw, ka = jr.split(jr.key(0), 4)
        >>> decoder = pcf.nn.PhaseSpaceTrackNet(
        ...     pcf.nn.TrackNet(out_size=2, key=kq),
        ...     pcf.nn.TrackNet(out_size=2, key=kv),
        ...     v_width=pcf.nn.VelocityWidthNet(2, key=kw),
        ... )
        >>> ae = pcf.nn.PathAutoencoder.make(
        ...     norm, gamma_range=(0.0, 1.0), decoder=decoder, key=ka
        ... )
        >>> sigma = ae.velocity_width(jnp.linspace(0.0, 1.0, 5))
        >>> sigma["vx"].shape
        (5,)

        """
        v_width = getattr(self.decoder, "v_width", None)
        if v_width is None:
            msg = (
                "velocity_width needs a decoder with a v_width (a "
                "PhaseSpaceTrackNet built with a VelocityWidthNet); got "
                f"{type(self.decoder).__name__} without one."
            )
            raise ValueError(msg)
        sigma = jax.vmap(v_width)(jnp.atleast_1d(gamma))
        if gamma.ndim == 0:
            sigma = sigma.squeeze(0)
        zeros = jnp.zeros_like(sigma)
        # The normalizer is affine, so the difference of two velocities is the
        # width times its scale, whatever the mean was.
        _, shifted = self.normalizer.inverse_transform(zeros, sigma)
        _, origin = self.normalizer.inverse_transform(zeros, zeros)
        return {k: shifted[k] - origin[k] for k in shifted}

    def misalignment(self, gamma: Gamma, /) -> Float[Array, " N"]:
        r"""Angle between the decoded velocity and the track tangent.

        Both directions are taken in physical Cartesian space, not in the
        standardized coordinates the networks see. Zero-length vectors count as
        a right angle. A position-only decoder or a running mean has no tangent,
        so it raises. Values near $\pi$ mean $\gamma$ runs against the velocity.

        Parameters
        ----------
        gamma : Array
            Ordering parameter, shape (N,) or a scalar.

        Returns
        -------
        theta : Array
            Angle in radians in $[0, \pi]$, shape (N,) (a scalar for scalar
            ``gamma``).

        Raises
        ------
        TypeError
            If the decoder is not an `AbstractPhaseSpaceTrackNet`.

        """
        # Stricter than `decode_phase_space`, which only needs a `phase_space`
        # method (so a running mean works there): this needs a tangent dq/dgamma.
        if not isinstance(self.decoder, AbstractPhaseSpaceTrackNet):
            msg = (
                "misalignment needs a differentiable track tangent, i.e. an "
                "AbstractPhaseSpaceTrackNet decoder (e.g. PhaseSpaceTrackNet); got "
                f"{type(self.decoder).__name__}, which has no tangent."
            )
            raise TypeError(msg)
        scales = physical_scales(self.normalizer, self.normalizer.n_spatial_dims)

        def angle(g: Gamma, /) -> Float[Array, ""]:
            v_hat, t_hat = physical_unit_vectors(self.decoder, g, scales)  # type: ignore[arg-type]
            return jnp.arccos(jnp.clip(jnp.dot(v_hat, t_hat), -1.0, 1.0))

        return jax.vmap(angle)(jnp.atleast_1d(gamma)).reshape(gamma.shape)

    def _require_phase_space(self, name: str, /) -> None:
        if not hasattr(self.decoder, "phase_space"):
            msg = (
                f"{name} needs a phase-space decoder with a `phase_space` method "
                f"(e.g. PhaseSpaceTrackNet); got {type(self.decoder).__name__}."
            )
            raise TypeError(msg)
