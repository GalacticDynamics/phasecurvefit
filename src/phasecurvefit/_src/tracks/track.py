r"""Tracks as values: pure functions of $\gamma$ in the model frame."""

__all__: tuple[str, ...] = (
    "AbstractTrack",
    "FunctionTrack",
    "HSGPTrack",
    "NNTrack",
    "VelocityTie",
    "hsgp_start",
)

import abc
import dataclasses
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from .frame import Frame, strip_unit
from phasecurvefit._src._repr import ReprMixin
from phasecurvefit._src.custom_types import FSz0
from phasecurvefit._src.nn.membership import WidthNet
from phasecurvefit._src.nn.phase_space_track_net import AbstractPhaseSpaceTrackNet
from phasecurvefit._src.nn.physical import (
    PhysicalScales,
    _safe_unit,
    physical_unit_vectors,
)
from phasecurvefit._src.nn.track_net import AbstractTrackNet
from phasecurvefit._src.nn.track_trainer import TrainParams, _as_range


def _optional_array(x: Any, /) -> Array | None:
    return None if x is None else jnp.asarray(x)


def _static_range(x: Any, /) -> tuple[float, float]:
    if any(isinstance(v, jax.core.Tracer) for v in x):
        msg = (
            "gamma_range must be two known numbers, not values traced by jit, vmap or "
            "grad. Read them, for example from result.track_range, outside the traced "
            "function."
        )
        raise TypeError(msg)
    lo, hi = _as_range(x)
    if not lo < hi:  # a NaN end too
        msg = f"gamma_range must satisfy max > min; got ({lo}, {hi})."
        raise ValueError(msg)
    return lo, hi


class AbstractTrack(ReprMixin, eqx.Module):
    r"""A track: its mean, widths and line density as functions of $\gamma$.

    Everything is in the model frame of ``frame``, as bare numbers; calling the
    track gives physical positions. A track holds no data and no priors, so it can
    be built inside a NumPyro model and rebuilt, by ``jax.vmap``, from the draws.

    A subclass gives `mean`. It may also give its own widths, through
    ``_native_width`` and ``_native_velocity_width``, and its own `log_density`.

    Attributes
    ----------
    frame
        The `Frame` of the model array.
    sigma
        Width of the positions about the track in the model frame, a scalar or one
        per component. ``None`` uses the track's own. `with_width` sets it from a
        physical width.
    sigma_v
        The same for the velocities; `with_velocity_width` sets it.
    width_scale
        Factor on the position width; `with_width_scale` sets it.
    gamma_range
        The range of $\gamma$ the track covers, two known numbers, low then
        high. A fit's ``result.track_range`` works; a traced value raises.

    """

    frame: eqx.AbstractVar[Frame]
    _: dataclasses.KW_ONLY
    sigma: Array | None = eqx.field(default=None, converter=_optional_array)
    sigma_v: Array | None = eqx.field(default=None, converter=_optional_array)
    width_scale: Array | None = eqx.field(default=None, converter=_optional_array)
    gamma_range: tuple[float | Array, float | Array] = eqx.field(
        static=True, default=(-1.0, 1.0), converter=_static_range
    )

    # --- the curve --------------------------------------------------------------

    @abc.abstractmethod
    def mean(self, gamma: FSz0, /) -> Float[Array, " D"]:
        r"""Return the track at $\gamma$: ``[q]``, or ``[q, v]`` with velocities."""

    def tangent(self, gamma: FSz0, /) -> Float[Array, " D"]:
        r"""Return $\mathrm{d}\,\mathrm{mean} / \mathrm{d}\gamma$."""
        gamma = jnp.asarray(gamma, dtype=float)
        return jax.jvp(self.mean, (gamma,), (jnp.ones_like(gamma),))[1]

    @property
    def n_dims(self) -> int:
        """Length of `mean`."""
        return int(jax.eval_shape(self.mean, jnp.zeros(())).shape[0])

    @property
    def has_velocity(self) -> bool:
        """Whether the track has a velocity curve."""
        return self.n_dims > self.frame.n_q

    @property
    def track_range(self) -> tuple[float | Array, float | Array]:
        """``gamma_range``, under the name a `~phasecurvefit.TrackResult` has."""
        return self.gamma_range

    def velocity(self, gamma: FSz0, /) -> Float[Array, " Dp"]:
        r"""Return the velocity curve at $\gamma$; raises for a track without one."""
        if not self.has_velocity:
            msg = f"this {type(self).__name__} has no velocity curve."
            raise ValueError(msg)
        return self.mean(gamma)[self.frame.n_q :]

    def __call__(self, gamma: Float[Array, "..."], /) -> dict[str, Any]:
        r"""Return physical positions at $\gamma$, of any shape.

        They are Quantities if the frame has a unit system. For the velocities too,
        use ``track.frame.unstack(track.mean(gamma))``.
        """
        gamma = jnp.asarray(gamma, dtype=float)
        w = jax.vmap(self.mean)(gamma.ravel())[:, : self.frame.n_q]
        return self.frame.unstack(w.reshape(*gamma.shape, -1))[0]

    # --- widths and line density ---------------------------------------------------

    def _native_width(self, gamma: FSz0, /) -> Array | None:  # noqa: ARG002
        """Return the track's own position width, used when ``sigma`` is ``None``."""
        return None

    def _native_velocity_width(self, gamma: FSz0, /) -> Array | None:  # noqa: ARG002
        """Return the track's own velocity width, used when ``sigma_v`` is ``None``."""
        return None

    def _width_profile(self, gamma: FSz0, /) -> Array | float:  # noqa: ARG002
        """Return a factor on the position width that varies along the track."""
        return 1.0

    def log_sigma(self, gamma: FSz0, /) -> Float[Array, " D"]:
        r"""Return the log width of each component of `mean` at $\gamma$."""
        n_q, n = self.frame.n_q, self.n_dims
        sigma = self._native_width(gamma) if self.sigma is None else self.sigma
        if sigma is None:
            if self.width_scale is None:
                msg = (
                    f"this {type(self).__name__} has no width. Set one with "
                    "with_width (physical) or with_width_scale (model frame)."
                )
                raise ValueError(msg)
            sigma = jnp.ones(())
        if self.width_scale is not None:
            sigma = sigma * self.width_scale
        sigma = jnp.broadcast_to(sigma * self._width_profile(gamma), (n_q,))
        if n == n_q:
            return jnp.log(sigma)
        sigma_v = (
            self._native_velocity_width(gamma) if self.sigma_v is None else self.sigma_v
        )
        if sigma_v is None:
            msg = (
                f"this {type(self).__name__} has a velocity curve and no velocity "
                "width; set one with with_velocity_width."
            )
            raise ValueError(msg)
        return jnp.log(jnp.concat([sigma, jnp.broadcast_to(sigma_v, (n - n_q,))]))

    def log_density(self, gamma: FSz0, /) -> FSz0:  # noqa: ARG002
        r"""Return the log line density at $\gamma$, up to a constant."""
        return jnp.zeros(())

    def with_width(self, sigma: Any, /) -> "AbstractTrack":
        """Return the track with this physical position width.

        ``sigma`` is a scalar or a dict of components: Quantities, or numbers in the
        frame's units. It replaces the track's own width and any width scale.
        """
        model = self.frame.sigma_to_model(sigma)
        return dataclasses.replace(self, sigma=model, width_scale=None)

    def with_width_scale(self, scale: Any, /) -> "AbstractTrack":
        """Return the track with its position width multiplied by ``scale``.

        A track with no width of its own, such as a fit without mixture membership,
        takes ``scale`` as its width in the model frame.
        """
        scale = jnp.asarray(scale)
        old = self.width_scale
        return dataclasses.replace(
            self, width_scale=scale if old is None else old * scale
        )

    def with_velocity_width(self, sigma_v: Any, /) -> "AbstractTrack":
        """Return the track with this physical velocity width, as `with_width`.

        Raises for a track with no velocity curve.
        """
        if not self.has_velocity:
            msg = (
                f"this {type(self).__name__} has no velocity curve to give a width; "
                "the width of a VelocityTie is its own sigma."
            )
            raise ValueError(msg)
        model = self.frame._velocity_sigma(sigma_v)  # noqa: SLF001
        return dataclasses.replace(self, sigma_v=model)


class NNTrack(AbstractTrack):
    r"""The track of a fit: its decoder and its width.

    Make one with `~phasecurvefit.TrackPipeline.track` or `from_params`. A
    position-only decoder gives ``mean = [q]``, and a phase-space decoder, such as
    `~phasecurvefit.nn.PhaseSpaceTrackNet`, gives ``mean = [q, v]``. The position
    width is the fitted `~phasecurvefit.nn.WidthNet`, which a fit has when it used
    mixture membership. The velocity width is the decoder's fitted
    `~phasecurvefit.nn.VelocityWidthNet`, or without one the constant width that
    training stood for, $\sigma_v^2 = 1 / (2 \lambda_v)$.

    The widths and ``gamma_range`` are keyword arguments, described on
    `AbstractTrack`.

    Attributes
    ----------
    decoder
        The decoder, $\gamma \to q$ (and $v$).
    frame
        The frame of the fit's normalizer.
    width
        The fitted width net, or ``None``.
    lambda_v
        The velocity weight the fit was trained with, or ``None`` if unknown.

    """

    decoder: AbstractTrackNet
    frame: Frame
    width: WidthNet | None = None
    lambda_v: float | None = eqx.field(static=True, default=None)

    @classmethod
    def from_params(
        cls, params: eqx.Module, /, *, lambda_v: float | None = None, usys: Any = None
    ) -> "NNTrack":
        """Build the track from a fit's `~phasecurvefit.FitParams`.

        ``lambda_v`` is the trainer's, which the params do not record; without it a
        phase-space track needs a decoder with a fitted ``v_width``, or
        `with_velocity_width`. ``usys`` is needed only for
        `~phasecurvefit.nn.TrainParams` fitted to Quantities.
        """
        if not isinstance(params, TrainParams):
            usys = params.usys  # type: ignore[attr-defined]  # FitParams
            params = params.nn  # type: ignore[attr-defined]
        model: Any = params.model  # type: ignore[attr-defined]
        return cls(
            decoder=model.decoder,
            frame=Frame.from_normalizer(model.normalizer, usys=usys),
            width=model.width,
            lambda_v=lambda_v,
            gamma_range=model.gamma_range,
        )

    def mean(self, gamma: FSz0, /) -> Float[Array, " D"]:
        """Return the decoded position, and velocity if the decoder has one."""
        if isinstance(self.decoder, AbstractPhaseSpaceTrackNet):
            return jnp.concat(self.decoder.phase_space(gamma))
        return self.decoder(gamma)

    def _native_width(self, gamma: FSz0, /) -> Array | None:
        return None if self.width is None else self.width(gamma)

    def _native_velocity_width(self, gamma: FSz0, /) -> Array | None:
        v_width = getattr(self.decoder, "v_width", None)
        if v_width is not None:
            return v_width(gamma)
        return jnp.asarray((2 * self.lambda_v) ** -0.5) if self.lambda_v else None

    def coupling_log_prior(self, grid: Float[Array, " G"], /) -> FSz0:
        r"""Return the decoder's velocity-tangent log prior, summed over ``grid``.

        It is a property of the track and not of any star, so add it to a model once,
        as ``numpyro.factor("coupling", track.coupling_log_prior(grid))``. Each grid
        point counts as one independent constraint on the angle, so more points make
        a stronger prior. It is 0 for a decoder without a coupling.
        """
        decoder = self.decoder
        coupling = getattr(decoder, "coupling", None)
        if not isinstance(decoder, AbstractPhaseSpaceTrackNet) or coupling is None:
            return jnp.zeros(())
        fr = self.frame
        scales = PhysicalScales(fr.q_scale, fr.p_scale, fr.p_shift)

        def nlp(g: FSz0, /) -> FSz0:
            return coupling.neg_log_prior(*physical_unit_vectors(decoder, g, scales), g)

        return -jnp.sum(jax.vmap(nlp)(grid))


class FunctionTrack(AbstractTrack):
    r"""A track from any function of $\gamma$, such as a spiral or a circle.

    The widths and ``gamma_range`` are keyword arguments, described on
    `AbstractTrack`.

    Attributes
    ----------
    fn
        Maps a scalar $\gamma$ to a dict of positions, or to a pair of dicts,
        positions and velocities. They are physical: Quantities, or numbers in the
        frame's units.
    frame
        The frame to work in.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from phasecurvefit.tracks import Frame, FunctionTrack

    >>> arc = lambda g: {"x": jnp.cos(g), "y": jnp.sin(g)}
    >>> frame = Frame.from_data(arc(jnp.linspace(-1.0, 1.0, 50)))
    >>> track = FunctionTrack(arc, frame).with_width(0.1)
    >>> bool(jnp.allclose(track(jnp.array(0.0))["x"], 1.0))
    True

    """

    fn: Callable[[Array], Any]
    frame: Frame

    def mean(self, gamma: FSz0, /) -> Float[Array, " D"]:
        """Return ``fn(gamma)`` in the model frame."""
        out = self.fn(gamma)
        return (
            self.frame.stack(*out) if isinstance(out, tuple) else self.frame.stack(out)
        )


# --- the Hilbert-space Gaussian process --------------------------------------


def _unit_gamma(
    gamma: Array, gamma_range: tuple[float | Array, float | Array], /
) -> Array:
    lo, hi = gamma_range
    return 2 * (gamma - lo) / (hi - lo) - 1


def _hsgp_basis(x: Array, n_basis: int, box: float, /) -> Float[Array, "*B M"]:
    """Laplacian eigenfunctions on ``[-box, box]`` at ``x``."""
    omega = jnp.arange(1, n_basis + 1) * jnp.pi / (2 * box)
    return jnp.sin(omega * (x[..., None] + box)) / jnp.sqrt(box)


def _sqrt_spd(alpha: Array, length: Array, n_basis: int, box: float, /) -> Array:
    """Square root of the squared-exponential spectral density, ``(..., M)``.

    In closed form: the root of the density itself underflows to 0 at short length
    scales, where its gradient is NaN.
    """
    omega = jnp.arange(1, n_basis + 1) * jnp.pi / (2 * box)
    alpha, length = alpha[..., None], length[..., None]
    root = (2 * jnp.pi) ** 0.25 * jnp.sqrt(length)
    return alpha * root * jnp.exp(-jnp.square(length * omega) / 4)


def _hsgp_channels(
    gamma: FSz0,
    beta: Float[Array, "C M"],
    alpha: Float[Array, " C"],
    length: Float[Array, " C"],
    /,
    *,
    L: float = 1.3,  # noqa: N803
    gamma_range: tuple[float | Array, float | Array] = (-1.0, 1.0),
) -> Float[Array, " C"]:
    r"""Evaluate Hilbert-space Gaussian processes at $\gamma$, one per row of ``beta``.

    Parameters
    ----------
    gamma
        A scalar.
    beta
        Basis weights, with a standard normal prior for a Gaussian process.
    alpha, length
        Amplitude (a standard deviation) and length scale of each process. The length
        scale is in the unit in which ``gamma_range`` is $[-1, 1]$.
    L
        Half-width of the box of the basis, in that unit.
    gamma_range
        The range that maps to $[-1, 1]$.

    """
    n_basis = beta.shape[-1]
    phi = _hsgp_basis(_unit_gamma(gamma, gamma_range), n_basis, L)
    return (beta * _sqrt_spd(alpha, length, n_basis, L)) @ phi


def hsgp_start(
    w: Float[Array, "N D"],
    gamma: Float[Array, " N"],
    mask: Bool[Array, " N"] | Float[Array, " N"],
    n_basis: int,
    /,
    *,
    length: float = 0.3,
    L: float = 1.3,  # noqa: N803
    gamma_range: tuple[float | Array, float | Array] = (-1.0, 1.0),
) -> Float[Array, "D {n_basis}"]:
    r"""Return ``beta`` of the `HSGPTrack` nearest the stars, to start inference from.

    A ridge fit of ``w`` on $\gamma$, for ``alpha = 1`` and the given ``length``:
    start those two there as well. It traces under ``jit``.

    Parameters
    ----------
    w
        Stars in the model frame.
    gamma
        Each star's $\gamma$, for example from `~phasecurvefit.TrackPipeline.encode`.
    mask
        Which stars to fit, or their weights. Rows left out may be NaN.
    n_basis
        Number of basis functions.
    length
        Length scale of every component, in the unit in which ``gamma_range`` is
        $[-1, 1]$. Lower it, and raise ``n_basis``, for a curve with tight bends.
    L, gamma_range
        As for `HSGPTrack`.

    """
    weight = jnp.asarray(mask, dtype=w.dtype)
    keep = weight > 0
    w = jnp.where(keep[:, None], w, 0.0)
    gamma = jnp.where(keep, gamma, 0.0)
    spd = _sqrt_spd(jnp.ones(()), jnp.asarray(length), n_basis, L)
    x = _hsgp_basis(_unit_gamma(gamma, gamma_range), n_basis, L) * spd
    xw = (x * weight[:, None]).T
    return jnp.linalg.solve(xw @ x + 0.1 * jnp.eye(n_basis), xw @ w).T


class HSGPTrack(AbstractTrack):
    r"""A track whose components are Hilbert-space Gaussian processes of $\gamma$.

    ``beta`` has one row per component of the mean: the positions, or the positions
    and the velocities. After those comes a row for the log line density if
    ``line_density`` is set, and then one for the log of the width's variation along
    the track if ``varying_width`` is. The priors are yours: a standard normal on
    ``beta`` makes each row a Gaussian process with amplitude ``alpha`` and length
    scale ``length``.

    The widths and ``gamma_range`` are keyword arguments, described on
    `AbstractTrack`.

    Attributes
    ----------
    beta
        Coefficients, a row per channel.
    alpha
        Amplitude of each row.
    length
        Length scale of each row, in the unit in which ``gamma_range`` is $[-1, 1]$.
    frame
        The frame to work in.
    line_density
        Whether ``beta`` has a row for the log line density.
    varying_width
        Whether ``beta`` has a row for the log of the width's variation.
    L
        Half-width of the box of the basis, in that unit.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from phasecurvefit.tracks import Frame, HSGPTrack, hsgp_start

    >>> gamma = jnp.linspace(-1.0, 1.0, 100)
    >>> q = {"x": gamma, "y": gamma**2}
    >>> frame = Frame.from_data(q)
    >>> beta = hsgp_start(frame.stack(q), gamma, jnp.ones(100), 16)
    >>> track = HSGPTrack(beta, jnp.ones(2), jnp.full(2, 0.3), frame)
    >>> bool(jnp.allclose(track(gamma)["y"], q["y"], atol=0.1))
    True

    For a band from draws, fix what every track shares with `functools.partial`, and
    take the rest from each draw. NumPyro's draws hold the other sites of the model as
    well, here ``f``:

    >>> from functools import partial
    >>> import phasecurvefit as pcf

    >>> gp_track = partial(HSGPTrack, length=jnp.full(2, 0.3), frame=frame)
    >>> def make_track(draw):
    ...     return gp_track(beta=draw["beta"], alpha=draw["alpha"])

    >>> shift = jnp.linspace(-0.01, 0.01, 20)[:, None, None]
    >>> draws = {
    ...     "beta": beta + shift,
    ...     "alpha": jnp.ones((20, 2)),
    ...     "f": jnp.full(20, 0.9),
    ... }
    >>> ens = pcf.TrackEnsemble.from_draws(make_track, draws, reference=track)
    >>> len(ens)
    20

    """

    beta: Float[Array, "C M"]
    alpha: Float[Array, " C"]
    length: Float[Array, " C"]
    frame: Frame
    line_density: bool = eqx.field(static=True, default=False)
    varying_width: bool = eqx.field(static=True, default=False)
    L: float = eqx.field(static=True, default=1.3)

    def __check_init__(self) -> None:
        n_q, n_p = self.frame.n_q, len(self.frame.p_keys)
        if self._n_mean not in (n_q, n_q + n_p):
            extra = int(self.line_density) + int(self.varying_width)
            msg = (
                f"beta has {self.beta.shape[0]} rows, {extra} of them extra; the mean "
                f"needs {n_q} (positions) or {n_q + n_p} (positions and velocities)."
            )
            raise ValueError(msg)
        for name in ("alpha", "length"):
            shape, rows = jnp.shape(getattr(self, name)), self.beta.shape[:1]
            if shape != rows:
                msg = f"{name} has shape {shape}; it needs one entry per row: {rows}."
                raise ValueError(msg)

    @property
    def _n_mean(self) -> int:
        return self.beta.shape[0] - int(self.line_density) - int(self.varying_width)

    def _rows(self, gamma: FSz0, rows: slice, /) -> Array:
        return _hsgp_channels(
            gamma,
            self.beta[rows],
            self.alpha[rows],
            self.length[rows],
            L=self.L,
            gamma_range=self.gamma_range,
        )

    def mean(self, gamma: FSz0, /) -> Float[Array, " D"]:
        """Return the first rows of the process."""
        return self._rows(gamma, slice(0, self._n_mean))

    def log_density(self, gamma: FSz0, /) -> FSz0:
        """Return the line-density row, or 0 without one."""
        if not self.line_density:
            return jnp.zeros(())
        i = self._n_mean
        return self._rows(gamma, slice(i, i + 1))[0]

    def _width_profile(self, gamma: FSz0, /) -> Array | float:
        if not self.varying_width:
            return 1.0
        return jnp.exp(self._rows(gamma, slice(-1, None))[0])


# --- the loose velocity tie --------------------------------------------------


class VelocityTie(eqx.Module):
    r"""Velocities along the track's tangent, for a track with no velocity curve.

    The stars' velocities have mean
    $v(\gamma) = s(\gamma)\, \hat t(\gamma) + \delta(\gamma)$ and width ``sigma``,
    with $\hat t$ the unit tangent of the track in physical space. The offset
    $\delta$ lets a stream's stars move a few degrees off the track: with no offset
    the tie is hard, and many stars pull the track onto their velocities. The
    velocities must be in the frame where the track is at rest.

    Everything is physical: Quantities, or numbers in the frame's units.

    Attributes
    ----------
    speed
        $s$, a scalar or a function of $\gamma$.
    sigma
        Width of each velocity component about the mean.
    offset
        $\delta$, a function of $\gamma$ that returns one array over the components,
        or ``None``.

    """

    speed: Any
    sigma: Any
    offset: Callable[[Array], Any] | None = None

    def mean_and_sigma(
        self, track: AbstractTrack, gamma: FSz0, /
    ) -> tuple[Float[Array, " Dp"], Float[Array, " Dp"]]:
        """Return the velocity mean and width at ``gamma``, in the model frame."""
        frame = track.frame
        t_hat = _safe_unit(frame.q_scale * track.tangent(gamma)[: frame.n_q])
        speed = self.speed(gamma) if callable(self.speed) else self.speed
        v = jnp.asarray(strip_unit(speed, frame.p_unit)) * t_hat
        if self.offset is not None:
            v = v + jnp.asarray(strip_unit(self.offset(gamma), frame.p_unit))
        sigma = frame._velocity_sigma(self.sigma)  # noqa: SLF001
        return (v - frame.p_shift) / frame.p_scale, sigma
