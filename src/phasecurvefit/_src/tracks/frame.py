"""`Frame`: the affine map between physical phase space and the model frame."""

__all__: tuple[str, ...] = ("Frame",)

from collections.abc import Mapping
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import plum
from jaxtyping import Array, Float

from phasecurvefit._src._repr import ReprMixin
from phasecurvefit._src.nn.normalize import AbstractNormalizer
from phasecurvefit._src.nn.physical import _check_key_order

# --- units: identities here, the Quantity versions are in `_interop` ----------


@plum.dispatch
def component_unit(x: object, usys: object, /) -> object:
    """Return the unit of ``usys`` that ``x`` is read in; ``None`` for an array."""
    return None


@plum.dispatch
def strip_unit(x: object, unit: object, /) -> object:
    """Return ``x`` as a bare number in ``unit``; an array is one already."""
    return x


@plum.dispatch
def attach_unit(x: object, unit: None, /) -> object:
    """Return ``x`` as a Quantity in ``unit``; ``None`` leaves it bare."""
    return x


def _stack(
    comps: Mapping[str, Any], keys: tuple[str, ...], unit: Any, what: str, /
) -> Float[Array, "*B C"]:
    """Stack components on a last axis, in the order of ``keys``, as bare numbers."""
    if set(comps) != set(keys):
        msg = f"{what} has components {sorted(comps)}; the frame has {sorted(keys)}."
        raise ValueError(msg)
    return jnp.stack([jnp.asarray(strip_unit(comps[k], unit)) for k in keys], axis=-1)


def _join(a: Float[Array, "*B C"], b: Float[Array, "*#B E"], /) -> Array:
    """Concatenate columns, broadcasting the axes before them."""
    batch = jnp.broadcast_shapes(a.shape[:-1], b.shape[:-1])
    return jnp.concat(
        [jnp.broadcast_to(x, (*batch, x.shape[-1])) for x in (a, b)], axis=-1
    )


def _nan_rows(x: Float[Array, "*B C"], /) -> Float[Array, "*B C"]:
    """Make a row NaN throughout if any of it is not finite."""
    return jnp.where(jnp.all(jnp.isfinite(x), axis=-1, keepdims=True), x, jnp.nan)


def _one_unit(comps: Mapping[str, Any], usys: Any, what: str, /) -> Any:
    units = {component_unit(v, usys) for v in comps.values()}
    if len(units) > 1:
        msg = f"the {what} need one dimension, and Quantities or arrays throughout."
        raise ValueError(msg)
    return units.pop() if units else None


class Frame(ReprMixin, eqx.Module):
    r"""The affine map from positions and velocities to the model frame.

    A track, and the NumPyro models built on it, work on one bare array per star,
    ``[q, p]`` with every component shifted and scaled to order one. The frame
    makes that array (`stack`), undoes it (`unstack`), and scales widths and errors
    (`sigma_to_model`). Units are stripped on the way in and put back on the way
    out, so nothing in between holds a Quantity.

    Build one with `from_normalizer`, from a fit, or with `from_data`.

    Attributes
    ----------
    q_shift
        Shift of each position: ``q = q_scale * q_model + q_shift``, in the units of
        ``usys``.
    q_scale
        Scale of each position.
    p_shift
        Shift of each velocity.
    p_scale
        Scale of each velocity.
    q_keys
        Names of the position components, in the order they are stacked.
    p_keys
        The same for the velocities. Empty for a frame of positions alone.
    usys
        The unit system of Quantity data, or ``None`` for plain arrays.
    q_unit
        The unit of ``usys`` that positions are read in.
    p_unit
        The unit of ``usys`` that velocities are read in.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from phasecurvefit.tracks import Frame

    >>> q = {"x": jnp.array([0.0, 2.0, 4.0]), "y": jnp.array([1.0, 1.0, 4.0])}
    >>> p = {"x": jnp.array([1.0, 1.0, 1.0]), "y": jnp.array([0.0, 1.0, 2.0])}
    >>> frame = Frame.from_data(q, p)
    >>> w = frame.stack(q, p)
    >>> w.shape
    (3, 4)
    >>> q2, p2 = frame.unstack(w)
    >>> bool(jnp.allclose(q2["y"], q["y"]))
    True

    """

    q_shift: Float[Array, " Dq"]
    q_scale: Float[Array, " Dq"]
    p_shift: Float[Array, " Dp"]
    p_scale: Float[Array, " Dp"]
    q_keys: tuple[str, ...] = eqx.field(static=True)
    p_keys: tuple[str, ...] = eqx.field(static=True)
    usys: Any = eqx.field(static=True, default=None)
    q_unit: Any = eqx.field(static=True, default=None)
    p_unit: Any = eqx.field(static=True, default=None)

    @classmethod
    def from_normalizer(
        cls, normalizer: AbstractNormalizer, /, *, usys: Any = None
    ) -> "Frame":
        """Read the frame off a fit's normalizer, which must be affine.

        ``usys`` is the unit system of the fit, needed when its data were
        Quantities.
        """
        # The scale is the difference between a far point and the origin. Far, so
        # the rounding of a large shift does not reach a small scale.
        far = 2.0**20
        zeros = jnp.zeros((1, normalizer.n_spatial_dims))
        q0, p0 = normalizer.inverse_transform(zeros, zeros)
        q1, p1 = normalizer.inverse_transform(zeros + far, zeros + far)
        q_keys, p_keys = tuple(q0), tuple(p0)
        _check_key_order(q_keys, p_keys)
        q_unit = _one_unit(q0, usys, "positions")
        p_unit = _one_unit(p0, usys, "velocities")
        q_shift = _stack(q0, q_keys, q_unit, "q")[0]
        p_shift = _stack(p0, p_keys, p_unit, "p")[0]
        return cls(
            q_shift=q_shift,
            q_scale=(_stack(q1, q_keys, q_unit, "q")[0] - q_shift) / far,
            p_shift=p_shift,
            p_scale=(_stack(p1, p_keys, p_unit, "p")[0] - p_shift) / far,
            q_keys=q_keys,
            p_keys=p_keys,
            usys=usys,
            q_unit=q_unit,
            p_unit=p_unit,
        )

    @classmethod
    def from_data(
        cls,
        q: Mapping[str, Any],
        p: Mapping[str, Any] | None = None,
        /,
        *,
        usys: Any = None,
    ) -> "Frame":
        """Make a frame from tracers, without a fit.

        Components may have any one shape: all their entries are tracers.
        Positions lose their mean and are divided by one length, their rms spread
        per axis, so a round width stays round. Velocities are divided by their rms
        speed and are not shifted. A scale of 0, from one star, stars in one place or
        stars at rest, is replaced by 1. Rows that are not finite, such as padding,
        are left out, of the positions and of the velocities separately: a star whose
        velocity alone is NaN still counts in the scale of the positions. Leave out
        tracers of weight 0 yourself, or set both their position and their velocity to
        NaN. ``usys`` is needed for Quantities.
        """
        p = {} if p is None else p
        q_keys, p_keys = tuple(q), tuple(p)
        if p_keys:
            _check_key_order(q_keys, p_keys)
        q_unit = _one_unit(q, usys, "positions")
        p_unit = _one_unit(p, usys, "velocities")
        qs = _nan_rows(_stack(q, q_keys, q_unit, "q")).reshape(-1, len(q_keys))
        length = jnp.sqrt(jnp.mean(jnp.nanvar(qs, axis=0)))
        # The mean of equal numbers can be off by rounding, and the variance with it.
        same = jnp.all(jnp.nanmax(qs, axis=0) == jnp.nanmin(qs, axis=0))
        length = jnp.where(same | (length == 0), 1.0, length)
        speed = jnp.zeros(())
        if p_keys:
            ps = _nan_rows(_stack(p, p_keys, p_unit, "p")).reshape(-1, len(p_keys))
            speed = jnp.sqrt(jnp.nanmean(jnp.sum(jnp.square(ps), axis=-1)))
            speed = jnp.where(speed == 0, 1.0, speed)
        return cls(
            q_shift=jnp.nanmean(qs, axis=0),
            q_scale=jnp.full(len(q_keys), length),
            p_shift=jnp.zeros(len(p_keys)),
            p_scale=jnp.full(len(p_keys), speed),
            q_keys=q_keys,
            p_keys=p_keys,
            usys=usys,
            q_unit=q_unit,
            p_unit=p_unit,
        )

    @property
    def n_q(self) -> int:
        """Number of position components."""
        return len(self.q_keys)

    def stack(
        self, q: Mapping[str, Any], p: Mapping[str, Any] | None = None, /
    ) -> Float[Array, "*B D"]:
        """Return the model-frame array ``[q, p]``, or ``[q]`` if ``p`` is empty.

        Components may be arrays or Quantities of any one shape. Plain arrays are
        read in the frame's units.
        """
        w = (_stack(q, self.q_keys, self.q_unit, "q") - self.q_shift) / self.q_scale
        if not p:
            return w
        v = (_stack(p, self.p_keys, self.p_unit, "p") - self.p_shift) / self.p_scale
        return jnp.concat([w, v], axis=-1)

    def unstack(
        self, w: Float[Array, "*B D"], /
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return positions and velocities, undoing `stack`.

        Velocities are ``{}`` when ``w`` holds positions alone. With a unit system
        the components are Quantities.
        """
        n_q, n = self.n_q, w.shape[-1]
        if n not in (n_q, n_q + len(self.p_keys)):
            msg = f"w has {n} columns; the frame has {n_q} + {len(self.p_keys)}."
            raise ValueError(msg)
        q = w[..., :n_q] * self.q_scale + self.q_shift
        out_q = {
            k: attach_unit(q[..., i], self.q_unit) for i, k in enumerate(self.q_keys)
        }
        if n == n_q:
            return out_q, {}
        p = w[..., n_q:] * self.p_scale + self.p_shift
        return out_q, {
            k: attach_unit(p[..., i], self.p_unit) for i, k in enumerate(self.p_keys)
        }

    def sigma_to_model(
        self, sigma_q: Any, sigma_p: Any = None, /
    ) -> Float[Array, "*B D"]:
        """Scale 1-sigma widths or errors to the model frame: no shift.

        Each is a scalar, for every component, or a dict of components (scalars or
        per-star arrays); Quantities, or numbers in the frame's units. Without
        ``sigma_p`` only the position columns are returned.
        """
        out = self._sigma(sigma_q, self.q_keys, self.q_unit, "sigma_q") / self.q_scale
        if sigma_p is None:
            return out
        return _join(out, self._velocity_sigma(sigma_p))

    def _velocity_sigma(self, sigma_p: Any, /) -> Float[Array, "*B Dp"]:
        """Return the velocity columns of `sigma_to_model`."""
        return self._sigma(sigma_p, self.p_keys, self.p_unit, "sigma_p") / self.p_scale

    @staticmethod
    def _sigma(s: Any, keys: tuple[str, ...], unit: Any, what: str, /) -> Array:
        if isinstance(s, Mapping):
            return _stack(s, keys, unit, what)
        s = jnp.asarray(strip_unit(s, unit))
        if s.ndim:
            msg = f"{what} must be a scalar or a dict of components, got {s.shape}."
            raise ValueError(msg)
        return jnp.full(len(keys), s)
