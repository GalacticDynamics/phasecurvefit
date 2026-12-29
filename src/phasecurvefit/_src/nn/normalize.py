"""Normalizers for autoencoder data preprocessing."""

__all__: tuple[str, ...] = ("AbstractNormalizer", "StandardScalerNormalizer")

import abc
from typing import Any

import jax
import jax.numpy as jnp
import plum
import wadler_lindig as wl
from jaxtyping import Array, Bool, Float

from phasecurvefit._src._repr import ReprMixin, attrs_pdoc
from phasecurvefit._src.custom_types import ArrayComponents, VectorComponents


class AbstractNormalizer(ReprMixin, metaclass=abc.ABCMeta):
    """Abstract base class for normalizers used in autoencoders."""

    def __pdoc__(self, **kw: Any) -> wl.AbstractDoc:
        """Return the constructor form, from the instance attributes."""
        return attrs_pdoc(self, vars(self).items(), **kw)

    @abc.abstractmethod
    def __init__(
        self, qs: VectorComponents, ps: VectorComponents, **kwargs: object
    ) -> None:
        """Initialize the normalizer with data to compute statistics if needed."""

    @abc.abstractmethod
    def transform(
        self, qs: VectorComponents, ps: VectorComponents
    ) -> tuple[Float[Array, "N D"], Float[Array, "N D"]]:
        """Transform the data using the fitted normalizer."""

    def transform_position_errors(
        self, errors: VectorComponents
    ) -> Float[Array, "N D"]:
        """Rescale position errors to the normalized frame (no centering).

        Not abstract, so a normalizer written before position errors existed
        still works; it only fails when errors are actually given.
        """
        msg = (
            f"{type(self).__name__} does not support position errors; "
            "implement `transform_position_errors`."
        )
        raise NotImplementedError(msg)

    def transform_velocity_errors(
        self, errors: VectorComponents
    ) -> Float[Array, "N D"]:
        """Rescale velocity errors to the normalized frame (no centering).

        Not abstract, for the same reason as `transform_position_errors`.
        """
        msg = (
            f"{type(self).__name__} does not support velocity errors; "
            "implement `transform_velocity_errors`."
        )
        raise NotImplementedError(msg)

    @abc.abstractmethod
    def inverse_transform(
        self, qs: Float[Array, "N D"], ps: Float[Array, "N D"]
    ) -> tuple[ArrayComponents, ArrayComponents]:
        """Inverse transform the data back to original space."""

    @property
    @abc.abstractmethod
    def n_spatial_dims(self) -> int:
        """Number of spatial dimensions the normalizer was fitted on."""


# A pytree, so a model that holds one can be returned from ``jit``: the
# statistics are traced values there, and an opaque leaf would keep them as
# leaked tracers.
@jax.tree_util.register_pytree_with_keys_class
class StandardScalerNormalizer(AbstractNormalizer):
    """Standardize phase-space data to zero mean and unit variance.

    This normalizer computes per-component statistics from the provided
    position and velocity dictionaries, then uses them to scale data during
    `transform()` and restore it during `inverse_transform()`.

    Parameters
    ----------
    qs
        Mapping of position components to arrays with shape ``(N,)``.
    ps
        Mapping of velocity components to arrays with shape ``(N,)``.
    where
        Boolean array of shape ``(N,)``: the tracers to compute the statistics
        from. ``None`` (the default) uses all of them.
    **kwargs
        Ignored extra arguments for compatibility with other normalizers.

    Examples
    --------
    Basic usage with dict-based phase-space data

    >>> import jax.numpy as jnp
    >>> qs = {"x": jnp.array([0.0, 1.0, 2.0]), "y": jnp.array([0.5, 1.5, 2.5])}
    >>> ps = {"vx": jnp.array([1.0, 1.0, 2.0]), "vy": jnp.array([0.0, 1.0, 1.0])}
    >>> normalizer = StandardScalerNormalizer(qs, ps)
    >>> q_std, p_std = normalizer.transform(qs, ps)
    >>> q_orig, p_orig = normalizer.inverse_transform(q_std, p_std)

    Using the spatial dimension count

    >>> normalizer = StandardScalerNormalizer(qs, ps)
    >>> normalizer.n_spatial_dims
    2

    """

    @plum.dispatch
    def __init__(
        self: "StandardScalerNormalizer",
        qs: VectorComponents,
        ps: VectorComponents,
        /,
        *,
        where: Bool[Array, " N"] | None = None,
        **_: object,
    ) -> None:
        # Resolves to the plain no-op ``AbstractNormalizer.__init__`` (next in
        # the MRO), not back into this plum dispatch. Kept for static checkers.
        super().__init__(qs, ps)  # type: ignore[safe-super]  # no-op abstract init

        rows = None if where is None else where[:, None]

        # Positions
        self.q_comps = list(qs.keys())
        xs = jnp.stack(list(qs.values()), axis=1)
        self.q_mean = jnp.mean(xs, axis=0, where=rows)
        self.q_std = jnp.std(xs, axis=0, where=rows) + 1e-8  # Prevent division by zero

        # Velocities
        self.p_comps = list(ps.keys())
        vs = jnp.stack(list(ps.values()), axis=1)
        self.p_mean = jnp.mean(vs, axis=0, where=rows)
        self.p_std = jnp.std(vs, axis=0, where=rows) + 1e-8  # Prevent division by zero

    def tree_flatten_with_keys(
        self,
    ) -> tuple[
        tuple[tuple[Any, Any], ...],
        tuple[tuple[str, ...], tuple[str, ...]],
    ]:
        """Flatten to the statistics, with the component names as static data."""
        children = tuple(
            (jax.tree_util.GetAttrKey(k), getattr(self, k))
            for k in ("q_mean", "q_std", "p_mean", "p_std")
        )
        return children, (tuple(self.q_comps), tuple(self.p_comps))

    @classmethod
    def tree_unflatten(
        cls,
        aux: tuple[tuple[str, ...], tuple[str, ...]],
        children: tuple[Any, ...],
    ) -> "StandardScalerNormalizer":
        """Rebuild from the flattened form, bypassing ``__init__``.

        ``__init__`` computes the statistics, which are already in ``children``.
        """
        n = object.__new__(cls)
        n.q_comps, n.p_comps = list(aux[0]), list(aux[1])
        n.q_mean, n.q_std, n.p_mean, n.p_std = children
        return n

    @plum.dispatch
    def transform(
        self, qs: VectorComponents, ps: VectorComponents
    ) -> tuple[Float[Array, "N D"], Float[Array, "N D"]]:
        """Standardize the input data: zero mean and unit variance."""
        # Positions
        out_qs = jnp.stack([qs[k] for k in self.q_comps], axis=1)
        out_qs = (out_qs - self.q_mean) / self.q_std

        # Velocities
        out_ps = jnp.stack([ps[k] for k in self.p_comps], axis=1)
        out_ps = (out_ps - self.p_mean) / self.p_std

        return out_qs, out_ps

    @plum.dispatch
    def transform_position_errors(
        self, errors: VectorComponents
    ) -> Float[Array, "N D"]:
        """Divide position errors by the per-component scale: they don't shift."""
        return jnp.stack([errors[k] for k in self.q_comps], axis=1) / self.q_std

    @plum.dispatch
    def transform_velocity_errors(
        self, errors: VectorComponents
    ) -> Float[Array, "N D"]:
        """Divide velocity errors by the per-component scale: they don't shift."""
        return jnp.stack([errors[k] for k in self.p_comps], axis=1) / self.p_std

    def inverse_transform(
        self, qs: Float[Array, "N D"], ps: Float[Array, "N D"]
    ) -> tuple[ArrayComponents, ArrayComponents]:
        """Inverse the standardization to return to original data space."""
        # Positions
        qs = (qs * self.q_std) + self.q_mean
        out_qs = {k: qs[..., i] for i, k in enumerate(self.q_comps)}

        # Velocities
        ps = (ps * self.p_std) + self.p_mean
        out_ps = {k: ps[..., i] for i, k in enumerate(self.p_comps)}

        return out_qs, out_ps

    @property
    def n_spatial_dims(self) -> int:
        """Number of spatial dimensions the normalizer was fitted on."""
        return len(self.q_comps)
