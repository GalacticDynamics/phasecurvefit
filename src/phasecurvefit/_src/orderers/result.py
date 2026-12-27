"""Unified result type for ordering algorithms.

``OrderingResult`` is the single concrete result returned by orderers. It holds
the four fields the autoencoder consumes (``positions``, ``velocities``,
``indices``, ``gamma_range``) plus an optional ``backbone`` polyline, and a
single backbone-aware ``__call__``:

- with a ``backbone`` (e.g. from ``MSTOrderer``): interpolate along the smooth
  tip-to-tip polyline (a clean centerline);
- without one (e.g. from the local-flow walk): interpolate along the ordered
  visited observations, reproducing the legacy walk behavior.

``WalkLocalFlowResult`` is a thin subclass of this class (see ``algorithm``),
preserving its public name while sharing all logic.
"""

__all__: tuple[str, ...] = ("OrderingResult", "Polyline")

from dataclasses import KW_ONLY

import equinox as eqx
import jax.numpy as jnp
import jax.tree as jt
import numpy as np
from jaxtyping import Array, Bool, Int, PRNGKeyArray

from zeroth import zeroth

from phasecurvefit._src.abstract_result import AbstractResult
from phasecurvefit._src.checks import value_error_if
from phasecurvefit._src.custom_types import BSzN, FSzN, ISz0, ISzN, VectorComponents


def _visited_mask(indices: Int[Array, " N"], /) -> BSzN:
    """Per-tracer mask of the tracers `indices` names.

    ``indices`` has one entry per ordering *slot*, with ``-1`` on the slots that
    hold nothing. Slot ``i`` is not tracer ``i``, so ``indices >= 0`` is a
    per-slot mask and cannot be combined with a per-tracer one. This scatters the
    named tracers instead; the padding goes out of range and is dropped.
    """
    n_obs = indices.shape[0]
    return (
        jnp.zeros(n_obs, bool)
        .at[jnp.where(indices >= 0, indices, n_obs)]
        .set(True, mode="drop")
    )


class Polyline(eqx.Module):
    """An ordered polyline with a static number of vertices, of which ``size`` are real.

    The backbone type every orderer State uses. Vertices past ``size`` repeat the
    last real one, so they add no length.

    Attributes
    ----------
    vertices : dict[str, Array]
        One array of shape ``(B,)`` per position component.
    size : Int[Array, ""]
        The number of real leading vertices.

    """

    vertices: dict[str, Array]
    size: ISz0

    def stacked(self) -> Array:
        """Vertices as a ``(B, D)`` array, components in sorted key order."""
        return jnp.stack([self.vertices[k] for k in sorted(self.vertices)], axis=1)


class OrderingResult(AbstractResult):
    r"""Unified result of an ordering algorithm.

    Attributes
    ----------
    positions : dict[str, Array]
        Original (not reordered) position components, 1D arrays of shape
        ``(n_obs,)``.
    velocities : dict[str, Array]
        Original velocity components, same shape as ``positions``.
    indices : Int[Array, " n_obs"]
        Observation indices in visit order, padded with ``-1`` for unvisited
        observations. The *position* in the array is the step in the ordering
        and the *value* is the original observation index::

            indices = [3, 7, 1, 5, -1, -1]
            #          ^ 1st is observation 3
            #             ^ 2nd is observation 7, and so on
            #                      ^ two observations were not visited

        Use `ordering` for the visited indices alone.
    gamma_range : tuple[float, float]
        Static valid range of the ordering parameter for ``__call__``.
    backbone : dict[str, Array] | None
        Optional ordered polyline (tip-to-tip) that ``__call__`` interpolates
        along. ``None`` for walk-style results, which interpolate along the
        ordered visited observations instead.
    backbone_size : Int[Array, ""] | None
        Number of valid leading vertices in ``backbone`` when it has been
        padded to a static shape (e.g. by ``MSTOrderer``, whose backbone length
        is data-dependent and so unknown at trace time under ``jit``/``vmap``).
        ``None`` (default) means every vertex in
        ``backbone`` is valid.
    chord : Float[Array, " n_obs"] | None
        Arc length along the curve this result represents, per observation, in
        **input order** -- not reordered. Unvisited observations carry ``nan``.

        This is the physical along-track coordinate: the distance travelled from
        the curve's start, in position units. Unlike the ordering, it is
        continuous and it reflects how the observations are actually spaced, so
        it is the natural affine parameter for a downstream fit. ``None`` when
        the orderer does not provide one, in which case consumers fall back to
        index-uniform spacing.
    position_errors : dict[str, Array] | None
        Per-tracer 1-sigma position errors, as passed to ``order()``: a dict with
        the positions' keys, in their units. ``None`` (default) means none were
        given. No orderer uses them yet; they are carried so that
        :meth:`~phasecurvefit.nn.TrackTrainer.prepare` picks them up from the result,
        as it does ``weights``.
    velocity_errors : dict[str, Array] | None
        Per-tracer 1-sigma velocity errors: a dict with the velocities' keys, in
        their units, carried like ``position_errors``. Only a phase-space decoder
        uses them. ``None`` (default) means none were given.
    weights : Float[Array, " n_obs"] | None
        Per-observation weights, in **input order**, as passed to ``order()``.
        ``None`` (default) means every observation counts equally. Orderers
        carry them through unchanged so that
        :meth:`~phasecurvefit.nn.TrackTrainer.prepare` picks them up from the
        result. A density field enters as one observation per pixel, weighted
        by the density there.
    velocity_aware : bool
        Inherited from :class:`~phasecurvefit._src.abstract_result.AbstractResult`.
        For an orderer, it reflects the *metric* it was configured with -- see
        ``AbstractDistanceMetric.uses_velocity`` -- not any scale parameter: a
        zero scale makes a phase-space metric numerically position-only, but
        the orderer is still configured to use velocity. Orderers that order on
        position alone leave it ``False``.

    Notes
    -----
    Accessors, all derived from ``indices``:

    - `visited`: boolean mask over observations, in input order
    - `n_visited`, `n_skipped`, `all_visited`: counts and a summary flag
    - `ordering`: visited indices in order (``indices`` without the ``-1``)
    - `skipped_indices`: indices of observations that were not visited
    - `ordered`: positions and velocities reordered along the ordering

    Calling the result, ``result(gamma)``, interpolates a position along the
    ordering for any $\gamma$ in ``gamma_range``: along ``backbone`` when there
    is one, otherwise between the visited observations in order.

    Examples
    --------
    Create an ``OrderingResult`` from ordering observations:

    >>> import jax.numpy as jnp
    >>> import phasecurvefit as pcf

    >>> # Define phase-space data
    >>> positions = {
    ...     "x": jnp.array([0.0, 1.0, 2.0, 3.0]),
    ...     "y": jnp.array([0.0, 0.5, 1.0, 1.5]),
    ... }
    >>> velocities = {"x": jnp.ones(4), "y": jnp.full(4, 0.5)}
    >>> indices = jnp.array([0, 1, 2, 3])  # All observations visited

    >>> # Create a result object
    >>> result = pcf.orderers.OrderingResult(
    ...     positions=positions,
    ...     velocities=velocities,
    ...     indices=indices,
    ...     gamma_range=(0.0, 1.0),
    ... )

    Access ordering properties:

    >>> result.ordering  # Ordered indices
    Array([0, 1, 2, 3], dtype=int32)
    >>> result.n_visited  # Number of observations included
    Array(4, dtype=int32)
    >>> result.n_skipped  # Number of observations skipped
    Array(0, dtype=int32)
    >>> result.all_visited  # Were all observations included?
    Array(True, dtype=bool)

    Get ordered data:

    >>> ordered_pos, ordered_vel = result.ordered
    >>> ordered_pos["x"]
    Array([0., 1., 2., 3.], dtype=float32)

    Interpolate positions along the ordering using ``gamma``:

    >>> # gamma=0 returns the first position, gamma=1 the last
    >>> result(jnp.array(0.0))
    {'x': Array(0., dtype=float32), 'y': Array(0., dtype=float32)}
    >>> result(jnp.array(0.5))
    {'x': Array(1.5, dtype=float32), 'y': Array(0.75, dtype=float32)}
    >>> result(jnp.array(1.0))
    {'x': Array(3., dtype=float32), 'y': Array(1.5, dtype=float32)}

    With a ``backbone`` (e.g., from ``MSTOrderer``), ``__call__`` interpolates
    along the smooth polyline instead:

    >>> backbone = {"x": jnp.array([0.0, 1.5, 3.0]), "y": jnp.array([0.0, 0.75, 1.5])}
    >>> result_with_backbone = pcf.orderers.OrderingResult(
    ...     positions=positions,
    ...     velocities=velocities,
    ...     indices=indices,
    ...     gamma_range=(0.0, 1.0),
    ...     backbone=backbone,
    ... )
    >>> result_with_backbone(jnp.array(0.5))
    {'x': Array(1.5, dtype=float32), 'y': Array(0.75, dtype=float32)}

    Interpolation works under ``jit``, ``vmap`` and ``grad``:

    >>> import jax
    >>> jax.jit(lambda g: result(g))(0.25)["x"]
    Array(0.75, dtype=float32)
    >>> jax.vmap(result)(jnp.linspace(0, 1, 5))["x"].shape
    (5,)
    >>> jax.grad(lambda g: result(g)["x"])(0.5)
    Array(3., dtype=float32, weak_type=True)

    """

    positions: VectorComponents
    velocities: VectorComponents
    indices: ISzN
    _: KW_ONLY
    gamma_range: tuple[float, float] = eqx.field(static=True, default=(0.0, 1.0))
    backbone: VectorComponents | None = None
    backbone_size: ISz0 | None = None
    chord: FSzN | None = None
    weights: FSzN | None = None
    position_errors: VectorComponents | None = None
    velocity_errors: VectorComponents | None = None

    def __check_init__(self) -> None:
        """Reject a degenerate ``gamma_range`` (its width divides in ``__call__``)."""
        min_gamma, max_gamma = self.gamma_range
        if not max_gamma > min_gamma:
            msg = f"gamma_range must satisfy max > min; got {self.gamma_range}."
            raise ValueError(msg)

    # -- ordering introspection ------------------------------------------

    @property
    def visited(self) -> BSzN:
        """Boolean array indicating which observations were visited."""
        return _visited_mask(self.indices)

    @property
    def n_visited(self) -> ISz0:
        """Number of observations that were visited (not skipped)."""
        return jnp.sum(self.visited)

    @property
    def n_skipped(self) -> ISz0:
        """Number of observations that were not visited (skipped)."""
        return jnp.sum(~self.visited)

    @property
    def all_visited(self) -> Bool[Array, " "]:
        """Whether all observations were visited (no skips)."""
        return jnp.all(self.visited)

    @property
    def skipped_indices(self) -> Int[Array, " n_skipped"]:
        """Indices of skipped observations (marked as -1 in indices)."""
        return jnp.setdiff1d(jnp.arange(len(self.indices)), self.ordering)

    @property
    def ordering(self) -> Int[Array, " n_visited"]:
        """Indices of visited observations in the order they were visited."""
        return self.indices[self.indices >= 0]

    @property
    def ordered(self) -> tuple[VectorComponents, VectorComponents]:
        """Positions and velocities ordered by the walk (visited only)."""
        order = lambda x: x[self.ordering]  # noqa: E731
        return (jt.map(order, self.positions), jt.map(order, self.velocities))

    # -- interpolation ---------------------------------------------------

    def __call__(
        self, gamma: Array, /, *, key: PRNGKeyArray | None = None
    ) -> VectorComponents:
        r"""Interpolate spatial positions from ordering parameter $\gamma$.

        Uses linear interpolation between consecutive control points. The
        control points are the ``backbone`` polyline vertices when a backbone is
        present, otherwise the ordered visited observations. ``gamma`` must lie
        within ``gamma_range``; values outside it raise ``ValueError`` (under
        ``jit``, a JAX runtime error at run time).
        It is normalized to ``[0, 1]`` before interpolation.
        """
        del key
        gamma = jnp.asarray(gamma)

        min_gamma, max_gamma = self.gamma_range
        gamma_range_width = max_gamma - min_gamma
        gamma = value_error_if(
            gamma,
            jnp.any(jnp.logical_or(gamma < min_gamma, gamma > max_gamma)),
            "gamma must be in [min_gamma, max_gamma]",
        )
        gamma_normalized = (gamma - min_gamma) / gamma_range_width

        if self.backbone is not None:
            return self._interp_backbone(self.backbone, gamma_normalized)
        return self._interp_ordered(gamma_normalized)

    @staticmethod
    def _lerp_bracket(
        gamma_normalized: Array, n_control: int | Array, /
    ) -> tuple[Array, Array, Array]:
        """Bracketing indices and weights for linear interpolation over n points."""
        indices_float = gamma_normalized * (n_control - 1)
        floor = jnp.floor(indices_float)
        ceil = jnp.ceil(indices_float)
        idx_lower = jnp.clip(floor.astype(jnp.int32), 0, n_control - 1)
        idx_upper = jnp.clip(ceil.astype(jnp.int32), 0, n_control - 1)
        return idx_lower, idx_upper, indices_float - floor

    def _interp_backbone(
        self, backbone: VectorComponents, gamma_normalized: Array, /
    ) -> VectorComponents:
        """Interpolate along the backbone polyline vertices.

        Uses ``backbone_size`` as the valid vertex count when set (the backbone
        arrays may be padded to a static shape beyond that point).
        """
        n_control: int | Array
        if self.backbone_size is None:
            n_control = np.shape(zeroth(backbone.values()))[0]
            if n_control == 0:
                msg = "Cannot interpolate: the backbone has no vertices."
                raise ValueError(msg)
        else:
            n_control = self.backbone_size
        lo, hi, w = self._lerp_bracket(gamma_normalized, n_control)

        def interpolate_component(vals: Array) -> Array:
            return (1 - w) * vals[lo] + w * vals[hi]

        return jt.map(interpolate_component, backbone)

    def _interp_ordered(self, gamma_normalized: Array, /) -> VectorComponents:
        """Interpolate along the ordered visited observations (legacy walk)."""
        visited_indices = jnp.where(self.indices >= 0, self.indices, 0)
        lo, hi, w = self._lerp_bracket(gamma_normalized, self.n_visited)
        orig_lo, orig_hi = visited_indices[lo], visited_indices[hi]

        def interpolate_component(q_vals: Array) -> Array:
            return (1 - w) * q_vals[orig_lo] + w * q_vals[orig_hi]

        return jt.map(interpolate_component, self.positions)
