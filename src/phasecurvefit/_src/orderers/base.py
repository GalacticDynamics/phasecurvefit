"""The pluggable orderer abstraction, with State-based ``init/step/run/project``.

An *orderer* is static configuration. Fitting it to phase-space tracers
``(positions, velocities)`` goes through a State, a pytree of what the fit has
learned so far:

- ``init(key, q, p)`` starts a State;
- ``step(state, q, p)`` advances it once (a SOM epoch, a walk step; a no-op for
  orderers that finish in ``init``) and ``run(state, q, p, num_steps)`` scans
  ``step``;
- ``project(state, q, p)`` orders tracers with it and returns an
  :class:`~phasecurvefit._src.orderers.result.OrderingResult`;
- ``params(state)`` drops what only applies to the data the State was fitted
  on, so ``project(params, q_new, p_new)`` orders other data.

The data, weights and errors are arguments to every call and are never stored.
:func:`order` is ``init`` + ``run`` + ``project``. Every method traces under
``jit`` and ``vmap`` unless a backend runs on the host
(``MSTOrderer(neighbors=SciPy())``). Quantity inputs are stripped into the unit
system of ``metadata`` at each call, the State holds bare numbers in it, and
``project`` gives its result the inputs' units back.

``indices`` stores visited observation indices in visit order as a prefix of
length ``n_visited``, with all remaining entries set to ``-1``; ``gamma_range``
is static.
"""

__all__: tuple[str, ...] = (
    "AbstractOrderer",
    "OrderInfo",
    "chord_along_ordering",
    "order",
    "order_by_chord",
    "static_scalar",
)

import abc
import dataclasses
import operator
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, SupportsIndex

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import plum
from jaxtyping import Array, Float, Int, PRNGKeyArray

from zeroth import zeroth

from phasecurvefit._src._repr import ReprMixin
from phasecurvefit._src.abstract_result import AbstractResult
from phasecurvefit._src.algorithm import StateMetadata
from phasecurvefit._src.checks import (
    check_matching_keys,
    check_position_errors,
    check_velocity_errors,
    check_weights,
    drop_absent,
    fill_absent,
)
from phasecurvefit._src.custom_types import VectorComponents
from phasecurvefit._src.orderers.result import OrderingResult
from phasecurvefit._src.phasespace import safe_norm

# A State: an equinox Module of arrays (and static configuration).
State = Any


class OrderInfo(eqx.Module):
    """Diagnostics from ``step``, stacked along a leading axis by ``run``.

    Attributes
    ----------
    step
        The State's step counter after the step: epochs done for a SOM,
        tracers placed for the walk (the start counts as 1, so the first step
        gives 2), always 0 for orderers that finish in ``init``. For a walk
        with ``direction="both"`` it adds the two halves' counts (counting the
        start once). The halves can step onto the same tracer, so it can
        exceed the number of tracers visited.

    """

    step: Int[Array, "..."]


@plum.dispatch
def strip_units(
    positions: VectorComponents,
    velocities: VectorComponents,
    metadata: StateMetadata | Mapping[str, Any] | None,
    /,
) -> tuple[dict[str, Array], dict[str, Array], None]:
    """Strip Quantity inputs into ``metadata``'s unit system: ``(q, p, usys)``.

    Plain arrays pass through with ``usys=None``; the ``unxt`` interop
    registers the Quantity version.
    """
    check_matching_keys(positions=positions, velocities=velocities)
    q = {k: jnp.asarray(v) for k, v in positions.items()}
    p = {k: jnp.asarray(v) for k, v in velocities.items()}
    return q, p, None


@plum.dispatch
def ustrip_scalar(
    x: object,
    usys: object,
    /,
    *,
    dimension: str | None = None,
) -> object:
    """Return a hyperparameter as a bare number in ``usys`` (Quantities: interop).

    ``dimension`` (e.g. ``"length"``), when given, makes a Quantity of another
    dimension an error instead of being read in that dimension's unit.
    """
    return x


@plum.dispatch
def attach_units(
    result: AbstractResult,
    positions: VectorComponents,
    velocities: VectorComponents,
    usys: None,
    /,
) -> AbstractResult:
    """Give ``project``'s result the inputs' units back (identity for arrays)."""
    return result


def static_scalar(x: object, /) -> object:
    """Turn a concrete bare scalar into a Python float, for a static field.

    Static fields must hash. ``None``, a Quantity (stripped later, by
    ``_with_usys``), a traced value and a non-scalar are kept as they are. A
    concrete array scalar becomes a float too, so it is no longer a pytree leaf
    of the orderer: to differentiate with respect to a hyperparameter, build the
    orderer inside the function being differentiated, where the value is traced.
    """
    if x is None or hasattr(x, "unit") or isinstance(x, jax.core.Tracer):
        return x
    if jnp.ndim(x) != 0:  # type: ignore[arg-type]
        return x
    return float(x)  # type: ignore[arg-type]


def _n_obs(positions: VectorComponents, /) -> int:
    return int(jnp.shape(zeroth(positions.values()))[0])


def check_fitted_size(
    visited: Array | None, n_obs: int, /, *, size: int | None = None
) -> None:
    """Reject projecting other data with a State that remembers its own.

    A State's ``visited`` marks which of the tracers it was fitted on the fit
    kept, so it only applies to those tracers. A State with no such array can
    record the number it was fitted on as ``size``.
    """
    fitted = size if visited is None else visited.shape[0]
    if fitted is not None and fitted != n_obs:
        msg = (
            f"This state was fitted on {fitted} tracers, so it applies only to "
            f"those; got {n_obs}. "
            "To order other data, project with orderer.params(state)."
        )
        raise ValueError(msg)


# Frames a warning should skip to land on the user's line: this package, and the
# plum dispatch and equinox bound-method wrappers between it and the caller. A
# fixed ``stacklevel`` can't be right for every entry point (``orderer.init``,
# ``pcf.order``, a ``ChainOrderer`` stage). Pass as ``skip_file_prefixes``.
_NOT_CALLER: tuple[str, ...] = tuple(
    str(d) + os.sep
    for d in (
        Path(__file__).parents[2],  # src/phasecurvefit
        Path(plum.__file__).parent,
        Path(eqx.__file__).parent,
    )
)


def order_by_chord(
    chord: Float[Array, " N"], weights: Float[Array, " N"] | None, /
) -> tuple[Int[Array, " N"], Float[Array, " N"]]:
    """Order tracers by ``chord``, leaving zero-weight tracers out.

    Returns ``(indices, chord)``: the tracers in ascending ``chord``, ties in
    input order, then ``-1`` for each tracer with weight 0, whose chord becomes
    NaN. A positive weight changes nothing.
    """
    if weights is None:
        return jnp.argsort(chord, stable=True).astype(jnp.int32), chord
    present = weights > 0
    order = jnp.lexsort((chord, ~present))  # present first, then by chord
    n_present = jnp.sum(present)
    indices = jnp.where(jnp.arange(order.shape[0]) < n_present, order, -1)
    return indices.astype(jnp.int32), jnp.where(present, chord, jnp.nan)


def chord_along_ordering(
    positions: VectorComponents, indices: Int[Array, " n_obs"]
) -> Float[Array, " n_obs"]:
    """Arc length along the ordered observations, in input order.

    The chord contract is "distance travelled along the curve this result
    represents". For an orderer whose curve *is* the path through the visited
    observations -- the local-flow walk -- that is the cumulative distance
    between consecutive ordered points, which is what this computes.

    An orderer that projects onto a curve should not use this: projecting is not
    the same as summing along the ordering, and such an orderer has already paid
    for the projection. The SOM and ridge orderers project onto a smooth
    backbone, and the MST onto its longest path, where summing along the
    ordering would count the scatter across the curve as length.

    Parameters
    ----------
    positions
        Phase-space positions, full arrays in input order.
    indices
        The result's ``indices``: visited observations in order, ``-1``-padded.

    Returns
    -------
    Array, shape (n_obs,)
        Arc length per observation in **input order**. Unvisited observations
        carry ``nan``, matching the ``chord`` field's contract.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from phasecurvefit._src.orderers.base import chord_along_ordering

    >>> pos = {"x": jnp.array([0.0, 1.0, 2.0, 9.0]), "y": jnp.zeros(4)}
    >>> chord_along_ordering(pos, jnp.array([0, 1, 2, -1]))
    Array([ 0.,  1.,  2., nan], dtype=float32)

    """
    indices = jnp.asarray(indices)
    n_obs = indices.shape[0]
    valid = indices >= 0
    # Gather with the padding parked on index 0 rather than compacting: a
    # boolean mask is not traceable, and `order()` is called under `jit`.
    gather = jnp.where(valid, indices, 0)
    comps = sorted(positions)
    q = jnp.stack([jnp.asarray(positions[c])[gather] for c in comps], axis=-1)
    # A step counts only between two genuinely visited observations, so the
    # parked padding contributes nothing to the cumulative length. The padding
    # repeats index 0, a zero-length step whose plain norm has a NaN gradient;
    # ``safe_norm`` is finite there, and does not overflow float32 for lengths
    # near 1e19 (kpc in metres). A NaN position stays a NaN step, so a bad
    # input shows in the chord instead of being counted as no distance.
    root = safe_norm(jnp.diff(q, axis=0))
    step = jnp.where(valid[1:] & valid[:-1], root, 0.0)
    s = jnp.concat([jnp.zeros(1, dtype=step.dtype), jnp.cumsum(step)])
    # Scatter back to input order. Unvisited entries are sent to a scratch slot
    # past the end, which is then dropped, so they cannot clobber index 0.
    scatter = jnp.where(valid, indices, n_obs)
    out = jnp.full(n_obs + 1, jnp.nan, dtype=s.dtype).at[scatter].set(s)
    return out[:n_obs]


def _check_not_empty(positions: Any, velocities: Any, /) -> None:
    if (isinstance(positions, dict) and not positions) and (
        isinstance(velocities, dict) and not velocities
    ):
        # An empty dict satisfies both the plain-array and Quantity dispatch
        # signatures equally, so plum cannot pick one and raises -- naming its
        # own internals rather than the caller's mistake. Restricted to dicts
        # specifically: ``not positions`` alone is also true for e.g. ``None``,
        # a different mistake.
        msg = (
            "positions and velocities cannot both be empty; there is nothing to order."
        )
        raise ValueError(msg)


def _strip(
    positions: Any,
    velocities: Any,
    metadata: StateMetadata | Mapping[str, Any] | None,
    /,
) -> tuple[dict[str, Array], dict[str, Array], Any]:
    """Every public call's entry: refuse empty data, then strip units."""
    _check_not_empty(positions, velocities)
    return strip_units(positions, velocities, metadata)


def _present_prior(
    prior: AbstractResult | None, weights: Float[Array, " N"] | None, /
) -> AbstractResult | None:
    """Take the zero-weight tracers out of a prior stage's ordering."""
    if prior is None or weights is None:
        return prior
    return eqx.tree_at(lambda r: r.indices, prior, drop_absent(prior.indices, weights))


class AbstractOrderer(ReprMixin, eqx.Module):
    """Base class for ordering algorithms.

    An orderer is static configuration: its fitting goes through a State (see
    the module docstring). Subclasses implement the private, plain-array
    hooks ``_init``, ``_project`` and, if they take steps, ``_step`` and
    ``num_steps``; the public methods strip units, validate the inputs and
    call them.

    Every public method takes the data ``(positions, velocities)`` and the
    keywords ``weights``, ``position_errors``, ``velocity_errors`` and
    ``metadata``.

    ``weights`` are optional per-observation multiplicities, shape
    ``(n_obs,)``: dimensionless, finite and non-negative, with at least one
    positive. A tracer of weight ``w`` counts like ``w`` identical copies of
    it, and a tracer of weight 0 is absent: no orderer fits it or visits it,
    so it is ``-1`` in the result's ``indices``. Its position and velocity may
    be NaN or inf: the public methods hand the hooks a present tracer's values
    in its place, and the result carries the caller's. Between positive weights,
    orderers that fit a density (``SOMOrderer``, ``RidgeOrderer``) use them,
    and the nearest-neighbour orderers (``LocalFlowOrderer``, ``MSTOrderer``)
    give the same ordering for any positive weights as for none.

    ``position_errors`` and ``velocity_errors`` are optional 1-sigma
    measurement errors, per tracer and per component, in the data's units
    (dicts with the positions' or velocities' keys). They are a separate
    thing from weights and are never turned into weights. No orderer uses
    them yet: every call accepts them, and ``project`` validates them and
    carries them on its result, with the weights, so
    :class:`~phasecurvefit.nn.TrackTrainer` sees them.

    ``prior`` is an optional result from a previous ordering stage. An orderer
    that can refine a prior ordering uses it: ``SOMOrderer`` fits the tracers
    it visited, ``LocalFlowOrderer`` takes its start index from it. An orderer
    that restricts itself to the tracers ``prior`` visited must not reintroduce
    ones it left unvisited. A tracer of weight 0 counts as unvisited by
    ``prior``, whether or not that stage was given the weights.
    """

    # --- the plain-array hooks subclasses implement ---------------------------

    @abc.abstractmethod
    def _init(
        self,
        key: PRNGKeyArray,
        q: dict[str, Array],
        p: dict[str, Array],
        prior: AbstractResult | None,
        weights: Float[Array, " N"] | None,
        /,
    ) -> State: ...

    def _step(
        self,
        state: State,
        q: dict[str, Array],  # noqa: ARG002
        p: dict[str, Array],  # noqa: ARG002
        weights: Float[Array, " N"] | None,  # noqa: ARG002
        /,
    ) -> tuple[State, OrderInfo]:
        """Advance ``state`` once; a no-op for orderers that finish in ``init``."""
        return state, OrderInfo(step=jnp.zeros((), jnp.int32))

    def _run(
        self,
        state: State,
        q: dict[str, Array],
        p: dict[str, Array],
        num_steps: int,
        weights: Float[Array, " N"] | None,
        /,
    ) -> tuple[State, OrderInfo]:
        """``num_steps`` of ``_step`` in a jitted ``lax.scan``."""
        if num_steps == 0:  # static: nothing to compile
            # Trace one step without running it, so the data is checked as it is
            # for any other count.
            jax.eval_shape(lambda s: self._step(s, q, p, weights), state)
            return state, OrderInfo(step=jnp.zeros((0,), jnp.int32))
        return _scan_steps(self, state, q, p, num_steps, weights)

    @abc.abstractmethod
    def _project(
        self,
        state: State,
        q: dict[str, Array],
        p: dict[str, Array],
        prior: AbstractResult | None,
        weights: Float[Array, " N"] | None,
        /,
    ) -> OrderingResult: ...

    def _with_usys(self, usys: object, /) -> "AbstractOrderer":  # noqa: ARG002
        """Return this orderer with Quantity hyperparameters stripped into ``usys``."""
        return self

    def num_steps(self, n_obs: int, /) -> int:  # noqa: ARG002
        """Count the steps ``run`` takes from ``init`` to a finished fit of ``n_obs``.

        0 for orderers that finish in ``init`` (``MSTOrderer``,
        ``RidgeOrderer``); ``n_epochs`` for ``SOMOrderer``; the walk's maximum
        length for ``LocalFlowOrderer``. :func:`~phasecurvefit.order` runs this
        many.
        """
        return 0

    # --- the public API ---------------------------------------------------------

    def init(
        self,
        key: PRNGKeyArray | None,
        positions: VectorComponents,
        velocities: VectorComponents,
        /,
        *,
        prior: AbstractResult | None = None,
        weights: Float[Array, " n_obs"] | None = None,
        position_errors: VectorComponents | None = None,  # noqa: ARG002
        velocity_errors: VectorComponents | None = None,  # noqa: ARG002
        metadata: StateMetadata | Mapping[str, Any] | None = None,
    ) -> State:
        """Start a State for these tracers.

        ``key`` (``None``: ``jax.random.key(0)``) seeds any random draw, such
        as ``RidgeOrderer``'s subsample. ``prior`` is a previous stage's result.
        The errors are accepted for a uniform signature and not used.
        """
        q, p, usys = _strip(positions, velocities, metadata)
        weights = None if weights is None else check_weights(weights, _n_obs(q))
        q, p = fill_absent((q, p), weights)
        prior = _present_prior(prior, weights)
        key = jr.key(0) if key is None else key
        return self._with_usys(usys)._init(key, q, p, prior, weights)  # noqa: SLF001

    def step(
        self,
        state: State,
        positions: VectorComponents,
        velocities: VectorComponents,
        /,
        *,
        weights: Float[Array, " n_obs"] | None = None,
        position_errors: VectorComponents | None = None,  # noqa: ARG002
        velocity_errors: VectorComponents | None = None,  # noqa: ARG002
        metadata: StateMetadata | Mapping[str, Any] | None = None,
    ) -> tuple[State, OrderInfo]:
        """Advance ``state`` by one step.

        Pass the same data, weights and ``metadata`` the state was started on:
        the state holds bare numbers in that unit system and does not record it.
        """
        q, p, usys = _strip(positions, velocities, metadata)
        weights = None if weights is None else check_weights(weights, _n_obs(q))
        q, p = fill_absent((q, p), weights)
        return self._with_usys(usys)._step(state, q, p, weights)  # noqa: SLF001

    def run(
        self,
        state: State,
        positions: VectorComponents,
        velocities: VectorComponents,
        /,
        num_steps: SupportsIndex,
        *,
        weights: Float[Array, " n_obs"] | None = None,
        position_errors: VectorComponents | None = None,  # noqa: ARG002
        velocity_errors: VectorComponents | None = None,  # noqa: ARG002
        metadata: StateMetadata | Mapping[str, Any] | None = None,
    ) -> tuple[State, OrderInfo]:
        """Advance ``state`` by ``num_steps`` steps (a static int).

        Equal to ``num_steps`` calls of ``step``, so a run split into chunks
        ends where one run would. The info is stacked along a leading axis.
        """
        num_steps = operator.index(num_steps)  # a numpy integer is fine too
        if num_steps < 0:
            msg = f"num_steps must be non-negative, got {num_steps}."
            raise ValueError(msg)
        q, p, usys = _strip(positions, velocities, metadata)
        weights = None if weights is None else check_weights(weights, _n_obs(q))
        q, p = fill_absent((q, p), weights)
        return self._with_usys(usys)._run(state, q, p, num_steps, weights)  # noqa: SLF001

    def project(
        self,
        state: State,
        positions: VectorComponents,
        velocities: VectorComponents,
        /,
        *,
        prior: AbstractResult | None = None,
        weights: Float[Array, " n_obs"] | None = None,
        position_errors: VectorComponents | None = None,
        velocity_errors: VectorComponents | None = None,
        metadata: StateMetadata | Mapping[str, Any] | None = None,
    ) -> OrderingResult:
        """Order tracers with ``state``, without changing it.

        With the State itself, ``positions`` and ``velocities`` must be the
        tracers it was fitted on, and the result is what
        :func:`~phasecurvefit.order` returns. A different number of tracers is
        refused (except by the ridge, whose state holds no per-tracer data);
        other data of the same number is not detected. With
        ``params(state)``, any tracers are ordered by projecting them onto what
        was learned. Either way, pass the ``metadata`` the state was fitted
        with: the state holds bare numbers in that unit system and does not
        record it. Pass the
        ``weights`` it was fitted with too: a stage that uses them in its
        membership (the SOM with an ``outlier_mixture``) keeps a different set
        of tracers without them, and the ridge and the plain SOM order the
        tracers of weight 0 again.
        """
        q, p, usys = _strip(positions, velocities, metadata)
        n = _n_obs(q)
        weights = None if weights is None else check_weights(weights, n)
        position_errors = check_position_errors(position_errors, positions)
        velocity_errors = check_velocity_errors(velocity_errors, velocities)
        filled = fill_absent((q, p), weights)
        prior = _present_prior(prior, weights)
        result = self._with_usys(usys)._project(state, *filled, prior, weights)  # noqa: SLF001
        result = dataclasses.replace(
            result,
            positions=q,  # as given, not the filled ones
            velocities=p,
            weights=weights,
            position_errors=position_errors,
            velocity_errors=velocity_errors,
        )
        return attach_units(result, positions, velocities, usys)

    def params(self, state: State, /) -> State:
        """Return the part of ``state`` that applies to any data.

        The same State with what only applies to the tracers it was fitted on
        (which of them it kept, the walk's own visit order) dropped, so
        ``project(params, q_new, p_new)`` orders other data.
        """
        if hasattr(state, "visited"):
            return dataclasses.replace(state, visited=None)
        return state

    def __or__(self, other: "AbstractOrderer") -> "AbstractOrderer":
        """Compose two orderers into a :class:`ChainOrderer`."""
        # Lazy import: chain imports AbstractOrderer from this module.
        from phasecurvefit._src.orderers.chain import ChainOrderer  # noqa: PLC0415

        return ChainOrderer(self, other)


@eqx.filter_jit
def _scan_steps(
    orderer: AbstractOrderer,
    state: State,
    q: dict[str, Array],
    p: dict[str, Array],
    num_steps: int,
    weights: Float[Array, " N"] | None,
    /,
) -> tuple[State, OrderInfo]:
    """Scan ``orderer._step`` ``num_steps`` times, as one compiled program."""
    dynamic, static = eqx.partition(state, eqx.is_array)

    def body(carry: State, _: None) -> tuple[State, OrderInfo]:
        new, info = orderer._step(eqx.combine(carry, static), q, p, weights)  # noqa: SLF001
        return eqx.partition(new, eqx.is_array)[0], info

    dynamic, info = jax.lax.scan(body, dynamic, None, length=num_steps)
    return eqx.combine(dynamic, static), info


def order(
    positions: VectorComponents,
    velocities: VectorComponents,
    orderer: AbstractOrderer | None = None,
    /,
    *,
    key: PRNGKeyArray | None = None,
    prior: AbstractResult | None = None,
    weights: Float[Array, " n_obs"] | None = None,
    position_errors: VectorComponents | None = None,
    velocity_errors: VectorComponents | None = None,
    metadata: StateMetadata | Mapping[str, Any] | None = None,
) -> AbstractResult:
    """Order tracers with ``orderer``: ``init``, ``run`` to the end, ``project``.

    With no ``orderer``, ``order(positions, velocities)`` runs the default: an
    MST backbone ordering refined by a 15-prototype SOM
    (``MSTOrderer(...) | SOMOrderer(n_prototypes=15)``), oriented along the
    velocities and bridging any gap in the path rather than dropping a side of
    it. It needs at least 15 tracers and takes no ``prior`` (a ``ValueError``
    says so for either). Pass any
    :class:`~phasecurvefit.orderers.AbstractOrderer` -- e.g. ``MSTOrderer()``
    for a few tracers, or ``LocalFlowOrderer()`` for the velocity-following walk
    -- to select a different algorithm.

    With an orderer this is ``orderer.init``, then ``orderer.run`` for
    ``orderer.num_steps(n_obs)`` steps, then ``orderer.project``, so it equals
    calling those yourself. ``key`` seeds the orderer's random draws, if any.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import phasecurvefit as pcf

    The default is an MST backbone refined by a SOM, oriented along the
    velocity:

    >>> ang = jnp.linspace(0.0, jnp.pi, 40)
    >>> arc = {"x": jnp.cos(ang), "y": jnp.sin(ang)}
    >>> flow = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}
    >>> res = pcf.order(arc, flow)
    >>> res.indices[:5]
    Array([0, 1, 2, 3, 4], dtype=int32)
    >>> res.gamma_range  # the walk's would be (0.0, 1.0)
    (-1.0, 1.0)

    Three tracers are too few for the SOM, so pass an orderer, e.g. the MST
    alone or the velocity-following walk:

    >>> q = {"x": jnp.array([0.0, 1.0, 2.0])}
    >>> p = {"x": jnp.array([1.0, 1.0, 1.0])}
    >>> mst = pcf.orderers.MSTOrderer(orient_by_velocity=True)
    >>> pcf.order(q, p, mst).indices
    Array([0, 1, 2], dtype=int32)

    >>> res = pcf.order(q, p, pcf.orderers.LocalFlowOrderer(metric_scale=1.0))
    >>> res.indices
    Array([0, 1, 2], dtype=int32)

    The same, step by step:

    >>> walk = pcf.orderers.LocalFlowOrderer(metric_scale=1.0)
    >>> state = walk.init(None, q, p)
    >>> state, info = walk.run(state, q, p, walk.num_steps(3))
    >>> walk.project(state, q, p).indices
    Array([0, 1, 2], dtype=int32)

    ``weights`` gives each tracer a weight, e.g. the density at each pixel of a
    density field. Orderers that can use them do, and the result carries them
    on to :class:`~phasecurvefit.nn.TrackTrainer`:

    >>> mst = pcf.orderers.MSTOrderer()
    >>> pcf.order(q, p, mst, weights=jnp.array([1.0, 2.0, 1.0])).weights
    Array([1., 2., 1.], dtype=float32)

    """
    _check_not_empty(positions, velocities)
    kw: dict[str, Any] = {"weights": weights, "metadata": metadata}
    if orderer is None:
        # Lazy import: the default chains orderers that import this module.
        from phasecurvefit._src.orderers.defaults import (  # noqa: PLC0415
            N_PROTOTYPES,
            default_orderer,
        )

        if prior is not None:
            # The default is MST | SOM: the MST cannot refine a prior ordering,
            # and the SOM is fed the MST's. Dropping ``prior`` silently would
            # change the answer without telling the caller.
            msg = (
                "`prior` is not used by the default orderer (MST | SOM); "
                "pass an explicit orderer that takes it, e.g. "
                "`pcf.orderers.LocalFlowOrderer()`."
            )
            raise ValueError(msg)
        # An input with no arrays (e.g. None) is left to dispatch, which names
        # the type error.
        leaves = jax.tree.leaves(positions)
        n = int(jnp.shape(leaves[0])[0]) if leaves else N_PROTOTYPES
        if leaves and weights is not None:
            present = check_weights(weights, n) > 0
            if not isinstance(present, jax.core.Tracer):  # else `n` is all we know
                n = int(present.sum())
        if n < N_PROTOTYPES:
            msg = (
                f"the default orderer (MST | SOM) needs at least {N_PROTOTYPES} "
                f"tracers of positive weight for its SOM, got {n}; pass an "
                "orderer, e.g. `pcf.orderers.MSTOrderer()`."
            )
            raise ValueError(msg)
        orderer = default_orderer()
    state = orderer.init(key, positions, velocities, prior=prior, **kw)
    n = int(jnp.shape(zeroth(positions.values()))[0])
    state, _ = orderer.run(state, positions, velocities, orderer.num_steps(n), **kw)
    return orderer.project(
        state,
        positions,
        velocities,
        prior=prior,
        position_errors=position_errors,
        velocity_errors=velocity_errors,
        **kw,
    )
