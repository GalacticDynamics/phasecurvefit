"""Sequential composition of orderers.

``ChainOrderer`` runs its stages in order, threading each stage's result into
the next as ``prior``::

    pcf.order(q, p, MSTOrderer(k=10) | LocalFlowOrderer())

``init`` fits every stage but the last to the end and starts the last; ``step``
and ``run`` advance the last stage; ``project`` threads the priors through every
stage again.
"""

__all__: tuple[str, ...] = ("ChainOrderer", "ChainState")

import warnings

import equinox as eqx
import jax.random as jr
from jaxtyping import Array, Float, PRNGKeyArray

from .base import AbstractOrderer, OrderInfo, State
from phasecurvefit._src.abstract_result import AbstractResult


class ChainState(eqx.Module):
    """One State per stage of a :class:`ChainOrderer`."""

    stages: tuple[State, ...]


class ChainOrderer(AbstractOrderer):
    """Run several orderers in sequence, threading results forward.

    Parameters
    ----------
    *stages
        The orderers to run, in order. Nested chains are flattened, so
        ``a | b | c`` yields one three-stage chain rather than a nest.

    Notes
    -----
    Each stage draws from its own key, split from the ``key`` given to
    ``init`` or ``order``. A ``RidgeOrderer`` that subsamples (above 2000
    samples for its bandwidth, 10 000 for its backbone) therefore draws a
    different subsample as a stage than it does standalone.

    Every stage gets the same ``weights``, so a tracer of weight 0 is absent
    from all of them. ``position_errors`` and ``velocity_errors`` are
    validated and carried on the result; no stage uses them.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import phasecurvefit as pcf

    >>> pos = {"x": jnp.linspace(0.0, 3.0, 4), "y": jnp.zeros(4)}
    >>> vel = {"x": jnp.ones(4), "y": jnp.zeros(4)}

    >>> chain = pcf.orderers.ChainOrderer(
    ...     pcf.orderers.LocalFlowOrderer(), pcf.orderers.LocalFlowOrderer()
    ... )
    >>> pcf.order(pos, vel, chain).indices
    Array([0, 1, 2, 3], dtype=int32)

    The ``|`` operator builds the same thing, and flattens:

    >>> chain = pcf.orderers.LocalFlowOrderer() | pcf.orderers.LocalFlowOrderer()
    >>> len(chain.stages)
    2

    """

    # A pytree field, not static: a stage may hold an array or Quantity
    # hyperparameter (``LocalFlowOrderer.metric_scale``), and equinox warns on
    # arrays in a static field.
    stages: tuple[AbstractOrderer, ...]

    def __init__(self, *stages: AbstractOrderer) -> None:
        flat = tuple(
            s
            for stage in stages
            for s in (stage.stages if isinstance(stage, ChainOrderer) else (stage,))
        )
        if not flat:
            msg = "ChainOrderer requires at least one stage."
            raise ValueError(msg)
        self.stages = flat

    def _with_usys(self, usys: object, /) -> "ChainOrderer":
        return ChainOrderer(*(s._with_usys(usys) for s in self.stages))  # noqa: SLF001

    def num_steps(self, n_obs: int, /) -> int:
        """Return the last stage's: ``init`` already ran the others to the end."""
        return self.stages[-1].num_steps(n_obs)

    def _init(
        self,
        key: PRNGKeyArray,
        q: dict[str, Array],
        p: dict[str, Array],
        prior: AbstractResult | None,
        weights: Float[Array, " N"] | None,
        /,
    ) -> ChainState:
        """Fit every stage but the last, each fed the one before as ``prior``."""
        n = int(next(iter(q.values())).shape[0])
        keys = jr.split(key, len(self.stages))
        states = []
        for stage, k in zip(self.stages[:-1], keys[:-1], strict=True):
            st = stage._init(k, q, p, prior, weights)  # noqa: SLF001
            st, _ = stage._run(st, q, p, stage.num_steps(n), weights)  # noqa: SLF001
            states.append(st)
            # project runs this again, and warns there: do not warn twice.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                prior = stage._project(st, q, p, prior, weights)  # noqa: SLF001
        states.append(self.stages[-1]._init(keys[-1], q, p, prior, weights))  # noqa: SLF001
        return ChainState(stages=tuple(states))

    def _step(
        self,
        state: ChainState,
        q: dict[str, Array],
        p: dict[str, Array],
        weights: Float[Array, " N"] | None,
        /,
    ) -> tuple[ChainState, OrderInfo]:
        last, info = self.stages[-1]._step(state.stages[-1], q, p, weights)  # noqa: SLF001
        return ChainState(stages=(*state.stages[:-1], last)), info

    def _run(
        self,
        state: ChainState,
        q: dict[str, Array],
        p: dict[str, Array],
        num_steps: int,
        weights: Float[Array, " N"] | None,
        /,
    ) -> tuple[ChainState, OrderInfo]:
        last, info = self.stages[-1]._run(  # noqa: SLF001
            state.stages[-1], q, p, num_steps, weights
        )
        return ChainState(stages=(*state.stages[:-1], last)), info

    def _project(
        self,
        state: ChainState,
        q: dict[str, Array],
        p: dict[str, Array],
        prior: AbstractResult | None,
        weights: Float[Array, " N"] | None,
        /,
    ) -> AbstractResult:
        """Project with each stage in turn, feeding its result to the next."""
        for stage, st in zip(self.stages, state.stages, strict=True):
            prior = stage._project(st, q, p, prior, weights)  # noqa: SLF001
        assert prior is not None  # noqa: S101  # __init__ rejects zero stages
        return prior

    def params(self, state: ChainState, /) -> ChainState:
        """Each stage's params."""
        return ChainState(
            stages=tuple(
                s.params(st) for s, st in zip(self.stages, state.stages, strict=True)
            )
        )
