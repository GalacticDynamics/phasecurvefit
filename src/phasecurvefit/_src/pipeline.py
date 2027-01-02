r"""`TrackPipeline`: ordering and track training as one State-based fit.

A `TrackPipeline` is static configuration: an orderer, a
`~phasecurvefit.nn.TrackTrainer` and a `~phasecurvefit.nn.Plan`. A fit goes
through a `FitState`, which holds the orderer's State, the trainer's
`~phasecurvefit.nn.TrainState` and two hashes:

- `TrackPipeline.init` starts it, `TrackPipeline.run` (or `TrackPipeline.step`,
  one epoch) advances it, and `TrackPipeline.fit` does both for the whole plan;
- `TrackPipeline.project`, `TrackPipeline.encode` and `TrackPipeline.result`
  apply it to data, from the state or from `TrackPipeline.params`, the part of
  it that applies to any data;
- `TrackPipeline.restart` starts a phase again from where the one before it
  ended.

The data, weights and errors are arguments of every call and are never stored.
The state holds an exact, order-sensitive hash of them instead, so a run on
other data raises. `bootstrap` fits the pipeline to bootstrap resamples, as one
vmapped program, and returns a `TrackEnsemble`.
"""

__all__: tuple[str, ...] = (
    "FitInfo",
    "FitParams",
    "FitState",
    "TrackEnsemble",
    "TrackPipeline",
    "bootstrap",
)

import dataclasses
import operator
import zlib
from collections.abc import Callable, Mapping
from typing import Any, Final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray, UInt32

from zeroth import zeroth

from phasecurvefit._src._repr import ReprMixin
from phasecurvefit._src.algorithm import StateMetadata
from phasecurvefit._src.custom_types import VectorComponents
from phasecurvefit._src.nn.normalize import AbstractNormalizer
from phasecurvefit._src.nn.plan import Plan
from phasecurvefit._src.nn.result import TrackResult
from phasecurvefit._src.nn.track_net import Decoder
from phasecurvefit._src.nn.track_trainer import (
    AlreadyDoneError,
    Projection,
    TrackTrainer,
    TrainInfo,
    TrainParams,
)
from phasecurvefit._src.nn.train_state import _PHASES, TrainState
from phasecurvefit._src.orderers.base import (
    AbstractOrderer,
    OrderInfo,
    State,
    strip_units,
    ustrip_scalar,
)
from phasecurvefit._src.orderers.defaults import default_orderer
from phasecurvefit._src.orderers.result import OrderingResult
from phasecurvefit._src.som import SOMMixture
from phasecurvefit._src.tracks.track import AbstractTrack, NNTrack

type Stage = Literal["order", "encoder", "decoder", "joint"]

_STAGES: tuple[Stage, ...] = ("order", *_PHASES)

# --- hashing -----------------------------------------------------------------

_GOLDEN = 0x9E3779B9


def _fmix(h: Array, /) -> Array:
    """MurmurHash3's 32-bit finaliser, elementwise on ``uint32``."""
    h = h ^ (h >> 16)
    h = h * jnp.uint32(0x85EBCA6B)
    h = h ^ (h >> 13)
    h = h * jnp.uint32(0xC2B2AE35)
    return h ^ (h >> 16)


def _bits(x: Array, /) -> UInt32[Array, " M"]:
    """Return the raw bits of ``x`` as a flat ``uint32`` array, NaNs made equal."""
    x = jnp.asarray(x)
    if jnp.issubdtype(x.dtype, jnp.floating):
        x = jnp.where(jnp.isnan(x), jnp.asarray(jnp.nan, x.dtype), x)
    if x.dtype == jnp.bool_:
        x = x.astype(jnp.uint8)
    size = x.dtype.itemsize
    if size >= 4:  # 8-byte types bitcast to pairs of uint32
        return jax.lax.bitcast_convert_type(x, jnp.uint32).ravel()
    uint = jnp.uint8 if size == 1 else jnp.uint16
    return jax.lax.bitcast_convert_type(x, uint).astype(jnp.uint32).ravel()


def tree_hash(tree: Any, /) -> UInt32[Array, ""]:
    """Return an exact, order-sensitive ``uint32`` hash of the arrays in ``tree``.

    Every bit of every array counts, weighted by its position, so reordering
    rows changes the hash. NaNs hash alike whatever their payload. The tree's
    structure counts too: a ``None`` is not the same as an array of ones. It
    traces under ``jit`` and ``vmap``. It is not a cryptographic hash.
    """
    leaves, treedef = jax.tree.flatten(eqx.filter(tree, eqx.is_array))
    # crc32, not hash(): the hash of a checkpoint must not change between runs.
    h = _fmix(jnp.uint32(zlib.crc32(str(treedef).encode())))
    for j, leaf in enumerate(leaves):
        b = _bits(leaf)
        i = jnp.arange(b.shape[0], dtype=jnp.uint32)
        leaf_h = jnp.sum(_fmix(b + i * jnp.uint32(_GOLDEN)), dtype=jnp.uint32)
        h = _fmix(h ^ (leaf_h + jnp.uint32(j + 1) * jnp.uint32(_GOLDEN)))
    return h


def _strip_errors(errors: VectorComponents | None, usys: Any, /) -> Any:
    if errors is None:
        return None
    return {k: jnp.asarray(ustrip_scalar(v, usys)) for k, v in errors.items()}


def _data_hash(
    q: VectorComponents,
    p: VectorComponents,
    weights: Float[Array, " N"] | None,
    position_errors: VectorComponents | None,
    velocity_errors: VectorComponents | None,
    metadata: StateMetadata | None,
    /,
) -> UInt32[Array, ""]:
    """Hash the data in ``metadata``'s unit system.

    The hash is exact, so the same data given in another unit hash equal only
    when the conversion into the unit system rounds to the same bits; it often
    does not (kpc and pc, say). Integer and float weights hash differently.
    """
    qs, ps, usys = strip_units(q, p, metadata)
    return tree_hash(
        (
            qs,
            ps,
            None if weights is None else jnp.asarray(weights),
            _strip_errors(position_errors, usys),
            _strip_errors(velocity_errors, usys),
        )
    )


def _is_concrete(x: Any, /) -> bool:
    return not isinstance(x, jax.core.Tracer)


_NEW_DATA = (
    "the data differ from those the state was started on (values, order, "
    "weights, errors or units); pass the same data, or allow_new_data=True to "
    "train on other data on purpose."
)


def _guard(x: Any, bad: Array, msg: str, /) -> Any:
    """Return ``x``, raising ``msg`` if ``bad``: now if concrete, else when run.

    Under ``jit`` the check is tied to ``x``, so it runs whenever ``x`` is used.
    """
    if _is_concrete(bad):
        if bool(bad):
            raise ValueError(msg)
        return x
    return eqx.error_if(x, bad, msg)


def _n_obs(q: VectorComponents, /) -> int:
    return int(jnp.shape(zeroth(q.values()))[0])


# --- states, params and info --------------------------------------------------


class FitState(eqx.Module):
    """Everything a `TrackPipeline` fit carries from one call to the next.

    It has one pytree structure for its whole life, so it can be an argument or
    a result of an ``eqx.filter_jit`` function, and ``eqx.filter_vmap`` can
    batch it. Build one with `TrackPipeline.init`.

    Attributes
    ----------
    order
        The orderer's State, e.g. a `~phasecurvefit.orderers.ChainState` of an
        `~phasecurvefit.orderers.MSTState` and a
        `~phasecurvefit.orderers.SOMState`.
    train
        The `~phasecurvefit.nn.TrainState` of the networks.
    order_done
        Steps of the orderer run so far (epochs, for a SOM).
    data_hash
        Hash of the positions, velocities, weights and errors the state was
        started on, in its unit system. `TrackPipeline.run` checks it.
    order_hash
        Hash of the orderer's State the networks' targets came from, set when
        the first network epoch runs and checked by every later one.
    usys
        The unit system of Quantity data, or ``None`` for plain arrays. Static.

    """

    order: State
    train: TrainState
    order_done: Int[Array, ""]
    data_hash: UInt32[Array, ""]
    order_hash: UInt32[Array, ""]
    usys: Any = eqx.field(static=True, default=None)


class FitParams(eqx.Module):
    """The part of a `FitState` that applies to any data; from `TrackPipeline.params`.

    It is what to save, to project other data with, or to start another fit
    from (``from_params`` of `TrackPipeline.init`). The networks do not depend
    on the number of tracers; the orderer's part can (an MST backbone has one
    vertex per tracer it was fitted on).

    Attributes
    ----------
    order
        The orderer's params (``orderer.params(state)``), or ``None`` when
        `TrackPipeline.params` was asked for the networks only.
    nn
        The networks' `~phasecurvefit.nn.TrainParams`.
    usys
        The unit system of the data the fit was made on, or ``None``. Static.

    """

    order: State | None
    nn: TrainParams
    usys: Any = eqx.field(static=True, default=None)


class FitInfo(eqx.Module):
    """Diagnostics of `TrackPipeline.run`, `TrackPipeline.step` and `TrackPipeline.fit`.

    Attributes
    ----------
    order
        The orderer's `~phasecurvefit.orderers.OrderInfo`, one entry per step.
    train
        The networks' `~phasecurvefit.nn.TrainInfo`, one entry per epoch.

    """

    order: OrderInfo
    train: TrainInfo


def _empty_info(dtype: Any, /) -> tuple[OrderInfo, TrainInfo]:
    return (
        OrderInfo(step=jnp.zeros((0,), jnp.int32)),
        TrainInfo(
            loss=jnp.zeros((0,), dtype=dtype), phase=jnp.zeros((0,), dtype=jnp.int32)
        ),
    )


def _check_counts(num_epochs: Mapping[str, int], /) -> dict[str, int]:
    unknown = set(num_epochs) - set(_STAGES)
    if unknown:
        msg = f"num_epochs has unknown stages {sorted(unknown)}; use {_STAGES}."
        raise ValueError(msg)
    counts: dict[str, int] = {s: operator.index(num_epochs.get(s, 0)) for s in _STAGES}
    for s, n in counts.items():
        if n < 0:
            msg = f"num_epochs[{s!r}] must be non-negative, got {n}."
            raise ValueError(msg)
    return counts


# --- the pipeline ---------------------------------------------------------------


class TrackPipeline(ReprMixin, eqx.Module):
    r"""Order tracers and fit a smooth track through them, as one State-based fit.

    A pipeline is static configuration: the orderer, the
    `~phasecurvefit.nn.TrackTrainer` and the `~phasecurvefit.nn.Plan`. It holds
    no data and no state, so build it once and reuse it.

    Parameters
    ----------
    orderer
        The ordering stage. ``None`` (the default) is an MST backbone refined by
        a 15-prototype SOM that leaves out tracers its mixture calls background
        (``SOMOrderer(outlier_mixture=SOMMixture())``); it needs at least 15
        tracers.
    trainer
        The `~phasecurvefit.nn.TrackTrainer`. ``None`` uses its defaults.
    plan
        Steps of each stage, a `~phasecurvefit.nn.Plan`. ``None`` is ``Plan()``:
        the orderer's own steps, then 800 encoder, 100 decoder and 200 joint
        epochs.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import jax.random as jr
    >>> import phasecurvefit as pcf

    >>> ang = jnp.linspace(0.0, jnp.pi, 60)
    >>> q = {"x": 5.0 * jnp.cos(ang), "y": 5.0 * jnp.sin(ang)}
    >>> p = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}
    >>> pipe = pcf.TrackPipeline(plan=pcf.Plan(encoder=5, decoder=5, joint=5))
    >>> state, info = pipe.fit(jr.key(0), q, p)
    >>> info.train.loss.shape
    (15,)
    >>> fit = pipe.result(state, q, p)
    >>> fit(jnp.linspace(*fit.track_range, 3))["x"].shape
    (3,)

    Five more joint epochs, on the same data:

    >>> state, more = pipe.run(state, q, p, num_epochs={"joint": 5})
    >>> state.train.done.tolist()
    [5, 5, 10]

    """

    orderer: AbstractOrderer
    trainer: TrackTrainer
    plan: Plan

    def __init__(
        self,
        orderer: AbstractOrderer | None = None,
        trainer: TrackTrainer | None = None,
        plan: Plan | None = None,
    ) -> None:
        self.orderer = (
            default_orderer(outlier_mixture=SOMMixture())
            if orderer is None
            else orderer
        )
        self.trainer = TrackTrainer() if trainer is None else trainer
        self.plan = Plan() if plan is None else plan

    def replace(self, **changes: Any) -> "TrackPipeline":
        """Return a copy with some of ``orderer``, ``trainer`` and ``plan`` changed."""
        return dataclasses.replace(self, **changes)

    def _n_order(self, n_obs: int, plan: Plan, /) -> int:
        n = plan.order
        return self.orderer.num_steps(n_obs) if n is None else n

    # --- fitting ----------------------------------------------------------------

    def init(
        self,
        key: PRNGKeyArray,
        q: VectorComponents,
        p: VectorComponents,
        /,
        *,
        decoder: Decoder = None,
        from_params: FitParams | None = None,
        normalizer: Literal["auto", "refit"] | AbstractNormalizer = "auto",
        weights: Float[Array, " N"] | None = None,
        position_errors: VectorComponents | None = None,
        velocity_errors: VectorComponents | None = None,
        metadata: StateMetadata | None = None,
    ) -> FitState:
        r"""Start a fit: the orderer's State and the networks', at step 0.

        Parameters
        ----------
        key
            Split once for the orderer and once for the networks (their initial
            weights and every epoch's key). ``run`` takes no key.
        q, p
            Positions and velocities, dicts with matching keys, or Quantity
            dicts with ``metadata``.
        decoder
            The track net: ``None`` (a q-only `~phasecurvefit.nn.TrackNet`), a
            module such as a `~phasecurvefit.nn.PhaseSpaceTrackNet`, or a
            callable that returns one from ``decoder(key=...)``, such as
            ``functools.partial(FourierTrackNet, out_size=2)``, for fresh
            weights per key.
        from_params
            `FitParams` of an earlier fit to start the networks from: their
            weights and normalizer are copied, with fresh optimizer states and
            counters. The orderer is fitted afresh. ``metadata`` defaults to
            the unit system of the params.
        normalizer
            ``"auto"`` fits the normalizer to ``q`` and ``p``, or keeps the one
            of ``from_params``; ``"refit"`` always fits it. Or a normalizer.
        weights
            Per-tracer weights, e.g. the density at each pixel of a density
            field.
        position_errors, velocity_errors
            Per-tracer 1-sigma measurement errors, dicts with the positions'
            and velocities' keys, in their units. Only the joint phase uses
            them; see `~phasecurvefit.nn.TrackTrainer.prepare`.
        metadata
            A `~phasecurvefit.StateMetadata` with the unit system of Quantity
            data.

        Returns
        -------
        FitState
            Pass the same data, weights and errors to every later call.

        """
        if metadata is None and from_params is not None and from_params.usys:
            metadata = StateMetadata(usys=from_params.usys)
        _, _, usys = strip_units(q, p, metadata)
        key_order, key_train = jr.split(key)
        okw: dict[str, Any] = {"weights": weights, "metadata": metadata}
        ostate = self.orderer.init(key_order, q, p, **okw)
        # Training needs an ordering only for its gamma range, which is static.
        ordering = self.orderer.project(ostate, q, p, **okw)
        train = self.trainer.init(
            key_train,
            q,
            p,
            ordering,
            plan=self.plan,
            decoder=decoder,
            normalizer=normalizer,
            from_params=None if from_params is None else from_params.nn,
        )
        return FitState(
            order=ostate,
            train=train,
            order_done=jnp.zeros((), jnp.int32),
            data_hash=_data_hash(
                q, p, weights, position_errors, velocity_errors, metadata
            ),
            order_hash=jnp.zeros((), jnp.uint32),
            usys=usys,
        )

    def fit(
        self,
        key: PRNGKeyArray,
        q: VectorComponents,
        p: VectorComponents,
        /,
        **init_kw: Any,
    ) -> tuple[FitState, FitInfo]:
        """`init`, then `run` the whole plan. It traces under ``jit`` and ``vmap``.

        ``init_kw`` are the keywords of `init`; the weights and errors among
        them go to `run` too. ``exclude`` (see `run`) is the one keyword that
        only `run` takes.
        """
        exclude = init_kw.pop("exclude", None)
        state = self.init(key, q, p, **init_kw)
        counts: dict[str, int] = dict(zip(_PHASES, self.plan.counts, strict=True))
        counts["order"] = self._n_order(_n_obs(q), self.plan)
        data_kw = {
            k: init_kw.get(k) for k in ("weights", "position_errors", "velocity_errors")
        }
        # The state was just made from this data: no need to hash it again.
        return self.run(
            state,
            q,
            p,
            num_epochs=counts,
            allow_new_data=True,
            exclude=exclude,
            **data_kw,
        )

    def run(
        self,
        state: FitState,
        q: VectorComponents,
        p: VectorComponents,
        /,
        *,
        num_epochs: Mapping[str, int] | None = None,
        weights: Float[Array, " N"] | None = None,
        position_errors: VectorComponents | None = None,
        velocity_errors: VectorComponents | None = None,
        exclude: Bool[Array, " N"] | None = None,
        allow_new_data: bool = False,
    ) -> tuple[FitState, FitInfo]:
        """Advance the fit: finish the plan, or run some more steps of some stages.

        Stages run in order: the orderer (``"order"``), then the encoder, decoder
        and joint phases of the networks. The networks train on the orderer's
        ordering as it stands when they start, so the orderer cannot step once
        they have.

        Parameters
        ----------
        state
            From `init`, or an earlier `run`, `step` or `restart`.
        q, p, weights, position_errors, velocity_errors
            The data the state was started on. A different value, order or unit
            raises: a ``ValueError`` on concrete data, an
            ``EquinoxRuntimeError`` under ``jit``.
        exclude
            Tracers to keep out of the track fit, e.g. the progenitor: a
            boolean array, ``True`` where a tracer is left out (see
            `TrackTrainer.prepare`). They still take part in the ordering. It
            is not part of the data the state is checked against, so give the
            same mask to every call of a fit.
        num_epochs
            ``None`` (the default) runs what the plan has left. It reads the
            state's counters, so it needs a concrete state (not under ``jit``),
            and it raises `~phasecurvefit.nn.AlreadyDoneError` on a finished
            fit. A mapping such as ``{"joint": 200}`` runs that many more steps
            of each stage it names, past the plan if need be, with the
            schedules held at their end values. Counts are static ints, so a
            mapping works under ``jit``.
        allow_new_data
            Skip the data check, to train on purpose on other data.

        Returns
        -------
        state : FitState
        info : FitInfo

        """
        metadata = None if state.usys is None else StateMetadata(usys=state.usys)
        if not allow_new_data:
            h = _data_hash(q, p, weights, position_errors, velocity_errors, metadata)
            state = _guard(state, h != state.data_hash, _NEW_DATA)

        if num_epochs is None:
            counts = self._left(state, _n_obs(q))
        else:
            counts = _check_counts(num_epochs)
        order_info, train_info = _empty_info(state.train.log_bg_density.dtype)
        okw: dict[str, Any] = {"weights": weights, "metadata": metadata}

        ostate, order_done = state.order, state.order_done
        if counts["order"]:
            msg = (
                "the orderer cannot step once the networks have begun training "
                "on its ordering; restart(at='order') to order again."
            )
            ostate = _guard(ostate, jnp.sum(state.train.done) > 0, msg)
            ostate, order_info = self.orderer.run(ostate, q, p, counts["order"], **okw)
            order_done = order_done + counts["order"]

        train, order_hash = state.train, state.order_hash
        net: dict[str, int] = {ph: counts[ph] for ph in _PHASES}
        if any(net.values()):
            oh = tree_hash(ostate)
            started = jnp.sum(train.done) > 0
            msg = (
                "the orderer's state differs from the one the networks were "
                "trained on; restart(at='order') to order and train again."
            )
            train = _guard(train, started & (oh != order_hash), msg)
            order_hash = jnp.where(started, order_hash, oh)
            ordering = self.orderer.project(
                ostate,
                q,
                p,
                position_errors=position_errors,
                velocity_errors=velocity_errors,
                **okw,
            )
            data = self.trainer.prepare(q, p, ordering, exclude=exclude)
            train, train_info = self.trainer.run(train, data, num_epochs=net)

        new = FitState(
            order=ostate,
            train=train,
            order_done=jnp.asarray(order_done, jnp.int32),
            data_hash=state.data_hash,
            order_hash=order_hash,
            usys=state.usys,
        )
        return new, FitInfo(order=order_info, train=train_info)

    def _left(self, state: FitState, n_obs: int, /) -> dict[str, int]:
        """Return what the plan has left of each stage (concrete states only)."""
        if not (_is_concrete(state.order_done) and _is_concrete(state.train.done)):
            msg = (
                "num_epochs=None reads the state's counters, so it runs only on a "
                "concrete state; under jit pass num_epochs."
            )
            raise TypeError(msg)
        # The state's plan: a restart can have given it another.
        n_order = self._n_order(n_obs, state.train.plan)
        left = {"order": max(n_order - int(state.order_done), 0)}
        for ph, t, d in zip(
            _PHASES, state.train.planned, state.train.done, strict=True
        ):
            left[ph] = max(int(t - d), 0)
        if not any(left.values()):
            msg = (
                "the plan is finished; pass num_epochs to train past it, "
                "e.g. num_epochs={'joint': 100}."
            )
            raise AlreadyDoneError(msg)
        return left

    def step(
        self,
        state: FitState,
        q: VectorComponents,
        p: VectorComponents,
        /,
        *,
        weights: Float[Array, " N"] | None = None,
        position_errors: VectorComponents | None = None,
        velocity_errors: VectorComponents | None = None,
        exclude: Bool[Array, " N"] | None = None,
    ) -> tuple[FitState, FitInfo]:
        """Run one step of the first stage the plan has left; eager only.

        It raises `~phasecurvefit.nn.AlreadyDoneError` on a finished fit.
        """
        left = self._left(state, _n_obs(q))
        stage = next(s for s in _STAGES if left[s])
        return self.run(
            state,
            q,
            p,
            num_epochs={stage: 1},
            weights=weights,
            position_errors=position_errors,
            velocity_errors=velocity_errors,
            exclude=exclude,
        )

    def restart(
        self,
        state: FitState,
        key: PRNGKeyArray,
        /,
        *,
        at: Literal["order", "encoder", "decoder", "joint"],
        plan: Plan | None = None,
        q: VectorComponents | None = None,
        p: VectorComponents | None = None,
        weights: Float[Array, " N"] | None = None,
        position_errors: VectorComponents | None = None,
        velocity_errors: VectorComponents | None = None,
    ) -> FitState:
        """Start stage ``at``, and every stage after it, again.

        A network phase starts from where the one before it ended (see
        `~phasecurvefit.nn.TrackTrainer.restart`), so the earlier phases are not
        trained again. ``at="order"`` orders again from the start, and so needs
        the data ``q`` and ``p`` (with the weights and errors the state was
        started on), and starts the networks again from a new encoder.
        ``plan`` (``None``: the pipeline's) sets the restarted phases'
        schedules; `run` with this pipeline then finishes it. ``key`` replaces
        the state's key for the restarted stages.
        """
        if at not in _STAGES:
            msg = f"at must be one of {_STAGES}, got {at!r}."
            raise ValueError(msg)
        plan = self.plan if plan is None else plan
        if at != "order":
            # The orderer is not restarted, so it keeps its step count.
            plan = plan.replace(order=state.train.plan.order)
            train = self.trainer.restart(state.train, key, at=at, plan=plan)
            return dataclasses.replace(state, train=train)
        if q is None or p is None:
            msg = "restart(at='order') orders the data again, so it needs q and p."
            raise ValueError(msg)
        metadata = None if state.usys is None else StateMetadata(usys=state.usys)
        h = _data_hash(q, p, weights, position_errors, velocity_errors, metadata)
        state = _guard(state, h != state.data_hash, _NEW_DATA)
        key_order, key_train = jr.split(key)
        ostate = self.orderer.init(key_order, q, p, weights=weights, metadata=metadata)
        train = self.trainer.restart(state.train, key_train, at="encoder", plan=plan)
        return dataclasses.replace(
            state,
            order=ostate,
            train=train,
            order_done=jnp.zeros((), jnp.int32),
            order_hash=jnp.zeros((), jnp.uint32),
        )

    # --- applying a fit -----------------------------------------------------------

    def params(
        self,
        state: FitState,
        /,
        *,
        parts: tuple[Literal["order", "nn"], ...] = ("order", "nn"),
    ) -> FitParams:
        """Return the part of ``state`` that applies to any data.

        ``parts=("nn",)`` leaves the orderer out (``order=None``), so a fit
        started from the params orders afresh and a projection needs no
        orderer.
        """
        unknown = set(parts) - {"order", "nn"}
        if unknown or "nn" not in parts:
            msg = f"parts must hold 'nn' and may hold 'order', got {parts!r}."
            raise ValueError(msg)
        return FitParams(
            order=self.orderer.params(state.order) if "order" in parts else None,
            nn=self.trainer.params(state.train),
            usys=state.usys,
        )

    def project(
        self,
        state: FitState | FitParams,
        q: VectorComponents,
        p: VectorComponents,
        /,
        *,
        weights: Float[Array, " N"] | None = None,
        position_errors: VectorComponents | None = None,
        velocity_errors: VectorComponents | None = None,
    ) -> OrderingResult:
        """Order tracers with the orderer's part of ``state``, without training.

        With a `FitState` they must be the tracers it was fitted on; with
        `FitParams`, any tracers.
        """
        if state.order is None:
            msg = (
                "these params hold no orderer (made with parts=('nn',)); "
                "make them with parts=('order', 'nn') to project."
            )
            raise ValueError(msg)
        metadata = None if state.usys is None else StateMetadata(usys=state.usys)
        return self.orderer.project(
            state.order,
            q,
            p,
            weights=weights,
            position_errors=position_errors,
            velocity_errors=velocity_errors,
            metadata=metadata,
        )

    def encode(
        self,
        state: FitState | FitParams,
        q: VectorComponents,
        p: VectorComponents,
        /,
    ) -> Projection:
        r"""Return the encoder's $\gamma$ and membership of every tracer."""
        return self.trainer.encode(_nn(state), q, p)

    def result(
        self,
        state: FitState | FitParams,
        q: VectorComponents,
        p: VectorComponents,
        /,
        *,
        weights: Float[Array, " N"] | None = None,
        position_errors: VectorComponents | None = None,  # noqa: ARG002
        velocity_errors: VectorComponents | None = None,  # noqa: ARG002
        track_ends: Literal["half_max", "mask"] = "half_max",
    ) -> TrackResult:
        r"""Return the fitted track and every tracer's $\gamma$ and membership.

        It encodes ``q`` and ``p`` with the networks, from the state or from
        params, so it works on any tracers, and traces under ``jit``. The
        errors are accepted for a uniform signature and not used.
        ``track_ends`` is as for `~phasecurvefit.nn.TrackTrainer.result`.
        """
        return self.trainer.result(
            _nn(state), q, p, None, weights=weights, track_ends=track_ends
        )

    def track(self, state: FitState | FitParams, /) -> NNTrack:
        """Return the fitted track as a value, for a NumPyro model or for plotting.

        It holds the decoder, the fitted width and the frame of the normalizer, and no
        data. See `phasecurvefit.tracks`.
        """
        params = self.params(state) if isinstance(state, FitState) else state
        return NNTrack.from_params(params, lambda_v=self.trainer.lambda_v)


def _nn(state: FitState | FitParams, /) -> TrainState | TrainParams:
    return state.train if isinstance(state, FitState) else state.nn


# --- ensembles --------------------------------------------------------------------


def _take(tree: Any, idx: Array, /) -> Any:
    """``tree[idx]`` leafwise; a Quantity is a pytree with its value as one leaf."""
    return jax.tree.map(lambda v: jnp.asarray(v)[idx], tree)


def _member(tree: Any, i: int, /) -> Any:
    """Entry ``i`` of a stacked pytree; non-array leaves are shared."""
    return jax.tree.map(lambda v: v[i] if eqx.is_array(v) else v, tree)


# Points the reference is followed at, and draws compared at once, in `offsets`.
_N_REFERENCE: Final = 400
_N_DRAWS: Final = 100


def _first_lap(c: Float[Array, "K D"], /) -> Int[Array, ""]:
    """Return the index at which ``c`` is about to come back to its start.

    A ring of a little more than one turn ends by retracing its first points. This
    finds the length of the end that lies on the start, up to a tenth of ``c``, and
    stops two points before it. A curve that only crosses itself, or closes, has no
    such end. The ends of a fitted ring do not meet exactly, so they may be 2% of its
    length apart. The limit of a tenth keeps out a tight spiral of several turns.
    """
    k = len(c)
    start = jnp.arange(k // 10)

    def apart(m: Array, /) -> Array:
        end = c[jnp.minimum(k - 1 - m + start, k - 1)]
        return jnp.mean(jnp.linalg.norm(c[start] - end, axis=-1), where=start <= m)

    d = jax.vmap(apart)(start)
    length = jnp.sum(jnp.linalg.norm(jnp.diff(c, axis=0), axis=-1))
    m = jnp.argmin(d)
    return k - 3 - jnp.where(d[m] < 0.02 * length, m, 0)


def _follow(
    c: Float[Array, "K D"], v: Float[Array, "N D"], first_lap: Int[Array, ""], /
) -> tuple[Float[Array, ""], Int[Array, " K"]]:
    """Match each point of ``c`` to one of ``v``, never going back along ``v``.

    Returns the cost of the best such match and its indices into ``v`` laid end to end
    twice, since a ring may start elsewhere than ``c``. An open ``v`` could then stand
    for two parts of a ``c`` that crosses itself. So if the points of ``c`` up to
    ``first_lap`` take more than one length of ``v``, the best match to a single ``v``
    is returned instead. The first two points of ``c`` do not count, since ``c`` may
    start where it crosses itself. A dynamic program: ``best[j]`` is the least cost of
    the points of ``c`` so far, with the last of them matched at ``j`` or before.
    """
    n = len(v)
    index = jnp.arange(2 * n)
    # The log keeps the points a short ``v`` does not reach from outweighing the
    # ones it does. The spacing of ``v`` only keeps it finite.
    spacing = jnp.mean(jnp.sum(jnp.square(jnp.diff(v, axis=0)), axis=-1))

    def forward(best: Array, point: Array, /) -> tuple[Array, Array]:
        d2 = jnp.sum(jnp.square(v - point), axis=-1)
        cost = best + jnp.tile(jnp.log(d2 + spacing), 2)
        best = jax.lax.cummin(cost)
        return best, cost <= best

    def backward(j: Array, is_best: Array, /) -> tuple[Array, Array]:
        j = jnp.max(jnp.where(is_best & (index <= j), index, 0))
        return j, j

    best, is_best = jax.lax.scan(forward, jnp.zeros(2 * n, v.dtype), c)
    last = index[jnp.array([n - 1, -1])]
    _, match = jax.lax.scan(jax.vmap(backward, (0, None)), last, is_best, reverse=True)
    twice = (match[first_lap, 1] - match[2, 1] <= n).astype(int)
    return best[last[twice]], match[:, twice]


def _identity(track: Any, /) -> Any:
    """Make a track from a draw that already is one."""
    return track


class TrackEnsemble(ReprMixin, eqx.Module):
    r"""A reference track and draws of it, whose spread is the track's uncertainty.

    The draws come from anywhere: `bootstrap` gives fits to resamples of the data,
    and `from_draws` takes the posterior draws of a model, such as one written with
    `phasecurvefit.numpyro`. ``len(ensemble)`` is the number of draws, and
    ``ensemble[i]`` is the track of draw ``i``, called a member below.

    Each member has its own $\gamma$, so members are compared with the reference
    in space: at a point on the reference, a member's offset is the vector
    from that point to the member's nearest point, minus its component along
    the reference's tangent. The member is followed along the reference, in
    whichever direction fits, so where a track crosses itself the nearest point is
    looked for on the same branch. A member that covers only a small part of a track
    that crosses itself can still be matched to the wrong part.

    A ring may start elsewhere than the reference. On a reference of more than one turn,
    a member that starts where the ends overlap can be NaN at one end, for up to the
    length of the overlap. Past 1.1 turns, members are NaN along a longer stretch. The
    finite offsets are right in both cases. On a tight spiral of a little more than one
    turn, whose turns lie within about 2% of its length of each other, a member that
    stops short can get finite offsets where it does not reach.

    Attributes
    ----------
    reference : TrackResult | AbstractTrack
        The track that offsets are measured from. For `bootstrap` it is the fit to
        all the data.
    draws : Any
        The draws, a pytree stacked along a leading axis. For `bootstrap` they are the
        members themselves, as one stacked `~phasecurvefit.TrackResult`.
    make : Callable
        Builds the track of one draw.

    """

    reference: TrackResult | AbstractTrack
    draws: Any
    make: Callable[[Any], Any]

    @classmethod
    def from_draws(
        cls,
        make: Callable[[Any], Any],
        draws: Any,
        /,
        *,
        reference: TrackResult | AbstractTrack,
    ) -> "TrackEnsemble":
        r"""Build an ensemble from draws of a track's parameters.

        Parameters
        ----------
        make
            Builds a track from one draw, for example the code that builds it in
            your model. It is called under ``vmap``, so it may return a
            `~phasecurvefit.tracks.FunctionTrack` that closes over the draw.
        draws
            Any pytree whose arrays all have the draws along their first axis, such
            as the dict of posterior samples from NumPyro.
        reference
            The track to measure offsets from, such as ``make`` of the posterior
            median, or ``pipe.track(state)``.

        Examples
        --------
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import phasecurvefit as pcf
        >>> from phasecurvefit.tracks import Frame, FunctionTrack

        >>> q = {"x": jnp.array([-5.0, 5.0]), "y": jnp.array([-5.0, 5.0])}
        >>> frame = Frame.from_data(q)
        >>> def circle(radius):
        ...     fn = lambda g: {"x": radius * jnp.cos(g), "y": radius * jnp.sin(g)}
        ...     return FunctionTrack(fn, frame)

        >>> radii = 5 + 0.1 * jr.normal(jr.key(0), (500,))
        >>> ens = pcf.TrackEnsemble.from_draws(circle, radii, reference=circle(5.0))
        >>> len(ens)
        500
        >>> bool(jnp.allclose(ens.band_radius(jnp.zeros(1)), 0.1, rtol=0.1))
        True

        """
        shapes = {jnp.shape(x)[:1] for x in jax.tree.leaves(draws) if eqx.is_array(x)}
        if len(shapes) != 1 or shapes <= {(), (0,)}:
            msg = (
                "the arrays in draws need one leading axis, over at least one draw; "
                f"they start with {sorted(shapes)}."
            )
            raise ValueError(msg)
        return cls(reference=reference, draws=draws, make=make)

    @classmethod
    def from_params(
        cls,
        pipe: TrackPipeline,
        member_params: FitParams,
        q: VectorComponents,
        p: VectorComponents,
        /,
        *,
        reference: FitState | FitParams,
        weights: Float[Array, " N"] | None = None,
    ) -> "TrackEnsemble":
        """Build an ensemble from members' params, stacked along a leading axis.

        Each member, and ``reference``, is applied to ``q`` and ``p`` with
        `TrackPipeline.result`. ``member_params`` is what an
        ``eqx.filter_vmap`` of ``pipe.params(pipe.fit(...)[0])`` returns.
        """

        def result(params: FitState | FitParams, /) -> TrackResult:
            return pipe.result(params, q, p, weights=weights)

        members = eqx.filter_vmap(result)(member_params)
        return cls.from_draws(_identity, members, reference=result(reference))

    def __len__(self) -> int:
        """Return the number of draws."""
        arrays = jax.tree.leaves(eqx.filter(self.draws, eqx.is_array))
        return int(arrays[0].shape[0])

    def __getitem__(self, i: int, /) -> Any:
        """Return the track of draw ``i``."""
        # JAX clamps an index that is out of range, so iteration would never end.
        i = range(len(self))[operator.index(i)]
        return self.make(_member(self.draws, i))

    def offsets(
        self, gamma: Float[Array, " G"], /, *, n_dense: int = 1000
    ) -> Float[Array, "M G D"] | Any:
        r"""Offset of each member from the reference, across the reference.

        Parameters
        ----------
        gamma
            Points on the reference, as its own $\gamma$ (within
            ``reference.track_range``).
        n_dense
            Points at which each member's track is evaluated, over its
            ``track_range``, to find the one nearest each reference point.

        Returns
        -------
        Array
            The perpendicular offsets, with shape ``(n_members, len(gamma),
            n_spatial_dims)`` and the last axis in the order of the position
            components. With Quantity tracks they are a Quantity in the unit
            of the first position component. NaN where a member's nearest
            point is one of its ends, which means its track stops short of
            that reference point. The nearest point is the one found by following
            the member along the reference. That is the nearest of the whole member,
            unless it crosses itself, folds back or strays so far that its nearest
            points come out of order.

        """
        values, wrap = self._offsets(gamma, n_dense)
        return wrap(values)

    def _offsets(
        self, gamma: Float[Array, " G"], n_dense: int, /
    ) -> tuple[Float[Array, "M G D"], Any]:
        """Offsets as bare values, and a function that puts their unit back."""
        ref = self.reference
        gamma = jnp.atleast_1d(jnp.asarray(gamma))
        q = ref(gamma)
        keys = list(q)

        # Quantities are read in the first component's unit, as offsets are.
        unit = getattr(q[keys[0]], "unit", None)
        qtype = type(q[keys[0]])

        def wrap(a: Array, /) -> Any:
            return a if unit is None else qtype(a, unit)

        def stack(q: Mapping[str, Array], /) -> Float[Array, "N D"]:
            return jnp.stack(
                [q[k] if unit is None else q[k].ustrip(unit) for k in keys],  # type: ignore[attr-defined]  # Quantity iff unit
                axis=-1,
            )

        c = stack(q)
        dc = jax.vmap(jax.jacfwd(lambda g: stack(ref(g))))(gamma)
        t = dc / jnp.linalg.norm(dc, axis=-1, keepdims=True)

        def along(track: Any, n: int, /) -> Float[Array, " {n}"]:
            if track.track_range is None:
                msg = "the reference and every member need a track_range."
                raise ValueError(msg)
            lo, hi = track.track_range
            return jnp.linspace(lo, hi, n)

        # Follow the reference on a grid of its own, so that the offset at one gamma
        # does not depend on which others are asked for.
        grid = along(ref, _N_REFERENCE)
        c_grid = stack(ref(grid))
        first_lap = _first_lap(c_grid)
        after = jnp.searchsorted(grid, gamma)
        index = jnp.arange(2 * n_dense)

        def one(draw: Any, /) -> Float[Array, "G D"]:
            member = self.make(draw)
            v = stack(member(along(member, n_dense)))
            # Its gamma may run the other way.
            v = jnp.stack([v, v[::-1]])
            cost, match = jax.vmap(_follow, (None, 0, None))(c_grid, v, first_lap)
            way = jnp.argmin(cost)
            v = jnp.tile(v[way], (2, 1))
            # The nearest point between the matches two grid points either side.
            match = jnp.pad(match[way], 2, mode="edge")
            near = (index >= match[after, None]) & (index <= match[after + 3, None])
            d2 = jnp.sum((v[None] - c[:, None]) ** 2, axis=-1)
            i = jnp.argmin(jnp.where(near, d2, jnp.inf), axis=1)
            d = v[i] - c
            d = d - jnp.sum(d * t, axis=-1, keepdims=True) * t
            stops_short = (i % n_dense == 0) | (i % n_dense == n_dense - 1)
            return jnp.where(stops_short[:, None], jnp.nan, d)

        arrays, static = eqx.partition(self.draws, eqx.is_array)
        values = jax.lax.map(
            lambda draw: one(eqx.combine(draw, static)), arrays, batch_size=_N_DRAWS
        )
        return values, wrap

    def band_radius(
        self, gamma: Float[Array, " G"], /, level: float = 0.68, *, n_dense: int = 1000
    ) -> Float[Array, " G"] | Any:
        r"""Distance from the reference track that holds ``level`` of the members.

        At each point it is the ``level`` quantile of the members' distances
        from the reference (the norms of :meth:`offsets`), and so the radius of
        the band about it. A member whose track stops short of that point counts
        as outside the band, so the result is NaN where fewer than ``level`` of
        the members reach. Plot the reference with this distance on either side
        of it.

        It measures the variance of the fit and not its bias, so where the
        track bends the true curve can lie outside it more often than
        ``level`` implies; see the explanation page on track uncertainty.

        With Quantity tracks it is a Quantity, in the unit of the first
        position component, as :meth:`offsets` is.

        """
        values, wrap = self._offsets(gamma, n_dense)
        dist = jnp.linalg.norm(values, axis=-1)
        r = jnp.quantile(jnp.where(jnp.isnan(dist), jnp.inf, dist), level, axis=0)
        return wrap(jnp.where(jnp.isinf(r), jnp.nan, r))


def bootstrap(
    pipe: TrackPipeline,
    key: PRNGKeyArray,
    q: VectorComponents,
    p: VectorComponents,
    /,
    *,
    n_samples: int = 20,
    decoder: Decoder = None,
    weights: Float[Array, " N"] | None = None,
    position_errors: VectorComponents | None = None,
    velocity_errors: VectorComponents | None = None,
    exclude: Bool[Array, " N"] | None = None,
    metadata: StateMetadata | None = None,
) -> TrackEnsemble:
    r"""Fit a track and its uncertainty, by refitting bootstrap resamples.

    Runs ``pipe.fit`` once on all the data, then on ``n_samples`` resamples,
    each of ``N`` tracers drawn from the ``N`` with replacement and with its own
    key. The members are fitted as one ``eqx.filter_vmap`` program. Every stage is
    refitted, so the spread of the members covers the ordering, the outlier
    clipping, the membership, the training and the noise in the data.

    A resample repeats some tracers and leaves out others. Repeats are passed as
    repeated rows, so ``weights`` stay free for their own meaning. A resampled
    tracer keeps its weight and its errors, and the positions are not
    perturbed, since the resample already carries their noise. Tracers of weight
    0 are absent, so they are never drawn, and a resample has as many tracers as
    are present. A bootstrap
    treats each tracer as one independent draw, so it gives an honest
    uncertainty only when the tracers are independent, for example stars, and
    not the pixels of an image.

    Parameters
    ----------
    pipe
        The pipeline to fit.
    key
        Split once for the reference fit and once for each member.
    q, p
        Phase-space tracers.
    n_samples
        Number of resamples. Each costs one fit.
    decoder
        As for `TrackPipeline.init`. A callable, such as
        ``functools.partial(FourierTrackNet, out_size=2)``, is called as
        ``decoder(key=...)`` and gives each member fresh weights.
    weights, position_errors, velocity_errors, metadata
        As for `TrackPipeline.init`; resampled with the tracers.
    exclude
        Tracers to keep out of the track fit (`TrackPipeline.run`); resampled
        with the tracers, so a repeated progenitor stays excluded.

    Returns
    -------
    TrackEnsemble
        The full-data fit and the fits to the resamples, each applied to all
        the data.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import jax.random as jr
    >>> import phasecurvefit as pcf
    >>> ang = jnp.linspace(0.0, jnp.pi, 60)
    >>> q = {"x": 5.0 * jnp.cos(ang), "y": 5.0 * jnp.sin(ang)}
    >>> p = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}
    >>> pipe = pcf.TrackPipeline(plan=pcf.Plan(encoder=5, decoder=5, joint=5))
    >>> ens = pcf.bootstrap(pipe, jr.key(0), q, p, n_samples=2)
    >>> len(ens)
    2
    >>> gamma = jnp.linspace(*ens.reference.track_range, 5)
    >>> ens.offsets(gamma).shape
    (2, 5, 2)

    """
    weights = None if weights is None else jnp.asarray(weights)
    if n_samples < 1:
        msg = f"n_samples must be >= 1, got {n_samples}."
        raise ValueError(msg)
    kw: dict[str, Any] = {"decoder": decoder, "metadata": metadata}
    n = _n_obs(q)
    key_ref, key_members = jr.split(key)
    reference, _ = pipe.fit(
        key_ref,
        q,
        p,
        weights=weights,
        position_errors=position_errors,
        velocity_errors=velocity_errors,
        exclude=exclude,
        **kw,
    )

    def member(k: PRNGKeyArray, /) -> FitParams:
        key_draw, key_fit = jr.split(k)
        if weights is None:
            w, idx = None, jr.randint(key_draw, (n,), 0, n)
        else:
            # An absent tracer is not there to be drawn: draw as many tracers as
            # are present, from those. The absent rows stay absent, where they
            # are, so a `start_idx` on a present row still has a tracer there.
            n_present = jnp.sum(weights > 0)
            present_first = jnp.argsort(weights <= 0, stable=True)
            idx = present_first[jr.randint(key_draw, (n,), 0, n_present)]
            w = jnp.where(weights > 0, weights[idx], 0)
        state, _ = pipe.fit(
            key_fit,
            *_take((q, p), idx),
            weights=w,
            position_errors=None
            if position_errors is None
            else _take(position_errors, idx),
            velocity_errors=None
            if velocity_errors is None
            else _take(velocity_errors, idx),
            exclude=None if exclude is None else jnp.asarray(exclude)[idx],
            **kw,
        )
        return pipe.params(state)

    members = eqx.filter_vmap(member)(jr.split(key_members, n_samples))
    return TrackEnsemble.from_params(
        pipe, members, q, p, reference=reference, weights=weights
    )
