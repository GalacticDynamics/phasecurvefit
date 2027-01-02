r"""`TrackTrainer`: the three-phase autoencoder training as ``init / prepare / run``.

A `TrackTrainer` is static configuration: loss weights, the optimizer and the
batch size. It holds no arrays and no epoch counts, so two equal trainers hash
equal and share compiled code. Training goes in four calls:

- `TrackTrainer.init` builds the `PathAutoencoder` (with the decoder you give it)
  and returns a `TrainState` at epoch 0 of every phase of a `Plan`;
- `TrackTrainer.prepare` turns the data into `TrainData`, padded to a size
  bucket and masked, so fits of similar size share compiled code;
- `TrackTrainer.run` (or `TrackTrainer.step`, one epoch) trains;
- `TrackTrainer.result` and `TrackTrainer.encode` read the trained model, from
  the state or from `TrackTrainer.params`, its part that applies to any data;
- `TrackTrainer.restart` starts a phase again from where the one before it ended.

The data is an argument of every call and is never stored in the state.
"""

__all__: tuple[str, ...] = (
    "AlreadyDoneError",
    "Projection",
    "TrackTrainer",
    "TrainData",
    "TrainInfo",
    "TrainParams",
)

import dataclasses
import operator
from collections.abc import Mapping
from typing import Any, Literal, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxknn import bucket
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from .autoencoder import PathAutoencoder, _with_final_sigma_max
from .membership import MixtureMembershipConfig
from .normalize import AbstractNormalizer, StandardScalerNormalizer
from .order_net import _chord_values
from .phase_space_track_net import AbstractPhaseSpaceTrackNet
from .plan import Plan
from .result import TrackResult, _encode_to_result
from .track_net import AbstractTrackNet, Decoder, DecoderFactory
from .train_state import (
    _PHASES,
    Phase,
    TrainState,
    _as_key,
    _fresh_joint_opt,
    _init_state,
    _is_concrete,
    _run_phase,
    _same_membership,
    _where_tree,
)
from .trainer import default_optimizer
from phasecurvefit._src.checks import (
    check_position_errors,
    check_velocity_errors,
    check_weights,
    drop_absent,
    fill_absent,
    value_error_if,
)
from phasecurvefit._src.custom_types import VectorComponents
from phasecurvefit._src.orderers.result import OrderingResult


class AlreadyDoneError(RuntimeError):
    """`TrackTrainer.run` was asked to finish a plan that is already finished."""


class TrainData(eqx.Module):
    r"""The training data, padded to a size bucket; made by `TrackTrainer.prepare`.

    Every array has one row per tracer plus padding up to ``bucket(N)``: the
    smallest of $2^j$ and $3 \cdot 2^{j-1}$ that holds ``N``. Fits whose sizes
    share a bucket share compiled code. Padding rows repeat the last tracer,
    are never ordered, and are flagged ``False`` in ``valid``, so no phase
    trains on them.

    The positions, velocities and errors are kept in the data's own units (and
    Quantities stay Quantities); each training call maps them into the model's
    frame, which lives in the `TrainState`.
    """

    positions: VectorComponents
    velocities: VectorComponents
    indices: Int[Array, " M"]
    chord: Float[Array, " M"] | None
    weights: Float[Array, " M"] | None
    position_errors: VectorComponents | None
    velocity_errors: VectorComponents | None
    valid: Bool[Array, " M"]
    exclude: Bool[Array, " M"] | None = None


class TrainInfo(eqx.Module):
    """Per-epoch diagnostics of `TrackTrainer.run` and `TrackTrainer.step`.

    Attributes
    ----------
    loss
        The training loss of each epoch, in the order the epochs ran. Each
        phase has its own objective, so losses are not comparable across
        phases.
    phase
        The phase of each epoch: 0 encoder, 1 decoder, 2 joint.

    """

    loss: Float[Array, " E"]
    phase: Int[Array, " E"]


class TrainParams(eqx.Module):
    """The part of a `TrainState` that applies to any data; from `TrackTrainer.params`.

    Its size does not depend on the number of tracers, so it is what to save,
    to project other data with (`TrackTrainer.encode`, `TrackTrainer.result`),
    or to start another fit from (``from_params`` of `TrackTrainer.init`).

    Attributes
    ----------
    model
        The trained autoencoder, with its normalizer.
    log_bg_density
        Log of the background density of the mixture membership (0 without
        membership), as fixed from the training data.
    log_bg_velocity
        Log of the velocity background density on each axis, as fixed from the
        training data.
        ``None`` unless the membership has ``velocity_membership``. Its
        exponential is the ``velocity_background_density`` with which
        `posterior_membership` scores other data as the training did.

    """

    model: PathAutoencoder
    log_bg_density: Float[Array, ""]
    log_bg_velocity: Float[Array, " D"] | None


class Projection(eqx.Module):
    r"""The encoder's $\gamma$ and membership probability of every tracer."""

    gamma: Float[Array, " N"]
    prob: Float[Array, " N"]


def _as_kde_options(x: bool | Mapping[str, Any], /) -> bool | tuple[Any, ...]:  # noqa: FBT001
    """Return ``weight_by_density`` in a hashable form."""
    return tuple(sorted(x.items())) if isinstance(x, Mapping) else bool(x)


def _as_range(x: tuple[float, float], /) -> tuple[float, float]:
    lo, hi = x
    return (float(lo), float(hi))


def _pad_rows(x: Any, n_pad: int, /) -> Any:
    """Pad every leaf by repeating its last row ``n_pad`` times.

    Quantities are pytrees with their value as the leaf, so they keep their unit.
    """
    return jax.tree.map(
        lambda v: jnp.pad(
            jnp.asarray(v), [(0, n_pad)] + [(0, 0)] * (jnp.ndim(v) - 1), mode="edge"
        ),
        x,
    )


def _pad_exclude(exclude: Any, n: int, n_pad: int, /) -> Bool[Array, " M"]:
    """Check ``exclude`` is one boolean per tracer and pad it with ``False``."""
    exclude = jnp.asarray(exclude)
    if exclude.shape != (n,) or exclude.dtype != jnp.bool_:
        msg = (
            f"exclude must be a boolean array of shape ({n},), one per tracer; "
            f"got {exclude.dtype} of shape {exclude.shape}."
        )
        raise ValueError(msg)
    return jnp.pad(exclude, (0, n_pad), constant_values=False)


def _check_phase_counts(num_epochs: Mapping[str, int], /) -> dict[str, int]:
    unknown = set(num_epochs) - set(_PHASES)
    if unknown:
        msg = f"num_epochs has unknown phases {sorted(unknown)}; use {_PHASES}."
        raise ValueError(msg)
    return {ph: operator.index(num_epochs.get(ph, 0)) for ph in _PHASES}


class TrackTrainer(eqx.Module):
    r"""Static configuration of the three-phase autoencoder training.

    **Phase 1 (encoder)** trains the `OrderingNet` to predict $\gamma$ and the
    membership probability, with the ordering as supervision. **Phase 2
    (decoder)** trains the track net, with the encoder frozen, on a running mean
    of the member positions. **Phase 3 (joint)** trains both on spatial
    reconstruction plus velocity alignment, with the velocity weight ramped over
    ``lambda_p``. How many epochs each phase runs is a `Plan`, given to `init`.

    Every field is static: a trainer is hashable, holds no arrays, and equal
    trainers share compiled code.

    Parameters
    ----------
    optimizer
        Optax optimizer of all three phases (AdamW, learning rate 1e-3, weight
        decay 1e-7 by default). Build it once and reuse it: a new instance
        makes a new trainer, which compiles again.
    batch_size
        Tracers per batch.
    lambda_prob
        Weight of the encoder's membership terms (phase 1).
    lambda_q
        Weight of the spatial reconstruction (phase 3). Not used with
        ``membership``.
    lambda_p
        ``(start, stop)`` of the velocity-alignment weight, ramped over phase 3.
    lambda_v
        Weight of the velocity reconstruction of a phase-space decoder (phases 2
        and 3). It stands for an intrinsic velocity width
        $\sigma_v^2 = 1 / (2 \lambda_v)$, which velocity errors add to in
        quadrature. Phase 3 does not use it when the decoder has a ``v_width``,
        whose fitted $\sigma_v(\gamma)$ sets the width instead.
    target_window
        Width in $\gamma$ of the running mean the decoder fits in phase 2.
    weight_by_density
        Weight tracers by their inverse density in $\gamma$ in phase 3, or a
        mapping of options for the density estimate (``bandwidth``). Use with
        care.
    freeze_encoder
        Freeze the encoder in phase 3. ``None`` (the default) freezes it when
        ``membership`` is set and trains it otherwise.
    membership
        A `MixtureMembershipConfig` to model the data as a foreground and
        background mixture (Hogg, Bovy & Lang 2010, sec. 3) in phase 3, or
        ``None`` for the classifier-style membership.
    member_threshold
        Membership probability above which a tracer counts as a member.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> import jax.random as jr
    >>> import phasecurvefit as pcf

    >>> ang = jnp.linspace(0.0, jnp.pi, 40)
    >>> pos = {"x": 5.0 * jnp.cos(ang), "y": 5.0 * jnp.sin(ang)}
    >>> vel = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}
    >>> ordering = pcf.order(pos, vel)

    >>> trainer = pcf.nn.TrackTrainer()
    >>> plan = pcf.nn.Plan(encoder=2, decoder=2, joint=2)
    >>> state = trainer.init(jr.key(0), pos, vel, ordering, plan=plan)
    >>> data = trainer.prepare(pos, vel, ordering)
    >>> state, info = trainer.run(state, data)
    >>> info.loss.shape
    (6,)
    >>> fit = trainer.result(state, pos, vel, ordering)
    >>> fit.gamma.shape
    (40,)

    """

    optimizer: optax.GradientTransformation = eqx.field(
        static=True, default=default_optimizer
    )
    batch_size: int = eqx.field(static=True, default=100, converter=operator.index)
    lambda_prob: float = eqx.field(static=True, default=1.0, converter=float)
    lambda_q: float = eqx.field(static=True, default=1.0, converter=float)
    lambda_p: tuple[float, float] = eqx.field(
        static=True, default=(0.1, 0.5), converter=_as_range
    )
    lambda_v: float = eqx.field(static=True, default=1.0, converter=float)
    target_window: float = eqx.field(static=True, default=0.05, converter=float)
    # Stored as a bool or a tuple of items; a Mapping is accepted (converter).
    weight_by_density: bool | tuple[Any, ...] | Mapping[str, Any] = eqx.field(
        static=True, default=False, converter=_as_kde_options
    )
    freeze_encoder: bool | None = eqx.field(static=True, default=None)
    membership: MixtureMembershipConfig | None = eqx.field(static=True, default=None)
    member_threshold: float = eqx.field(static=True, default=0.5, converter=float)

    def __check_init__(self) -> None:
        if self.batch_size < 1:
            msg = f"batch_size must be positive, got {self.batch_size}."
            raise ValueError(msg)

    # ---------------------------------------------------------------

    def init(
        self,
        key: PRNGKeyArray,
        q: VectorComponents,
        p: VectorComponents,
        ordering: OrderingResult,
        /,
        *,
        plan: Plan,
        decoder: Decoder = None,
        normalizer: Literal["auto", "refit"] | AbstractNormalizer = "auto",
        from_params: TrainParams | None = None,
    ) -> TrainState:
        r"""Build the autoencoder and return a `TrainState` at epoch 0.

        Parameters
        ----------
        key
            The key of the whole training, split once for the networks'
            initial weights and once for training, whose key is stored in the
            state: `run` and `step` take no key. Use a key of the default
            implementation (``jax.random.key(seed)``).
        q, p
            Positions and velocities, dicts with matching keys (Quantity dicts
            work too). They fit the normalizer and, with ``membership``, the
            background density, except the tracers of weight 0 in
            ``ordering.weights``.
        ordering
            The ordering to train on, from `phasecurvefit.order`. Its
            ``gamma_range`` sets the encoder's.
        plan
            Epochs per phase; it sets the length of every schedule.
        decoder
            The track net. ``None`` (the default) is a q-only `TrackNet`. A
            module, such as a `PhaseSpaceTrackNet`, is used with its weights as
            the start. A callable, such as
            ``functools.partial(FourierTrackNet, out_size=2)``, is called as
            ``decoder(key=...)`` with a key derived from ``key`` and returns the
            module, so each key gets fresh weights.
        normalizer
            ``"auto"`` (the default) fits a `StandardScalerNormalizer` to
            ``q`` and ``p``, or keeps the one of ``from_params``. ``"refit"``
            fits a new one even with ``from_params``. Or a normalizer to use as
            it is.
        from_params
            `TrainParams` of an earlier fit to start from: its networks and
            their weights (``decoder`` is then ignored), with fresh optimizer
            states and every phase at epoch 0. Use it to fit another stream of
            the same kind in fewer epochs.

        Returns
        -------
        TrainState

        """
        key_model, key_train = jr.split(_as_key(key))
        # A tracer of weight 0 is absent: the statistics skip it, and the
        # background density needs only the extent, which a repeated row keeps.
        weights = ordering.weights
        present = None if weights is None else jnp.asarray(weights) > 0
        q, p = fill_absent((q, p), weights)
        if isinstance(normalizer, AbstractNormalizer):
            norm = normalizer
        elif normalizer == "auto" and from_params is not None:
            norm = from_params.model.normalizer
        elif normalizer in ("auto", "refit"):
            norm = StandardScalerNormalizer(q, p)
            if present is not None:
                # Chosen, not always masked: with every weight positive the
                # masked mean can differ from the plain one in the last bits.
                masked = StandardScalerNormalizer(q, p, where=present)
                norm = _where_tree(jnp.all(present), norm, masked)
        else:
            msg = (
                "normalizer must be 'auto', 'refit' or a normalizer, "
                f"got {normalizer!r}."
            )
            raise ValueError(msg)
        if from_params is not None:
            model = eqx.tree_at(lambda m: m.normalizer, from_params.model, norm)
            qs, ps = norm.transform(q, p)
            return _init_state(
                model, jnp.concat([qs, ps], axis=1), self, plan, key_train
            )
        if decoder is not None and not isinstance(decoder, AbstractTrackNet):
            if not callable(decoder):
                msg = (  # type: ignore[unreachable]  # runtime check of the annotation
                    "decoder must be None, a track net, or a callable that returns "
                    "one from `decoder(key=...)`, such as "
                    "`functools.partial(FourierTrackNet, out_size=2)`; "
                    f"got {type(decoder).__name__}."
                )
                raise TypeError(msg)
            # The key `PathAutoencoder.make` would give a default decoder. The cast
            # is for mypy, which does not exclude the net after the check above.
            make = cast("DecoderFactory", decoder)
            decoder = make(key=jr.split(key_model)[1])
        model = PathAutoencoder.make(
            norm, gamma_range=ordering.gamma_range, decoder=decoder, key=key_model
        )
        qs, ps = norm.transform(q, p)
        return _init_state(model, jnp.concat([qs, ps], axis=1), self, plan, key_train)

    def prepare(
        self,
        q: VectorComponents,
        p: VectorComponents,
        ordering: OrderingResult,
        /,
        *,
        weights: Float[Array, " N"] | None = None,
        position_errors: VectorComponents | None = None,
        velocity_errors: VectorComponents | None = None,
        exclude: Bool[Array, " N"] | None = None,
    ) -> TrainData:
        r"""Return the data as `TrainData`: fixed shape, padded and masked.

        It does not depend on the state, so prepare the data once and pass it
        to every `run` or `step` of a training.

        Parameters
        ----------
        q, p
            Positions and velocities, one row per tracer of ``ordering``.
        ordering
            The ordering to train on; its ``indices`` and ``chord`` are used.
        weights
            Per-tracer weights, e.g. the density at each pixel of a density
            field. All three phases use them, and a tracer of weight 2 counts
            like two coincident tracers of weight 1. ``None`` (the default)
            takes ``ordering.weights``. Weights given only here do not change
            the ordering's ``chord``, so a walk's chord still includes its
            steps to tracers of weight 0. Nor do they change the normalizer and
            the background densities of the mixture membership, which `init`
            takes from the tracers that have a positive weight in the ordering.
            Give the weights to `order` to leave the others out of all of these.
        position_errors, velocity_errors
            1-sigma measurement errors per axis, dicts with the positions' and
            the velocities' keys, in their units. Only the joint phase uses
            them. With ``membership`` the position errors join the foreground
            width in the mixture likelihood; without it they weight each
            position residual by its inverse variance. Velocity errors need a
            phase-space decoder: each squared velocity residual is divided by
            $1 + 2 \lambda_v e^2$, or, if the decoder has a ``v_width``, the
            error adds to the fitted width in quadrature. ``None`` takes the
            ordering's own.
        exclude
            Tracers to keep out of the fit of the track, e.g. the progenitor
            and the dense clump round it, which sit off the stream's smooth
            track and would drag it. ``True`` marks a tracer to leave out. An
            excluded tracer still has its place in the ordering (so the
            ordering parameter is unchanged), but the decoder and the joint
            phase neither fit it nor count it. It is still given a ``gamma``
            and membership by `TrackTrainer.project`. ``None`` (the default)
            excludes none.

        Returns
        -------
        TrainData

        """
        if weights is None:
            weights = ordering.weights
        if position_errors is None:
            position_errors = ordering.position_errors
        if velocity_errors is None:
            velocity_errors = ordering.velocity_errors
        position_errors = check_position_errors(position_errors, q)
        velocity_errors = check_velocity_errors(velocity_errors, p)

        n = ordering.indices.shape[0]
        n_pad = bucket(n) - n
        w = None
        if weights is not None:
            weights = check_weights(weights, n)
            # An absent row may be NaN, and its errors are only placeholders.
            q, p, position_errors, velocity_errors = fill_absent(
                (q, p, position_errors, velocity_errors), weights
            )
            # Padding weighs 0: switched off.
            w = jnp.pad(weights, (0, n_pad))
        # A `ValueError` when concrete; with nothing to fit the loss is only NaN.
        on = jnp.ones(n) if weights is None else weights
        if exclude is not None:
            exclude = _pad_exclude(exclude, n, n_pad)
            on = jnp.where(exclude[:n], 0.0, on)
        indices = value_error_if(
            ordering.indices,
            ~jnp.any(drop_absent(ordering.indices, on) >= 0),
            "nothing to train on: the ordering has no ordered tracers, or all of "
            "them have weight 0 or are excluded.",
        )
        chord = None
        if ordering.chord is not None:
            chord = _pad_rows(_chord_values(ordering.chord), n_pad)
        return TrainData(
            positions=_pad_rows(q, n_pad),
            velocities=_pad_rows(p, n_pad),
            indices=jnp.pad(indices, (0, n_pad), constant_values=-1),
            chord=chord,
            weights=w,
            position_errors=_pad_rows(position_errors, n_pad),
            velocity_errors=_pad_rows(velocity_errors, n_pad),
            valid=jnp.arange(n + n_pad) < n,
            exclude=exclude,
        )

    # ---------------------------------------------------------------

    def _train(
        self, state: TrainState, data: TrainData, counts: Mapping[str, int], /
    ) -> tuple[TrainState, TrainInfo]:
        """Run each phase for its count of epochs, in order."""
        norm = state.model.normalizer
        qs, ps = norm.transform(data.positions, data.velocities)
        all_ws = jnp.concat([qs, ps], axis=1)
        kw: dict[str, Any] = {
            "chord": data.chord,
            "weights": data.weights,
            "position_errors": None
            if data.position_errors is None
            else norm.transform_position_errors(data.position_errors),
            "velocity_errors": None
            if data.velocity_errors is None
            else norm.transform_velocity_errors(data.velocity_errors),
            "valid": data.valid,
            "exclude": data.exclude,
        }
        # Checked here, not only by the joint phase, so that a plan with no joint
        # epochs refuses the same input as one with joint epochs.
        if data.velocity_errors is not None and not isinstance(
            state.model.decoder, AbstractPhaseSpaceTrackNet
        ):
            msg = (
                "velocity_errors need a phase-space decoder (e.g. "
                "`PhaseSpaceTrackNet`): the decoder must predict a velocity."
            )
            raise ValueError(msg)
        losses: list[Array] = []
        phases: list[Array] = []
        for i, phase in enumerate(_PHASES):
            n = counts[phase]
            if n == 0:
                continue
            state, loss = _run_phase(state, all_ws, data.indices, self, phase, n, **kw)
            losses.append(loss)
            phases.append(jnp.full((n,), i, dtype=jnp.int32))
        if not losses:
            return state, TrainInfo(
                loss=jnp.zeros((0,), dtype=jnp.result_type(float)),
                phase=jnp.zeros((0,), dtype=jnp.int32),
            )
        return state, TrainInfo(loss=jnp.concat(losses), phase=jnp.concat(phases))

    def run(
        self,
        state: TrainState,
        data: TrainData,
        /,
        *,
        num_epochs: Mapping[str, int] | None = None,
    ) -> tuple[TrainState, TrainInfo]:
        """Train: finish the plan, or run some more epochs of some phases.

        Phases run in order (encoder, decoder, joint), each building on the one
        before it, so a phase can only start once the earlier ones have
        finished their plan. A run cut into pieces gives the same result as one
        run, up to float rounding: every epoch's key and schedule value depend
        only on the global epoch and the plan.

        Parameters
        ----------
        state
            From `init`, or an earlier `run` or `step`.
        data
            From `prepare`; the same on every call of a training.
        num_epochs
            ``None`` (the default) runs what the plan has left of every phase.
            It reads the state's counters, so it needs a concrete state (not
            under ``jit``), and it raises `AlreadyDoneError` on a finished
            state. A mapping such as ``{"joint": 200}`` runs that many more
            epochs of each phase it names; past the end of the plan the
            schedules hold their end values. Counts are static ints, so a
            mapping works under ``jit``.

        Returns
        -------
        state : TrainState
        info : TrainInfo

        """
        if num_epochs is None:
            if isinstance(state.done, jax.core.Tracer):
                msg = (
                    "num_epochs=None reads the state's epoch counters, so it runs "
                    "only on a concrete state; under jit pass num_epochs."
                )
                raise TypeError(msg)
            left = [
                max(int(t - d), 0)
                for t, d in zip(state.planned, state.done, strict=True)
            ]
            if not any(left):
                msg = (
                    "the plan is finished; pass num_epochs to train past it, "
                    "e.g. num_epochs={'joint': 100}."
                )
                raise AlreadyDoneError(msg)
            counts: dict[str, int] = dict(zip(_PHASES, left, strict=True))
        else:
            counts = _check_phase_counts(num_epochs)
        return self._train(state, data, counts)

    def step(
        self, state: TrainState, data: TrainData, /, *, phase: Phase
    ) -> tuple[TrainState, TrainInfo]:
        """Train one epoch of ``phase``; the same as ``run(num_epochs={phase: 1})``."""
        if phase not in _PHASES:
            msg = f"phase must be one of {_PHASES}, got {phase!r}."
            raise ValueError(msg)
        return self._train(state, data, _check_phase_counts({phase: 1}))

    # ---------------------------------------------------------------

    def params(self, state: TrainState, /) -> TrainParams:
        """Return the part of ``state`` that applies to any data."""
        return TrainParams(
            model=state.model,
            log_bg_density=state.log_bg_density,
            log_bg_velocity=state.log_bg_velocity,
        )

    def restart(
        self,
        state: TrainState,
        key: PRNGKeyArray,
        /,
        *,
        at: Phase,
        plan: Plan | None = None,
    ) -> TrainState:
        """Start phase ``at``, and every phase after it, again.

        The network starts from where the phase before ``at`` ended, as stored
        in ``state.phase_ends``. A restart at ``"encoder"`` draws a new encoder
        from ``key``, and the decoder keeps its initial weights. The restarted
        phases get fresh optimizer states and counters, ``key`` replaces the
        state's key, and ``plan`` (``None``: the state's own) sets the
        schedules of ``at`` and the phases after it. The phases before ``at``
        keep their counters and their counts from the state's plan, whatever
        ``plan`` says of them, since they are not trained again.

        Use it to change a setting of a later phase without training the
        earlier ones again, or to train a phase for longer with the schedule
        stretched to match. It traces under ``jit``.

        Examples
        --------
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import phasecurvefit as pcf

        >>> ang = jnp.linspace(0.0, jnp.pi, 40)
        >>> pos = {"x": 5.0 * jnp.cos(ang), "y": 5.0 * jnp.sin(ang)}
        >>> vel = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}
        >>> ordering = pcf.order(pos, vel)
        >>> trainer = pcf.nn.TrackTrainer()
        >>> plan = pcf.nn.Plan(encoder=2, decoder=2, joint=2)
        >>> state = trainer.init(jr.key(0), pos, vel, ordering, plan=plan)
        >>> state, _ = trainer.run(state, trainer.prepare(pos, vel, ordering))
        >>> longer = plan.replace(joint=4)
        >>> state = trainer.restart(state, jr.key(1), at="joint", plan=longer)
        >>> state.done.tolist(), state.planned.tolist()
        ([2, 2, 0], [2, 2, 4])

        """
        if at not in _PHASES:
            msg = f"at must be one of {_PHASES}, got {at!r}."
            raise ValueError(msg)
        if not _same_membership(self.membership, state):
            msg = (
                "the trainer's membership differs from the one the state was "
                "initialised with: restart with the same trainer."
            )
            raise ValueError(msg)
        i = _PHASES.index(at)
        # A phase's end is stored only once it reaches its plan, so the phases
        # before ``at`` must have.
        unfinished = jnp.any(
            jnp.asarray(state.done)[:i] < jnp.asarray(state.planned)[:i]
        )
        msg = (
            f"restart at {at!r} starts from where the phases before it ended, "
            "but one of them has not finished its plan."
        )
        if _is_concrete(unfinished):
            if bool(unfinished):
                raise ValueError(msg)
        else:
            state = eqx.error_if(state, unfinished, msg)
        plan = state.plan if plan is None else plan
        # The phases before ``at`` are done and are not trained again.
        plan = dataclasses.replace(
            plan, **{name: getattr(state.plan, name) for name in _PHASES[:i]}
        )
        key_model, key_train = jr.split(_as_key(key))
        after_encoder, after_decoder = state.phase_ends
        if i == 0:
            fresh = PathAutoencoder.make(
                after_encoder.normalizer,
                gamma_range=after_encoder.gamma_range,
                decoder=after_encoder.decoder,
                key=key_model,
            )
            model = eqx.tree_at(lambda m: m.encoder, after_encoder, fresh.encoder)
        else:
            # A plan of 0 decoder epochs never stores the decoder's end: the
            # joint phase then starts from the encoder's.
            model = (
                after_encoder
                if i == 1
                else _where_tree(state.done[1] > 0, after_decoder, after_encoder)
            )
        if self.membership is not None:
            model = _with_final_sigma_max(model, self.membership, 0, plan.joint)
        fresh_opt = (
            self.optimizer.init(eqx.filter(model.encoder, eqx.is_array)),
            self.optimizer.init(eqx.filter(model.decoder, eqx.is_array)),
            _fresh_joint_opt(model, self),
        )
        return eqx.tree_at(
            lambda s: (
                s.model,
                s.opt,
                s.done,
                s.planned,
                s.phase_ends,
                s.key_data,
                s.carry_key_data,
            ),
            dataclasses.replace(state, plan=plan),
            (
                model,
                tuple(
                    f if j >= i else o
                    for j, (f, o) in enumerate(zip(fresh_opt, state.opt, strict=True))
                ),
                jnp.asarray(state.done).at[i:].set(0),
                jnp.asarray(plan.counts, dtype=jnp.int32),
                (model, model)
                if i == 0
                else (after_encoder, model)
                if i == 1
                else state.phase_ends,
                jr.key_data(key_train),
                jr.key_data(jr.split(jr.fold_in(key_train, 21), 3)),
            ),
        )

    def encode(
        self,
        state: TrainState | TrainParams,
        q: VectorComponents,
        p: VectorComponents,
        /,
    ) -> Projection:
        r"""Return the encoder's $\gamma$ and membership of every tracer."""
        gamma, prob = state.model.encode(q, p)
        return Projection(gamma=gamma, prob=prob)

    def result(
        self,
        state: TrainState | TrainParams,
        q: VectorComponents,
        p: VectorComponents,
        ordering: OrderingResult | None,
        /,
        *,
        weights: Float[Array, " N"] | None = None,
        track_ends: Literal["half_max", "mask"] = "half_max",
    ) -> TrackResult:
        """Return the trained fit to ``q`` and ``p`` as a `TrackResult`.

        Its ``indices`` hold the members by increasing gamma, padded with ``-1``
        to one entry per tracer. A tracer of weight 0 is never a member. It
        traces under ``jit``.

        Parameters
        ----------
        state
            A trained state, or its `params`.
        q, p
            The tracers to encode, usually the training data.
        ordering
            The ordering trained on, which supplies the weights when ``weights``
            is ``None``; or ``None``.
        weights
            Per-tracer weights for finding the ends of the track, and for
            leaving out the tracers of weight 0.
        track_ends
            How ``track_range`` finds the ends of the curve. ``"half_max"``
            (the default) cuts where the weighted number of samples per unit
            length falls to half its value just inside, the true end of a curve
            blurred by any symmetric kernel. ``"mask"`` reads each end from the
            cap of a mask made by thickening a curve; use it for segmentation
            maps and other images with a definite edge.

        """
        model = state.model
        return _encode_to_result(
            model,
            q,
            p,
            prob_threshold=self.member_threshold,
            gamma_range=model.gamma_range,
            weights=(
                ordering.weights
                if weights is None and ordering is not None
                else weights
            ),
            track_ends=track_ends,
        )
