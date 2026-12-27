r"""`TrackTrainer`: the three-phase autoencoder training as ``init / prepare / run``.

A `TrackTrainer` is static configuration: loss weights, the optimizer and the
batch size. It holds no arrays and no epoch counts, so two equal trainers hash
equal and share compiled code. Training goes in four calls:

- `TrackTrainer.init` builds the `PathAutoencoder` (with the decoder you give it)
  and returns a `TrainState` at epoch 0 of every phase of a `Plan`;
- `TrackTrainer.prepare` turns the data into `TrainData`, padded to a size
  bucket and masked, so fits of similar size share compiled code;
- `TrackTrainer.run` (or `TrackTrainer.step`, one epoch) trains;
- `TrackTrainer.result` and `TrackTrainer.encode` read the trained model.

The data is an argument of every call and is never stored in the state.
"""

__all__: tuple[str, ...] = (
    "AlreadyDoneError",
    "Projection",
    "TrackTrainer",
    "TrainData",
    "TrainInfo",
)

import operator
from collections.abc import Callable, Mapping
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxknn import bucket
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from .autoencoder import PathAutoencoder
from .membership import MixtureMembershipConfig
from .normalize import AbstractNormalizer, StandardScalerNormalizer
from .order_net import _chord_values
from .phase_space_track_net import AbstractPhaseSpaceTrackNet
from .plan import Plan
from .result import AutoencoderResult, _encode_to_result
from .track_net import AbstractTrackNet
from .train_state import _PHASES, Phase, TrainState, _as_key, _init_state, _run_phase
from .trainer import default_optimizer
from phasecurvefit._src.checks import (
    check_position_errors,
    check_velocity_errors,
    check_weights,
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
        Weight of the spatial reconstruction (phase 3).
    lambda_p
        ``(start, stop)`` of the velocity-alignment weight, ramped over phase 3.
    lambda_v
        Weight of the velocity reconstruction of a phase-space decoder (phases 2
        and 3). It stands for an intrinsic velocity width
        $\sigma_v^2 = 1 / (2 \lambda_v)$, which velocity errors add to in
        quadrature.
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
    >>> import jax
    >>> import jax.numpy as jnp
    >>> import phasecurvefit as pcf

    >>> ang = jnp.linspace(0.0, jnp.pi, 40)
    >>> pos = {"x": 5.0 * jnp.cos(ang), "y": 5.0 * jnp.sin(ang)}
    >>> vel = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}
    >>> ordering = pcf.order(pos, vel)

    >>> trainer = pcf.nn.TrackTrainer()
    >>> plan = pcf.nn.Plan(encoder=2, decoder=2, joint=2)
    >>> state = trainer.init(jax.random.key(0), pos, vel, ordering, plan=plan)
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
        decoder: AbstractTrackNet
        | Callable[[PRNGKeyArray], AbstractTrackNet]
        | None = None,
        normalizer: Literal["auto"] | AbstractNormalizer = "auto",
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
            background density.
        ordering
            The ordering to train on, from `phasecurvefit.order`. Its
            ``gamma_range`` sets the encoder's.
        plan
            Epochs per phase; it sets the length of every schedule.
        decoder
            The track net. ``None`` (the default) is a q-only `TrackNet`. A
            module, such as a `PhaseSpaceTrackNet`, is used with its weights as
            the start. A callable is called with a key derived from ``key`` and
            returns the module, so each key gets fresh weights.
        normalizer
            ``"auto"`` (the default) fits a `StandardScalerNormalizer` to
            ``q`` and ``p``; or a normalizer to use as it is.

        Returns
        -------
        TrainState

        """
        key_model, key_train = jr.split(_as_key(key))
        if isinstance(normalizer, AbstractNormalizer):
            norm = normalizer
        elif normalizer == "auto":
            norm = StandardScalerNormalizer(q, p)
        else:
            msg = f"normalizer must be 'auto' or a normalizer, got {normalizer!r}."  # type: ignore[unreachable]  # runtime check of a Literal
            raise ValueError(msg)
        if decoder is not None and not isinstance(decoder, AbstractTrackNet):
            if not callable(decoder):
                msg = (  # type: ignore[unreachable]  # runtime check of the annotation
                    "decoder must be None, a track net, or a callable that takes "
                    f"a key and returns one; got {type(decoder).__name__}."
                )
                raise TypeError(msg)
            # The key `PathAutoencoder.make` would give a default decoder.
            decoder = decoder(jr.split(key_model)[1])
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
            takes ``ordering.weights``.
        position_errors, velocity_errors
            1-sigma measurement errors per axis, dicts with the positions' and
            the velocities' keys, in their units. Only the joint phase uses
            them. With ``membership`` the position errors join the foreground
            width in the mixture likelihood; without it they weight each
            position residual by its inverse variance. Velocity errors need a
            phase-space decoder: each squared velocity residual is divided by
            $1 + 2 \lambda_v e^2$. ``None`` takes the ordering's own.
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
            # Padding weighs 0: switched off.
            w = jnp.pad(check_weights(weights, n), (0, n_pad))
        chord = None
        if ordering.chord is not None:
            chord = _pad_rows(_chord_values(ordering.chord), n_pad)
        return TrainData(
            positions=_pad_rows(q, n_pad),
            velocities=_pad_rows(p, n_pad),
            indices=jnp.pad(ordering.indices, (0, n_pad), constant_values=-1),
            chord=chord,
            weights=w,
            position_errors=_pad_rows(position_errors, n_pad),
            velocity_errors=_pad_rows(velocity_errors, n_pad),
            valid=jnp.arange(n + n_pad) < n,
            exclude=None if exclude is None else _pad_exclude(exclude, n, n_pad),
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
                "velocity_errors need a phase-space decoder "
                "(`PhaseSpaceTrackNet`): the decoder must predict a velocity."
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

    def encode(
        self, state: TrainState, q: VectorComponents, p: VectorComponents, /
    ) -> Projection:
        r"""Return the encoder's $\gamma$ and membership of every tracer."""
        gamma, prob = state.model.encode(q, p)
        return Projection(gamma=gamma, prob=prob)

    def result(
        self,
        state: TrainState,
        q: VectorComponents,
        p: VectorComponents,
        ordering: OrderingResult,
        /,
        *,
        weights: Float[Array, " N"] | None = None,
        track_ends: Literal["half_max", "mask"] = "half_max",
    ) -> AutoencoderResult:
        """Return the trained fit to ``q`` and ``p`` as an `AutoencoderResult`.

        Its ``indices`` hold the members by increasing gamma, padded with ``-1``
        to one entry per tracer. It traces under ``jit``.

        Parameters
        ----------
        state
            A trained state.
        q, p
            The tracers to encode, usually the training data.
        ordering
            The ordering trained on; supplies the weights when ``weights`` is
            ``None``.
        weights
            Per-tracer weights for finding the ends of the track.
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
            weights=ordering.weights if weights is None else weights,
            track_ends=track_ends,
        )
