r"""Resumable training phases and the fixed-structure `TrainState`.

Autoencoder training has three phases, and `TrackTrainer` runs them in pieces. A
`TrainState` holds everything a phase needs to carry on from where it stopped:
the model, the three optimizer states, the optimizer's random keys, and how many
epochs of each phase are `done` of the `planned` ones. `_run_phase` trains a
phase for some more epochs.

Running a phase for $n_1$ epochs and then $n_2$ more gives the same result as one
run of $n_1 + n_2$ epochs, up to float rounding. Two things make that so.

- Each epoch's random key depends on the phase and the global epoch index only:
  ``fold_in(fold_in(key, phase), epoch)``.
- Each schedule (the velocity weight $\lambda_p$, the width ceiling, the
  membership ramp and the coupling ramp) is a clipped function of the global
  epoch index and the *planned* length of the phase, not of the length of one
  call.

The structure of a `TrainState` does not change: every optimizer state exists
from ``TrackTrainer.init`` on, as does the width net when membership is on, so
``eqx.filter_jit`` compiles one program per phase and number of epochs, and a
traced ``done`` is fine.
"""

__all__: tuple[str, ...] = ("TrainState",)

import operator
from typing import TYPE_CHECKING, Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray, UInt32

from jaxmore.nn import EpochWindow

from .abstractautoencoder import AbstractAutoencoder
from .autoencoder import (
    EncoderDecoderTrainingConfig,
    PathAutoencoder,
    _check_velocity_mixture,
    _decoder_targets,
    _encode_all,
    _joint_filter_spec,
    _joint_problem,
    _log_bg_density,
    _log_bg_velocity,
    _with_final_sigma_max,
)
from .membership import MixtureMembershipConfig
from .order_net import OrderingTrainingConfig, _ordering_problem
from .phase_space_loss import _warn_default_weights
from .phase_space_track_net import AbstractPhaseSpaceTrackNet
from .physical import physical_scales
from .plan import Plan
from .track_net import TrackTrainingConfig, _track_problem
from phasecurvefit._src.checks import _check_error_array

if TYPE_CHECKING:
    from .track_trainer import TrackTrainer

type Phase = Literal["encoder", "decoder", "joint"]

_PHASES: tuple[Phase, ...] = ("encoder", "decoder", "joint")

# Offsets of the fixed keys derived from the base key, next to the three phase keys.
_DENSITY_KEY, _ENCODE_KEY, _MEAN_KEY = 10, 11, 12


class TrainState(eqx.Module):
    """Everything autoencoder training carries from one epoch to the next.

    It has one pytree structure for its whole life, so it can be an argument or
    a result of an ``eqx.filter_jit`` function (some leaves are functions, which
    plain ``jax.jit`` refuses) and, once split with ``eqx.partition``, a ``lax``
    carry. Build one with `TrackTrainer.init`; advance it with `TrackTrainer.run`
    or `TrackTrainer.step`.

    A state held as numpy arrays (read back from the host) runs too, but is not
    copied: the leaves a call leaves alone are shared with the state it returns.

    Attributes
    ----------
    model
        The autoencoder, with its normalizer. When training uses mixture
        membership it holds a `WidthNet` from the start, whose ``sigma_max`` is
        the width ceiling reached so far.
    opt
        Optimizer states of the encoder, decoder and joint phases. The joint one
        is made from the initial model; training replaces it with one made from
        the model the joint phase starts from, so it is only meaningful once that
        phase has begun.
    done
        Epochs completed in each phase, in order ``(encoder, decoder, joint)``.
    planned
        Epochs each phase's schedules span: the `Plan`, as an array.
    phase_ends
        The model after the encoder phase and after the decoder phase. A phase
        that starts later rebuilds its targets from the first of them, so a
        piece in the middle of a phase sees the same targets as the first piece.
        Until a phase ends its slot holds the initial model.
    log_bg_density
        Log of the flat background density of the mixture membership, fixed at
        ``init`` from the data (0 without membership).
    log_bg_velocity
        Log of the flat velocity background density on each axis, fixed at
        ``init`` too.
        ``None`` unless the membership has ``velocity_membership``.
    key_data
        Raw data of the base key; phase and epoch keys are made from it with
        ``fold_in``.
    carry_key_data
        Raw data of each phase's optimizer-carry key, which the step threads
        from batch to batch.
    plan
        The `Plan`, static.
    membership
        Whether the state was initialised with mixture membership, static.
        Training refuses a `TrackTrainer` that differs in this, or in
        ``velocity_membership``. The other
        membership settings (background density, ceiling, ramp, width size) are
        part of the trainer that must be the same on every call; they are not
        compared.

    """

    model: PathAutoencoder
    opt: tuple[optax.OptState, optax.OptState, optax.OptState]
    done: Int[Array, " 3"]
    planned: Int[Array, " 3"]
    phase_ends: tuple[PathAutoencoder, PathAutoencoder]
    log_bg_density: Float[Array, ""]
    log_bg_velocity: Float[Array, " D"] | None
    key_data: UInt32[Array, " ..."]
    carry_key_data: UInt32[Array, "3 ..."]
    plan: Plan = eqx.field(static=True)
    membership: bool = eqx.field(static=True)


def _as_key(key: PRNGKeyArray | UInt32[Array, " 2"], /) -> PRNGKeyArray:
    """Return a typed key, given one or raw key data.

    Anything else, such as a Python int, raises JAX's own ``TypeError``.
    """
    typed = hasattr(key, "dtype") and jnp.issubdtype(key.dtype, jax.dtypes.prng_key)
    return key if typed else jr.wrap_key_data(key)


def _init_state(
    model: AbstractAutoencoder,
    all_ws: Float[Array, "N TwoF"],
    trainer: "TrackTrainer",
    plan: Plan,
    key: PRNGKeyArray,
    /,
) -> TrainState:
    r"""Start autoencoder training: a `TrainState` at epoch 0 of every phase.

    ``all_ws`` are the phase-space coordinates in the model's normalized frame,
    shape ``(N, 2 * n_dims)``. They fix the background density of the mixture
    membership. ``key`` is the base random key of the whole training, stored as
    raw key data: training takes no key after this.
    """
    if not isinstance(model, PathAutoencoder):
        msg = f"training needs a PathAutoencoder, got {type(model).__name__}."
        raise TypeError(msg)
    _warn_default_weights(
        model.decoder,
        trainer.lambda_q,
        trainer.lambda_v,
        mixture=trainer.membership is not None,
    )
    if isinstance(model.decoder, AbstractPhaseSpaceTrackNet):
        # Fail now, not after the first two phases, if the velocity keys are
        # in a different order from the position keys.
        physical_scales(model.normalizer, all_ws.shape[1] // 2)

    key = _as_key(key)
    membership = trainer.membership
    log_bg_density = jnp.zeros((), dtype=all_ws.dtype)
    log_bg_velocity = None
    if membership is not None:
        if model.width is None:
            model = eqx.tree_at(
                lambda m: m.width,
                model,
                membership.make_width_net(key=jr.fold_in(key, 20)),
                is_leaf=lambda x: x is None,
            )
        log_bg_density = _log_bg_density(membership, all_ws)
        log_bg_velocity = _log_bg_velocity(
            membership, all_ws, model.decoder, trainer.lambda_v
        )
        # The width reports the ceiling it has trained under: `start` at epoch 0.
        model = _with_final_sigma_max(model, membership, 0, plan.joint)

    opt = (
        trainer.optimizer.init(eqx.filter(model.encoder, eqx.is_array)),
        trainer.optimizer.init(eqx.filter(model.decoder, eqx.is_array)),
        _fresh_joint_opt(model, trainer),
    )
    return TrainState(
        model=model,
        opt=opt,
        done=jnp.zeros(3, dtype=jnp.int32),
        planned=jnp.asarray(plan.counts, dtype=jnp.int32),
        phase_ends=(model, model),
        log_bg_density=log_bg_density,
        log_bg_velocity=log_bg_velocity,
        key_data=jr.key_data(key),
        carry_key_data=jr.key_data(jr.split(jr.fold_in(key, 21), 3)),
        plan=plan,
        membership=membership is not None,
    )


def _same_membership(
    membership: MixtureMembershipConfig | None, state: TrainState, /
) -> bool:
    """Whether ``membership`` is the kind of mixture ``state`` was initialised with."""
    in_mixture = membership is not None and membership.velocity_membership
    return (membership is not None) == state.membership and in_mixture == (
        state.log_bg_velocity is not None
    )


def _is_concrete(x: Array, /) -> bool:
    return not isinstance(x, jax.core.Tracer)


def _where_tree(pred: Array, new: Any, old: Any, /) -> Any:
    """Choose ``new`` where ``pred`` holds and ``old`` elsewhere, leaf by leaf."""
    new_dyn, static = eqx.partition(new, eqx.is_array)
    old_dyn = eqx.filter(old, eqx.is_array)
    dyn = jax.tree.map(lambda a, b: jnp.where(pred, a, b), new_dyn, old_dyn)
    return eqx.combine(dyn, static)


def _check_ready(state: TrainState, phase: Phase, p: int, /) -> None:
    """Raise if an earlier phase is unfinished or a later one has begun (concrete only).

    A phase builds its targets from the phases before it, and a later phase has
    already used the encoder and decoder that this one would change.
    """
    if not (_is_concrete(state.done) and _is_concrete(state.planned)):
        return
    for q in range(p):
        if state.done[q] < state.planned[q]:
            n = int(state.planned[q])
            msg = (
                f"the {phase} phase needs the {_PHASES[q]} phase to have finished "
                f"its plan ({n} epoch{'' if n == 1 else 's'}), but only "
                f"{int(state.done[q])} done."
            )
            raise ValueError(msg)
    for q in range(p + 1, 3):
        if state.done[q] > 0:
            msg = (
                f"the {phase} phase cannot run more epochs: the {_PHASES[q]} phase "
                f"has begun and was built on this phase's end."
            )
            raise ValueError(msg)


def _fresh_joint_opt(model: PathAutoencoder, config: "TrackTrainer", /) -> Any:
    """Return the joint phase's optimizer state for ``model`` (no normalizer)."""
    bare = eqx.tree_at(lambda m: m.normalizer, model, None)
    spec = _joint_filter_spec(bare, config.membership, config.freeze_encoder)
    return config.optimizer.init(eqx.filter(bare, spec))


def _joint_opt(state: TrainState, config: "TrackTrainer", /) -> Any:
    """Return the joint optimizer state, fresh while the phase is unstarted.

    It starts from the model the joint phase starts from, not the initial one (they
    differ for an optimizer whose state copies the parameters).
    """
    return _where_tree(
        state.done[2] == 0, _fresh_joint_opt(state.model, config), state.opt[2]
    )


def _encoder_config(t: "TrackTrainer", /) -> OrderingTrainingConfig:
    """Return the phase-1 (`OrderingNet`) config of a `TrackTrainer`."""
    return OrderingTrainingConfig(
        optimizer=t.optimizer,
        n_epochs=0,  # unused: `_run_phase` takes the epochs
        batch_size=t.batch_size,
        lambda_prob=t.lambda_prob,
        show_pbar=False,
    )


def _decoder_config(t: "TrackTrainer", /) -> TrackTrainingConfig:
    """Return the phase-2 (track net) config of a `TrackTrainer`."""
    return TrackTrainingConfig(
        optimizer=t.optimizer,
        n_epochs=0,
        batch_size=t.batch_size,
        show_pbar=False,
        lambda_v=t.lambda_v,
    )


def _joint_config(t: "TrackTrainer", /) -> EncoderDecoderTrainingConfig:
    """Return the phase-3 (joint) config of a `TrackTrainer`."""
    return EncoderDecoderTrainingConfig(
        optimizer=t.optimizer,
        n_epochs=0,
        batch_size=t.batch_size,
        show_pbar=False,
        lambda_q=t.lambda_q,
        lambda_p=t.lambda_p,
        lambda_v=t.lambda_v,
        member_threshold=t.member_threshold,
        membership=t.membership,
        freeze_encoder=t.freeze_encoder,
        weight_by_density=(
            dict(t.weight_by_density)
            if isinstance(t.weight_by_density, tuple)
            else t.weight_by_density
        ),
    )


def _build_phase(
    state: TrainState,
    all_ws: Array,
    ordering_indices: Array,
    config: "TrackTrainer",
    p: int,
    /,
    *,
    chord: Array | None,
    weights: Array | None,
    position_errors: Array | None,
    velocity_errors: Array | None,
    valid: Array,
    exclude: Array | None = None,
) -> tuple[Any, Any, Any, Any, Any]:
    """Set up phase ``p``: ``(trainer, data, mask, carry, normalizer)``.

    The targets of the later phases are rebuilt here, from the encoder as the first
    phase left it (``phase_ends[0]``) and the data, so every piece of a phase sees
    the same ones. ``normalizer`` is the one the joint phase takes out of the
    model for the loop, else ``None``. ``valid`` flags the real rows: the rest
    are the size-bucket padding of `TrainData`, which no phase trains on. The
    first two phases see only ordered tracers, and padding is never ordered; the
    joint phase leaves padding out of its member mask and gives it weight 0.
    ``exclude`` flags tracers kept out of the track fit: the decoder and joint
    phases give them no say (the decoder's mask drops them, the joint phase's
    weight is 0). The encoder phase is unchanged, so they keep their place in
    the ordering.
    """
    key = _as_key(state.key_data)
    carry_key = _as_key(state.carry_key_data[p])
    model = state.model
    encoder = state.phase_ends[0].encoder

    trainer: Any
    data: Any
    mask: Any
    if p == 0:
        cfg = _encoder_config(config)
        trainer, data, mask = _ordering_problem(
            model.encoder, all_ws, ordering_indices, cfg, chord=chord, weights=weights
        )
        return trainer, data, mask, (model.encoder, state.opt[0], carry_key), None

    if p == 1:
        dcfg = _decoder_config(config)
        gamma, qs_mean, ps_mean, mask = _decoder_targets(
            encoder,
            all_ws,
            ordering_indices,
            weights,
            member_threshold=config.member_threshold,
            exclude=exclude,
            target_window=config.target_window,
            is_phase_space=isinstance(model.decoder, AbstractPhaseSpaceTrackNet),
            encode_key=jr.fold_in(key, _ENCODE_KEY),
            mean_key=jr.fold_in(key, _MEAN_KEY),
        )
        trainer, data = _track_problem(
            model.decoder, gamma, qs_mean, mask, dcfg, weights=weights, ps_mean=ps_mean
        )
        return trainer, data, mask, (model.decoder, state.opt[1], carry_key), None

    jcfg = _joint_config(config)
    shape = (all_ws.shape[0], all_ws.shape[1] // 2)
    if position_errors is not None:
        position_errors = _check_error_array(position_errors, shape)
    if velocity_errors is not None:
        velocity_errors = _check_error_array(velocity_errors, shape, "velocity_errors")
    _, prob = _encode_all(encoder, all_ws, jr.fold_in(key, _ENCODE_KEY))
    if weights is None:
        # Weight 0 switches the padding off; 1 elsewhere is the same as no weights.
        weights = valid.astype(all_ws.dtype)
    if exclude is not None:
        weights = jnp.where(exclude, 0.0, weights).astype(weights.dtype)
    is_member = (prob > config.member_threshold) & valid
    if exclude is not None:
        is_member = is_member & ~exclude
    trainer, data, mask, normalizer = _joint_problem(
        model,
        encoder,
        all_ws,
        is_member,
        jcfg,
        weights=weights,
        position_errors=position_errors,
        velocity_errors=velocity_errors,
        log_bg_density=state.log_bg_density,
        log_bg_velocity=state.log_bg_velocity,
        density_key=jr.fold_in(key, _DENSITY_KEY),
    )
    bare = eqx.tree_at(lambda m: m.normalizer, model, None)
    return (
        trainer,
        data,
        mask,
        (bare, _joint_opt(state, config), carry_key),
        normalizer,
    )


def _advance(
    state: TrainState,
    p: int,
    part: Any,
    opt: Any,
    carry_key: PRNGKeyArray,
    n: int,
    normalizer: Any,
    membership: MixtureMembershipConfig | None,
    /,
) -> TrainState:
    """Return the state after phase ``p`` ran ``n`` more epochs, ending in ``part``."""
    model = state.model
    new_done = state.done[p] + n
    if p == 0:
        model = eqx.tree_at(lambda m: m.encoder, model, part)
    elif p == 1:
        model = eqx.tree_at(lambda m: m.decoder, model, part)
    else:
        model = eqx.tree_at(
            lambda m: m.normalizer, part, normalizer, is_leaf=lambda x: x is None
        )
        if membership is not None:
            model = _with_final_sigma_max(model, membership, new_done, state.planned[2])

    phase_ends = state.phase_ends
    if p < 2:
        # The end of a phase is its model once it has reached its planned length
        # (and later pieces past the plan move it, as no later phase has begun).
        end = _where_tree(new_done >= state.planned[p], model, phase_ends[p])
        phase_ends = (end, phase_ends[1]) if p == 0 else (phase_ends[0], end)

    return eqx.tree_at(
        lambda s: (s.model, s.opt, s.done, s.phase_ends, s.carry_key_data),
        state,
        (
            model,
            tuple(opt if i == p else o for i, o in enumerate(state.opt)),
            jnp.asarray(state.done).at[p].set(new_done),
            phase_ends,
            jnp.asarray(state.carry_key_data).at[p].set(jr.key_data(carry_key)),
        ),
    )


def _run_phase(
    state: TrainState,
    all_ws: Float[Array, "N TwoF"],
    ordering_indices: Int[Array, " N"],
    config: "TrackTrainer",
    phase: Phase,
    num_epochs: int,
    /,
    *,
    chord: Float[Array, " N"] | None,
    weights: Float[Array, " N"] | None,
    position_errors: Float[Array, "N D"] | None,
    velocity_errors: Float[Array, "N D"] | None,
    valid: Bool[Array, " N"],
    exclude: Bool[Array, " N"] | None = None,
) -> tuple[TrainState, Float[Array, " {num_epochs}"]]:
    r"""Train one phase for ``num_epochs`` more epochs.

    The arrays are in the model's normalized frame. Phases run in order: each phase
    needs every earlier one to have completed its plan (the decoder phase needs the
    encoder phase, the joint phase needs both). The decoder and joint phases build
    their targets from the encoder the encoder phase ended with, and the joint phase
    starts from the trained decoder. That is checked when ``state`` is concrete.

    ``num_epochs`` is a static Python int and sets the length of the loop only.
    Past the end of the plan, the schedules stay at their end values.
    """
    # `TrackTrainer` checks the phase name and skips phases of no epochs.
    p = _PHASES.index(phase)
    n = operator.index(num_epochs)
    if n < 0:
        msg = f"num_epochs must be non-negative, got {n}."
        raise ValueError(msg)
    if not _same_membership(config.membership, state):
        msg = (
            "the trainer's membership differs from the one the state was "
            "initialised with: initialise the state with the same trainer."
        )
        raise ValueError(msg)
    if state.log_bg_velocity is not None:
        # `init` checked its own trainer's lambda_v; this one may differ.
        _check_velocity_mixture(
            state.model.decoder,
            config.lambda_v,
            "MixtureMembershipConfig(velocity_membership=True)",
        )
    _check_ready(state, phase, p)

    trainer, data, mask, carry, normalizer = _build_phase(
        state,
        all_ws,
        ordering_indices,
        config,
        p,
        chord=chord,
        weights=weights,
        position_errors=position_errors,
        velocity_errors=velocity_errors,
        valid=valid,
        exclude=exclude,
    )
    step_key = jr.fold_in(_as_key(state.key_data), p)
    (part, opt, carry_key), losses = trainer.run(
        carry,
        (mask, data),
        num_epochs=n,
        batch_size=config.batch_size,
        key=step_key,
        show_pbar=False,
        jit=True,
        window=EpochWindow(state.done[p], state.planned[p]),
    )
    new_state = _advance(
        state, p, part, opt, carry_key, n, normalizer, config.membership
    )
    return new_state, losses
