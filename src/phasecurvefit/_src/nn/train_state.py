r"""Resumable training phases and the fixed-structure `TrainState`.

`train_autoencoder` runs three phases from start to finish. This module runs the
same phases in pieces. A `TrainState` holds everything a phase needs to carry on
from where it stopped: the model, the three optimizer states, the optimizer's
random keys, and how many epochs of each phase are `done` of the `planned`
ones. `run_phase` then trains a phase for some more epochs.

Running a phase for $n_1$ epochs and then $n_2$ more gives the same result as one
run of $n_1 + n_2$ epochs, up to float rounding. Two things make that so.

- Each epoch's random key depends on the phase and the global epoch index only:
  ``fold_in(fold_in(key, phase), epoch)``.
- Each schedule (the velocity weight $\lambda_p$, the width ceiling, the
  membership ramp and the coupling ramp) is a clipped function of the global
  epoch index and the *planned* length of the phase, not of the length of one
  call.

The structure of a `TrainState` does not change: every optimizer state exists
from `init_train_state` on, as does the width net when membership is on, so
``eqx.filter_jit`` compiles one program per phase and number of epochs, and a
traced ``done`` is fine.
"""

__all__: tuple[str, ...] = ("TrainState", "init_train_state", "run_phase")

import operator
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from jaxtyping import Array, Float, Int, PRNGKeyArray, UInt32

from jaxmore.nn import EpochWindow

from .abstractautoencoder import AbstractAutoencoder
from .autoencoder import (
    PathAutoencoder,
    TrainingConfig,
    _decoder_targets,
    _encode_all,
    _joint_filter_spec,
    _joint_problem,
    _log_bg_density,
    _with_final_sigma_max,
)
from .membership import MixtureMembershipConfig
from .order_net import _ordering_problem
from .phase_space_loss import _warn_default_weights_with_coupling
from .phase_space_track_net import AbstractPhaseSpaceTrackNet
from .physical import physical_scales
from .plan import Plan
from .track_net import _track_problem
from .trainer import _resolve_pbar
from phasecurvefit._src.checks import _check_error_array

type Phase = Literal["encoder", "decoder", "joint"]

_PHASES: tuple[Phase, ...] = ("encoder", "decoder", "joint")

# Offsets of the fixed keys derived from the base key, next to the three phase keys.
_DENSITY_KEY, _ENCODE_KEY, _MEAN_KEY = 10, 11, 12


class TrainState(eqx.Module):
    """Everything autoencoder training carries from one epoch to the next.

    It has one pytree structure for its whole life, so it can be an argument or
    a result of an ``eqx.filter_jit`` function (some leaves are functions, which
    plain ``jax.jit`` refuses) and, once split with ``eqx.partition``, a ``lax``
    carry. Build one with `init_train_state`; advance it with `run_phase`.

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
        is made from the initial model; `run_phase` replaces it with one made from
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
    key_data
        Raw data of the base key; phase and epoch keys are ``fold_in``s of it.
    carry_key_data
        Raw data of each phase's optimizer-carry key, which the step threads
        from batch to batch.
    plan
        The `Plan`, static.
    membership
        Whether the state was initialised with mixture membership, static.
        `run_phase` refuses a configuration that differs in this. The other
        membership settings (background density, ceiling, ramp, width size) are
        part of the configuration that must be the same on every call; they are
        not compared.

    """

    model: PathAutoencoder
    opt: tuple[optax.OptState, optax.OptState, optax.OptState]
    done: Int[Array, " 3"]
    planned: Int[Array, " 3"]
    phase_ends: tuple[PathAutoencoder, PathAutoencoder]
    log_bg_density: Float[Array, ""]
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


def init_train_state(
    model: AbstractAutoencoder,
    all_ws: Float[Array, "N TwoF"],
    /,
    *,
    config: TrainingConfig | None = None,
    plan: Plan | None = None,
    key: PRNGKeyArray,
) -> TrainState:
    r"""Start autoencoder training: a `TrainState` at epoch 0 of every phase.

    Parameters
    ----------
    model
        The untrained `PathAutoencoder`.
    all_ws
        Phase-space coordinates in the model's normalized frame, shape
        ``(N, 2 * n_dims)``. They fix the background density of the mixture
        membership; they are data and every `run_phase` call takes them again.
    config
        The training configuration. Its epoch counts only set the default
        ``plan``. `run_phase` takes the same config on every call.
    plan
        Epochs per phase. ``None`` (the default) is ``config.plan``.
    key
        The base random key of the whole training. It is stored in the state as
        raw key data: `run_phase` takes no key. Use a key of the default
        implementation (``jax.random.key(seed)`` or ``PRNGKey``); the state
        does not record another one.

    Returns
    -------
    TrainState

    """
    if not isinstance(model, PathAutoencoder):
        msg = f"init_train_state needs a PathAutoencoder, got {type(model).__name__}."
        raise TypeError(msg)
    config = TrainingConfig() if config is None else config
    plan = config.plan if plan is None else plan
    _warn_default_weights_with_coupling(model.decoder, config.lambda_q, config.lambda_v)
    if isinstance(model.decoder, AbstractPhaseSpaceTrackNet):
        # Fail now, not after the first two phases, if the velocity keys are
        # in a different order from the position keys.
        physical_scales(model.normalizer, all_ws.shape[1] // 2)

    key = _as_key(key)
    membership = config.membership
    log_bg_density = jnp.zeros((), dtype=all_ws.dtype)
    if membership is not None:
        if model.width is None:
            model = eqx.tree_at(
                lambda m: m.width,
                model,
                membership.make_width_net(key=jr.fold_in(key, 20)),
                is_leaf=lambda x: x is None,
            )
        log_bg_density = _log_bg_density(membership, all_ws)
        # The width reports the ceiling it has trained under: `start` at epoch 0.
        model = _with_final_sigma_max(model, membership, 0, plan.joint)

    opt = (
        config.optimizer.init(eqx.filter(model.encoder, eqx.is_array)),
        config.optimizer.init(eqx.filter(model.decoder, eqx.is_array)),
        _fresh_joint_opt(model, config),
    )
    return TrainState(
        model=model,
        opt=opt,
        done=jnp.zeros(3, dtype=jnp.int32),
        planned=jnp.asarray(plan.counts, dtype=jnp.int32),
        phase_ends=(model, model),
        log_bg_density=log_bg_density,
        key_data=jr.key_data(key),
        carry_key_data=jr.key_data(jr.split(jr.fold_in(key, 21), 3)),
        plan=plan,
        membership=membership is not None,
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


def _fresh_joint_opt(model: PathAutoencoder, config: TrainingConfig, /) -> Any:
    """Return the joint phase's optimizer state for ``model`` (no normalizer)."""
    bare = eqx.tree_at(lambda m: m.normalizer, model, None)
    spec = _joint_filter_spec(
        bare, config.membership, config.freeze_encoder_final_training
    )
    return config.optimizer.init(eqx.filter(bare, spec))


def _joint_opt(state: TrainState, config: TrainingConfig, /) -> Any:
    """Return the joint optimizer state, fresh while the phase is unstarted.

    It starts from the model the joint phase starts from, not the initial one (they
    differ for an optimizer whose state copies the parameters).
    """
    return _where_tree(
        state.done[2] == 0, _fresh_joint_opt(state.model, config), state.opt[2]
    )


def _build_phase(
    state: TrainState,
    all_ws: Array,
    ordering_indices: Array,
    config: TrainingConfig,
    p: int,
    /,
    *,
    chord: Array | None,
    weights: Array | None,
    position_errors: Array | None,
    velocity_errors: Array | None,
) -> tuple[Any, Any, Any, Any, Any]:
    """Set up phase ``p``: ``(trainer, data, mask, carry, normalizer)``.

    The targets of the later phases are rebuilt here, from the encoder as the first
    phase left it (``phase_ends[0]``) and the data, so every piece of a phase sees
    the same ones. ``normalizer`` is the one the joint phase takes out of the
    model for the loop, else ``None``.
    """
    key = _as_key(state.key_data)
    carry_key = _as_key(state.carry_key_data[p])
    model = state.model
    encoder = state.phase_ends[0].encoder

    trainer: Any
    data: Any
    mask: Any
    if p == 0:
        cfg = config.encoderonly_config()
        trainer, data, mask = _ordering_problem(
            model.encoder, all_ws, ordering_indices, cfg, chord=chord, weights=weights
        )
        return trainer, data, mask, (model.encoder, state.opt[0], carry_key), None

    if p == 1:
        dcfg = config.decoderonly_config()
        gamma, qs_mean, ps_mean, mask = _decoder_targets(
            encoder,
            all_ws,
            ordering_indices,
            weights,
            member_threshold=config.member_threshold,
            is_phase_space=isinstance(model.decoder, AbstractPhaseSpaceTrackNet),
            encode_key=jr.fold_in(key, _ENCODE_KEY),
            mean_key=jr.fold_in(key, _MEAN_KEY),
        )
        trainer, data = _track_problem(
            model.decoder, gamma, qs_mean, mask, dcfg, weights=weights, ps_mean=ps_mean
        )
        return trainer, data, mask, (model.decoder, state.opt[1], carry_key), None

    jcfg = config.autoencoder_config()
    shape = (all_ws.shape[0], all_ws.shape[1] // 2)
    if position_errors is not None:
        position_errors = _check_error_array(position_errors, shape)
    if velocity_errors is not None:
        velocity_errors = _check_error_array(velocity_errors, shape, "velocity_errors")
    _, prob = _encode_all(encoder, all_ws, jr.fold_in(key, _ENCODE_KEY))
    trainer, data, mask, normalizer = _joint_problem(
        model,
        encoder,
        all_ws,
        prob > config.member_threshold,
        jcfg,
        weights=weights,
        position_errors=position_errors,
        velocity_errors=velocity_errors,
        log_bg_density=state.log_bg_density,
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


def run_phase(
    state: TrainState,
    all_ws: Float[Array, "N TwoF"],
    ordering_indices: Int[Array, " N"],
    /,
    *,
    config: TrainingConfig,
    phase: Phase,
    num_epochs: int,
    chord: Float[Array, " N"] | None = None,
    weights: Float[Array, " N"] | None = None,
    position_errors: Float[Array, "N D"] | None = None,
    velocity_errors: Float[Array, "N D"] | None = None,
) -> tuple[TrainState, Float[Array, " {num_epochs}"]]:
    r"""Train one phase for ``num_epochs`` more epochs.

    The data and ``config`` are arguments, not part of the state, and must be the
    same on every call of a training. Phases run in order: each phase needs every
    earlier one to have completed its plan (the decoder phase needs the encoder
    phase, the joint phase needs both). The decoder and joint phases build their
    targets from the encoder the encoder phase ended with, and the joint phase
    starts from the trained decoder. That is checked when ``state`` is concrete.

    ``num_epochs`` is a static Python int and sets the length of the loop only.
    Past the end of the plan, the schedules stay at their end values. The whole
    function is traceable; under ``jit`` close over ``config`` and the data, as
    a `TrainingConfig` is not hashable.

    Parameters
    ----------
    state
        From `init_train_state` or an earlier `run_phase`.
    all_ws, ordering_indices, chord, weights, position_errors, velocity_errors
        As for `train_autoencoder`'s array overload.
    config
        The configuration the state was initialised with.
    phase
        ``"encoder"``, ``"decoder"`` or ``"joint"``.
    num_epochs
        Epochs to run in this call.

    Returns
    -------
    state : TrainState
    losses : Array, shape (num_epochs,)

    """
    if phase not in _PHASES:
        msg = f"phase must be one of {_PHASES}, got {phase!r}."
        raise ValueError(msg)
    p = _PHASES.index(phase)
    n = operator.index(num_epochs)
    if n < 0:
        msg = f"num_epochs must be non-negative, got {n}."
        raise ValueError(msg)
    if (config.membership is not None) != state.membership:
        msg = (
            "config.membership differs from the one the state was initialised "
            "with: initialise the state with the same config."
        )
        raise ValueError(msg)
    # The checks of `jaxmore`'s trainer, which an empty phase would otherwise skip.
    batch_size = operator.index(config.batch_size)
    if batch_size <= 0:
        msg = f"batch_size must be a positive int, got {config.batch_size!r}."
        raise ValueError(msg)
    if n:
        _check_ready(state, phase, p)

    # An empty phase builds its problem too: `train_autoencoder` runs empty phases,
    # and their inputs are checked as those of a phase of one epoch.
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
    )
    if n == 0:
        return state, jnp.zeros((0,), dtype=jnp.result_type(float))
    step_key = jr.fold_in(_as_key(state.key_data), p)
    (part, opt, carry_key), losses = trainer.run(
        carry,
        (mask, data),
        num_epochs=n,
        batch_size=config.batch_size,
        key=step_key,
        show_pbar=_resolve_pbar(config.show_pbar, (data, step_key)),
        jit=True,
        window=EpochWindow(state.done[p], state.planned[p]),
    )
    new_state = _advance(
        state, p, part, opt, carry_key, n, normalizer, config.membership
    )
    return new_state, losses
