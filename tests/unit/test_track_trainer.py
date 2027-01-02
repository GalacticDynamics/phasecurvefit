"""`TrackTrainer`: static config, ``init / prepare / run / step / encode / result``.

These are unit tests of the State API, so every training here is a plan of two
epochs per phase on 40 tracers. They check what each call returns, that the data
is padded to a size bucket and the padding is never trained on, that the trainer
is static and hashable, and that training traces under ``filter_jit`` and maps
under ``filter_vmap``.
"""

import functools as ft

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import pytest
from jaxknn import bucket

import phasecurvefit as pcf

N = 40
PLAN = pcf.nn.Plan(encoder=2, decoder=2, joint=2)
ALL = {"encoder": 2, "decoder": 2, "joint": 2}


@ft.cache
def _data() -> tuple[dict, dict, pcf.orderers.OrderingResult]:  # type: ignore[type-arg]
    ang = jnp.linspace(0.0, jnp.pi, N)
    pos = {"x": 5.0 * jnp.cos(ang), "y": 5.0 * jnp.sin(ang)}
    vel = {"x": -jnp.sin(ang), "y": jnp.cos(ang)}
    return pos, vel, pcf.orderers.OrderingResult(pos, vel, jnp.arange(N))


@ft.cache
def _trainer(*, membership: bool = False) -> pcf.nn.TrackTrainer:
    m = pcf.nn.MixtureMembershipConfig(width_size=8, depth=1) if membership else None
    return pcf.nn.TrackTrainer(batch_size=16, membership=m)


@ft.cache
def _init(*, membership: bool = False) -> pcf.nn.TrainState:
    pos, vel, ordering = _data()
    return _trainer(membership=membership).init(
        jr.key(0), pos, vel, ordering, plan=PLAN
    )


@ft.cache
def _prepared() -> pcf.nn.TrainData:
    pos, vel, ordering = _data()
    return _trainer().prepare(pos, vel, ordering)


@ft.cache
def _trained(*, membership: bool = False):
    return _trainer(membership=membership).run(
        _init(membership=membership), _prepared()
    )


def _leaves(tree):
    return jax.tree.leaves(eqx.filter(tree, eqx.is_array))


def _same(a, b, /) -> bool:
    return all(
        bool(jnp.array_equal(x, y)) for x, y in zip(_leaves(a), _leaves(b), strict=True)
    )


# ----------------------------------------------------------------- the config


def test_equal_trainers_are_equal_and_hash_equal():
    assert pcf.nn.TrackTrainer() == pcf.nn.TrackTrainer()
    assert hash(pcf.nn.TrackTrainer()) == hash(pcf.nn.TrackTrainer())


def test_the_trainer_holds_no_arrays():
    assert jax.tree.leaves(pcf.nn.TrackTrainer()) == []


def test_unhashable_options_are_stored_hashably():
    t = pcf.nn.TrackTrainer(lambda_p=[0.2, 0.4], weight_by_density={"bandwidth": 0.1})  # type: ignore[arg-type]
    assert t.lambda_p == (0.2, 0.4)
    assert t.weight_by_density == (("bandwidth", 0.1),)
    assert isinstance(hash(t), int)


def test_a_new_optimizer_makes_a_different_trainer():
    assert pcf.nn.TrackTrainer(optimizer=optax.adam(1e-3)) != pcf.nn.TrackTrainer()


def test_batch_size_must_be_positive():
    with pytest.raises(ValueError, match="batch_size"):
        pcf.nn.TrackTrainer(batch_size=0)


# ----------------------------------------------------------------------- init


def test_init_starts_every_phase_at_zero_with_the_plan():
    state = _init()
    assert state.done.tolist() == [0, 0, 0]
    assert state.planned.tolist() == [2, 2, 2]
    assert state.plan == PLAN


def test_init_builds_a_q_only_track_net_by_default():
    assert isinstance(_init().model.decoder, pcf.nn.TrackNet)


def test_init_starts_from_the_weights_of_a_decoder_module():
    pos, vel, ordering = _data()
    decoder = pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=jr.key(5))
    state = _trainer().init(jr.key(0), pos, vel, ordering, plan=PLAN, decoder=decoder)
    assert _same(state.model.decoder, decoder)


def test_init_calls_a_decoder_callable_with_a_key_from_its_own():
    pos, vel, ordering = _data()

    def make(key):
        return pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=key)

    a = _trainer().init(jr.key(0), pos, vel, ordering, plan=PLAN, decoder=make)
    b = _trainer().init(jr.key(0), pos, vel, ordering, plan=PLAN, decoder=make)
    c = _trainer().init(jr.key(1), pos, vel, ordering, plan=PLAN, decoder=make)
    assert _same(a.model.decoder, b.model.decoder)
    assert not _same(a.model.decoder, c.model.decoder)


def test_init_calls_a_partial_net_with_the_key_by_name():
    pos, vel, ordering = _data()
    make = ft.partial(pcf.nn.FourierTrackNet, out_size=2, width_size=8, depth=1)
    a = _trainer().init(jr.key(0), pos, vel, ordering, plan=PLAN, decoder=make)
    b = _trainer().init(jr.key(1), pos, vel, ordering, plan=PLAN, decoder=make)
    # The key a default decoder gets: the second half of the networks' key.
    key = jr.split(jr.split(jr.key(0))[0])[1]
    direct = pcf.nn.FourierTrackNet(out_size=2, width_size=8, depth=1, key=key)
    assert _same(a.model.decoder, direct)
    assert not _same(a.model.decoder, b.model.decoder)


def test_init_refuses_a_decoder_that_is_neither_a_net_nor_callable():
    pos, vel, ordering = _data()
    with pytest.raises(TypeError, match="decoder"):
        _trainer().init(jr.key(0), pos, vel, ordering, plan=PLAN, decoder=3)  # type: ignore[arg-type]


def test_init_uses_a_normalizer_it_is_given():
    pos, vel, ordering = _data()
    norm = pcf.nn.StandardScalerNormalizer({k: 2 * v for k, v in pos.items()}, vel)
    state = _trainer().init(jr.key(0), pos, vel, ordering, plan=PLAN, normalizer=norm)
    assert state.model.normalizer is norm


def test_init_refuses_an_unknown_normalizer_option():
    pos, vel, ordering = _data()
    with pytest.raises(ValueError, match="normalizer"):
        _trainer().init(jr.key(0), pos, vel, ordering, plan=PLAN, normalizer="bogus")  # type: ignore[arg-type]


def test_init_with_membership_gives_the_model_a_width_net():
    assert _init(membership=True).model.width is not None
    assert _init().model.width is None


# -------------------------------------------------------------------- prepare


def test_prepare_pads_to_the_size_bucket():
    data = _prepared()
    assert data.indices.shape == (bucket(N),)
    assert data.positions["x"].shape == (bucket(N),)  # type: ignore[union-attr]
    assert int(data.valid.sum()) == N
    assert bool(jnp.all(data.indices[N:] == -1))


def test_sizes_in_one_bucket_give_the_same_shapes():
    pos, vel, _ = _data()
    shapes = set()
    for n in (37, 40, 45):
        p = {k: v[:n] for k, v in pos.items()}
        v_ = {k: v[:n] for k, v in vel.items()}
        o = pcf.orderers.OrderingResult(p, v_, jnp.arange(n))
        shapes.add(_trainer().prepare(p, v_, o).indices.shape)
    assert shapes == {(48,)}


def test_prepare_takes_the_weights_and_errors_of_the_ordering():
    pos, vel, _ = _data()
    w = jnp.linspace(1.0, 2.0, N)
    err = {k: jnp.full(N, 0.1) for k in pos}
    o = pcf.orderers.OrderingResult(
        pos, vel, jnp.arange(N), weights=w, position_errors=err, velocity_errors=err
    )
    data = _trainer().prepare(pos, vel, o)
    assert jnp.array_equal(data.weights[:N], w)  # type: ignore[index]
    assert bool(jnp.all(data.weights[N:] == 0))  # type: ignore[index]
    assert data.position_errors["x"].shape == (bucket(N),)  # type: ignore[index,union-attr]
    assert data.velocity_errors["y"].shape == (bucket(N),)  # type: ignore[index,union-attr]


def test_prepare_keywords_override_the_ordering():
    pos, vel, ordering = _data()
    w = jnp.linspace(1.0, 2.0, N)
    data = _trainer().prepare(pos, vel, ordering, weights=w)
    assert jnp.array_equal(data.weights[:N], w)  # type: ignore[index]


def test_prepare_checks_the_errors():
    pos, vel, ordering = _data()
    with pytest.raises(ValueError):  # noqa: PT011
        _trainer().prepare(
            pos, vel, ordering, position_errors={k: -jnp.ones(N) for k in pos}
        )


# ------------------------------------------------------------- run and step


def test_run_finishes_the_plan():
    state, info = _trained()
    assert state.done.tolist() == [2, 2, 2]
    assert info.loss.shape == (6,)
    assert info.phase.tolist() == [0, 0, 1, 1, 2, 2]
    assert bool(jnp.all(jnp.isfinite(info.loss)))


def test_run_with_membership_finishes_the_plan():
    state, info = _trained(membership=True)
    assert state.done.tolist() == [2, 2, 2]
    assert bool(jnp.all(jnp.isfinite(info.loss)))


def test_run_on_a_finished_state_raises():
    state, _ = _trained()
    with pytest.raises(pcf.nn.AlreadyDoneError):
        _trainer().run(state, _prepared())


def test_run_continues_past_the_plan_when_told_how_far():
    state, _ = _trained()
    state, info = _trainer().run(state, _prepared(), num_epochs={"joint": 1})
    assert state.done.tolist() == [2, 2, 3]
    assert info.phase.tolist() == [2]


def test_run_refuses_an_unknown_phase():
    with pytest.raises(ValueError, match="unknown phases"):
        _trainer().run(_init(), _prepared(), num_epochs={"both": 1})


def test_run_of_no_epochs_returns_the_state_and_an_empty_info():
    state, info = _trainer().run(_init(), _prepared(), num_epochs={})
    assert state is _init()
    assert info.loss.shape == (0,)


def test_steps_equal_one_run():
    trainer, data = _trainer(), _prepared()
    state = _init()
    for phase in ("encoder", "encoder", "decoder", "decoder", "joint", "joint"):
        state, info = trainer.step(state, data, phase=phase)
        assert info.loss.shape == (1,)
    one, _ = _trained()
    assert _same(state.model, one.model)


def test_step_refuses_an_unknown_phase():
    with pytest.raises(ValueError, match="phase"):
        _trainer().step(_init(), _prepared(), phase="both")  # type: ignore[arg-type]


def test_the_padding_is_never_trained_on():
    # Move the padding rows far away: nothing may change.
    data = _prepared()
    far = eqx.tree_at(
        lambda d: (d.positions, d.velocities),
        data,
        tuple(
            {k: v.at[N:].set(1e3) for k, v in tree.items()}  # type: ignore[union-attr]
            for tree in (data.positions, data.velocities)
        ),
    )
    for membership in (False, True):
        trainer, state = _trainer(membership=membership), _init(membership=membership)
        a, info_a = trainer.run(state, data)
        b, info_b = trainer.run(state, far)
        assert jnp.array_equal(info_a.loss, info_b.loss)
        assert _same(a.model, b.model)


# ------------------------------------------------------- encode and result


def test_encode_gives_gamma_and_prob_of_every_tracer():
    pos, vel, _ = _data()
    proj = _trainer().encode(_trained()[0], pos, vel)
    assert isinstance(proj, pcf.nn.Projection)
    assert proj.gamma.shape == (N,)
    assert proj.prob.shape == (N,)


def test_result_is_a_fit_of_every_tracer():
    pos, vel, ordering = _data()
    fit = _trainer().result(_trained()[0], pos, vel, ordering)
    assert isinstance(fit, pcf.nn.TrackResult)
    assert fit.indices.shape == (N,)
    assert fit.track_range is not None


def test_result_traces_under_jit():
    pos, vel, ordering = _data()
    trainer, state = _trainer(), _trained()[0]
    eager = trainer.result(state, pos, vel, ordering)
    jitted = eqx.filter_jit(trainer.result)(state, pos, vel, ordering)
    assert jnp.allclose(eager.gamma, jitted.gamma, atol=1e-6)


# --------------------------------------------------------------- jit and vmap


def test_run_under_jit_equals_eager():
    trainer, data = _trainer(), _prepared()
    jitted, info = eqx.filter_jit(lambda s, d: trainer.run(s, d, num_epochs=ALL))(
        _init(), data
    )
    eager, info_eager = _trained()
    assert jnp.allclose(info.loss, info_eager.loss, rtol=1e-5)
    assert jitted.done.tolist() == [2, 2, 2]


def test_run_with_no_counts_refuses_a_traced_state():
    trainer, data = _trainer(), _prepared()
    with pytest.raises(TypeError, match="concrete"):
        eqx.filter_jit(trainer.run)(_init(), data)


def test_init_and_run_map_over_keys():
    pos, vel, ordering = _data()
    trainer, data = _trainer(), _prepared()

    def fit(key):
        state = trainer.init(key, pos, vel, ordering, plan=PLAN)
        return trainer.run(state, data, num_epochs=ALL)[1].loss

    losses = eqx.filter_vmap(fit)(jr.split(jr.key(0), 2))
    assert losses.shape == (2, 6)
    assert not bool(jnp.array_equal(losses[0], losses[1]))


# ------------------------------------------------- decoders and errors


def test_velocity_errors_need_a_phase_space_decoder():
    pos, vel, ordering = _data()
    data = _trainer().prepare(
        pos, vel, ordering, velocity_errors={k: jnp.full(N, 0.1) for k in vel}
    )
    with pytest.raises(ValueError, match="phase-space decoder"):
        _trainer().run(_init(), data, num_epochs={"encoder": 2})


def test_a_phase_space_decoder_trains_with_both_errors():
    pos, vel, ordering = _data()
    kq, kv = jr.split(jr.key(3))
    decoder = pcf.nn.PhaseSpaceTrackNet(
        pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=kq),
        pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=kv),
    )
    trainer = _trainer()
    state = trainer.init(jr.key(0), pos, vel, ordering, plan=PLAN, decoder=decoder)
    err = {k: jnp.full(N, 0.1) for k in pos}
    data = trainer.prepare(pos, vel, ordering, position_errors=err, velocity_errors=err)
    state, info = trainer.run(state, data)
    assert bool(jnp.all(jnp.isfinite(info.loss)))


# ----------------------------------------------------------- progenitor exclusion


def _exclude_first(k: int = 5) -> jax.Array:
    return jnp.arange(N) < k


def test_prepare_pads_exclude_with_false():
    pos, vel, ordering = _data()
    data = _trainer().prepare(pos, vel, ordering, exclude=_exclude_first())
    assert data.exclude is not None
    assert data.exclude.shape == (bucket(N),)
    assert int(data.exclude.sum()) == 5
    assert not bool(data.exclude[N:].any())


def test_prepare_exclude_defaults_to_none():
    assert _prepared().exclude is None


@pytest.mark.parametrize("bad", [jnp.zeros(N - 1, dtype=bool), jnp.zeros(N)])
def test_prepare_rejects_a_malformed_exclude(bad):
    pos, vel, ordering = _data()
    with pytest.raises(ValueError, match="exclude must be a boolean array"):
        _trainer().prepare(pos, vel, ordering, exclude=bad)


@pytest.mark.parametrize("membership", [False, True])
def test_exclusion_changes_the_fit_and_it_stays_finite(membership):
    pos, vel, ordering = _data()
    trainer = _trainer(membership=membership)
    data = trainer.prepare(pos, vel, ordering, exclude=_exclude_first(10))
    state, info = trainer.run(_init(membership=membership), data)
    assert bool(jnp.all(jnp.isfinite(info.loss)))
    plain, _ = _trained(membership=membership)
    assert not _same(state.model.decoder, plain.model.decoder)
