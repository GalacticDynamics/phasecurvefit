"""Training phases resume: n1 epochs and then n2 more equal n1 + n2 in one run.

Each epoch's key and each schedule value depend on the global epoch index and the
planned length of the phase, so how a run is cut into pieces cannot change it.
The tests keep to a few epochs on 32 tracers: a phase here is 4 epochs, cut 2 + 2.
They check every phase and every schedule (the velocity weight, the width
ceiling, the membership ramp and the coupling ramp), eagerly and under ``jit``
with a traced ``done``.
"""

import dataclasses
import functools as ft
from dataclasses import dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest
from jax.extend.source_info_util import summarize

import phasecurvefit as pcf
from phasecurvefit._src.nn.autoencoder import (
    PathAutoencoderTrainer,
    _joint_filter_spec,
    train_ordering_and_track_net,
)
from phasecurvefit._src.nn.trainer import EqxScanTrainer

N = 32
PIECE = 2  # epochs of each of the two pieces
TOTAL = 2 * PIECE  # epochs of a phase, and the length of its schedules
PHASES = ("encoder", "decoder", "joint")
VARIANTS = ("plain", "membership", "coupled")


@dataclass(frozen=True)
class Setup:
    """A small problem: model, normalized data, ordering and config."""

    model: Any
    ws: Any
    idx: Any
    cfg: Any


@ft.cache
def _setup(variant: str, /) -> Setup:
    t = jnp.linspace(0.0, 2.0, N)
    pos = {"x": jnp.cos(t), "y": jnp.sin(t)}
    vel = {"x": -jnp.sin(t), "y": jnp.cos(t)}
    norm = pcf.nn.StandardScalerNormalizer(pos, vel)
    qs, ps = norm.transform(pos, vel)
    cfg_kw: dict[str, Any] = {}
    decoder = None
    if variant == "membership":
        # Mid-ramp when the second piece starts, so a restarted ramp would show.
        cfg_kw["membership"] = pcf.nn.MixtureMembershipConfig(
            width_size=8, depth=1, warmup_frac=0.75
        )
    if variant == "coupled":
        kq, kv, kc = jr.split(jr.key(3), 3)
        decoder = pcf.nn.PhaseSpaceTrackNet(
            pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=kq),
            pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=kv),
            pcf.nn.LearnedTangentCoupling(warmup_frac=0.75, key=kc),
        )
        # The defaults would warn: a coupling outweighs data at weight 1.
        cfg_kw.update(lambda_q=100.0, lambda_v=100.0)
    model = pcf.nn.PathAutoencoder.make(
        norm,
        gamma_range=(0.0, 1.0),
        ordering_width_size=8,
        ordering_depth=1,
        decoder=decoder,
        key=jr.key(0),
    )
    cfg = pcf.nn.TrainingConfig(
        n_epochs_encoder=TOTAL,
        n_epochs_decoder=TOTAL,
        n_epochs_both=TOTAL,
        batch_size=16,
        show_pbar=False,
        **cfg_kw,
    )
    return Setup(model, jnp.concat([qs, ps], axis=1), jnp.arange(N), cfg)


def _run(s: Setup, state, phase: Any, n: int, /):
    return pcf.nn.run_phase(state, s.ws, s.idx, config=s.cfg, phase=phase, num_epochs=n)


@ft.cache
def _init(variant: str, /):
    s = _setup(variant)
    return pcf.nn.init_train_state(s.model, s.ws, config=s.cfg, key=jr.key(1))


@ft.cache
def _before(variant: str, phase: str, /):
    """Return the state at the start of ``phase``, the earlier ones run to plan."""
    state = _init(variant)
    for earlier in PHASES[: PHASES.index(phase)]:
        state, _ = _run(_setup(variant), state, earlier, TOTAL)
    return state


@ft.cache
def _one_run(variant: str, phase: str, /):
    return _run(_setup(variant), _before(variant, phase), phase, TOTAL)


@ft.cache
def _split_run(variant: str, phase: str, /):
    s = _setup(variant)
    state, first = _run(s, _before(variant, phase), phase, PIECE)
    state, second = _run(s, state, phase, PIECE)
    return state, jnp.concatenate([first, second])


def _leaves(tree, /):
    return jax.tree.leaves(eqx.filter(tree, eqx.is_array))


def _assert_same(a, b, /, *, atol: float = 1e-6):
    la, lb = _leaves(a), _leaves(b)
    assert len(la) == len(lb)
    for x, y in zip(la, lb, strict=True):
        assert jnp.allclose(x, y, atol=atol, rtol=1e-5)


def _assert_resumed(variant: str, phase: str, /):
    one, one_losses = _one_run(variant, phase)
    split, split_losses = _split_run(variant, phase)
    assert jnp.allclose(split_losses, one_losses, atol=1e-6, rtol=1e-5)
    _assert_same(split.model, one.model)
    _assert_same(split.opt, one.opt)
    assert jnp.array_equal(split.done, one.done)
    assert jnp.array_equal(split.carry_key_data, one.carry_key_data)


# --- a split run is one run ---------------------------------------------------


@pytest.mark.parametrize(
    ("variant", "phase"),
    [
        *(("plain", phase) for phase in PHASES),
        ("membership", "joint"),
        ("coupled", "joint"),
    ],
)
def test_split_run_equals_one_run(variant, phase):
    """Every phase: 2 epochs and 2 more match 4.

    The joint phase ramps lambda_p; with membership the width ceiling and the
    membership ramp resume mid-schedule, and a learned coupling's ramp too. A
    joint phase that rebuilds its targets from the moving encoder is covered too
    (its member mask comes from the encoder at the end of the encoder phase); the
    density weights are tested separately below.
    """
    _assert_resumed(variant, phase)


# --- the schedules, one by one ------------------------------------------------


def _trainer(variant: str, /) -> PathAutoencoderTrainer:
    cfg = _setup(variant).cfg
    coupling = _setup(variant).model.decoder
    return PathAutoencoderTrainer(
        make_step=None,  # type: ignore[arg-type]
        loss_agg_fn=None,  # type: ignore[arg-type]
        lambda_p_range=cfg.lambda_p,
        membership=cfg.membership,
        coupling_warmup_frac=getattr(
            getattr(coupling, "coupling", None), "warmup_frac", None
        ),
    )


def _schedules(trainer, epoch: int, /, *, num_epochs: int, total):
    kw = trainer.prepare_step_kw(
        epoch_idx=jnp.asarray(epoch),
        num_epochs=num_epochs,
        epoch_key=jr.key(0),
        total_epochs=total,
    )
    return {k: v for k, v in kw.items() if k != "filter_spec"}


@pytest.mark.parametrize(
    ("variant", "names"),
    [
        ("plain", ["lambda_p"]),
        ("membership", ["lambda_p", "sigma_ceil", "rampup"]),
        ("coupled", ["lambda_p", "coupling_rampup"]),
    ],
)
def test_schedules_read_the_global_epoch_and_the_planned_total(variant, names):
    """A schedule at epoch 2 of 4 is the same in a piece of 2 as in a run of 4.

    A piece that restarted its schedule would give the values of epoch 0.
    """
    trainer = _trainer(variant)
    whole = _schedules(trainer, 2, num_epochs=TOTAL, total=jnp.asarray(TOTAL))
    piece = _schedules(trainer, 2, num_epochs=PIECE, total=jnp.asarray(TOTAL))
    restarted = _schedules(trainer, 0, num_epochs=PIECE, total=jnp.asarray(PIECE))
    for name in names:
        assert jnp.allclose(piece[name], whole[name])
        assert not jnp.allclose(restarted[name], whole[name])


@pytest.mark.parametrize("variant", VARIANTS)
def test_schedules_hold_their_end_values_past_the_plan(variant):
    """Past the planned length every schedule is clipped, not extrapolated."""
    trainer = _trainer(variant)
    last = _schedules(trainer, TOTAL - 1, num_epochs=1, total=jnp.asarray(TOTAL))
    past = _schedules(trainer, 5 * TOTAL, num_epochs=1, total=jnp.asarray(TOTAL))
    assert past.keys() == last.keys()
    for name in last:
        assert jnp.allclose(past[name], last[name])


@pytest.mark.parametrize("total", [0, 1])
def test_lambda_p_stays_at_its_start_past_a_plan_of_at_most_one_epoch(total):
    """A plan of 0 or 1 epochs has no ramp: later epochs do not jump to the end."""
    trainer = _trainer("plain")
    lo, _ = trainer.lambda_p_range
    got = _schedules(trainer, 3, num_epochs=1, total=jnp.asarray(total))
    assert jnp.allclose(got["lambda_p"], lo)


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_traced_total_gives_the_schedules_of_a_python_int_one(variant):
    """A ``total_epochs`` array traced under jit agrees with a Python int."""
    trainer = _trainer(variant)

    def traced(total):
        return _schedules(trainer, 1, num_epochs=1, total=total)

    concrete = traced(TOTAL)
    jitted = jax.jit(traced)(jnp.asarray(TOTAL))
    for name in concrete:
        assert jnp.allclose(jitted[name], concrete[name], rtol=1e-6)


@pytest.mark.parametrize("n", [2, 7, 13, 51])
@pytest.mark.parametrize("frac", [0.3, 0.4, 0.5])
def test_a_static_plan_length_gives_the_v04_bits(n, frac):
    """The one-shot trainers pass the length as a Python int and keep v0.4's bits.

    The array path differs from them in the last float32 bit for some lengths, so
    the static one must not share it. Each value is compared with the formula
    v0.4 used, exactly.
    """
    e = jnp.arange(n)
    start, stop = 0.5, 0.1
    ceiling = jnp.exp(
        jnp.log(start) + (jnp.log(stop) - jnp.log(start)) * (e.astype(float) / (n - 1))
    )
    ramp = jnp.clip(e.astype(float) / (frac * (n - 1)), 0.0, 1.0)
    got_ceiling = jax.vmap(lambda i: pcf.nn.sigma_ceiling(i, n, start=start, stop=stop))
    got_ramp = jax.vmap(lambda i: pcf.nn.membership_rampup(i, n, warmup_frac=frac))
    assert jnp.array_equal(got_ceiling(e), ceiling)
    assert jnp.array_equal(got_ramp(e), ramp)


@pytest.mark.parametrize("n", [6, 7, 13, 51])
def test_a_compiled_static_plan_gives_the_v04_lambda_p_and_ceiling(n):
    """Inside a compiled scan, as the one-shot trainers run it, the bits are v0.4's.

    The eager check above does not fuse the arithmetic; the compiled one does,
    and that is where a fraction clipped after the division, or a schedule that
    takes the array path, moves the last bit of ``lambda_p`` or of the ceiling.
    """
    trainer = _trainer("membership")
    assert trainer.membership is not None
    lo, hi = trainer.lambda_p_range
    start, stop = trainer.membership.sigma_ceiling

    def reference(e):
        frac = e.astype(float) / (n - 1)
        ceiling = jnp.exp(jnp.log(start) + (jnp.log(stop) - jnp.log(start)) * frac)
        return lo + (hi - lo) * frac, ceiling

    def head(e):
        kw = trainer.prepare_step_kw(epoch_idx=e, num_epochs=n, epoch_key=jr.key(0))
        return kw["lambda_p"], kw["sigma_ceil"]

    def scanned(f):
        return jax.jit(
            lambda: jax.lax.scan(lambda c, e: (c, f(e)), 0, jnp.arange(n))[1]
        )()

    for got, want in zip(scanned(head), scanned(reference), strict=True):
        assert jnp.array_equal(got, want)


@pytest.mark.parametrize("n", [0, 1])
def test_a_static_plan_of_at_most_one_epoch_has_a_python_float_lambda_p(n):
    """v0.4 made ``lambda_p`` a Python constant there; an array compiles differently.

    A one-epoch ``train_ordering_and_track_net`` without membership changed its
    last bits when ``lambda_p`` became an array.
    """
    trainer = _trainer("plain")
    kw = trainer.prepare_step_kw(
        epoch_idx=jnp.asarray(0), num_epochs=n, epoch_key=jr.key(0)
    )
    assert isinstance(kw["lambda_p"], float)
    assert kw["lambda_p"] == trainer.lambda_p_range[0]


@pytest.mark.parametrize("n_epochs", [6, 7, 13])
def test_a_one_shot_trainer_runs_the_same_eagerly_and_under_jit(n_epochs):
    """Both see the plan length as a constant, so the compiled bits are the same."""
    s = _setup("membership")
    cfg = dataclasses.replace(s.cfg, n_epochs_both=n_epochs).autoencoder_config()

    def fit():
        return train_ordering_and_track_net(
            s.model, s.ws, mask=jnp.ones(N, dtype=bool), config=cfg, key=jr.key(2)
        )

    eager = fit()
    jitted = eqx.filter_jit(fit)()
    for a, b in zip(_leaves(eager), _leaves(jitted), strict=True):
        assert np.array_equal(a, b)


# --- under jit ----------------------------------------------------------------


@pytest.mark.parametrize("phase", PHASES)
def test_split_run_under_jit_with_a_traced_done(phase):
    """One compiled piece serves both pieces, and the two match one run."""
    s = _setup("membership")
    traces = []

    def piece(state):
        traces.append(1)
        return pcf.nn.run_phase(
            state, s.ws, s.idx, config=s.cfg, phase=phase, num_epochs=PIECE
        )

    jitted = eqx.filter_jit(piece)
    state, first = jitted(_before("membership", phase))
    state, second = jitted(state)
    assert len(traces) == 1  # `done` went in as an array: 0, then 2

    one, losses = _one_run("membership", phase)
    _assert_same(state.model, one.model)
    _assert_same(state.opt, one.opt)
    _assert_same(jnp.concatenate([first, second]), losses)
    assert jnp.array_equal(state.done, one.done)


def test_no_joint_epochs_leave_a_joint_optimizer_state_of_the_trained_model():
    s = _setup("plain")
    copy_params = optax.GradientTransformation(
        init=lambda params: jax.tree.map(jnp.copy, params),
        update=lambda updates, state, _params=None: (updates, state),
    )
    cfg = dataclasses.replace(s.cfg, optimizer=copy_params, n_epochs_both=0)
    trained, opt_states, _ = pcf.nn.train_autoencoder(
        s.model, s.ws, s.idx, config=cfg, key=jr.key(1)
    )
    bare = eqx.tree_at(lambda m: m.normalizer, trained.model, None)
    spec = _joint_filter_spec(bare, None, cfg.freeze_encoder_final_training)
    _assert_same(opt_states["both"], eqx.filter(bare, spec))


def _subjaxprs(eqn, /):
    """Yield the jaxprs an equation carries (branches, bodies), closed or open."""
    for v in eqn.params.values():
        for x in v if isinstance(v, (list, tuple)) else (v,):
            if hasattr(x, "eqns"):
                yield x
            elif hasattr(getattr(x, "jaxpr", None), "eqns"):
                yield x.jaxpr


def _callbacks(jaxpr, /, *, in_cond=False):
    """List the host callbacks in ``jaxpr`` that run on a successful call.

    The same walker as ``test_jit_entry_points._callbacks`` (tests cannot import each
    other): ``eqx.error_if`` puts a ``pure_callback`` on the failing branch of a
    ``cond``, which a call whose checks pass never takes, so one made by
    ``equinox/_errors.py`` under a ``cond`` is not counted. Any other callback is.
    """
    found = []
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        where = summarize(eqn.source_info).replace("\\", "/")
        is_error_branch = in_cond and "equinox/_errors.py" in where
        if name in ("debug_callback", "io_callback") or (
            name == "pure_callback" and not is_error_branch
        ):
            found.append(name)
        for sub in _subjaxprs(eqn):
            found += _callbacks(sub, in_cond=in_cond or name == "cond")
    return found


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("phase", PHASES)
def test_run_phase_has_no_host_callbacks(variant, phase):
    """The traced path has no callback that runs on a successful call.

    The failing branch of an ``eqx.error_if`` check stands; any other callback counts.
    """
    s = _setup(variant)
    # The default progress-bar setting, which must add no callback when traced.
    cfg = dataclasses.replace(s.cfg, show_pbar=None)
    dyn, static = eqx.partition(_before(variant, phase), eqx.is_array)

    def program(dyn):
        state, losses = pcf.nn.run_phase(
            eqx.combine(dyn, static),
            s.ws,
            s.idx,
            config=cfg,
            phase=phase,
            num_epochs=1,
        )
        return eqx.filter(state, eqx.is_array), losses

    assert _callbacks(jax.make_jaxpr(program)(dyn).jaxpr) == []


# --- the state ----------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_the_structure_of_the_state_does_not_change(variant):
    """Between phases the pytree structure, shapes and dtypes are the same."""
    init = _init(variant)
    tail = _before(variant, "joint")
    final, _ = _one_run(variant, "joint")
    for later in (tail, final):
        assert jax.tree.structure(later) == jax.tree.structure(init)  # type: ignore[operator]
        for x, y in zip(_leaves(later), _leaves(init), strict=True):
            assert jnp.shape(x) == jnp.shape(y)
            assert jnp.result_type(x) == jnp.result_type(y)
            # A leaf that turned weakly typed would recompile a jitted phase.
            assert getattr(x, "weak_type", False) == getattr(y, "weak_type", False)


def test_the_plan_is_static_and_planned_holds_its_counts():
    state = _init("plain")
    assert state.plan == _setup("plain").cfg.plan
    # A `Plan` has no array fields, so it flattens to no leaves wherever it sits; only
    # the field's static flag keeps it out of the treedef's children.
    plan_field = {f.name: f for f in dataclasses.fields(pcf.nn.TrainState)}["plan"]
    assert plan_field.metadata["static"]
    assert state.planned.tolist() == [TOTAL, TOTAL, TOTAL]
    assert state.done.tolist() == [0, 0, 0]


def test_phase_ends_hold_the_model_each_phase_finished_with():
    init = _init("plain")
    s = _setup("plain")
    # Until the encoder phase ends, its slot holds the initial model.
    half, _ = _run(s, init, "encoder", PIECE)
    _assert_same(half.phase_ends[0], init.model)
    enc = _before("plain", "decoder")
    _assert_same(enc.phase_ends[0].encoder, enc.model.encoder)
    dec = _before("plain", "joint")
    _assert_same(dec.phase_ends[1].decoder, dec.model.decoder)
    _assert_same(dec.phase_ends[0].encoder, enc.model.encoder)
    final, _ = _one_run("plain", "joint")
    # The joint phase moves the model and leaves the snapshots alone.
    _assert_same(final.phase_ends, dec.phase_ends)
    assert not jnp.allclose(
        jnp.concatenate([x.ravel() for x in _leaves(final.model.decoder)]),
        jnp.concatenate([x.ravel() for x in _leaves(dec.model.decoder)]),
    )


def test_log_bg_density_is_fixed_at_init():
    s = _setup("membership")
    state = _init("membership")
    expected = jnp.log(
        s.cfg.membership.resolve_background_density(s.ws[:, : s.ws.shape[1] // 2])
    )
    assert jnp.allclose(state.log_bg_density, expected)
    final, _ = _one_run("membership", "joint")
    assert jnp.array_equal(final.log_bg_density, state.log_bg_density)
    assert state.log_bg_density.ndim == 0
    assert _init("plain").log_bg_density == 0.0


def test_width_ends_at_exactly_the_stop_and_the_start():
    """Comparisons such as ``sigma_max == stop`` hold, as they did for a float."""
    start, stop = _setup("membership").cfg.membership.sigma_ceiling
    assert bool(_init("membership").model.width.sigma_max == start)
    final, _ = _one_run("membership", "joint")
    assert bool(final.model.width.sigma_max == stop)
    # Part way through the phase it reports the ceiling of the last epoch done.
    assert _init("membership").model.width.sigma_max.ndim == 0
    after, _ = _run(_setup("membership"), _before("membership", "joint"), "joint", 2)
    mid = pcf.nn.sigma_ceiling(1, TOTAL, start=start, stop=stop)
    assert jnp.allclose(after.model.width.sigma_max, mid)


@pytest.mark.parametrize("n", [0, 1])
def test_a_ceiling_of_one_epoch_is_exactly_the_start(n):
    """As before: ``start``, not ``exp(log(start))``, also for a traced length."""
    kw = {"start": 0.05, "stop": 0.1}
    assert bool(pcf.nn.sigma_ceiling(0, n, **kw) == 0.05)
    traced = jax.jit(lambda m: pcf.nn.sigma_ceiling(0, m, **kw))(jnp.asarray(n))
    assert bool(traced == 0.05)


def test_width_stays_at_the_start_when_the_joint_plan_is_one_epoch_or_none():
    """The schedule never leaves `start`, so neither does a run past the plan."""
    s = _setup("membership")
    # A start that does not survive exp(log(start)) in float32, so only an exact
    # end passes the comparison.
    start = 0.2
    membership = dataclasses.replace(s.cfg.membership, sigma_ceiling=(start, 0.1))
    cfg = dataclasses.replace(s.cfg, membership=membership)
    # A longer plan starts at `start` too, and only the exact branch for `done <= 1`
    # keeps it from being `exp(log(start))`.
    long_plan = pcf.nn.Plan(TOTAL, TOTAL, TOTAL)
    state = pcf.nn.init_train_state(
        s.model, s.ws, config=cfg, plan=long_plan, key=jr.key(1)
    )
    assert state.model.width is not None
    assert bool(state.model.width.sigma_max == start)
    for joint in (0, 1):
        plan = pcf.nn.Plan(TOTAL, TOTAL, joint)
        state = pcf.nn.init_train_state(
            s.model, s.ws, config=cfg, plan=plan, key=jr.key(1)
        )
        assert state.model.width is not None
        assert bool(state.model.width.sigma_max == start)
        for phase in ("encoder", "decoder"):
            state, _ = pcf.nn.run_phase(
                state, s.ws, s.idx, config=cfg, phase=phase, num_epochs=TOTAL
            )
        state, _ = pcf.nn.run_phase(
            state, s.ws, s.idx, config=cfg, phase="joint", num_epochs=3
        )
        assert state.model.width is not None
        assert bool(state.model.width.sigma_max == start)


def test_the_one_shot_joint_phase_keeps_a_width_net_the_model_has():
    """`train_ordering_and_track_net` trains a given width net and ends at `stop`."""
    s = _setup("membership")
    _, stop = s.cfg.membership.sigma_ceiling
    width = s.cfg.membership.make_width_net(key=jr.key(5))
    model = eqx.tree_at(lambda m: m.width, s.model, width, is_leaf=lambda x: x is None)

    def weight(epochs):
        cfg = dataclasses.replace(s.cfg, n_epochs_both=epochs).autoencoder_config()
        trained, _, _ = train_ordering_and_track_net(
            model, s.ws, mask=jnp.ones(N, dtype=bool), config=cfg, key=jr.key(1)
        )
        assert trained.width is not None
        return trained.width

    # Not replaced: with no epochs the given net comes back as it was.
    assert jnp.array_equal(weight(0).mlp.layers[0].weight, width.mlp.layers[0].weight)
    # Trained: with epochs its weights move, and the width ends at `stop`.
    trained = weight(TOTAL)
    assert not jnp.array_equal(trained.mlp.layers[0].weight, width.mlp.layers[0].weight)
    assert bool(trained.sigma_max == stop)


def test_a_phase_cannot_run_before_the_one_it_builds_on():
    s = _setup("plain")
    with pytest.raises(ValueError, match="needs the encoder phase"):
        _run(s, _init("plain"), "decoder", 1)
    half, _ = _run(s, _init("plain"), "encoder", PIECE)
    with pytest.raises(ValueError, match="needs the encoder phase"):
        _run(s, half, "joint", 1)
    half, _ = _run(s, _before("plain", "decoder"), "decoder", PIECE)
    with pytest.raises(ValueError, match="needs the decoder phase"):
        _run(s, half, "joint", 1)


def test_a_phase_cannot_skip_over_an_unfinished_one():
    """The joint phase needs the encoder too, even when the decoder plan is empty."""
    s = _setup("plain")
    cfg = dataclasses.replace(s.cfg, n_epochs_decoder=0)
    state = pcf.nn.init_train_state(s.model, s.ws, config=cfg, key=jr.key(1))
    half, _ = pcf.nn.run_phase(
        state, s.ws, s.idx, config=cfg, phase="encoder", num_epochs=PIECE
    )
    with pytest.raises(ValueError, match="needs the encoder phase"):
        pcf.nn.run_phase(half, s.ws, s.idx, config=cfg, phase="joint", num_epochs=1)


def test_a_phase_cannot_run_after_a_later_one_has_begun():
    s = _setup("plain")
    started, _ = _run(s, _before("plain", "joint"), "joint", 1)
    with pytest.raises(ValueError, match="phase has begun"):
        _run(s, started, "encoder", 1)


def test_a_phase_past_its_plan_moves_its_end_with_it():
    """Extra epochs of the encoder leave ``phase_ends[0]`` at the newest encoder."""
    s = _setup("plain")
    state, _ = _run(s, _init("plain"), "encoder", TOTAL)
    state, _ = _run(s, state, "encoder", PIECE)
    _assert_same(state.phase_ends[0].encoder, state.model.encoder)
    newest = state.model.encoder
    state, _ = _run(s, state, "decoder", PIECE)
    # The decoder phase builds on that encoder and leaves it, and its end, alone.
    _assert_same(state.phase_ends[0].encoder, newest)
    _assert_same(state.model.encoder, newest)


def test_the_joint_optimizer_state_starts_from_the_model_the_joint_phase_starts_from():
    """An optimizer whose state copies the parameters sees the trained ones."""
    s = _setup("plain")
    copy_params = optax.GradientTransformation(
        init=lambda params: jax.tree.map(jnp.copy, params),
        update=lambda updates, state, _params=None: (updates, state),
    )
    cfg = dataclasses.replace(s.cfg, optimizer=copy_params)
    state = pcf.nn.init_train_state(s.model, s.ws, config=cfg, key=jr.key(1))
    for phase in ("encoder", "decoder"):
        state, _ = pcf.nn.run_phase(
            state, s.ws, s.idx, config=cfg, phase=phase, num_epochs=TOTAL
        )
    start = state.model
    state, _ = pcf.nn.run_phase(
        state, s.ws, s.idx, config=cfg, phase="joint", num_epochs=1
    )
    bare = eqx.tree_at(lambda m: m.normalizer, start, None)
    spec = _joint_filter_spec(bare, None, cfg.freeze_encoder_final_training)
    _assert_same(state.opt[2], eqx.filter(bare, spec))


def test_a_state_copied_to_the_host_runs_and_equals_the_device_one():
    """A checkpoint read back as numpy arrays is a state like any other."""
    s = _setup("plain")
    start = _before("plain", "joint")
    host = jax.device_get(start)
    assert isinstance(host.done, np.ndarray)
    from_host, host_losses = _run(s, host, "joint", PIECE)
    from_device, device_losses = _run(s, start, "joint", PIECE)
    _assert_same(from_host.model, from_device.model)
    _assert_same(host_losses, device_losses)
    assert jnp.array_equal(from_host.done, from_device.done)


@pytest.mark.parametrize(
    ("batch_size", "error"), [(0, ValueError), (-16, ValueError), (16.0, TypeError)]
)
def test_a_bad_batch_size_is_refused_by_an_empty_phase_too(batch_size, error):
    s = _setup("plain")
    cfg = dataclasses.replace(s.cfg, batch_size=batch_size)
    state = pcf.nn.init_train_state(s.model, s.ws, config=cfg, key=jr.key(1))
    with pytest.raises(error):
        pcf.nn.run_phase(state, s.ws, s.idx, config=cfg, phase="encoder", num_epochs=0)


@pytest.mark.parametrize("n", [0, 1])
def test_a_membership_ramp_of_one_epoch_or_none_is_full(n):
    """A schedule too short to ramp must not switch the membership term off."""
    assert bool(pcf.nn.membership_rampup(0, n, warmup_frac=0.5) == 1.0)
    traced = jax.jit(lambda m: pcf.nn.membership_rampup(0, m, warmup_frac=0.5))(
        jnp.asarray(n)
    )
    assert bool(traced == 1.0)


@pytest.mark.parametrize(
    ("epoch", "want"), [(0, 0.0), (2, 0.4), (5, 1.0), (8, 1.0), (50, 1.0)]
)
def test_the_membership_ramp_rises_over_the_warmup_fraction(epoch, want):
    """Over ``0.5 * (11 - 1)`` epochs: 0 at the start, 2 of 5 at epoch 2, 1 after."""
    got = pcf.nn.membership_rampup(epoch, 11, warmup_frac=0.5)
    assert float(got) == pytest.approx(want)


def test_the_joint_phase_never_trains_sigma_max():
    """A cap that the loss ignores must stay out of the optimizer's state."""
    spec = _joint_filter_spec(
        _init("membership").model, _setup("membership").cfg.membership, None
    )
    assert spec.width.sigma_max is False


def test_a_one_epoch_joint_phase_runs_with_a_float32_model_under_x64():
    """The schedules take the dtype of the loss, so a float32 fit works in x64 mode."""
    s = _setup("plain")
    cfg = dataclasses.replace(s.cfg, n_epochs_encoder=1, n_epochs_decoder=1)
    cfg = dataclasses.replace(cfg, n_epochs_both=1)
    with jax.enable_x64(True):  # noqa: FBT003
        model = jax.tree.map(
            lambda x: (
                x.astype(jnp.float32)
                if eqx.is_array(x) and jnp.issubdtype(x.dtype, jnp.floating)
                else x
            ),
            s.model,
        )
        _, _, losses = pcf.nn.train_autoencoder(
            model, s.ws.astype(jnp.float32), s.idx, config=cfg, key=jr.key(1)
        )
    assert bool(jnp.all(jnp.isfinite(losses)))


@pytest.mark.parametrize("phase", PHASES)
def test_a_phase_draws_its_batches_from_the_state_key_folded_with_its_index(
    phase, monkeypatch
):
    """The run key of phase ``p`` is ``fold_in(key, p)``; the phases do not share it."""
    seen = []
    original = EqxScanTrainer.run

    def spy(self, *args, key, **kw):
        seen.append(jr.key_data(key))
        return original(self, *args, key=key, **kw)

    monkeypatch.setattr(EqxScanTrainer, "run", spy)
    s = _setup("plain")
    state = _before("plain", phase)
    seen.clear()
    _run(s, state, phase, 1)
    expected = jr.fold_in(jr.wrap_key_data(state.key_data), PHASES.index(phase))
    assert len(seen) == 1
    assert np.array_equal(seen[0], jr.key_data(expected))


def test_a_python_int_is_not_a_key():
    """As before, an int key is JAX's ``TypeError``, not an ``AttributeError``."""
    s = _setup("plain")
    with pytest.raises(TypeError, match="PRNG key"):
        pcf.nn.train_autoencoder(s.model, s.ws, s.idx, config=s.cfg, key=1)


def test_a_phase_threads_its_carry_key_and_leaves_the_others_alone():
    """The next piece of a phase continues from the key the last one ended with."""
    state = _init("plain")
    after, _ = _run(_setup("plain"), state, "encoder", PIECE)
    assert not jnp.array_equal(after.carry_key_data[0], state.carry_key_data[0])
    assert jnp.array_equal(after.carry_key_data[1:], state.carry_key_data[1:])


def test_the_joint_phase_reads_the_background_density_of_the_state():
    """It is fixed at init and must reach the mixture loss, not be recomputed."""
    s = _setup("membership")
    state = _before("membership", "joint")
    other = eqx.tree_at(lambda x: x.log_bg_density, state, state.log_bg_density + 1.0)
    _, losses = _run(s, state, "joint", 1)
    _, other_losses = _run(s, other, "joint", 1)
    assert not jnp.allclose(losses, other_losses)


def test_zero_epochs_change_nothing():
    state = _init("plain")
    same, losses = _run(_setup("plain"), state, "encoder", 0)
    assert same is state
    assert losses.shape == (0,)


def test_a_negative_epoch_count_is_refused():
    with pytest.raises(ValueError, match="num_epochs must be non-negative"):
        _run(_setup("plain"), _init("plain"), "encoder", -1)


def test_init_needs_a_path_autoencoder():
    s = _setup("plain")
    with pytest.raises(TypeError, match="needs a PathAutoencoder"):
        pcf.nn.init_train_state(s.model.encoder, s.ws, config=s.cfg, key=jr.key(1))


@pytest.mark.parametrize(
    ("config_variant", "state_variant"),
    [("membership", "plain"), ("plain", "membership")],
)
def test_a_state_and_a_config_must_agree_on_membership(config_variant, state_variant):
    with pytest.raises(ValueError, match="differs from the one the state"):
        _run(
            _setup(config_variant),
            _before(state_variant, "joint"),
            "joint",
            1,
        )


def test_a_state_made_with_a_width_net_but_no_membership_config_is_refused():
    """The width net alone does not say how the state was made: the flag does."""
    s = _setup("membership")
    width = s.cfg.membership.make_width_net(key=jr.key(5))
    model = eqx.tree_at(lambda m: m.width, s.model, width, is_leaf=lambda x: x is None)
    cfg = dataclasses.replace(s.cfg, membership=None)
    state = pcf.nn.init_train_state(model, s.ws, config=cfg, key=jr.key(1))
    with pytest.raises(ValueError, match="differs from the one the state"):
        _run(s, state, "encoder", 1)


def test_an_empty_phase_still_checks_its_inputs():
    """As before, velocity errors without a phase-space decoder are refused."""
    s = _setup("plain")
    err = jnp.full((*s.ws.shape[:1], s.ws.shape[1] // 2), 0.1)
    with pytest.raises(ValueError, match="need a phase-space decoder"):
        pcf.nn.run_phase(
            _before("plain", "joint"),
            s.ws,
            s.idx,
            config=s.cfg,
            phase="joint",
            num_epochs=0,
            velocity_errors=err,
        )


def test_init_keeps_a_width_net_the_model_already_has():
    s = _setup("membership")
    width = s.cfg.membership.make_width_net(key=jr.key(5))
    model = eqx.tree_at(lambda m: m.width, s.model, width, is_leaf=lambda x: x is None)
    state = pcf.nn.init_train_state(model, s.ws, config=s.cfg, key=jr.key(1))
    assert state.model.width is not None
    assert jnp.array_equal(
        state.model.width.mlp.layers[0].weight, width.mlp.layers[0].weight
    )


def test_split_joint_run_with_density_weights_and_errors_equals_one_run():
    """Each piece takes its density weights from the encoder the phase began with."""
    s = _setup("plain")
    cfg = dataclasses.replace(s.cfg, weight_by_density=True)
    extra = {
        "weights": jnp.linspace(0.5, 1.5, N),
        "position_errors": jnp.full((N, s.ws.shape[1] // 2), 0.1),
    }

    def run(state, phase, n):
        return pcf.nn.run_phase(
            state, s.ws, s.idx, config=cfg, phase=phase, num_epochs=n, **extra
        )

    state = pcf.nn.init_train_state(s.model, s.ws, config=cfg, key=jr.key(1))
    for phase in ("encoder", "decoder"):
        state, _ = run(state, phase, TOTAL)
    one, one_losses = run(state, "joint", TOTAL)
    half, first = run(state, "joint", PIECE)
    both, second = run(half, "joint", PIECE)
    _assert_same(both.model, one.model)
    _assert_same(jnp.concatenate([first, second]), one_losses)


def test_the_joint_phase_takes_position_and_velocity_errors():
    s = _setup("coupled")  # velocity errors need a phase-space decoder
    err = jnp.full((*s.ws.shape[:1], s.ws.shape[1] // 2), 0.1)
    state, losses = pcf.nn.run_phase(
        _before("coupled", "joint"),
        s.ws,
        s.idx,
        config=s.cfg,
        phase="joint",
        num_epochs=1,
        position_errors=err,
        velocity_errors=err,
    )
    assert int(state.done[2]) == 1
    assert bool(jnp.all(jnp.isfinite(losses)))


def test_an_unknown_phase_is_refused():
    with pytest.raises(ValueError, match="phase must be one of"):
        _run(_setup("plain"), _init("plain"), "both", 1)


# --- Plan ---------------------------------------------------------------------


def test_plan_replace_and_defaults():
    plan = pcf.nn.Plan()
    assert plan.counts == (800, 100, 200)
    assert plan.replace(joint=400).counts == (800, 100, 400)


def test_plan_repr_lists_the_counts():
    assert repr(pcf.nn.Plan(1, 2, 3)) == "Plan(encoder=1, decoder=2, joint=3)"


def test_plan_counts_epochs_as_jaxmore_does():
    """Whatever ``operator.index`` takes (numpy integers, bools) is a count."""
    plan = pcf.nn.Plan(np.int64(3), np.int32(2), joint=True)  # type: ignore[arg-type]
    assert plan.counts == (3, 2, 1)
    assert type(plan.encoder) is int
    assert type(plan.joint) is int


@pytest.mark.parametrize("bad", [-1, 2**31])
def test_plan_refuses_a_count_the_int32_counters_cannot_hold(bad):
    with pytest.raises(ValueError, match="non-negative int"):
        pcf.nn.Plan(joint=bad)


@pytest.mark.parametrize("bad", [2.5, np.float64(3.0)])
def test_plan_refuses_a_float_count_with_a_type_error_as_before(bad):
    with pytest.raises(TypeError):
        pcf.nn.Plan(joint=bad)


def test_training_config_has_a_plan():
    cfg = pcf.nn.TrainingConfig(n_epochs_encoder=3, n_epochs_decoder=2, n_epochs_both=1)
    assert cfg.plan == pcf.nn.Plan(encoder=3, decoder=2, joint=1)
