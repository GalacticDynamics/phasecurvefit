"""Training phases resume: n1 epochs and then n2 more equal n1 + n2 in one run.

Each epoch's key and each schedule value depend on the global epoch index and the
planned length of the phase, so how a run is cut into pieces cannot change it.
The tests keep to a few epochs on 30 tracers (padded to 32): a phase here is 4
epochs, cut 2 + 2. They check every phase and every schedule (the velocity
weight, the width ceiling, the membership ramp and the coupling ramp), eagerly
and under ``jit`` with a traced ``done``. Training goes through `TrackTrainer`.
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
from phasecurvefit._src.nn.train_state import _init_state, _joint_config
from phasecurvefit._src.nn.trainer import EqxScanTrainer

N = 30  # padded to bucket(30) = 32 rows by `TrackTrainer.prepare`
PIECE = 2  # epochs of each of the two pieces
TOTAL = 2 * PIECE  # epochs of a phase, and the length of its schedules
PLAN = pcf.nn.Plan(encoder=TOTAL, decoder=TOTAL, joint=TOTAL)
PHASES = ("encoder", "decoder", "joint")
VARIANTS = ("plain", "membership", "coupled")

_T = jnp.linspace(0.0, 2.0, N)
POS = {"x": jnp.cos(_T), "y": jnp.sin(_T)}
VEL = {"x": -jnp.sin(_T), "y": jnp.cos(_T)}
ORDERING = pcf.orderers.OrderingResult(POS, VEL, jnp.arange(N), gamma_range=(0.0, 1.0))


@dataclass(frozen=True)
class Setup:
    """A small problem: trainer, decoder and the prepared data."""

    trainer: pcf.nn.TrackTrainer
    decoder: Any
    data: pcf.nn.TrainData


@ft.cache
def _setup(variant: str, /) -> Setup:
    kw: dict[str, Any] = {}
    kq, kv, kc = jr.split(jr.key(3), 3)
    decoder: Any = pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=kq)
    if variant == "membership":
        # Mid-ramp when the second piece starts, so a restarted ramp would show.
        kw["membership"] = pcf.nn.MixtureMembershipConfig(
            width_size=8, depth=1, warmup_frac=0.75
        )
    if variant == "coupled":
        decoder = pcf.nn.PhaseSpaceTrackNet(
            decoder,
            pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=kv),
            pcf.nn.LearnedTangentCoupling(warmup_frac=0.75, key=kc),
        )
        # The defaults would warn: a coupling outweighs data at weight 1.
        kw.update(lambda_q=100.0, lambda_v=100.0)
    trainer = pcf.nn.TrackTrainer(batch_size=16, **kw)
    return Setup(trainer, decoder, trainer.prepare(POS, VEL, ORDERING))


def _make_state(s: Setup, plan: pcf.nn.Plan = PLAN, trainer: Any = None, /):
    trainer = s.trainer if trainer is None else trainer
    return trainer.init(jr.key(0), POS, VEL, ORDERING, plan=plan, decoder=s.decoder)


def _run(s: Setup, state, phase: Any, n: int, /):
    state, info = s.trainer.run(state, s.data, num_epochs={phase: n})
    return state, info.loss


@ft.cache
def _init(variant: str, /):
    return _make_state(_setup(variant))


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


@pytest.mark.parametrize("phase", PHASES)
def test_split_run_equals_one_run(phase):
    """Every phase: 2 epochs and 2 more match 4. The joint one ramps lambda_p."""
    _assert_resumed("plain", phase)


def test_split_joint_run_with_membership_equals_one_run():
    """The width ceiling and the membership ramp resume mid-schedule."""
    _assert_resumed("membership", "joint")


def test_split_joint_run_with_learned_coupling_equals_one_run():
    """The coupling ramp of a learned coupling resumes mid-schedule."""
    _assert_resumed("coupled", "joint")


def test_steps_equal_one_run():
    """`step` is one epoch of `run`: four steps match a run of four."""
    s = _setup("plain")
    state = _before("plain", "decoder")
    losses = []
    for _ in range(TOTAL):
        state, info = s.trainer.step(state, s.data, phase="decoder")
        losses.append(info.loss)
        assert info.phase.tolist() == [1]
    one, one_losses = _one_run("plain", "decoder")
    assert jnp.allclose(jnp.concatenate(losses), one_losses, atol=1e-6, rtol=1e-5)
    _assert_same(state.model, one.model)


def test_run_finishes_the_plan_as_the_phases_one_by_one():
    """``run`` with no counts runs every phase to plan, in order."""
    s = _setup("plain")
    state, info = s.trainer.run(_init("plain"), s.data)
    one, _ = _one_run("plain", "joint")
    _assert_same(state.model, one.model)
    assert info.phase.tolist() == [0] * TOTAL + [1] * TOTAL + [2] * TOTAL
    assert state.done.tolist() == [TOTAL, TOTAL, TOTAL]


# --- the schedules, one by one ------------------------------------------------


def _trainer(variant: str, /) -> PathAutoencoderTrainer:
    s = _setup(variant)
    return PathAutoencoderTrainer(
        make_step=None,  # type: ignore[arg-type]
        loss_agg_fn=None,  # type: ignore[arg-type]
        lambda_p_range=s.trainer.lambda_p,
        membership=s.trainer.membership,
        coupling_warmup_frac=getattr(
            getattr(s.decoder, "coupling", None), "warmup_frac", None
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
    """A static plan length keeps the bits of the formula v0.4 used.

    The array path differs from them in the last float32 bit for some lengths, so
    the static one must not share it. Each value is compared with that formula,
    exactly.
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
    """Inside a compiled scan the bits are v0.4's too.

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
    model = _init("membership").model
    qs, ps = model.normalizer.transform(POS, VEL)
    ws = jnp.concat([qs, ps], axis=1)
    cfg = dataclasses.replace(_joint_config(s.trainer), n_epochs=n_epochs)

    def fit():
        return train_ordering_and_track_net(
            model, ws, mask=jnp.ones(N, dtype=bool), config=cfg, key=jr.key(2)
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
        return s.trainer.run(state, s.data, num_epochs={phase: PIECE})

    jitted = eqx.filter_jit(piece)
    state, first = jitted(_before("membership", phase))
    state, second = jitted(state)
    assert len(traces) == 1  # `done` went in as an array: 0, then 2

    one, losses = _one_run("membership", phase)
    _assert_same(state.model, one.model)
    _assert_same(state.opt, one.opt)
    _assert_same(jnp.concatenate([first.loss, second.loss]), losses)
    assert jnp.array_equal(state.done, one.done)


def test_run_without_counts_refuses_a_traced_state():
    """``num_epochs=None`` reads the counters, which a traced state does not have."""
    s = _setup("plain")
    with pytest.raises(TypeError, match="under jit pass num_epochs"):
        eqx.filter_jit(lambda st: s.trainer.run(st, s.data))(_init("plain"))


def test_restart_refuses_an_unknown_phase():
    """``restart`` names its phases."""
    s = _setup("plain")
    bad: Any = "order"  # deliberately invalid
    with pytest.raises(ValueError, match="at must be one of"):
        s.trainer.restart(_init("plain"), jr.key(1), at=bad)


def test_restart_refuses_a_trainer_with_other_membership():
    """A state restarts only with a trainer of the same membership."""
    trainer = _setup("membership").trainer
    with pytest.raises(ValueError, match="membership differs"):
        trainer.restart(_init("plain"), jr.key(1), at="encoder")


def test_restart_at_joint_with_membership():
    """A restart at joint with membership keeps the earlier phases' counts."""
    s = _setup("membership")
    state = s.trainer.restart(_before("membership", "joint"), jr.key(1), at="joint")
    assert state.done.tolist() == [TOTAL, TOTAL, 0]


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
def test_run_has_no_host_callbacks(variant, phase):
    """The traced path has no callback that runs on a successful call.

    The failing branch of an ``eqx.error_if`` check stands; any other callback counts.
    """
    s = _setup(variant)
    dyn, static = eqx.partition(_before(variant, phase), eqx.is_array)

    def program(dyn):
        state, info = s.trainer.run(
            eqx.combine(dyn, static), s.data, num_epochs={phase: 1}
        )
        return eqx.filter(state, eqx.is_array), info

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
    assert state.plan == PLAN
    # A `Plan` has no array fields, so it flattens to no leaves wherever it sits; only
    # the field's static flag keeps it out of the treedef's children.
    plan_field = {f.name: f for f in dataclasses.fields(pcf.nn.TrainState)}["plan"]
    assert plan_field.metadata["static"]
    assert not any(isinstance(x, pcf.nn.Plan) for x in jax.tree.leaves(state))
    assert state.planned.tolist() == [TOTAL, TOTAL, TOTAL]
    assert state.done.tolist() == [0, 0, 0]


def test_equal_trainers_hash_equal():
    """A trainer is static: equal ones share compiled code."""
    a = pcf.nn.TrackTrainer(batch_size=16, lambda_p=(0.1, 0.5))
    b = pcf.nn.TrackTrainer(batch_size=16, lambda_p=[0.1, 0.5])  # type: ignore[arg-type]
    assert a == b
    assert hash(a) == hash(b)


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
    qs, _ = state.model.normalizer.transform(POS, VEL)
    expected = jnp.log(s.trainer.membership.resolve_background_density(qs))  # type: ignore[union-attr]
    assert jnp.allclose(state.log_bg_density, expected)
    final, _ = _one_run("membership", "joint")
    assert jnp.array_equal(final.log_bg_density, state.log_bg_density)
    assert state.log_bg_density.ndim == 0
    assert _init("plain").log_bg_density == 0.0


def test_width_ends_at_exactly_the_stop_and_the_start():
    """Comparisons such as ``sigma_max == stop`` hold, as they did for a float."""
    start, stop = _setup("membership").trainer.membership.sigma_ceiling  # type: ignore[union-attr]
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
    """As in v0.5: ``start``, not ``exp(log(start))``, also for a traced length."""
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
    assert s.trainer.membership is not None
    membership = dataclasses.replace(s.trainer.membership, sigma_ceiling=(start, 0.1))
    trainer = pcf.nn.TrackTrainer(batch_size=16, membership=membership)
    # A longer plan starts at `start` too, and only the exact branch for `done <= 1`
    # keeps it from being `exp(log(start))`.
    state = _make_state(
        s, pcf.nn.Plan(encoder=TOTAL, decoder=TOTAL, joint=TOTAL), trainer
    )
    assert state.model.width is not None
    assert bool(state.model.width.sigma_max == start)
    for joint in (0, 1):
        state = _make_state(
            s, pcf.nn.Plan(encoder=TOTAL, decoder=TOTAL, joint=joint), trainer
        )
        assert state.model.width is not None
        assert bool(state.model.width.sigma_max == start)
        state, _ = trainer.run(
            state, s.data, num_epochs={"encoder": TOTAL, "decoder": TOTAL}
        )
        state, _ = trainer.run(state, s.data, num_epochs={"joint": 3})
        assert state.model.width is not None
        assert bool(state.model.width.sigma_max == start)


def test_the_one_shot_joint_phase_keeps_a_width_net_the_model_has():
    """`train_ordering_and_track_net` trains a given width net and ends at `stop`."""
    s = _setup("membership")
    _, stop = s.trainer.membership.sigma_ceiling  # type: ignore[union-attr]
    model = _init("membership").model  # it already holds a width net
    width = model.width
    assert width is not None
    qs, ps = model.normalizer.transform(POS, VEL)
    ws = jnp.concat([qs, ps], axis=1)

    def trained_width(epochs):
        cfg = dataclasses.replace(_joint_config(s.trainer), n_epochs=epochs)
        trained, _, _ = train_ordering_and_track_net(
            model, ws, mask=jnp.ones(N, dtype=bool), config=cfg, key=jr.key(1)
        )
        assert trained.width is not None
        return trained.width

    # Not replaced: with no epochs the given net comes back as it was.
    assert jnp.array_equal(
        trained_width(0).mlp.layers[0].weight, width.mlp.layers[0].weight
    )
    # Trained: with epochs its weights move, and the width ends at `stop`.
    trained = trained_width(TOTAL)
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
    state = _make_state(s, PLAN.replace(decoder=0))
    half, _ = _run(s, state, "encoder", PIECE)
    with pytest.raises(ValueError, match="needs the encoder phase"):
        _run(s, half, "joint", 1)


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


@pytest.mark.parametrize("joint", [TOTAL, 0])
def test_the_joint_optimizer_state_starts_from_the_model_the_joint_phase_starts_from(
    joint,
):
    """An optimizer whose state copies the parameters sees the trained ones.

    With a joint plan of 0 epochs too: `init` makes the joint optimizer state from
    the initial model, and the first joint epochs rebuild it from the trained one.
    """
    copy_params = optax.GradientTransformation(
        init=lambda params: jax.tree.map(jnp.copy, params),
        update=lambda updates, state, _params=None: (updates, state),
    )
    s = dataclasses.replace(
        _setup("plain"),
        trainer=pcf.nn.TrackTrainer(batch_size=16, optimizer=copy_params),
    )
    state = _make_state(s, PLAN.replace(joint=joint))
    state, _ = s.trainer.run(
        state, s.data, num_epochs={"encoder": TOTAL, "decoder": TOTAL}
    )
    start = state.model
    state, _ = _run(s, state, "joint", 1)
    bare = eqx.tree_at(lambda m: m.normalizer, start, None)
    spec = _joint_filter_spec(bare, None, s.trainer.freeze_encoder)
    _assert_same(state.opt[2], eqx.filter(bare, spec))


def test_a_state_copied_to_the_host_runs_and_equals_the_device_one():
    """A checkpoint read back as numpy arrays is a state like any other."""
    s = _setup("plain")
    start = _before("plain", "joint")
    host = jax.device_get(start)
    assert isinstance(host.done, np.ndarray)
    from_host, host_info = s.trainer.run(host, s.data, num_epochs={"joint": PIECE})
    from_device, device_info = s.trainer.run(start, s.data, num_epochs={"joint": PIECE})
    _assert_same(from_host.model, from_device.model)
    _assert_same(host_info.loss, device_info.loss)
    assert jnp.array_equal(from_host.done, from_device.done)


@pytest.mark.parametrize(
    ("batch_size", "error"), [(0, ValueError), (-16, ValueError), (16.0, TypeError)]
)
def test_a_bad_batch_size_is_refused(batch_size, error):
    """A trainer refuses it when made, so no phase, an empty one included, can run."""
    with pytest.raises(error):
        pcf.nn.TrackTrainer(batch_size=batch_size)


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
        _init("membership").model, _setup("membership").trainer.membership, None
    )
    assert spec.width.sigma_max is False


def test_a_one_epoch_joint_phase_runs_with_a_float32_model_under_x64():
    """The schedules take the dtype of the loss, so a float32 fit works in x64 mode."""
    s = _setup("plain")
    # The model and the state are made in float32 (the default); the run is in x64.
    state = _make_state(s, pcf.nn.Plan(None, 1, 1, 1))
    with jax.enable_x64(True):  # noqa: FBT003
        state, info = s.trainer.run(state, s.data)
    assert info.loss.shape == (3,)
    assert bool(jnp.all(jnp.isfinite(info.loss)))
    assert state.done.tolist() == [1, 1, 1]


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
        s.trainer.init(1, POS, VEL, ORDERING, plan=PLAN, decoder=s.decoder)  # type: ignore[arg-type]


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
    assert losses.dtype == _one_run("plain", "encoder")[1].dtype


def test_a_finished_plan_is_not_run_again():
    s = _setup("plain")
    final, _ = _one_run("plain", "joint")
    with pytest.raises(pcf.nn.AlreadyDoneError, match="plan is finished"):
        s.trainer.run(final, s.data)


def test_a_negative_epoch_count_is_refused():
    with pytest.raises(ValueError, match="num_epochs must be non-negative"):
        _run(_setup("plain"), _init("plain"), "encoder", -1)


def _ws(model, /):
    """Return the data in the model's normalized frame, as `_init_state` takes it."""
    qs, ps = model.normalizer.transform(POS, VEL)
    return jnp.concat([qs, ps], axis=1)


def test_init_needs_a_path_autoencoder():
    s = _setup("plain")
    model = _init("plain").model
    with pytest.raises(TypeError, match="needs a PathAutoencoder"):
        _init_state(model.encoder, _ws(model), s.trainer, PLAN, jr.key(1))


@pytest.mark.parametrize(
    ("trainer_variant", "state_variant"),
    [("membership", "plain"), ("plain", "membership")],
)
def test_a_state_and_a_trainer_must_agree_on_membership(trainer_variant, state_variant):
    with pytest.raises(ValueError, match="differs from the one the state"):
        _run(
            _setup(trainer_variant),
            _before(state_variant, "joint"),
            "joint",
            1,
        )


def test_a_state_made_with_a_width_net_but_no_membership_is_refused():
    """The width net alone does not say how the state was made: the flag does."""
    s = _setup("membership")
    width = s.trainer.membership.make_width_net(key=jr.key(5))  # type: ignore[union-attr]
    state = eqx.tree_at(
        lambda st: st.model.width, _init("plain"), width, is_leaf=lambda x: x is None
    )
    with pytest.raises(ValueError, match="differs from the one the state"):
        _run(s, state, "encoder", 1)


def test_init_keeps_a_width_net_the_model_already_has():
    s = _setup("membership")
    base = _init("plain").model
    width = s.trainer.membership.make_width_net(key=jr.key(5))  # type: ignore[union-attr]
    model = eqx.tree_at(lambda m: m.width, base, width, is_leaf=lambda x: x is None)
    state = _init_state(model, _ws(model), s.trainer, PLAN, jr.key(1))
    assert state.model.width is not None
    assert jnp.array_equal(
        state.model.width.mlp.layers[0].weight, width.mlp.layers[0].weight
    )


def test_split_joint_run_with_density_weights_and_errors_equals_one_run():
    """Each piece takes its density weights from the encoder the phase began with."""
    s = _setup("plain")
    trainer = pcf.nn.TrackTrainer(batch_size=16, weight_by_density=True)
    data = trainer.prepare(
        POS,
        VEL,
        ORDERING,
        weights=jnp.linspace(0.5, 1.5, N),
        position_errors={"x": jnp.full(N, 0.1), "y": jnp.full(N, 0.1)},
    )
    state = _make_state(s, PLAN, trainer)
    state, _ = trainer.run(state, data, num_epochs={"encoder": TOTAL, "decoder": TOTAL})
    one, one_info = trainer.run(state, data, num_epochs={"joint": TOTAL})
    half, first = trainer.run(state, data, num_epochs={"joint": PIECE})
    both, second = trainer.run(half, data, num_epochs={"joint": PIECE})
    _assert_same(both.model, one.model)
    _assert_same(jnp.concatenate([first.loss, second.loss]), one_info.loss)


def test_the_joint_phase_takes_position_and_velocity_errors():
    s = _setup("coupled")  # velocity errors need a phase-space decoder
    err = {"x": jnp.full(N, 0.1), "y": jnp.full(N, 0.1)}
    data = s.trainer.prepare(
        POS, VEL, ORDERING, position_errors=err, velocity_errors=err
    )
    state, info = s.trainer.run(
        _before("coupled", "joint"), data, num_epochs={"joint": 1}
    )
    assert int(state.done[2]) == 1
    assert bool(jnp.all(jnp.isfinite(info.loss)))


@pytest.mark.parametrize("n_joint", [0, 1])
def test_an_empty_phase_still_checks_its_inputs(n_joint):
    """Velocity errors with a q-only decoder are refused with 0 joint epochs too."""
    s = _setup("plain")
    err = {"x": jnp.full(N, 0.1), "y": jnp.full(N, 0.1)}
    data = s.trainer.prepare(POS, VEL, ORDERING, velocity_errors=err)
    with pytest.raises(ValueError, match="need a phase-space decoder"):
        s.trainer.run(_before("plain", "joint"), data, num_epochs={"joint": n_joint})


def test_an_unknown_phase_is_refused():
    s = _setup("plain")
    with pytest.raises(ValueError, match="phase must be one of"):
        s.trainer.step(_init("plain"), s.data, phase="both")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown phases"):
        _run(s, _init("plain"), "both", 1)


# --- Plan ---------------------------------------------------------------------


def test_plan_replace_and_defaults():
    plan = pcf.nn.Plan()
    assert plan.counts == (800, 100, 200)
    assert plan.replace(joint=400).counts == (800, 100, 400)
    assert plan.joint == 200


def test_plan_repr_lists_the_counts():
    assert (
        repr(pcf.nn.Plan(4, 1, 2, 3)) == "Plan(order=4, encoder=1, decoder=2, joint=3)"
    )


def test_plan_counts_epochs_as_jaxmore_does():
    """Whatever ``operator.index`` takes (numpy integers, bools) is a count."""
    plan = pcf.nn.Plan(encoder=np.int64(3), decoder=np.int32(2), joint=True)  # type: ignore[arg-type]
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
