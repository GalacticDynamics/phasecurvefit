"""Phase 3 (joint) training of a phase-space decoder: loss, coupling, ramp."""

import functools as ft

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from jaxtyping import Array, Float

from jaxmore.nn import masked_mean

import phasecurvefit as pcf
from phasecurvefit._src.nn import autoencoder as ae_mod
from phasecurvefit._src.nn.autoencoder import (
    EncoderDecoderTrainingConfig,
    PathAutoencoderTrainer,
    compute_decoder_loss,
    train_ordering_and_track_net,
)
from phasecurvefit._src.nn.membership import mixture_membership_loss
from phasecurvefit._src.nn.phase_space_loss import (
    _phase_space_sample_terms,
    _phase_space_train_kw,
    _warn_default_weights_with_coupling,
)
from phasecurvefit._src.nn.physical import PhysicalScales, physical_scales
from phasecurvefit._src.nn.trainer import eqx_step
from phasecurvefit.nn import (
    AbstractTrackNet,
    LearnedTangentCoupling,
    PathAutoencoder,
    PhaseSpaceTrackNet,
    SoftTangentCoupling,
    StandardScalerNormalizer,
    TrackNet,
)

N = 32


class _Line(AbstractTrackNet):
    """A hand-built decoder ``w * gamma + b``."""

    w: Float[Array, " D"]
    b: Float[Array, " D"]
    out_size: int = eqx.field(static=True)

    def __init__(self, w, b):
        self.w = jnp.asarray(w, dtype=float)
        self.b = jnp.asarray(b, dtype=float)
        self.out_size = self.w.shape[0]

    def __call__(self, gamma, /, key=None):  # noqa: ARG002
        return self.w * gamma + self.b


def _arc(n=N):
    """Return a noiseless arc whose velocity is along the track."""
    t = jnp.linspace(0.0, 2.0, n)
    pos = {"x": jnp.cos(t), "y": jnp.sin(t)}
    vel = {"x": -jnp.sin(t), "y": jnp.cos(t)}
    return pos, vel


def _model(coupling=None):
    """Autoencoder with a small phase-space decoder, plus its data and scales."""
    pos, vel = _arc()
    norm = StandardScalerNormalizer(pos, vel)
    kq, kv, kae = jr.split(jr.key(0), 3)
    decoder = PhaseSpaceTrackNet(
        TrackNet(out_size=2, width_size=8, depth=1, key=kq),
        TrackNet(out_size=2, width_size=8, depth=1, key=kv),
        coupling,
    )
    model = PathAutoencoder.make(
        norm,
        gamma_range=(0.0, 1.0),
        ordering_width_size=8,
        ordering_depth=1,
        decoder=decoder,
        key=kae,
    )
    qs, ps = norm.transform(pos, vel)
    ws = jnp.concatenate([qs, ps], axis=1)
    return model, ws, physical_scales(norm, 2)


def _loss(model, ws, scales, *, mask=None, weights=None, errors=None, **kw):
    """Phase-3 loss with deterministic membership (every sample a member)."""
    kw = {
        "lambda_q": 1.0,
        "lambda_p": 1.0,
        "member_threshold": -1.0,
        "scales": scales,
        "coupling_rampup": 1.0,
        "key": jr.key(7),
    } | kw
    mask = jnp.ones(ws.shape[0], dtype=bool) if mask is None else mask
    n, two_f = ws.shape
    if errors is None:
        fill = jnp.zeros if kw.get("membership") is not None else jnp.ones
        errors = fill((n, two_f // 2))
    weights = jnp.ones(n) if weights is None else weights
    return compute_decoder_loss(model, ws, weights, errors, mask, **kw)


def _grads(model, ws, scales, **kw):
    return eqx.filter_grad(lambda m: _loss(m, ws, scales, **kw))(model)


def _norm(tree):
    leaves = jax.tree.leaves(eqx.filter(tree, eqx.is_array))
    return jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in leaves))


def _diff_norm(a, b):
    return _norm(jax.tree.map(jnp.subtract, a, b))


def _finite(tree):
    leaves = jax.tree.leaves(eqx.filter(tree, eqx.is_array))
    return all(bool(jnp.all(jnp.isfinite(x))) for x in leaves)


def _perturbed_learned_coupling():
    """Return a learned coupling whose kappa varies with gamma."""
    coupling = LearnedTangentCoupling(key=jr.key(1))
    last = coupling.mlp.layers[-1]
    return eqx.tree_at(
        lambda c: c.mlp.layers[-1].weight,
        coupling,
        last.weight + 2.0 * jr.normal(jr.key(2), last.weight.shape),
    )


@pytest.mark.parametrize(
    "make_coupling",
    [lambda: SoftTangentCoupling(kappa=5.0), _perturbed_learned_coupling],
    ids=["soft", "learned-varying"],
)
def test_coupling_gradient_reaches_q_and_v_not_encoder(make_coupling):
    """The coupling adds gradient to both decoder nets and none to the encoder.

    With a kappa that varies with gamma, a gradient through gamma would reach the
    encoder via kappa, so the learned case checks the outer stop-gradient.
    """
    coupled, ws, scales = _model(make_coupling())
    plain = eqx.tree_at(
        lambda m: m.decoder.coupling, coupled, None, is_leaf=lambda x: x is None
    )
    g_c = _grads(coupled, ws, scales, lambda_v=0.0)
    g_p = _grads(plain, ws, scales, lambda_v=0.0)

    assert _diff_norm(g_c.decoder.q, g_p.decoder.q) > 0
    assert _diff_norm(g_c.decoder.v, g_p.decoder.v) > 0
    enc_c = jax.tree.leaves(eqx.filter(g_c.encoder, eqx.is_array))
    enc_p = jax.tree.leaves(eqx.filter(g_p.encoder, eqx.is_array))
    assert all(jnp.array_equal(a, b) for a, b in zip(enc_c, enc_p, strict=True))


def test_no_coupling_gives_no_q_gradient_from_velocity_term():
    """Without coupling, the velocity loss trains only the velocity net."""
    model, ws, scales = _model(None)
    g = _grads(model, ws, scales, lambda_q=0.0, lambda_v=1.0)
    assert float(_norm(g.decoder.q)) == 0.0
    assert _norm(g.decoder.v) > 0


def test_lambda_v_reaches_the_loss():
    """Two velocity weights give two different Phase-3 losses."""
    model, ws, scales = _model(SoftTangentCoupling(kappa=5.0))
    l1 = _loss(model, ws, scales, lambda_v=1.0)
    l2 = _loss(model, ws, scales, lambda_v=3.0)
    assert not jnp.allclose(l1, l2)


def test_coupling_requires_scales():
    """A coupled decoder without physical scales raises a clear error."""
    model, ws, _ = _model(SoftTangentCoupling(kappa=5.0))
    with pytest.raises(ValueError, match="scales"):
        _loss(model, ws, None)


def test_empty_member_mask_is_finite():
    """An empty member mask leaves only the membership loss, with finite grads."""
    model, ws, scales = _model(SoftTangentCoupling(kappa=5.0))
    mask = jnp.zeros(ws.shape[0], dtype=bool)
    loss = _loss(model, ws, scales, mask=mask)
    g = _grads(model, ws, scales, mask=mask)
    # Every sample is a false positive, so the loss is the mean member prob.
    _, prob = jax.vmap(model.encoder, (0, None))(ws, None)
    assert jnp.isfinite(loss)
    assert jnp.allclose(loss, jnp.mean(prob))
    assert _finite(g)


def test_zero_velocity_tracer_is_finite():
    """A zero data velocity and a zero tangent and velocity give finite values."""
    model, ws, scales = _model(SoftTangentCoupling(kappa=5.0))
    ws = ws.at[0, 2:].set(0.0)
    assert jnp.isfinite(_loss(model, ws, scales))
    assert _finite(_grads(model, ws, scales))

    # A flat track (zero tangent) with zero physical velocity.
    flat = PhaseSpaceTrackNet(
        _Line([0.0, 0.0], [0.0, 0.0]),
        _Line([0.0, 0.0], [0.0, 0.0]),
        SoftTangentCoupling(kappa=5.0),
    )
    flat_model = eqx.tree_at(lambda m: m.decoder, model, flat)
    unit = PhysicalScales(
        q_scale=jnp.ones(2), p_scale=jnp.ones(2), p_shift=jnp.zeros(2)
    )
    assert jnp.isfinite(_loss(flat_model, ws, unit))
    assert _finite(_grads(flat_model, ws, unit))


def test_phase_space_decoder_nonnone_coupling_partitions_and_jits():
    """A coupled decoder survives partition/combine and a jitted loss call."""
    model, ws, scales = _model(LearnedTangentCoupling(key=jr.key(3)))
    dyn, static = eqx.partition(model, eqx.is_array)
    model2 = eqx.combine(dyn, static)
    eager = _loss(model2, ws, scales)
    jitted = eqx.filter_jit(_loss)(model2, ws, scales)
    assert jnp.allclose(eager, jitted, rtol=1e-5)


def test_learned_coupling_kappa_varies_and_stays_bounded():
    """A perturbed learned coupling varies with gamma inside its bounds."""
    coupling = LearnedTangentCoupling(key=jr.key(0))
    grid = jnp.linspace(0.0, 1.0, 21)
    for scale in (3.0, 300.0):  # moderate, then saturating both ends
        final = coupling.mlp.layers[-1]
        perturbed = eqx.tree_at(
            lambda c: c.mlp.layers[-1].weight,
            coupling,
            scale * jr.normal(jr.key(1), final.weight.shape),
        )
        kappa = jax.vmap(perturbed.kappa)(grid)
        assert jnp.ptp(kappa) > 1e-3
        assert jnp.all(kappa >= perturbed.kappa_min)
        assert jnp.all(kappa <= perturbed.kappa_max)


def test_aligned_noiseless_learned_coupling_is_finite():
    """Training a learned coupling on an aligned stream stays finite and capped."""
    model, ws, _ = _model(LearnedTangentCoupling(key=jr.key(3)))
    config = EncoderDecoderTrainingConfig(n_epochs=30, batch_size=16, show_pbar=False)
    model, _, losses = train_ordering_and_track_net(
        model, ws, jnp.ones(ws.shape[0], dtype=bool), config, key=jr.key(4)
    )
    coupling = model.decoder.coupling
    kappa = jax.vmap(coupling.kappa)(jnp.linspace(0.0, 1.0, 21))
    assert jnp.all(jnp.isfinite(losses))
    assert jnp.all(kappa <= coupling.kappa_max)


def test_mixture_mode_trains_with_phase_space_decoder():
    """Mixture membership trains a coupled phase-space decoder, finitely.

    ``warmup_frac=0.0`` also checks the trainer's coupling ramp at its edge.
    """
    model, ws, _ = _model(SoftTangentCoupling(kappa=5.0, warmup_frac=0.0))
    cfg = pcf.nn.TrainingConfig(
        n_epochs_encoder=3,
        n_epochs_decoder=3,
        n_epochs_both=5,
        batch_size=16,
        show_pbar=False,
        lambda_q=100.0,
        lambda_v=100.0,
        membership=pcf.nn.MixtureMembershipConfig(width_size=8, depth=1),
    )
    _, _, losses = pcf.nn.train_autoencoder(
        model, ws, jnp.arange(ws.shape[0]), config=cfg, key=jr.key(5)
    )
    assert jnp.all(jnp.isfinite(losses))


def test_trainer_emits_coupling_rampup_only_when_set():
    """The coupling ramp is emitted per epoch only with a warm-up fraction."""
    ramped = PathAutoencoderTrainer(
        make_step=eqx_step, loss_agg_fn=masked_mean, coupling_warmup_frac=0.5
    )
    plain = PathAutoencoderTrainer(make_step=eqx_step, loss_agg_fn=masked_mean)

    def kw(trainer, epoch):
        return trainer.prepare_step_kw(
            epoch_idx=jnp.array(epoch), num_epochs=11, epoch_key=jr.key(0)
        )

    assert float(kw(ramped, 0)["coupling_rampup"]) == 0.0
    assert float(kw(ramped, 10)["coupling_rampup"]) == 1.0
    assert "coupling_rampup" not in kw(plain, 0)


def _small_config(**kw):
    return pcf.nn.TrainingConfig(
        n_epochs_encoder=1,
        n_epochs_decoder=1,
        n_epochs_both=1,
        batch_size=16,
        show_pbar=False,
        **kw,
    )


def test_coupling_at_default_weights_warns():
    """A coupling with lambda_q = lambda_v = 1 warns, pointing at the caller."""
    model, ws, _ = _model(SoftTangentCoupling(kappa=5.0))
    with pytest.warns(UserWarning, match="lambda_q and lambda_v") as record:
        pcf.nn.train_autoencoder(
            model, ws, jnp.arange(ws.shape[0]), config=_small_config(), key=jr.key(5)
        )
    assert len(record) == 1


@pytest.mark.parametrize(
    ("coupling", "lambda_q", "lambda_v"),
    [
        (None, 1.0, 1.0),
        (SoftTangentCoupling(kappa=5.0), 1.0, 100.0),
        (SoftTangentCoupling(kappa=5.0), 100.0, 1.0),
    ],
    ids=["no-coupling", "lambda_v", "lambda_q"],
)
def test_no_default_weight_warning(coupling, lambda_q, lambda_v):
    """No warning without a coupling, or when either weight is set."""
    model, _, _ = _model(coupling)
    _warn_default_weights_with_coupling(model.decoder, lambda_q, lambda_v)


def test_no_default_weight_warning_for_q_only():
    model = PathAutoencoder.make(
        StandardScalerNormalizer(*_arc()), gamma_range=(0.0, 1.0), key=jr.key(0)
    )
    _warn_default_weights_with_coupling(model.decoder, 1.0, 1.0)


# ---- the Phase 3 phase-space loss, against hand-computed masked weighted means ----


def _mask_and_weights(n=N):
    """Return a partial mask and non-uniform weights, so a dropped factor shows."""
    mask = jnp.arange(n) % 3 != 0
    weights = 0.5 + jnp.linspace(0.0, 1.5, n)
    return mask, weights


def test_legacy_loss_is_the_masked_weighted_means():
    """The legacy loss is mismember + lq*Lq + lv*Lv + s*Lc, each a weighted mean."""
    model, ws, scales = _model(SoftTangentCoupling(5.0))
    mask, w = _mask_and_weights()
    errors = 0.5 + jr.uniform(jr.key(3), (N, 2))
    lq, lv, s = 2.0, 3.0, 0.4
    key = jr.key(7)
    got = _loss(
        model, ws, scales, mask=mask, weights=w, errors=errors,
        lambda_q=lq, lambda_v=lv, coupling_rampup=s, key=key,
    )  # fmt: skip
    _, skey1, skey2 = jr.split(key, 3)
    gamma, prob = jax.vmap(model.encoder, (0, None))(ws, skey1)
    q_pred = jax.vmap(model.decoder, (0, None))(gamma, skey2)
    sq_q = jnp.sum(jnp.square((ws[:, :2] - q_pred) / errors), axis=1)
    sq_v, nlp = _phase_space_sample_terms(model.decoder, ws, gamma, scales, skey2)
    # member_threshold=-1 makes every sample a member, so only ~mask is a false positive
    mismember = jnp.mean(jnp.where(~mask, prob, 0.0))
    want = (
        mismember
        + lq * masked_mean(w * sq_q, mask)
        + lv * masked_mean(w * sq_v, mask)
        + s * masked_mean(w * nlp, mask)
    )
    assert jnp.allclose(got, want, rtol=1e-5)


def test_legacy_loss_uses_position_errors():
    """Larger position errors in the legacy phase-space loss shrink the q term."""
    model, ws, scales = _model(None)
    small = _loss(model, ws, scales, errors=jnp.full((N, 2), 0.5), lambda_v=0.0)
    large = _loss(model, ws, scales, errors=jnp.full((N, 2), 2.0), lambda_v=0.0)
    assert large < small


def test_legacy_coupling_ramp_scales_the_coupling_term():
    """The coupling term is linear in ``coupling_rampup`` and gone at zero."""
    model, ws, scales = _model(SoftTangentCoupling(5.0))
    bare = eqx.tree_at(
        lambda m: m.decoder.coupling, model, None, is_leaf=lambda x: x is None
    )
    l0 = _loss(model, ws, scales, coupling_rampup=0.0)
    l1 = _loss(model, ws, scales, coupling_rampup=1.0)
    l2 = _loss(model, ws, scales, coupling_rampup=2.0)
    assert jnp.allclose(l0, _loss(bare, ws, scales), rtol=1e-6)
    assert jnp.abs(l1 - l0) > 1e-3
    assert jnp.allclose(l2 - l0, 2 * (l1 - l0), rtol=1e-4)


def _mixture():
    return pcf.nn.MixtureMembershipConfig(width_size=8, depth=1)


# A very low background density makes every sample a member (responsibility 1),
# so the member-weighted terms carry the whole loss.
_ALL_MEMBERS = {"log_bg_density": -1e4}


def _with_width(model):
    """Attach a width net, as the trainer does for mixture membership."""
    return eqx.tree_at(
        lambda m: m.width,
        model,
        _mixture().make_width_net(key=jr.key(9)),
        is_leaf=lambda x: x is None,
    )


def test_mixture_loss_ignores_masked_out_samples():
    """A masked-out on-track sample with a wild velocity leaves the loss alone."""
    model, ws, scales = _model(SoftTangentCoupling(5.0))
    model = _with_width(model)
    mask, w = _mask_and_weights()
    kw = {
        "mask": mask, "weights": w, "membership": _mixture(), "lambda_v": 5.0,
    } | _ALL_MEMBERS  # fmt: skip
    base = _loss(model, ws, scales, **kw)
    # Sample 0 is masked out and lies on the track, so it would be a member.
    ws_bad = ws.at[0, 2:].set(50.0)
    assert not bool(mask[0])
    assert jnp.allclose(_loss(model, ws_bad, scales, **kw), base, rtol=1e-5)


def test_mixture_coupling_enters_and_ramps():
    """The mixture loss has a coupling term, linear in the ramp, gone at zero."""
    model, ws, scales = _model(SoftTangentCoupling(5.0))
    model = _with_width(model)
    kw = {"membership": _mixture(), "lambda_v": 5.0} | _ALL_MEMBERS
    l0 = _loss(model, ws, scales, coupling_rampup=0.0, **kw)
    l1 = _loss(model, ws, scales, coupling_rampup=1.0, **kw)
    l2 = _loss(model, ws, scales, coupling_rampup=2.0, **kw)
    assert jnp.abs(l1 - l0) > 1e-3
    assert jnp.allclose(l2 - l0, 2 * (l1 - l0), rtol=1e-4)


def test_mixture_loss_weights_the_velocity_term():
    """The velocity term alone is a weighted mean, so weights change it."""
    model, ws, scales = _model(None)
    model = _with_width(model)
    _, w = _mask_and_weights()

    def velocity_term(weights):
        kw = {"membership": _mixture(), "weights": weights} | _ALL_MEMBERS
        return _loss(model, ws, scales, lambda_v=1.0, **kw) - _loss(
            model, ws, scales, lambda_v=0.0, **kw
        )

    assert not jnp.allclose(velocity_term(w), velocity_term(None), rtol=1e-3)


def _split_threshold(model, ws, mask, key):
    """Return a member threshold that makes only some masked samples members."""
    _, skey1, _ = jr.split(key, 3)
    _, prob = jax.vmap(model.encoder, (0, None))(ws, skey1)
    return float(jnp.median(prob)), prob


def test_legacy_phase_space_terms_use_the_member_mask():
    """Samples the encoder does not call members drop out of the phase-space terms."""
    model, ws, scales = _model(SoftTangentCoupling(5.0))
    mask, w = _mask_and_weights()
    key = jr.key(7)
    thr, prob = _split_threshold(model, ws, mask, key)
    is_member = prob > thr
    assert bool(jnp.any(mask & ~is_member))
    assert bool(jnp.any(mask & is_member))
    kw = {
        "mask": mask, "weights": w, "member_threshold": thr, "key": key,
        "lambda_q": 2.0, "lambda_v": 3.0, "coupling_rampup": 0.4,
    }  # fmt: skip
    got = _loss(model, ws, scales, **kw)
    _, skey1, skey2 = jr.split(key, 3)
    gamma, _ = jax.vmap(model.encoder, (0, None))(ws, skey1)
    q_pred = jax.vmap(model.decoder, (0, None))(gamma, skey2)
    sq_q = jnp.sum(jnp.square(ws[:, :2] - q_pred), axis=1)
    sq_v, nlp = _phase_space_sample_terms(model.decoder, ws, gamma, scales, skey2)
    member = mask & is_member
    mismember = jnp.mean(jnp.where(mask & ~is_member, 1 - prob, 0.0)) + jnp.mean(
        jnp.where(~mask & is_member, prob, 0.0)
    )
    want = (
        mismember
        + 2.0 * masked_mean(w * sq_q, member)
        + 3.0 * masked_mean(w * sq_v, member)
        + 0.4 * masked_mean(w * nlp, member)
    )
    assert jnp.allclose(got, want, rtol=1e-5)


def test_velocity_residual_gives_the_encoder_a_gradient():
    """The velocity term reaches the encoder through gamma; the coupling does not."""
    model, ws, scales = _model(None)

    def enc_grad(lambda_v):
        g = _grads(model, ws, scales, lambda_v=lambda_v, lambda_q=0.0)
        return _norm(g.encoder)

    assert enc_grad(1.0) > 1e-6
    assert enc_grad(0.0) < 1e-8


def test_mixture_velocity_term_is_responsibility_weighted():
    """With fractional responsibilities the velocity term is their weighted mean."""
    model, ws, scales = _model(None)
    model = _with_width(model)
    ws = ws.at[::2, :2].add(
        0.5
    )  # some samples off the track: fractional responsibility
    mask, w = _mask_and_weights()
    key = jr.key(7)
    bg = -2.0
    kw = {
        "membership": _mixture(), "log_bg_density": bg, "mask": mask,
        "weights": w, "key": key,
    }  # fmt: skip
    got = _loss(model, ws, scales, lambda_v=1.0, **kw) - _loss(
        model, ws, scales, lambda_v=0.0, **kw
    )
    _, skey1, skey2 = jr.split(key, 3)
    gamma, prob = jax.vmap(model.encoder, (0, None))(ws, skey1)
    q_pred = jax.vmap(model.decoder, (0, None))(gamma, skey2)
    sigma = jax.vmap(ft.partial(model.width, ceiling=jnp.asarray(1.0)))(gamma)
    _, resp = mixture_membership_loss(
        ws[:, :2], q_pred, prob, sigma, mask,
        log_bg_density=bg, rampup=jnp.asarray(1.0), weights=w,
        position_errors=jnp.zeros((N, 2)),
    )  # fmt: skip
    assert bool(jnp.any((resp > 0.05) & (resp < 0.95)))  # fractional, as intended
    sq_v, _ = _phase_space_sample_terms(model.decoder, ws, gamma, scales, skey2)
    r = resp * w * mask
    want = jnp.sum(r * sq_v) / jnp.sum(r)
    assert jnp.allclose(got, want, rtol=1e-4)


def test_mixture_velocity_term_does_not_move_the_width():
    """Responsibilities are fixed weights: the velocity term has no width gradient."""
    model, ws, scales = _model(None)
    model = _with_width(model)
    ws = ws.at[::2, :2].add(0.5)
    kw = {"membership": _mixture(), "log_bg_density": -2.0}

    def velocity_term(m):
        return _loss(m, ws, scales, lambda_v=1.0, **kw) - _loss(
            m, ws, scales, lambda_v=0.0, **kw
        )

    grads = eqx.filter_grad(velocity_term)(model)
    assert _norm(grads.width) < 1e-8
    assert _norm(grads.decoder) > 1e-6


# ---- the wiring around the losses ----


def test_phase_space_train_kw_carries_the_warmup_and_scales():
    """A coupled decoder hands its warm-up fraction and the scales to the trainer."""
    model, _, scales = _model(SoftTangentCoupling(5.0, warmup_frac=0.25))
    step_kw, trainer_kw = _phase_space_train_kw(model.decoder, model.normalizer, 2, 7.0)
    assert trainer_kw == {"coupling_warmup_frac": 0.25}
    assert step_kw["lambda_v"] == 7.0
    assert jnp.allclose(step_kw["scales"].q_scale, scales.q_scale)

    uncoupled, _, _ = _model(None)
    _, trainer_kw = _phase_space_train_kw(
        uncoupled.decoder, uncoupled.normalizer, 2, 1.0
    )
    assert trainer_kw == {}

    q_only = TrackNet(out_size=2, width_size=8, depth=1, key=jr.key(0))
    assert _phase_space_train_kw(q_only, model.normalizer, 2, 1.0) == ({}, {})


def test_velocity_residual_is_a_sum_over_components():
    """The per-sample velocity residual is the squared norm in normalized units."""
    model, ws, scales = _model(None)
    gamma = jnp.linspace(0.0, 1.0, ws.shape[0])
    sq_v, nlp = _phase_space_sample_terms(model.decoder, ws, gamma, scales, jr.key(0))
    v_pred = jax.vmap(model.decoder.velocity)(gamma)
    assert nlp is None
    assert jnp.allclose(sq_v, jnp.sum(jnp.square(ws[:, 2:] - v_pred), axis=1))


def test_phase2_fits_the_velocity_not_the_position():
    """After Phase 2 the decoded velocity is close to the data velocity."""
    model, ws, _ = _model(None)
    cfg = pcf.nn.TrainingConfig(
        n_epochs_encoder=300,
        n_epochs_decoder=400,
        n_epochs_both=1,
        batch_size=16,
        show_pbar=False,
    )
    result, _, _ = pcf.nn.train_autoencoder(
        model, ws, jnp.arange(ws.shape[0]), config=cfg, key=jr.key(1)
    )
    v_dec = jax.vmap(result.model.decoder.velocity)(result.gamma)
    err_to_v = jnp.mean(jnp.sum(jnp.square(v_dec - ws[:, 2:]), axis=1))
    err_to_q = jnp.mean(jnp.sum(jnp.square(v_dec - ws[:, :2]), axis=1))
    assert err_to_v < 0.5 * err_to_q


def test_velocity_key_order_fails_before_training(monkeypatch):
    """Mis-ordered velocity keys raise at the start, not after two phases."""
    pos, vel = _arc()
    norm = StandardScalerNormalizer(pos, {"y": vel["y"], "x": vel["x"]})
    decoder = PhaseSpaceTrackNet(
        TrackNet(out_size=2, width_size=8, depth=1, key=jr.key(0)),
        TrackNet(out_size=2, width_size=8, depth=1, key=jr.key(1)),
    )
    model = PathAutoencoder.make(
        norm, gamma_range=(0.0, 1.0), decoder=decoder, key=jr.key(2)
    )
    ws = jnp.zeros((N, 4))

    def no_training(*_args, **_kw):
        msg = "Phase 1 ran before the key order was checked"
        raise AssertionError(msg)

    monkeypatch.setattr(ae_mod, "train_ordering_net", no_training)
    with pytest.raises(ValueError, match="order"):
        pcf.nn.train_autoencoder(
            model, ws, jnp.arange(N), config=_small_config(), key=jr.key(3)
        )


def test_mixture_velocity_residual_gives_the_encoder_a_gradient():
    """In mixture mode the velocity term also reaches the encoder through gamma."""
    model, ws, scales = _model(None)
    model = _with_width(model)
    kw = {"membership": _mixture(), "log_bg_density": -2.0}

    def velocity_term(m):
        return _loss(m, ws, scales, lambda_v=1.0, **kw) - _loss(
            m, ws, scales, lambda_v=0.0, **kw
        )

    assert _norm(eqx.filter_grad(velocity_term)(model).encoder) > 1e-6


def test_lambda_velocity_does_not_switch_the_phase_space_terms_off():
    """lambda_velocity=0 keeps the velocity and coupling terms of a phase-space fit."""
    model, ws, scales = _model(SoftTangentCoupling(5.0))
    model = _with_width(model)

    def loss(lambda_v, ramp, lam_vel):
        membership = pcf.nn.MixtureMembershipConfig(
            width_size=8, depth=1, lambda_velocity=lam_vel
        )
        return _loss(
            model, ws, scales, membership=membership, log_bg_density=-2.0,
            lambda_v=lambda_v, coupling_rampup=ramp,
        )  # fmt: skip

    for lam_vel in (0.0, 1.0):
        assert jnp.abs(loss(1.0, 1.0, lam_vel) - loss(0.0, 1.0, lam_vel)) > 1e-3
        assert jnp.abs(loss(1.0, 1.0, lam_vel) - loss(1.0, 0.0, lam_vel)) > 1e-3
    assert jnp.allclose(loss(1.0, 1.0, 0.0), loss(1.0, 1.0, 1.0), rtol=1e-5)
