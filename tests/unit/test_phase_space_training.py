"""Phase 3 (joint) training of a phase-space decoder: loss, coupling, ramp."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from jaxtyping import Array, Float

from jaxmore.nn import masked_mean

import phasecurvefit as pcf
from phasecurvefit._src.nn.autoencoder import (
    EncoderDecoderTrainingConfig,
    PathAutoencoderTrainer,
    compute_decoder_loss,
    train_ordering_and_track_net,
)
from phasecurvefit._src.nn.phase_space_loss import (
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


def _loss(model, ws, scales, *, mask=None, **kw):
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
    fill = jnp.zeros if kw.get("membership") is not None else jnp.ones
    errors = fill((n, two_f // 2))
    return compute_decoder_loss(model, ws, jnp.ones(n), errors, mask, **kw)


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
