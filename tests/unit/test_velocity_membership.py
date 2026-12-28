"""Tests for the velocity in the mixture membership of a phase-space decoder."""

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phasecurvefit as pcf
from phasecurvefit._src.nn.autoencoder import (
    EncoderDecoderTrainingConfig,
    _log_bg_density,
    _log_bg_velocity,
    compute_decoder_loss,
    posterior_membership,
    train_ordering_and_track_net,
)
from phasecurvefit._src.nn.membership import mixture_membership_loss
from phasecurvefit._src.nn.phase_space_loss import (
    _phase_space_sample_terms,
    _velocity_log_density,
    _velocity_log_ratio,
)
from phasecurvefit._src.nn.physical import physical_scales
from phasecurvefit.nn import (
    MixtureMembershipConfig,
    PathAutoencoder,
    PhaseSpaceTrackNet,
    SoftTangentCoupling,
    StandardScalerNormalizer,
    TrackNet,
    VelocityWidthNet,
)

N = 24


def _model(*, v_width=True, q_only=False, coupling=None):
    """Autoencoder with a mixture width, plus its normalized phase-space data."""
    t = jnp.linspace(0.0, 2.0, N)
    pos = {"x": jnp.cos(t), "y": jnp.sin(t)}
    vel = {"x": -jnp.sin(t), "y": jnp.cos(t)}
    norm = StandardScalerNormalizer(pos, vel)
    kq, kv, kw, kae = jr.split(jr.key(0), 4)
    q = TrackNet(out_size=2, width_size=8, depth=1, key=kq)
    decoder = (
        q
        if q_only
        else PhaseSpaceTrackNet(
            q,
            TrackNet(out_size=2, width_size=8, depth=1, key=kv),
            coupling=coupling,
            v_width=VelocityWidthNet(2, key=kw) if v_width else None,
        )
    )
    model = PathAutoencoder.make(
        norm,
        gamma_range=(0.0, 1.0),
        ordering_width_size=8,
        ordering_depth=1,
        decoder=decoder,
        key=kae,
    )
    cfg = MixtureMembershipConfig(width_size=8, depth=1)
    model = eqx.tree_at(
        lambda m: m.width,
        model,
        cfg.make_width_net(key=jr.key(9)),
        is_leaf=lambda x: x is None,
    )
    qs, ps = norm.transform(pos, vel)
    return model, jnp.concat([qs, ps], axis=1)


def _bg_velocity(cfg, ws, decoder, /, *, lambda_v=1.0):
    """Return the log velocity background of a config that has one."""
    out = _log_bg_velocity(cfg, ws, decoder, lambda_v)
    assert out is not None
    return out


def _loss(model, ws, cfg, /, *, lambda_v=1.0, **kw):
    n = ws.shape[0]
    return compute_decoder_loss(
        model,
        ws,
        jnp.ones(n),
        jnp.ones((n, 2)),
        jnp.ones(n, dtype=bool),
        lambda_q=1.0,
        lambda_p=1.0,
        member_threshold=0.5,
        key=jr.key(7),
        membership=cfg,
        log_bg_density=_log_bg_density(cfg, ws),
        log_bg_velocity=_log_bg_velocity(cfg, ws, model.decoder, lambda_v),
        lambda_v=lambda_v,
        scales=physical_scales(model.normalizer, 2),
        **kw,
    )


@pytest.mark.parametrize("v_width", [True, False])
def test_velocity_log_density_is_the_gaussian(v_width):
    """The log density is a Gaussian in the velocity residual, errors in quadrature."""
    model, ws = _model(v_width=v_width)
    gamma = jnp.linspace(0.0, 1.0, N)
    err = 0.2 + jr.uniform(jr.key(1), (N, 2))
    got = _velocity_log_density(
        model.decoder, ws, gamma, None, velocity_errors=err, lambda_v=4.0
    )
    resid = ws[:, 2:] - jax.vmap(model.decoder.velocity)(gamma)
    sigma2 = jnp.square(jax.vmap(model.decoder.v_width)(gamma)) if v_width else 1 / 8.0
    var = sigma2 + err**2
    want = jnp.sum(-0.5 * resid**2 / var - 0.5 * jnp.log(2 * jnp.pi * var), axis=1)
    np.testing.assert_allclose(got, want, rtol=1e-5)


def test_log_ratio_extra_enters_the_responsibility():
    """A velocity that fits the background better pushes a star to background."""
    qs = jnp.zeros((3, 2))
    prob = jnp.full(3, 0.9)
    sigma = jnp.full(3, 0.1)
    mask = jnp.ones(3, dtype=bool)
    bg = -2.0
    _, plain = mixture_membership_loss(qs, qs, prob, sigma, mask, log_bg_density=bg)
    _, extra = mixture_membership_loss(
        qs,
        qs,
        prob,
        sigma,
        mask,
        log_ratio_extra=jnp.array([0.0, -20.0, 0.0]),
        log_bg_density=bg,
    )
    assert float(plain[1]) > 0.99
    assert float(extra[1]) < 0.01
    np.testing.assert_allclose(
        extra[jnp.array([0, 2])], plain[jnp.array([0, 2])], rtol=1e-6
    )


def _want_log_ratio(model, ws, gamma, /, *, density, errors, lambda_v):
    """Independent log ratio of the velocity densities, one axis at a time."""
    resid = np.asarray(ws[:, 2:] - jax.vmap(model.decoder.velocity)(gamma))
    var = np.full(resid.shape, 1 / (2 * lambda_v))
    if model.decoder.v_width is not None:
        var = np.asarray(jax.vmap(model.decoder.v_width)(gamma)) ** 2
    e2 = np.zeros(resid.shape) if errors is None else np.asarray(errors) ** 2
    log_fg = -0.5 * resid**2 / (var + e2) - 0.5 * np.log(2 * np.pi * (var + e2))
    # A density of one number is split evenly over the two axes.
    axis = np.full(2, density**0.5) if np.ndim(density) == 0 else np.asarray(density)
    log_bg = -0.5 * np.log(1 / axis**2 + 2 * np.pi * e2)
    return np.sum(log_fg - log_bg, axis=1)


@pytest.mark.parametrize("with_errors", [False, True])
@pytest.mark.parametrize("v_width", [False, True])
def test_velocity_log_ratio(v_width, with_errors):
    """The ratio is the Gaussian over the flat density, both spread by the error."""
    model, ws = _model(v_width=v_width)
    gamma = jnp.linspace(0.0, 1.0, N)
    err = 0.2 + jr.uniform(jr.key(1), (N, 2)) if with_errors else None
    got = _velocity_log_ratio(
        model.decoder,
        ws,
        gamma,
        None,
        log_bg_velocity=jnp.log(jnp.array([0.5, 0.14])),
        velocity_errors=err,
        lambda_v=4.0,
    )
    want = _want_log_ratio(
        model, ws, gamma, density=[0.5, 0.14], errors=err, lambda_v=4.0
    )
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("error", [1e4, 1e19, 1e30, jnp.inf])
def test_an_unmeasured_velocity_leaves_the_membership_to_the_position(error):
    """A huge velocity error favours neither component; a zero one changes nothing."""
    model, ws = _model()
    kw: dict[str, Any] = {"velocity": True, "velocity_background_density": 0.05}
    err = jnp.full((N, 2), error, dtype=ws.dtype)
    huge = posterior_membership(model, ws, velocity_errors=err, **kw)
    np.testing.assert_allclose(huge, posterior_membership(model, ws), atol=1e-3)
    zero = posterior_membership(model, ws, velocity_errors=jnp.zeros((N, 2)), **kw)
    np.testing.assert_allclose(zero, posterior_membership(model, ws, **kw), rtol=1e-5)


@pytest.mark.parametrize("missing", [0, 1])
def test_an_unmeasured_component_does_not_count(missing):
    """With one component unmeasured, the other alone decides, whatever the extents."""
    model, ws = _model()
    gamma = jnp.linspace(0.0, 1.0, N)
    density = np.array([0.5, 0.05])
    err = jnp.full((N, 2), 0.1).at[:, missing].set(1e9)
    got = _velocity_log_ratio(
        model.decoder,
        ws,
        gamma,
        None,
        log_bg_velocity=jnp.log(jnp.asarray(density, dtype=ws.dtype)),
        velocity_errors=err,
    )
    other = 1 - missing
    resid = np.asarray(ws[:, 2:] - jax.vmap(model.decoder.velocity)(gamma))[:, other]
    var = np.asarray(jax.vmap(model.decoder.v_width)(gamma))[:, other] ** 2 + 0.01
    want = -0.5 * resid**2 / var + 0.5 * np.log(
        (density[other] ** -2 + 2 * np.pi * 0.01) / (2 * np.pi * var)
    )
    np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("inflate", [1.0, 1.5])
def test_background_is_one_over_the_velocity_extent(inflate):
    """The velocity background is flat over the inflated extent of the velocities."""
    model, ws = _model()
    cfg = MixtureMembershipConfig(velocity_membership=True, background_inflate=inflate)
    extent = inflate * (jnp.max(ws[:, 2:], 0) - jnp.min(ws[:, 2:], 0))
    np.testing.assert_allclose(
        _bg_velocity(cfg, ws, model.decoder),
        -jnp.log(extent),
        rtol=1e-4,
    )


@pytest.mark.parametrize("bad_density", [-1.0, float("nan")])
def test_explicit_velocity_background_density(bad_density):
    """A configured velocity density is used as given and must be positive."""
    model, ws = _model()
    cfg = MixtureMembershipConfig(
        velocity_membership=True, velocity_background_density=0.25
    )
    np.testing.assert_allclose(
        _bg_velocity(cfg, ws, model.decoder), jnp.log(0.5), rtol=1e-6
    )
    bad = MixtureMembershipConfig(
        velocity_membership=True, velocity_background_density=bad_density
    )
    with pytest.raises(ValueError, match="velocity_background_density must be"):
        _log_bg_velocity(bad, ws, model.decoder, 1.0)


# ---------------------------------------------------------------------------
# What it refuses, through the public trainer


def _init(cfg, /, *, model=None, vel=None, **kw):
    t = jnp.linspace(0.0, 2.0, N)
    pos = {"x": jnp.cos(t), "y": jnp.sin(t)}
    vel = {"x": -jnp.sin(t), "y": jnp.cos(t)} if vel is None else vel
    ordering = pcf.orderers.OrderingResult(
        pos, vel, jnp.arange(N), gamma_range=(0.0, 1.0)
    )
    model = _model()[0] if model is None else model
    trainer = pcf.nn.TrackTrainer(membership=cfg, lambda_q=100.0, **kw)
    plan = pcf.nn.Plan(encoder=1, decoder=1, joint=1)
    state = trainer.init(
        jr.key(0), pos, vel, ordering, plan=plan, decoder=model.decoder
    )
    return trainer, state, trainer.prepare(pos, vel, ordering)


VEL = MixtureMembershipConfig(velocity_membership=True)


def test_needs_a_phase_space_decoder():
    """Velocity membership with a position-only decoder is refused."""
    with pytest.raises(ValueError, match="needs a phase-space decoder"):
        _init(VEL, model=_model(q_only=True)[0])


@pytest.mark.parametrize("lambda_v", [0.0, -1.0, float("nan")])
def test_needs_a_velocity_width(lambda_v):
    """Without a ``v_width``, ``lambda_v`` sets the width, so it must be positive."""
    model, ws = _model(v_width=False)
    with pytest.raises(ValueError, match="needs lambda_v > 0"):
        _init(VEL, model=model, lambda_v=lambda_v)
    with pytest.raises(ValueError, match="needs lambda_v > 0"):
        posterior_membership(model, ws, velocity=True, lambda_v=lambda_v)


def test_run_checks_the_lambda_v_of_its_own_trainer():
    """A trainer changed after `init` is checked too, not only the one at `init`."""
    _, state, data = _init(VEL, model=_model(v_width=False)[0])
    trainer = pcf.nn.TrackTrainer(membership=VEL, lambda_q=100.0, lambda_v=-1.0)
    with pytest.raises(ValueError, match="needs lambda_v > 0"):
        trainer.run(state, data)


def test_train_ordering_and_track_net_uses_the_velocity():
    """The function applies the option, and refuses a decoder without velocities."""

    def losses(cfg, *, q_only=False):
        model, ws = _model(q_only=q_only)
        config = EncoderDecoderTrainingConfig(
            n_epochs=1, batch_size=N, show_pbar=False, membership=cfg
        )
        return train_ordering_and_track_net(
            model, ws, jnp.ones(N, dtype=bool), config, key=jr.key(0)
        )[2]

    assert not jnp.allclose(losses(VEL), losses(MixtureMembershipConfig()))
    with pytest.raises(ValueError, match="needs a phase-space decoder"):
        losses(VEL, q_only=True)


def test_refuses_a_constant_velocity_component():
    """A fitted width collapses on a constant component, so it is refused."""
    vel = {"x": jnp.linspace(0.0, 1.0, N), "y": jnp.full(N, 3.0)}
    with pytest.raises(ValueError, match="every velocity component to vary"):
        _init(VEL, vel=vel)
    trainer, state, _ = _init(MixtureMembershipConfig(), vel=vel)
    assert state.log_bg_velocity is None
    assert trainer.params(state).log_bg_velocity is None


def test_params_carry_the_velocity_background():
    """What is saved can score other data as the training did."""
    trainer, state, _ = _init(VEL)
    saved = trainer.params(state).log_bg_velocity
    assert saved is not None
    np.testing.assert_array_equal(saved, state.log_bg_velocity)


@pytest.mark.parametrize("on_first", [True, False])
def test_the_option_cannot_change_after_init(on_first):
    """The background is fixed at ``init``, so another setting is refused."""
    off = MixtureMembershipConfig()
    first, second = (VEL, off) if on_first else (off, VEL)
    trainer, state, data = _init(first)
    state, _ = trainer.run(state, data)
    other = pcf.nn.TrackTrainer(membership=second, lambda_q=100.0)
    with pytest.raises(ValueError, match="membership differs"):
        other.restart(state, jr.key(1), at="joint")
    with pytest.raises(ValueError, match="membership differs"):
        other.run(state, data, num_epochs={"joint": 1})
    restarted = trainer.restart(state, jr.key(1), at="joint")
    assert restarted.done.tolist() == [1, 1, 0]


# ---------------------------------------------------------------------------
# The loss and the posterior


def test_loss_changes_and_trains_the_width():
    """The velocity changes the loss and trains the widths and the decoder."""
    model, ws = _model()
    off = MixtureMembershipConfig()
    assert not jnp.allclose(_loss(model, ws, off), _loss(model, ws, VEL))
    grads = eqx.filter_grad(lambda m: _loss(m, ws, VEL))(model)
    for part in (grads.decoder.v_width, grads.decoder.v, grads.width):
        norm = sum(
            float(jnp.sum(jnp.square(x)))
            for x in jax.tree.leaves(eqx.filter(part, eqx.is_array))
        )
        assert norm > 0


@pytest.mark.parametrize(
    ("v_width", "velocity_membership", "lambda_v"),
    [
        (False, False, 1.0),
        (False, False, 0.0),
        (False, True, 1.0),
        (True, False, 1.0),
        (True, True, 1.0),
    ],
)
def test_a_placeholder_error_keeps_the_gradients_finite(
    v_width, velocity_membership, lambda_v
):
    """The square of a normalized error of 1e20 overflows float32."""
    model, ws = _model(v_width=v_width)
    cfg = MixtureMembershipConfig(velocity_membership=velocity_membership)
    err = jnp.full((N, 2), 0.1).at[3].set(1e20)
    loss, grads = eqx.filter_value_and_grad(
        lambda m: _loss(m, ws, cfg, velocity_errors=err, lambda_v=lambda_v)
    )(model)
    assert jnp.isfinite(loss)
    for x in jax.tree.leaves(eqx.filter(grads, eqx.is_array)):
        assert jnp.all(jnp.isfinite(x))


@pytest.mark.parametrize("v_width", [False, True])
def test_loss_is_the_mixture_plus_the_coupling(v_width):
    """The velocity enters through the likelihood only; the coupling is unchanged."""
    model, ws = _model(v_width=v_width, coupling=SoftTangentCoupling(5.0))
    err = 0.2 + jr.uniform(jr.key(1), (N, 2))
    gamma, prob = jax.vmap(model.encoder, (0, None))(ws, None)
    nll, resp = mixture_membership_loss(
        ws[:, :2],
        jax.vmap(model.decoder)(gamma),
        prob,
        jax.vmap(lambda g: model.width(g, ceiling=1.0))(gamma),
        jnp.ones(N, dtype=bool),
        log_bg_density=_log_bg_density(VEL, ws),
        log_ratio_extra=jnp.asarray(
            _want_log_ratio(
                model,
                ws,
                gamma,
                density=jnp.exp(_bg_velocity(VEL, ws, model.decoder, lambda_v=4.0)),
                errors=err,
                lambda_v=4.0,
            )
        ),
        position_errors=jnp.ones((N, 2)),
    )
    scales = physical_scales(model.normalizer, 2)
    _, nlp = _phase_space_sample_terms(model.decoder, ws, gamma, scales, jr.key(0))
    assert nlp is not None
    want = nll + jnp.sum(resp * nlp) / jnp.sum(resp)
    got = _loss(model, ws, VEL, lambda_v=4.0, velocity_errors=err)
    np.testing.assert_allclose(got, want, rtol=1e-4)


@pytest.mark.parametrize("v_width", [False, True])
def test_posterior_membership_uses_every_option(v_width):
    """`posterior_membership(velocity=True)` is the responsibility of the loss."""
    model, ws = _model(v_width=v_width)
    pos_err = 0.1 + jr.uniform(jr.key(2), (N, 2))
    vel_err = 0.2 + jr.uniform(jr.key(1), (N, 2))
    gamma, prob = jax.vmap(model.encoder, (0, None))(ws, None)
    _, want = mixture_membership_loss(
        ws[:, :2],
        jax.vmap(model.decoder)(gamma),
        prob,
        jax.vmap(model.width)(gamma),
        jnp.ones(N, dtype=bool),
        log_bg_density=jnp.log(0.3),
        log_ratio_extra=jnp.asarray(
            _want_log_ratio(model, ws, gamma, density=0.02, errors=vel_err, lambda_v=4)
        ),
        position_errors=pos_err,
    )
    got = posterior_membership(
        model,
        ws,
        background_density=0.3,
        position_errors=pos_err,
        velocity=True,
        velocity_errors=vel_err,
        velocity_background_density=0.02,
        lambda_v=4.0,
    )
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6)


def test_posterior_membership_takes_an_array_lambda_v():
    """A NumPy scalar is traced by the jit, and is still checked."""
    model, ws = _model(v_width=False)
    got = posterior_membership(model, ws, velocity=True, lambda_v=np.float64(4.0))
    want = posterior_membership(model, ws, velocity=True, lambda_v=4.0)
    np.testing.assert_allclose(got, want, rtol=1e-5)
    with pytest.raises(RuntimeError, match="needs lambda_v > 0"):
        posterior_membership(model, ws, velocity=True, lambda_v=np.float64(-1.0))


@pytest.mark.parametrize("bad", [-2.3, 0.0, float("nan")])
@pytest.mark.parametrize("name", ["background_density", "velocity_background_density"])
def test_posterior_membership_refuses_a_density_that_is_not_positive(name, bad):
    """A log density passed by mistake would give values outside [0, 1]."""
    model, ws = _model()
    static: dict[str, Any] = {name: bad}
    traced: dict[str, Any] = {name: jnp.asarray(bad)}
    with pytest.raises(ValueError, match=f"^{name} must be positive"):
        posterior_membership(model, ws, velocity=True, **static)
    with pytest.raises(RuntimeError, match=f"{name} must be positive"):
        posterior_membership(model, ws, velocity=True, **traced)


def test_posterior_membership_derives_the_background():
    """Without a density it takes the extent of the velocities it is given."""
    model, ws = _model()
    density = jnp.exp(_bg_velocity(VEL, ws, model.decoder))
    got = posterior_membership(model, ws, velocity=True)
    want = posterior_membership(
        model, ws, velocity=True, velocity_background_density=density
    )
    np.testing.assert_allclose(got, want, rtol=1e-4)
    assert not jnp.allclose(got, posterior_membership(model, ws))


def test_posterior_membership_velocity_needs_phase_space():
    """A position-only decoder has no velocity density."""
    model, ws = _model(q_only=True)
    with pytest.raises(ValueError, match="phase-space decoder"):
        posterior_membership(model, ws, velocity=True)
