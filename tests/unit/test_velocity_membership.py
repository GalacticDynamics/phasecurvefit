"""Tests for the velocity in the mixture membership of a phase-space decoder."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from phasecurvefit._src.nn.autoencoder import (
    _log_bg_density,
    compute_decoder_loss,
    posterior_membership,
)
from phasecurvefit._src.nn.membership import mixture_membership_loss
from phasecurvefit._src.nn.phase_space_loss import _velocity_log_density
from phasecurvefit._src.nn.physical import physical_scales
from phasecurvefit.nn import (
    MixtureMembershipConfig,
    PathAutoencoder,
    PhaseSpaceTrackNet,
    StandardScalerNormalizer,
    TrackNet,
    VelocityWidthNet,
)

N = 24


def _model(*, v_width=True, q_only=False):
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


def _loss(model, ws, cfg, /, **kw):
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
        log_bg_density=_log_bg_density(cfg, ws, model.decoder),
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


def test_log_fg_extra_enters_the_responsibility():
    """A foreground factor below the background's pushes a star to background."""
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
        log_fg_extra=jnp.array([0.0, -20.0, 0.0]),
        log_bg_density=bg,
    )
    assert float(plain[1]) > 0.99
    assert float(extra[1]) < 0.01
    np.testing.assert_allclose(
        extra[jnp.array([0, 2])], plain[jnp.array([0, 2])], rtol=1e-6
    )


def test_background_density_is_over_phase_space():
    """With velocity membership the background is position times velocity."""
    model, ws = _model()
    pos_only = MixtureMembershipConfig()
    both = MixtureMembershipConfig(velocity_membership=True)
    extent_v = jnp.prod(jnp.max(ws[:, 2:], 0) - jnp.min(ws[:, 2:], 0))
    np.testing.assert_allclose(
        _log_bg_density(both, ws, model.decoder)
        - _log_bg_density(pos_only, ws, model.decoder),
        -jnp.log(extent_v),
        rtol=1e-4,
    )


def test_explicit_velocity_background_density():
    """A configured velocity density is used as given and must be positive."""
    model, ws = _model()
    cfg = MixtureMembershipConfig(
        velocity_membership=True,
        background_density=1.0,
        velocity_background_density=0.25,
    )
    np.testing.assert_allclose(
        _log_bg_density(cfg, ws, model.decoder), jnp.log(0.25), rtol=1e-6
    )
    bad = MixtureMembershipConfig(
        velocity_membership=True, velocity_background_density=-1.0
    )
    with pytest.raises(ValueError, match="velocity_background_density must be"):
        _log_bg_density(bad, ws, model.decoder)


def test_needs_a_phase_space_decoder():
    """Velocity membership with a position-only decoder is refused."""
    model, ws = _model(q_only=True)
    with pytest.raises(ValueError, match="needs a phase-space decoder"):
        _log_bg_density(
            MixtureMembershipConfig(velocity_membership=True), ws, model.decoder
        )


def test_loss_changes_and_trains_the_width():
    """The velocity changes the loss and trains the widths and the decoder."""
    model, ws = _model()
    off = MixtureMembershipConfig()
    on = MixtureMembershipConfig(velocity_membership=True)
    assert not jnp.allclose(_loss(model, ws, off), _loss(model, ws, on))
    grads = eqx.filter_grad(lambda m: _loss(m, ws, on))(model)
    for part in (grads.decoder.v_width, grads.decoder.v, grads.width):
        norm = sum(
            float(jnp.sum(jnp.square(x)))
            for x in jax.tree.leaves(eqx.filter(part, eqx.is_array))
        )
        assert norm > 0


def test_velocity_errors_flow_through_the_mixture():
    """Velocity errors raise the foreground variance, so they change the loss."""
    model, ws = _model()
    on = MixtureMembershipConfig(velocity_membership=True)
    err = jnp.full((N, 2), 0.5)
    a = _loss(model, ws, on)
    b = _loss(model, ws, on, velocity_errors=err)
    assert bool(jnp.isfinite(b))
    assert not jnp.allclose(a, b)


def test_posterior_membership_matches_the_training_responsibility():
    """`posterior_membership(velocity=True)` agrees with the loss's responsibility."""
    model, ws = _model()
    gamma, prob = jax.vmap(model.encoder, (0, None))(ws, None)
    extra = _velocity_log_density(model.decoder, ws, gamma, None)
    sigma = jax.vmap(model.width)(gamma)
    qs_pred = jax.vmap(model.decoder, (0, None))(gamma, None)
    cfg = MixtureMembershipConfig(velocity_membership=True)
    _, want = mixture_membership_loss(
        ws[:, :2],
        qs_pred,
        prob,
        sigma,
        jnp.ones(N, dtype=bool),
        log_bg_density=_log_bg_density(cfg, ws, model.decoder),
        log_fg_extra=extra,
    )
    got = posterior_membership(model, ws, velocity=True)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6)
    assert not jnp.allclose(got, posterior_membership(model, ws))


def test_posterior_membership_velocity_needs_phase_space():
    """A position-only decoder has no velocity density."""
    model, ws = _model(q_only=True)
    with pytest.raises(ValueError, match="phase-space decoder"):
        posterior_membership(model, ws, velocity=True)
