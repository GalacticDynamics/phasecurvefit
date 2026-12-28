"""Tests for the fitted velocity dispersion sigma_v(gamma).

A `PhaseSpaceTrackNet` with a ``v_width`` replaces the constant width that
``lambda_v`` stands for with a `VelocityWidthNet`, and the velocity term of the
joint loss becomes the Gaussian negative log likelihood with variance
``sigma_v(gamma)**2 + error**2`` on each component.
"""

import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phasecurvefit as pcf
from phasecurvefit._src.nn.autoencoder import compute_decoder_loss
from phasecurvefit._src.nn.phase_space_loss import (
    _phase_space_sample_terms,
    _warn_default_weights,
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


def _width(*, sigma_init=0.2, key=3):
    """Return a velocity width net that varies along gamma."""
    net = VelocityWidthNet(2, sigma_init=sigma_init, key=jr.key(key))
    last = net.mlp.layers[-1]
    return eqx.tree_at(
        lambda w: w.mlp.layers[-1].weight,
        net,
        last.weight + 0.5 * jr.normal(jr.key(5), last.weight.shape),
    )


def _model(*, v_width=True, coupling=None, mixture=False):
    """Autoencoder with a small phase-space decoder, plus its data and scales."""
    t = jnp.linspace(0.0, 2.0, N)
    pos = {"x": jnp.cos(t), "y": jnp.sin(t)}
    vel = {"x": -jnp.sin(t), "y": jnp.cos(t)}
    norm = StandardScalerNormalizer(pos, vel)
    kq, kv, kae = jr.split(jr.key(0), 3)
    decoder = PhaseSpaceTrackNet(
        TrackNet(out_size=2, width_size=8, depth=1, key=kq),
        TrackNet(out_size=2, width_size=8, depth=1, key=kv),
        coupling,
        _width() if v_width else None,
    )
    model = PathAutoencoder.make(
        norm,
        gamma_range=(0.0, 1.0),
        ordering_width_size=8,
        ordering_depth=1,
        decoder=decoder,
        key=kae,
    )
    if mixture:
        model = eqx.tree_at(
            lambda m: m.width,
            model,
            MixtureMembershipConfig(width_size=8, depth=1).make_width_net(
                key=jr.key(9)
            ),
            is_leaf=lambda x: x is None,
        )
    qs, ps = norm.transform(pos, vel)
    return model, jnp.concat([qs, ps], axis=1), physical_scales(norm, 2)


def _loss(model, ws, scales, /, *, velocity_errors=None, **kw):
    """Joint loss with every sample a member."""
    kw = {
        "lambda_q": 1.0,
        "lambda_p": 1.0,
        "member_threshold": -1.0,
        "scales": scales,
        "key": jr.key(7),
    } | kw
    n = ws.shape[0]
    fill = jnp.zeros if kw.get("membership") is not None else jnp.ones
    return compute_decoder_loss(
        model,
        ws,
        jnp.ones(n),
        fill((n, ws.shape[1] // 2)),
        jnp.ones(n, dtype=bool),
        velocity_errors=velocity_errors,
        **kw,
    )


# ---------------------------------------------------------------------------
# The network


class TestVelocityWidthNet:
    """The width network."""

    def test_shape_and_start(self):
        """It starts at ``sigma_init`` for every component and every gamma."""
        net = VelocityWidthNet(3, sigma_init=0.2, key=jr.key(0))
        sigma = jax.vmap(net)(jnp.linspace(-1.0, 1.0, 7))
        assert sigma.shape == (7, 3)
        np.testing.assert_allclose(sigma, 0.2, rtol=1e-5)

    def test_positive_above_the_floor(self):
        """The width is at least ``sigma_min`` however negative the net goes."""
        net = VelocityWidthNet(2, sigma_init=0.2, sigma_min=0.05, key=jr.key(0))
        last = net.mlp.layers[-1]
        assert last.bias is not None
        low = eqx.tree_at(
            lambda w: w.mlp.layers[-1].bias, net, jnp.full_like(last.bias, -50.0)
        )
        assert bool(jnp.all(low(jnp.array(0.0)) >= 0.05))
        assert bool(jnp.all(jnp.isfinite(low(jnp.array(0.0)))))

    def test_huge_output_stays_finite(self):
        """A diverging net returns a large width, not infinity."""
        net = VelocityWidthNet(2, key=jr.key(0))
        last = net.mlp.layers[-1]
        assert last.bias is not None
        high = eqx.tree_at(
            lambda w: w.mlp.layers[-1].bias, net, jnp.full_like(last.bias, 500.0)
        )
        assert bool(jnp.all(jnp.isfinite(high(jnp.array(0.0)))))

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"sigma_init": 0.0}, "sigma_init must be positive"),
            ({"sigma_min": 0.0}, "sigma_min must be positive"),
            ({"sigma_init": 0.01, "sigma_min": 0.02}, "must exceed sigma_min"),
        ],
    )
    def test_validation(self, kwargs, match):
        """Non-positive or inconsistent widths are rejected."""
        with pytest.raises(ValueError, match=match):
            VelocityWidthNet(2, key=jr.key(0), **kwargs)

    def test_jit_and_grad(self):
        """It compiles and differentiates."""
        net = _width()
        grads = eqx.filter_jit(
            eqx.filter_grad(lambda n: jnp.sum(jax.vmap(n)(jnp.linspace(0, 1, 5))))
        )(net)
        norm = sum(jnp.sum(jnp.square(x)) for x in jax.tree.leaves(grads))
        assert float(norm) > 0


class TestDecoderField:
    """``v_width`` on the decoder."""

    def test_default_is_none(self):
        """Without it a decoder has no fitted width."""
        q = TrackNet(out_size=2, key=jr.key(0))
        assert PhaseSpaceTrackNet(q, q).v_width is None

    def test_size_must_match(self):
        """The width needs one entry per component."""
        q = TrackNet(out_size=2, key=jr.key(0))
        with pytest.raises(ValueError, match=r"v_width.out_size \(3\)"):
            PhaseSpaceTrackNet(q, q, v_width=VelocityWidthNet(3, key=jr.key(1)))


# ---------------------------------------------------------------------------
# The loss


def _nll(resid, sigma, errors=None):
    var = sigma**2 if errors is None else sigma**2 + errors**2
    return jnp.sum(0.5 * resid**2 / var + 0.5 * jnp.log(var), axis=1) + jnp.log(
        2 * jnp.pi
    )


def test_sample_term_is_the_gaussian_nll():
    """The per-sample term is the Gaussian negative log likelihood, in nats."""
    model, ws, _ = _model()
    gamma = jnp.linspace(0.0, 1.0, N)
    got, _ = _phase_space_sample_terms(model.decoder, ws, gamma, None, jr.key(0))
    v_pred = jax.vmap(model.decoder.velocity)(gamma)
    sigma = jax.vmap(model.decoder.v_width)(gamma)
    np.testing.assert_allclose(got, _nll(ws[:, 2:] - v_pred, sigma), rtol=1e-5)


def test_sample_term_adds_errors_in_quadrature():
    """A velocity error joins the fitted width in the variance."""
    model, ws, _ = _model()
    gamma = jnp.linspace(0.0, 1.0, N)
    err = 0.3 + jr.uniform(jr.key(1), (N, 2))
    got, _ = _phase_space_sample_terms(
        model.decoder, ws, gamma, None, jr.key(0), velocity_errors=err
    )
    v_pred = jax.vmap(model.decoder.velocity)(gamma)
    sigma = jax.vmap(model.decoder.v_width)(gamma)
    np.testing.assert_allclose(got, _nll(ws[:, 2:] - v_pred, sigma, err), rtol=1e-5)


@pytest.mark.parametrize("mixture", [False, True])
def test_lambda_v_does_not_reach_a_fitted_width(mixture):
    """With a fitted width ``lambda_v`` has no effect on either joint loss."""
    model, ws, scales = _model(mixture=mixture)
    kw: dict[str, object] = {"membership": MixtureMembershipConfig()} if mixture else {}
    a = _loss(model, ws, scales, lambda_v=1.0, **kw)
    b = _loss(model, ws, scales, lambda_v=50.0, **kw)
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_without_a_width_lambda_v_still_weights_the_term():
    """A decoder without ``v_width`` keeps the weighted squared error."""
    model, ws, scales = _model(v_width=False)
    a = _loss(model, ws, scales, lambda_v=1.0)
    b = _loss(model, ws, scales, lambda_v=50.0)
    assert not jnp.allclose(a, b, rtol=1e-3)


def _grad_norm(tree):
    leaves = jax.tree.leaves(eqx.filter(tree, eqx.is_array))
    return float(jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in leaves)))


@pytest.mark.parametrize("mixture", [False, True])
def test_the_loss_trains_the_width(mixture):
    """The width net gets gradient from the velocity term, in both losses."""
    model, ws, scales = _model(mixture=mixture)
    kw: dict[str, object] = {"membership": MixtureMembershipConfig()} if mixture else {}
    grads = eqx.filter_grad(lambda m: _loss(m, ws, scales, **kw))(model)
    assert _grad_norm(grads.decoder.v_width) > 1e-3


def test_the_width_is_the_scatter_that_minimises_the_loss():
    """At fixed tracks, the loss falls as the width approaches the residual rms."""
    model, ws, _ = _model()
    gamma = jnp.linspace(0.0, 1.0, N)
    resid = ws[:, 2:] - jax.vmap(model.decoder.velocity)(gamma)
    rms = float(jnp.sqrt(jnp.mean(resid**2)))

    def total(sigma):
        width = VelocityWidthNet(2, sigma_init=sigma, key=jr.key(0))  # constant
        decoder = eqx.tree_at(lambda d: d.v_width, model.decoder, width)
        term, _ = _phase_space_sample_terms(decoder, ws, gamma, None, jr.key(0))
        return float(jnp.mean(term))

    assert total(rms) < total(0.5 * rms)
    assert total(rms) < total(2.0 * rms)


@pytest.mark.parametrize("mixture", [False, True])
def test_errors_and_width_together_are_finite(mixture):
    """A fitted width and velocity errors combine in either loss."""
    model, ws, scales = _model(mixture=mixture)
    kw = {"membership": MixtureMembershipConfig()} if mixture else {}
    err = 0.3 + jr.uniform(jr.key(1), (N, 2))
    out = _loss(model, ws, scales, velocity_errors=err, **kw)
    assert bool(jnp.isfinite(out))


# ---------------------------------------------------------------------------
# The warning


def _warns(decoder, lambda_q, lambda_v, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _warn_default_weights(decoder, lambda_q, lambda_v, **kw)
    return [str(w.message) for w in caught]


def _coupled(*, v_width, coupling=True):
    q = TrackNet(out_size=2, key=jr.key(0))
    return PhaseSpaceTrackNet(
        q,
        q,
        SoftTangentCoupling(5.0) if coupling else None,
        _width() if v_width else None,
    )


@pytest.mark.parametrize("coupling", [False, True])
def test_warning_names_lambda_q_alone_with_a_fitted_width(coupling):
    """A fitted width needs ``lambda_q`` set, with or without a coupling."""
    (msg,) = _warns(_coupled(v_width=True, coupling=coupling), 1.0, 1.0)
    assert "lambda_q is at its default" in msg
    assert "lambda_v" not in msg


@pytest.mark.parametrize(("mixture", "count"), [(False, 1), (True, 0)])
def test_trainer_init_warns_unless_the_mixture_ignores_lambda_q(mixture, count):
    """Mixture membership does not use ``lambda_q``, so it is not asked for."""
    t = jnp.linspace(0.0, 2.0, N)
    pos = {"x": jnp.cos(t), "y": jnp.sin(t)}
    vel = {"x": -jnp.sin(t), "y": jnp.cos(t)}
    ordering = pcf.orderers.OrderingResult(
        pos, vel, jnp.arange(N), gamma_range=(0.0, 1.0)
    )
    trainer = pcf.nn.TrackTrainer(
        membership=MixtureMembershipConfig() if mixture else None
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.init(
            jr.key(0),
            pos,
            vel,
            ordering,
            plan=pcf.nn.Plan(encoder=1, decoder=1, joint=1),
            decoder=_coupled(v_width=True),
        )
    files = [w.filename for w in caught if "lambda_q is at its" in str(w.message)]
    assert files == [__file__] * count


def test_no_warning_once_lambda_q_is_set_with_a_fitted_width():
    """Setting ``lambda_q`` silences it, whatever ``lambda_v`` is."""
    assert _warns(_coupled(v_width=True), 100.0, 1.0) == []


@pytest.mark.parametrize("mixture", [False, True])
def test_the_constant_width_warning_points_at_the_fitted_one(mixture):
    """Without a width the old warning stays and mentions the alternative."""
    (msg,) = _warns(_coupled(v_width=False), 1.0, 1.0, mixture=mixture)
    assert "VelocityWidthNet" in msg


# ---------------------------------------------------------------------------
# The accessor


class TestVelocityWidthAccessor:
    """`velocity_width` on the autoencoder and the result."""

    def test_physical_units(self):
        """The width is the normalized width times the velocity scale."""
        model, _, _ = _model()
        g = jnp.linspace(0.0, 1.0, 5)
        got = model.velocity_width(g)
        norm_sigma = jax.vmap(model.decoder.v_width)(g)
        p_std = model.normalizer.p_std
        np.testing.assert_allclose(got["x"], norm_sigma[:, 0] * p_std[0], rtol=1e-5)
        np.testing.assert_allclose(got["y"], norm_sigma[:, 1] * p_std[1], rtol=1e-5)

    def test_scalar_gamma(self):
        """A scalar gamma gives scalar widths."""
        model, _, _ = _model()
        assert model.velocity_width(jnp.array(0.3))["x"].shape == ()

    def test_raises_without_a_width(self):
        """A decoder with no ``v_width`` says so."""
        model, _, _ = _model(v_width=False)
        with pytest.raises(ValueError, match="needs a decoder with a v_width"):
            model.velocity_width(jnp.array(0.3))

    def test_a_large_mean_does_not_round_the_width(self):
        """The width keeps its precision however large the mean velocity is."""
        model, _, _ = _model()
        t = jnp.linspace(0.0, 2.0, N)
        vel = {"x": 1e5 + jnp.sin(t), "y": jnp.ones(N)}  # "y" has no spread
        norm = StandardScalerNormalizer({"x": t, "y": t**2}, vel)
        model = eqx.tree_at(lambda m: m.normalizer, model, norm)
        gamma = jnp.linspace(0.0, 1.0, 5)
        got = model.velocity_width(gamma)
        want = jax.vmap(model.decoder.v_width)(gamma) * norm.p_std
        np.testing.assert_allclose(got["x"], want[:, 0], rtol=1e-5)
        np.testing.assert_allclose(got["y"], want[:, 1], rtol=1e-5)

    def test_position_only_decoder_raises(self):
        """A position-only decoder has no width either."""
        t = jnp.linspace(0.0, 1.0, 10)
        norm = StandardScalerNormalizer({"x": t}, {"vx": t})
        ae = PathAutoencoder.make(norm, gamma_range=(0.0, 1.0), key=jr.key(0))
        with pytest.raises(ValueError, match="needs a decoder with a v_width"):
            ae.velocity_width(jnp.array(0.3))

    def test_result_forwards_within_the_range(self):
        """The result forwards to the model and checks the range."""
        x = jnp.linspace(0.0, 1.0, 30)
        pos, vel = {"x": x, "y": x**2}, {"x": jnp.ones(30), "y": 1 + x}
        ordering = pcf.order(pos, vel)
        decoder = PhaseSpaceTrackNet(
            TrackNet(out_size=2, key=jr.key(0)),
            TrackNet(out_size=2, key=jr.key(1)),
            v_width=VelocityWidthNet(2, key=jr.key(2)),
        )
        trainer = pcf.nn.TrackTrainer(batch_size=10, lambda_q=100.0)
        plan = pcf.nn.Plan(encoder=1, decoder=1, joint=1)
        state = trainer.init(jr.key(0), pos, vel, ordering, plan=plan, decoder=decoder)
        state, _ = trainer.run(state, trainer.prepare(pos, vel, ordering))
        fit = trainer.result(state, pos, vel, ordering)
        lo, hi = fit.gamma_range
        sigma = fit.velocity_width(jnp.linspace(lo, hi, 4))
        assert set(sigma) == {"x", "y"}
        assert sigma["x"].shape == (4,)
        with pytest.raises(Exception, match="gamma_range"):
            fit.velocity_width(jnp.array([lo, hi + 0.5]))
