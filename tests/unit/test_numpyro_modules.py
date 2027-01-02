"""Tests for the module helpers: weights as NumPyro sites."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

pytest.importorskip("numpyro")

import numpyro
import numpyro.distributions as dist
from numpyro import handlers
from numpyro.contrib.module import eqx_module
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO, init_to_mean
from numpyro.infer.autoguide import AutoNormal
from numpyro.infer.util import initialize_model

import phasecurvefit as pcf
import phasecurvefit.numpyro as pnp
from phasecurvefit._src.tracks.modules import _priors_at
from phasecurvefit.tracks import NNTrack

ANG = jnp.linspace(0.0, jnp.pi, 30)
Q = {"x": 5 * jnp.cos(ANG), "y": 5 * jnp.sin(ANG)}
P = {"x": -jnp.sin(ANG), "y": jnp.cos(ANG)}
GRID = jnp.linspace(-1.0, 1.0, 5)


def _params(seed=0, *, coupling=False):
    """Return an untrained phase-space fit, small, with a width net."""
    k = jr.split(jr.key(seed), 5)
    q, v = (pcf.nn.TrackNet(out_size=2, width_size=8, depth=2, key=x) for x in k[:2])
    kappa = pcf.nn.LearnedTangentCoupling(key=k[4]) if coupling else None
    model = pcf.nn.PathAutoencoder.make(
        pcf.nn.StandardScalerNormalizer(Q, P),
        gamma_range=(-1.0, 1.0),
        decoder=pcf.nn.PhaseSpaceTrackNet(q, v, kappa),
        key=k[2],
    )
    model = eqx.tree_at(
        lambda m: m.width,
        model,
        pcf.nn.WidthNet(width_size=8, sigma_init=1.0, key=k[3]),
        is_leaf=lambda x: x is None,
    )
    nn = pcf.nn.TrainParams(
        model=model, log_bg_density=jnp.zeros(()), log_bg_velocity=None
    )
    return pcf.FitParams(order=None, nn=nn)


PARAMS = _params()
TRACK = NNTrack.from_params(PARAMS, lambda_v=0.5)
W = TRACK.frame.stack(Q, P)


def _curve(track):
    return jax.vmap(track.mean)(GRID)


def _as_params(track, part):
    """Make one network of a track NumPyro params."""
    net = eqx_module(f"trk/{part}", getattr(track, part))
    return eqx.tree_at(lambda t: getattr(t, part), track, net)


def _site_values(params):
    """Return every weight of a fit by the name of its sample site."""
    return {
        f"trk/{part}/{k}": prior.loc
        for part in ("decoder", "width")
        if (net := getattr(params.nn.model, part)) is not None
        for k, prior in _priors_at(net, 1.0, None).items()
    }


def _bayes_model(w):
    track = _as_params(TRACK, "width")
    track = pnp.bayes_module("trk", track, "decoder", scale=0.05)
    pnp.stream("s", track, w, f=0.9, bg=pnp.uniform_background(w), n_grid=16)


def test_eqx_module_registers_a_network():
    """NumPyro's own `eqx_module` uses the site that `from_numpyro` reads."""
    with handlers.trace() as tr, handlers.seed(rng_seed=0):
        track = _as_params(TRACK, "decoder")
    assert set(tr) == {"trk/decoder$params"}
    np.testing.assert_array_equal(_curve(track), _curve(TRACK))


def test_bayes_module_needs_the_network():
    """A part that the track does not have raises."""
    with pytest.raises(ValueError, match="no 'nope'"):
        pnp.bayes_module("trk", TRACK, "nope")


def test_priors_at():
    """Priors sit on the trained values; "last" leaves out a coupling's net."""
    decoder = _params(coupling=True).nn.model.decoder
    last = _priors_at(decoder, 0.1, "last")
    assert set(last) == {
        f"{net}.mlp.layers[2].{k}" for net in "qv" for k in ("weight", "bias")
    }
    np.testing.assert_array_equal(
        last["q.mlp.layers[2].weight"].loc, decoder.q.mlp.layers[2].weight
    )
    assert set(last) < set(_priors_at(decoder, 0.1, None))
    with pytest.raises(ValueError, match="no weights named"):
        _priors_at(decoder, 0.1, ["nope"])


@pytest.mark.parametrize("coupling", [False, True])
def test_priors_at_the_heads_of_a_shared_decoder(coupling):
    """The last layers are the heads and the width net's, not the trunk's end."""
    k = jr.split(jr.key(0), 3)
    decoder = pcf.nn.SharedPhaseSpaceTrackNet(
        2,
        width_size=8,
        depth=2,
        coupling=pcf.nn.LearnedTangentCoupling(key=k[1]) if coupling else None,
        v_width=pcf.nn.VelocityWidthNet(2, key=k[2]),
        key=k[0],
    )
    assert set(_priors_at(decoder, 0.1, "last")) == {
        f"{layer}.{w}"
        for layer in ("q_head", "v_head", "v_width.mlp.layers[1]")
        for w in ("weight", "bias")
    }


def test_shared_decoder_fit_with_an_absent_tracer():
    """A fit with every phase-space option makes the trip to NumPyro and back."""
    n = len(ANG)
    q, p = jax.tree.map(lambda x: x.at[3].set(jnp.nan), (Q, P))
    weights = jnp.ones(n).at[3].set(0.0)
    k = jr.split(jr.key(0))
    pipe = pcf.TrackPipeline(
        orderer=pcf.orderers.MSTOrderer(),
        trainer=pcf.nn.TrackTrainer(
            membership=pcf.nn.MixtureMembershipConfig(velocity_membership=True),
            lambda_q=100.0,
        ),
        plan=pcf.nn.Plan(encoder=2, decoder=2, joint=2),
    )
    decoder = pcf.nn.SharedPhaseSpaceTrackNet(
        2, width_size=8, depth=2, v_width=pcf.nn.VelocityWidthNet(2, key=k[0]), key=k[1]
    )
    state, _ = pipe.fit(jr.key(1), q, p, weights=weights, decoder=decoder)
    params, track = pipe.params(state), pipe.track(state)
    w = track.frame.stack(q, p)

    def model(w, weights, track):
        track = pnp.bayes_module("trk", track)
        bg = pnp.uniform_background(w, mask=weights > 0)
        pnp.stream("s", track, w, f=0.9, bg=bg, weights=weights, n_grid=16)

    values = _site_values(params)

    def loss(values, w, weights):
        return numpyro.infer.util.log_density(model, (w, weights, track), {}, values)[0]

    lp, grad = eqx.filter_value_and_grad(loss)(values, w, weights)
    keep = weights > 0
    np.testing.assert_allclose(lp, loss(values, w[keep], weights[keep]), rtol=1e-5)
    assert all(jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grad))
    # The velocity width net is fitted by the stars.
    assert jnp.any(grad["trk/decoder/v_width.mlp.layers[1].bias"] != 0)

    back = pnp.from_numpyro(values, base=params, name="trk")
    np.testing.assert_array_equal(back.nn.log_bg_velocity, params.nn.log_bg_velocity)
    np.testing.assert_allclose(_curve(pipe.track(back)), _curve(track), rtol=1e-6)


@pytest.mark.heavy
def test_svi_moves_params_and_from_numpyro_brings_them_back():
    """SVI from the trained weights lowers the loss; the fit takes the result."""

    def model(w):
        track = _as_params(TRACK, "decoder")
        s = numpyro.sample("s", dist.LogNormal(0.0, 0.3))
        track = track.with_width_scale(s)
        pnp.stream("s", track, w, f=0.9, bg=pnp.uniform_background(w), n_grid=16)

    svi = SVI(model, AutoNormal(model), numpyro.optim.Adam(1e-2), Trace_ELBO())
    res = svi.run(jr.key(0), 60, W, progress_bar=False)
    assert float(res.losses[-10:].mean()) < float(res.losses[:10].mean())
    fitted = pnp.from_numpyro(res.params, base=PARAMS, name="trk")
    moved = NNTrack.from_params(fitted, lambda_v=0.5)
    assert float(jnp.max(jnp.abs(_curve(moved) - _curve(TRACK)))) > 1e-3
    # Only the decoder was registered, so the width is as it was.
    np.testing.assert_array_equal(
        jnp.exp(moved.log_sigma(GRID[0])), jnp.exp(TRACK.log_sigma(GRID[0]))
    )


def test_from_numpyro_makes_the_round_trip():
    """One fit's weights replace another's, and a wrong name raises."""
    other = _params(seed=1)
    values = _site_values(other)
    back = pnp.from_numpyro(values, base=PARAMS, name="trk")
    np.testing.assert_allclose(
        _curve(NNTrack.from_params(back)), _curve(NNTrack.from_params(other))
    )
    # At these seeds the widths agree as curves, so compare their weights.
    width = other.nn.model.width
    assert eqx.tree_equal(back.nn.model.width, width)
    assert not eqx.tree_equal(PARAMS.nn.model.width, width)
    with pytest.raises(ValueError, match="no weights under 'wrong'"):
        pnp.from_numpyro(values, base=PARAMS, name="wrong")


@pytest.mark.heavy
def test_bayesian_last_layer_with_nuts():
    """NUTS samples the last layer, and the draws rebuild one track each."""
    mcmc = MCMC(NUTS(_bayes_model), num_warmup=20, num_samples=10, progress_bar=False)
    mcmc.run(jr.key(0), W)
    draws = mcmc.get_samples()
    assert draws["trk/decoder/q.mlp.layers[2].weight"].shape == (10, 2, 8)
    assert draws["s/p_member"].shape == (10, 30)
    fits = eqx.filter_vmap(lambda d: pnp.from_numpyro(d, base=PARAMS, name="trk"))(
        draws
    )
    curves = eqx.filter_vmap(lambda f: _curve(NNTrack.from_params(f)))(fits)
    assert curves.shape == (10, 5, 4)
    # Draw 3, put into the network by hand.
    last = "mlp.layers[2]"
    one = eqx.tree_at(
        lambda t: [
            getattr(getattr(t.decoder, net).mlp.layers[2], k)
            for net in "qv"
            for k in ("weight", "bias")
        ],
        TRACK,
        [
            draws[f"trk/decoder/{net}.{last}.{k}"][3]
            for net in "qv"
            for k in ("weight", "bias")
        ],
    )
    np.testing.assert_allclose(_curve(one), curves[3], rtol=1e-4, atol=1e-5)


def test_bayes_module_sites():
    """Only the last layer is sampled, and the priors sit at the trained weights."""
    tr = handlers.trace(handlers.seed(_bayes_model, 0)).get_trace(W)
    sampled = [k for k, s in tr.items() if s["type"] == "sample"]
    assert sampled == [
        "trk/decoder/q.mlp.layers[2].weight",
        "trk/decoder/q.mlp.layers[2].bias",
        "trk/decoder/v.mlp.layers[2].weight",
        "trk/decoder/v.mlp.layers[2].bias",
        "s/w",
    ]


def test_nuts_starts_at_the_trained_weights():
    """`init_to_mean` puts NUTS on the trained last layer."""
    info = initialize_model(
        jr.key(0), _bayes_model, model_args=(W,), init_strategy=init_to_mean
    )
    fit = pnp.from_numpyro(info.param_info.z, base=PARAMS, name="trk")
    np.testing.assert_array_equal(_curve(NNTrack.from_params(fit)), _curve(TRACK))


def test_a_guide_starts_at_the_trained_weights():
    """`init_to_mean` puts a guide on the trained last layer."""
    guide = AutoNormal(_bayes_model, init_loc_fn=init_to_mean)
    svi = SVI(_bayes_model, guide, numpyro.optim.Adam(1e-3), Trace_ELBO())
    params = svi.get_params(svi.init(jr.key(0), W))
    fit = pnp.from_numpyro(params | guide.median(params), base=PARAMS, name="trk")
    np.testing.assert_array_equal(_curve(NNTrack.from_params(fit)), _curve(TRACK))


def test_a_network_without_an_mlp_has_no_last_layer():
    """`"last"` raises when there is nothing to put a prior on."""
    with pytest.raises(ValueError, match="no MLP to take a last layer of"):
        _priors_at(eqx.nn.Linear(1, 2, key=jr.key(0)), 0.1, "last")


def test_round_trip_of_a_fit_without_a_width():
    """A fit without a width net has decoder sites only, and gets them back."""
    base = eqx.tree_at(lambda f: f.nn.model.width, PARAMS, None)
    other = eqx.tree_at(lambda f: f.nn.model.width, _params(seed=1), None)
    values = _site_values(other)
    assert all(k.startswith("trk/decoder/") for k in values)
    # The param site of a model on the other fit's track.
    with handlers.trace() as tr, handlers.seed(rng_seed=0):
        _as_params(NNTrack.from_params(other), "decoder")
    site = "trk/decoder$params"
    back = pnp.from_numpyro({site: tr[site]["value"]}, base=base, name="trk")
    assert back.nn.model.width is None
    np.testing.assert_array_equal(
        _curve(NNTrack.from_params(back)), _curve(NNTrack.from_params(other))
    )


def test_from_numpyro_over_draws():
    """`eqx.filter_vmap` maps `from_numpyro` over draws."""
    values = _site_values(PARAMS)
    draws = jax.tree.map(lambda x: jnp.stack([x, 2 * x]), values)
    fits = eqx.filter_vmap(lambda v: pnp.from_numpyro(v, base=PARAMS, name="trk"))(
        draws
    )
    weight = fits.nn.model.decoder.q.mlp.layers[0].weight
    assert weight.shape == (2, *PARAMS.nn.model.decoder.q.mlp.layers[0].weight.shape)


def test_the_cap_of_the_width_is_no_weight():
    """`sigma_max` limits the width: no site holds it, and it stays as it was."""
    net = pcf.nn.WidthNet(width_size=8, sigma_max=0.1, key=jr.key(0))
    track = eqx.tree_at(lambda t: t.width, TRACK, net)
    assert not any("sigma_max" in k for k in _priors_at(net, 0.1, None))
    with handlers.trace() as tr, handlers.seed(rng_seed=0):
        new = pnp.bayes_module("trk", track, "width", keys=None)
    assert tr["trk/width$params"]["value"].sigma_max is None
    np.testing.assert_array_equal(new.width.sigma_max, net.sigma_max)


@pytest.mark.heavy
def test_from_numpyro_after_svi_on_a_bayes_module():
    """Params and the guide's median together give the network of the model."""
    guide = AutoNormal(_bayes_model)
    svi = SVI(_bayes_model, guide, numpyro.optim.Adam(1e-2), Trace_ELBO())
    res = svi.run(jr.key(0), 30, W, progress_bar=False)
    values = res.params | guide.median(res.params)
    fitted = pnp.from_numpyro(values, base=PARAMS, name="trk")
    with handlers.substitute(data=values), handlers.seed(rng_seed=0):
        used = pnp.bayes_module("trk", TRACK, "decoder", scale=0.05)
    np.testing.assert_allclose(
        _curve(NNTrack.from_params(fitted)), _curve(used), rtol=1e-4, atol=1e-6
    )
    assert float(jnp.max(jnp.abs(_curve(used) - _curve(TRACK)))) > 1e-3

    # Draws hold the sampled weights only, so the moved params go into the base.
    moved = pnp.from_numpyro(res.params, base=PARAMS, name="trk")
    draws = guide.sample_posterior(jr.key(1), res.params, sample_shape=(3,))
    ens = pcf.TrackEnsemble.from_draws(
        lambda d: NNTrack.from_params(pnp.from_numpyro(d, base=moved, name="trk")),
        draws,
        reference=NNTrack.from_params(fitted),
    )
    for i in range(3):
        one = res.params | {k: v[i] for k, v in draws.items()}
        with handlers.substitute(data=one), handlers.seed(rng_seed=0):
            used = pnp.bayes_module("trk", TRACK, "decoder", scale=0.05)
        np.testing.assert_allclose(_curve(ens[i]), _curve(used), rtol=1e-4, atol=1e-6)
