"""Tests for the phase-space API on `AutoencoderResult` and the external decoder."""

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phasecurvefit as pcf
from phasecurvefit._src.nn.result import _encode_to_result

N = 20
T = jnp.linspace(0.0, 1.0, N)
QS = {"x": T, "y": T**2}
PS = {"vx": 1 + T, "vy": 2 * T}


def _phase_space_result(coupling=None):
    """Build a result by hand with an untrained phase-space decoder."""
    norm = pcf.nn.StandardScalerNormalizer(QS, PS)
    kq, kv, ka = jr.split(jr.key(0), 3)
    decoder = pcf.nn.PhaseSpaceTrackNet(
        pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=kq),
        pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=kv),
        coupling,
    )
    ae = pcf.nn.PathAutoencoder.make(
        norm, gamma_range=(0.0, 1.0), decoder=decoder, key=ka
    )
    return pcf.nn.AutoencoderResult(
        positions=QS,
        velocities=PS,
        indices=jnp.arange(N),
        gamma=T,
        membership_prob=jnp.ones(N),
        model=ae,
        gamma_range=(0.0, 1.0),
    )


def test_result_phase_space_matches_decoder():
    result = _phase_space_result()
    gamma = jnp.linspace(0.0, 1.0, 7)
    q, p = result.phase_space(gamma)
    q_ref, p_ref = result.model.decode_phase_space(gamma)
    for k in q:
        np.testing.assert_array_equal(q[k], q_ref[k])
    for k in p:
        np.testing.assert_array_equal(p[k], p_ref[k])
    for k, v in result(gamma).items():
        np.testing.assert_allclose(q[k], v, rtol=1e-6)


def test_result_phase_space_rejects_out_of_range_gamma():
    result = _phase_space_result()
    with pytest.raises(Exception, match="gamma_range"):
        result.phase_space(jnp.array([0.5, 1.5]))
    with pytest.raises(Exception, match="gamma_range"):
        result.misalignment(jnp.array([-0.5, 0.5]))
    with pytest.raises(Exception, match="gamma_range"):
        result(jnp.array([0.5, 1.5]))


def test_result_misalignment_in_radians_range():
    result = _phase_space_result()
    theta = result.misalignment(jnp.linspace(0.0, 1.0, 9))
    assert theta.shape == (9,)
    assert jnp.all(jnp.isfinite(theta))
    assert jnp.all(theta >= 0.0)
    assert jnp.all(theta <= jnp.pi)
    scalar = result.misalignment(jnp.array(0.3))
    assert scalar.shape == ()


def test_coupling_kappa_requires_a_coupling():
    # A q-only decoder has no `coupling` attribute.
    norm = pcf.nn.StandardScalerNormalizer(QS, PS)
    ae = pcf.nn.PathAutoencoder.make(norm, gamma_range=(0.0, 1.0), key=jr.key(0))
    q_only = eqx.tree_at(lambda r: r.model, _phase_space_result(), ae)
    with pytest.raises(ValueError, match="coupling"):
        q_only.coupling_kappa(jnp.array([0.5]))
    # A phase-space decoder with coupling=None.
    with pytest.raises(ValueError, match="coupling"):
        _phase_space_result(None).coupling_kappa(jnp.array([0.5]))


def test_coupling_kappa_soft_is_constant_and_learned_varies_within_bounds():
    gamma = jnp.linspace(0.0, 1.0, 6)
    soft = _phase_space_result(pcf.nn.SoftTangentCoupling(kappa=7.0))
    np.testing.assert_allclose(soft.coupling_kappa(gamma), 7.0)
    assert soft.coupling_kappa(jnp.array(0.2)).shape == ()

    learned = _phase_space_result(pcf.nn.LearnedTangentCoupling(key=jr.key(1)))
    coupling = learned.model.decoder.coupling
    last = coupling.mlp.layers[-1]
    perturbed = eqx.tree_at(
        lambda c: c.mlp.layers[-1].weight,
        coupling,
        last.weight + 2.0 * jr.normal(jr.key(2), last.weight.shape),
    )
    learned = eqx.tree_at(lambda r: r.model.decoder.coupling, learned, perturbed)
    kappa = learned.coupling_kappa(gamma)
    assert kappa.shape == gamma.shape
    assert jnp.all(kappa >= coupling.kappa_min)
    assert jnp.all(kappa <= coupling.kappa_max)
    assert jnp.ptp(kappa) > 0.0


@pytest.fixture(scope="module")
def external_result():
    norm = pcf.nn.StandardScalerNormalizer(QS, PS)
    encoder = pcf.nn.OrderingNet(in_size=4, width_size=16, depth=1, key=jr.key(0))
    decoder = pcf.nn.RunningMeanDecoder.make(encoder, norm, QS, PS, window_size=0.3)
    model = pcf.nn.EncoderExternalDecoder(
        encoder=encoder, decoder=decoder, normalizer=norm
    )
    qn, pn = norm.transform(QS, PS)
    all_ws = jnp.concat([qn, pn], axis=1)
    cfg = pcf.nn.OrderingTrainingConfig(n_epochs=3, batch_size=16, show_pbar=False)
    encoder, _, _ = pcf.nn.train_ordering_net(
        model.encoder, all_ws, jnp.arange(N), cfg, key=jr.key(1)
    )
    model = eqx.tree_at(lambda m: m.encoder, model, encoder)
    model = eqx.tree_at(lambda m: m.decoder, model, model.decoder.update(model, all_ws))
    return _encode_to_result(
        model, QS, PS, prob_threshold=0.5, gamma_range=model.gamma_range
    )


def test_external_autoencoder_decode_phase_space(external_result):
    model = external_result.model
    gamma = model.encode(QS, PS)[0]
    q, p = model.decode_phase_space(gamma)
    assert q["x"].shape == (N,)
    assert p["vx"].shape == (N,)
    assert jnp.all(jnp.isfinite(q["x"]))
    assert jnp.all(jnp.isfinite(p["vx"]))
    # The result API forwards to it, and the position half equals `result(gamma)`.
    gr = jnp.clip(gamma, *external_result.gamma_range)
    q_res, p_res = external_result.phase_space(gr)
    np.testing.assert_allclose(q_res["x"], external_result(gr)["x"], rtol=1e-6)
    assert p_res["vy"].shape == (N,)


def test_external_autoencoder_misalignment_raises(external_result):
    with pytest.raises(TypeError, match="tangent"):
        external_result.model.misalignment(jnp.array([0.0]))
    with pytest.raises(TypeError, match="tangent"):
        external_result.misalignment(jnp.array(sum(external_result.gamma_range) / 2))
