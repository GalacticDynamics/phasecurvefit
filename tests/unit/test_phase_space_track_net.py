"""Tests for the phase-space (q, v) decoder."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phasecurvefit as pcf
from phasecurvefit.nn import (
    AbstractPhaseSpaceTrackNet,
    FourierTrackNet,
    PhaseSpaceTrackNet,
    SoftTangentCoupling,
    TrackNet,
)


def _net(d, *, q_cls=TrackNet, coupling=None):
    kq, kv = jr.split(jr.key(0))
    return PhaseSpaceTrackNet(
        q_cls(out_size=d, width_size=8, depth=2, key=kq),
        TrackNet(out_size=d, width_size=8, depth=2, key=kv),
        coupling,
    )


def test_is_abstract_phase_space_track_net():
    assert isinstance(_net(2), AbstractPhaseSpaceTrackNet)


def test_call_returns_position_only():
    net = _net(3)
    gamma = jnp.array(0.3)
    out = net(gamma)
    assert out.shape == (3,)
    np.testing.assert_array_equal(out, net.q(gamma))


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("q_cls", [TrackNet, FourierTrackNet])
def test_phase_space_shapes(d, q_cls):
    net = _net(d, q_cls=q_cls)
    gamma = jnp.array(0.7)
    q, v = net.phase_space(gamma)
    assert net.out_size == d
    assert q.shape == (d,)
    assert v.shape == (d,)
    np.testing.assert_array_equal(q, net.q(gamma))
    np.testing.assert_array_equal(v, net.velocity(gamma))
    np.testing.assert_array_equal(v, net.v(gamma))


def test_coupling_field():
    assert _net(2).coupling is None
    coupling = SoftTangentCoupling(kappa=5.0)
    assert _net(2, coupling=coupling).coupling is coupling


def test_out_size_mismatch_raises():
    kq, kv = jr.split(jr.key(0))
    with pytest.raises(ValueError, match="out_size"):
        PhaseSpaceTrackNet(TrackNet(out_size=2, key=kq), TrackNet(out_size=3, key=kv))


def _normalizer(d):
    pos = {k: jnp.linspace(0, 1, 20) for k in "xyz"[:d]}
    vel = {k: jnp.ones(20) for k in "xyz"[:d]}
    return pcf.nn.StandardScalerNormalizer(pos, vel)


def test_make_accepts_phase_space_decoder():
    ae = pcf.nn.PathAutoencoder.make(
        _normalizer(2), gamma_range=(0.0, 1.0), decoder=_net(2), key=jr.key(1)
    )
    assert isinstance(ae.decoder, PhaseSpaceTrackNet)


def test_make_rejects_wrong_out_size():
    with pytest.raises(ValueError, match="out_size"):
        pcf.nn.PathAutoencoder.make(
            _normalizer(2), gamma_range=(0.0, 1.0), decoder=_net(3), key=jr.key(1)
        )


def test_jit_and_vmap():
    net = _net(2)
    gammas = jnp.linspace(0.0, 1.0, 5)
    q, v = jax.jit(jax.vmap(net.phase_space))(gammas)
    assert q.shape == (5, 2)
    assert v.shape == (5, 2)
    np.testing.assert_allclose(q, jax.vmap(net)(gammas), rtol=1e-6)


@pytest.mark.parametrize("d", [1, 4])
def test_coupling_needs_out_size_2_or_3(d):
    with pytest.raises(ValueError, match="out_size 2 or 3"):
        _net(d, coupling=SoftTangentCoupling(kappa=5.0))


@pytest.mark.parametrize("d", [1, 4])
def test_no_coupling_allows_any_out_size(d):
    assert _net(d).out_size == d
