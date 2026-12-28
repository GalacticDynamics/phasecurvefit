"""Tests for `SharedPhaseSpaceTrackNet`, the phase-space decoder with one trunk."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phasecurvefit as pcf
from phasecurvefit.nn import (
    PhaseSpaceTrackNet,
    SharedPhaseSpaceTrackNet,
    SoftTangentCoupling,
    TrackNet,
    VelocityWidthNet,
)


def _n_params(tree):
    return sum(x.size for x in jax.tree.leaves(eqx.filter(tree, eqx.is_array)))


def test_outputs_and_phase_space_agree():
    """`phase_space` is the position and the velocity."""
    net = SharedPhaseSpaceTrackNet(2, width_size=16, depth=2, key=jr.key(0))
    g = jnp.array(0.3)
    q, v = net.phase_space(g)
    np.testing.assert_allclose(q, net(g))
    np.testing.assert_allclose(v, net.velocity(g))
    assert q.shape == v.shape == (2,)
    assert isinstance(net, pcf.nn.AbstractPhaseSpaceTrackNet)


def test_heads_read_the_same_features():
    """Both outputs are linear in the same trunk features."""
    net = SharedPhaseSpaceTrackNet(3, width_size=8, depth=1, key=jr.key(1))
    g = jnp.array(0.7)
    feats = jnp.tanh(net.trunk(g))
    np.testing.assert_allclose(net(g), net.q_head(feats), rtol=1e-6)
    np.testing.assert_allclose(net.velocity(g), net.v_head(feats), rtol=1e-6)


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_it_is_one_track_net_with_a_second_head(depth):
    """It adds one linear head to a `TrackNet` of the same width and depth."""
    shared = SharedPhaseSpaceTrackNet(2, width_size=32, depth=depth, key=jr.key(0))
    net = TrackNet(out_size=2, width_size=32, depth=depth, key=jr.key(1))
    pair = PhaseSpaceTrackNet(net, net)
    assert _n_params(shared) == _n_params(net) + (32 + 1) * 2
    if depth > 1:
        assert _n_params(shared) < 0.55 * _n_params(pair)


def test_one_hidden_layer_is_not_affine():
    """At ``depth=1`` the features still pass through the activation."""
    net = SharedPhaseSpaceTrackNet(2, width_size=8, depth=1, key=jr.key(0))
    lo, mid, hi = (net(jnp.asarray(g)) for g in (-2.0, 0.0, 2.0))
    assert float(jnp.max(jnp.abs(lo + hi - 2 * mid))) > 1e-3


def test_gradient_of_either_head_reaches_the_trunk():
    """The position and the velocity both train the shared trunk."""
    net = SharedPhaseSpaceTrackNet(2, width_size=8, depth=1, key=jr.key(0))
    g = jnp.array(0.4)
    outputs = (
        lambda n: n(g),
        lambda n: n.velocity(g),
        lambda n: n.phase_space(g)[0],
        lambda n: n.phase_space(g)[1],
    )
    for out in outputs:
        grads = eqx.filter_grad(lambda n, f=out: jnp.sum(f(n)))(net)
        assert float(jnp.sum(jnp.abs(grads.trunk.layers[0].weight))) > 0


def test_options_and_validation():
    """Coupling and width are the options of `PhaseSpaceTrackNet`, with its checks."""
    net = SharedPhaseSpaceTrackNet(
        2,
        width_size=8,
        coupling=SoftTangentCoupling(5.0),
        v_width=VelocityWidthNet(2, key=jr.key(1)),
        key=jr.key(0),
    )
    assert net.coupling is not None
    assert net.v_width is not None
    with pytest.raises(ValueError, match="depth must be at least 1"):
        SharedPhaseSpaceTrackNet(2, depth=0, key=jr.key(0))
    with pytest.raises(ValueError, match=r"v_width.out_size \(3\)"):
        SharedPhaseSpaceTrackNet(
            2, width_size=8, v_width=VelocityWidthNet(3, key=jr.key(1)), key=jr.key(0)
        )
    with pytest.raises(ValueError, match="coupling needs out_size 2 or 3"):
        SharedPhaseSpaceTrackNet(
            4, width_size=8, coupling=SoftTangentCoupling(5.0), key=jr.key(0)
        )


def test_trains_through_the_trainer():
    """It drops into `TrackTrainer` and gives a finite track and velocity."""
    t = np.linspace(0.0, 2.0, 40)
    pos = {"x": jnp.asarray(np.cos(t)), "y": jnp.asarray(np.sin(t))}
    vel = {"x": jnp.asarray(-np.sin(t)), "y": jnp.asarray(np.cos(t))}
    ordering = pcf.orderers.OrderingResult(
        pos, vel, jnp.arange(40), gamma_range=(0.0, 1.0)
    )
    decoder = SharedPhaseSpaceTrackNet(
        2,
        width_size=16,
        depth=1,
        coupling=SoftTangentCoupling(5.0),
        v_width=VelocityWidthNet(2, key=jr.key(2)),
        key=jr.key(0),
    )
    trainer = pcf.nn.TrackTrainer(batch_size=20, lambda_q=100.0)
    plan = pcf.nn.Plan(encoder=2, decoder=2, joint=2)
    state = trainer.init(jr.key(0), pos, vel, ordering, plan=plan, decoder=decoder)
    state, _ = trainer.run(state, trainer.prepare(pos, vel, ordering))
    result = trainer.result(state, pos, vel, ordering)
    assert isinstance(result.model.decoder, SharedPhaseSpaceTrackNet)
    out = result.model.decode_phase_space(jnp.asarray([0.2, 0.5]))
    assert bool(jnp.all(jnp.isfinite(out[0]["x"])))
    assert bool(jnp.all(jnp.isfinite(out[1]["y"])))
