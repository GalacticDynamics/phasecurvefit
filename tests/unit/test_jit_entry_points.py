"""Public entry points under ``jit``: those that trace do, those that don't say so."""

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import phasecurvefit as pcf

N = 40
T = jnp.linspace(0.0, 6.0, N)
POS = {"x": T, "y": jnp.sin(T)}
VEL = {"x": jnp.ones(N), "y": jnp.cos(T)}


@pytest.mark.parametrize(
    "orderer",
    [
        pcf.orderers.MSTOrderer(),
        pcf.orderers.SOMOrderer(),
        pcf.orderers.LocalFlowOrderer(),
        pcf.orderers.MSTOrderer() | pcf.orderers.SOMOrderer(),
    ],
    ids=["mst", "som", "localflow", "mst|som"],
)
def test_order_traces_and_matches_eager(orderer):
    eager = pcf.order(POS, VEL, orderer)
    traced = jax.jit(lambda q, p: pcf.order(q, p, orderer))(POS, VEL)
    assert jnp.array_equal(traced.indices, eager.indices)


def test_default_pipeline_traces():
    out = jax.jit(pcf.order)(POS, VEL)
    assert out.indices.shape == (N,)


def test_ridge_raises_a_clear_error_under_jit():
    with pytest.raises(TypeError, match="cannot be traced"):
        jax.jit(lambda q, p: pcf.order(q, p, pcf.orderers.RidgeOrderer()))(POS, VEL)


def test_fit_track_raises_a_clear_error_under_jit():
    with pytest.raises(TypeError, match=r"fit_track .* cannot be traced"):
        jax.jit(lambda q, p, k: pcf.fit_track(q, p, key=k))(POS, VEL, jr.key(0))


def test_bootstrap_track_raises_a_clear_error_under_jit():
    with pytest.raises(TypeError, match=r"bootstrap_track .* cannot be traced"):
        jax.jit(lambda q, p, k: pcf.bootstrap_track(q, p, key=k))(POS, VEL, jr.key(0))
