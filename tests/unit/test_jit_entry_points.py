"""Public entry points under ``jit``: the orderers trace, RidgeOrderer cannot."""

import jax
import jax.numpy as jnp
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
