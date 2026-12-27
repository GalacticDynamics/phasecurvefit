"""Acceptance test: an MSTOrderer result feeds the autoencoder unchanged."""

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from scipy.spatial import cKDTree

import phasecurvefit as pcf

pytestmark = pytest.mark.heavy


def _train(mst, *, plan, decoder=None, seed=0):
    trainer = pcf.nn.TrackTrainer()
    q, p = mst.positions, mst.velocities
    state = trainer.init(jr.key(seed), q, p, mst, plan=plan, decoder=decoder)
    state, _ = trainer.run(state, trainer.prepare(q, p, mst))
    return trainer.result(state, q, p, mst)


class TestMSTAutoencoderIntegration:
    """Tests for MST autoencoder integration."""

    def test_mst_result_feeds_autoencoder(self, sine_arc):
        """MST result feeds autoencoder."""
        pos, vel, _ = sine_arc(80, amp=2.0, shuffle=False)
        mst = pcf.order(pos, vel, pcf.orderers.MSTOrderer(k=8, jump_cap=2.0))
        result = _train(mst, plan=pcf.nn.Plan(encoder=5, joint=5))
        assert result is not None
        assert result.gamma.shape == (len(pos["x"]),)
        assert jnp.all(jnp.isfinite(result.gamma))

    def test_encoder_gamma_monotone_in_arclength(self, sine_arc):
        """Encoder gamma monotone in arclength."""
        pos, vel, _ = sine_arc(80, amp=2.0, shuffle=False)
        mst = pcf.order(pos, vel, pcf.orderers.MSTOrderer(k=8, jump_cap=2.0))
        result = _train(mst, plan=pcf.nn.Plan(encoder=200, joint=200))
        gamma_in_order = np.asarray(result.gamma)[np.asarray(mst.ordering)]
        rho = np.corrcoef(np.arange(gamma_in_order.size), gamma_in_order)[0, 1]
        assert abs(rho) > 0.9

    def test_decoder_traces_self_intersecting_curve(self, epitrochoid):
        """The decoded mean path hugs the data on a self-intersecting rose.

        Regression for the Phase-2 target being denoised over the (locally noisy)
        encoder gamma instead of the ordering: the decoder faithfully learns a
        blurred target and the mean path sits far off the curve.
        """
        pos, vel, _ = epitrochoid(n=2048, seed=1, shuffle=False)
        P = np.stack([np.asarray(pos["x"]), np.asarray(pos["y"])], axis=1)
        tree = cKDTree(P)
        med = float(np.median(tree.query(P, k=2)[0][:, 1]))
        mst = pcf.order(
            pos,
            vel,
            pcf.orderers.MSTOrderer(
                k=16,
                jump_cap=8.0 * med,
                sever_cos_threshold=0.9,
                orient_by_velocity=True,
                on_disconnected="largest",
            ),
        )

        decoder = pcf.nn.FourierTrackNet(
            out_size=2, n_frequencies=10, width_size=128, depth=3, key=jr.key(1)
        )
        result = _train(
            mst, plan=pcf.nn.Plan(encoder=500, decoder=800, joint=0), decoder=decoder
        )

        gamma_lo, gamma_hi = result.gamma_range
        path = result(jnp.linspace(gamma_lo, gamma_hi, 1000))
        A = np.stack([np.asarray(path["x"]), np.asarray(path["y"])], axis=1)
        hug = float(np.median(tree.query(A)[0]))
        assert hug < 4.0 * med, (
            f"decoder mean path {hug:.1f} too far (spacing {med:.1f})"
        )
