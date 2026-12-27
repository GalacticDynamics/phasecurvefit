"""Tests for the swappable trainable decoder (AbstractTrackNet / FourierTrackNet)."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

import phasecurvefit as pcf
from phasecurvefit._src.nn.track_net import (
    TrackTrainingConfig,
    decoder_loss,
    train_track_net,
)
from phasecurvefit._src.nn.train_state import _decoder_config, _joint_config


class TestFourierTrackNet:
    """The Fourier-feature decoder variant."""

    def test_subclasses_abstract_track_net(self):
        """Both concrete decoders share the AbstractTrackNet interface."""
        assert issubclass(pcf.nn.FourierTrackNet, pcf.nn.AbstractTrackNet)
        assert issubclass(pcf.nn.TrackNet, pcf.nn.AbstractTrackNet)

    def test_output_shape(self):
        """A scalar gamma decodes to an (out_size,) position."""
        d = pcf.nn.FourierTrackNet(
            out_size=2, n_frequencies=4, width_size=32, depth=2, key=jr.key(0)
        )
        out = d(jnp.array(0.3))
        assert out.shape == (2,)

    def test_feature_count_is_1_plus_2k(self):
        """The Fourier embedding has 1 + 2*n_frequencies features."""
        d = pcf.nn.FourierTrackNet(
            out_size=2, n_frequencies=4, width_size=8, depth=1, key=jr.key(0)
        )
        assert d.n_frequencies == 4
        feats = d.features(jnp.array(0.2))
        assert feats.shape == (1 + 2 * 4,)

    def test_differentiable_in_gamma(self):
        """The tangent (velocity) loss needs jvp of the decoder w.r.t. gamma."""
        d = pcf.nn.FourierTrackNet(
            out_size=2, n_frequencies=4, width_size=32, depth=2, key=jr.key(0)
        )
        primal, tangent = jax.jvp(d, (jnp.array(0.3),), (jnp.array(1.0),))
        assert primal.shape == (2,)
        assert tangent.shape == (2,)
        assert jnp.all(jnp.isfinite(tangent))


class TestSwappableDecoder:
    """PathAutoencoder.make accepts a decoder override."""

    @pytest.fixture
    def norm(self):
        """Return a 2D standard-scaler normalizer fixture."""
        q = {"x": jnp.linspace(0.0, 1.0, 10), "y": jnp.zeros(10)}
        p = {"x": jnp.ones(10), "y": jnp.zeros(10)}
        return pcf.nn.StandardScalerNormalizer(q, p)

    def test_default_decoder_is_tracknet(self, norm):
        """With no decoder override, make() builds the default TrackNet."""
        ae = pcf.nn.PathAutoencoder.make(norm, gamma_range=(0.0, 1.0), key=jr.key(2))
        assert isinstance(ae.decoder, pcf.nn.TrackNet)

    def test_make_uses_passed_decoder(self, norm):
        """A passed decoder is used verbatim."""
        dec = pcf.nn.FourierTrackNet(
            out_size=2, n_frequencies=3, width_size=16, depth=1, key=jr.key(1)
        )
        ae = pcf.nn.PathAutoencoder.make(
            norm, gamma_range=(-1.0, 1.0), decoder=dec, key=jr.key(2)
        )
        assert isinstance(ae.decoder, pcf.nn.FourierTrackNet)
        assert ae.decoder is dec

    def test_out_size_mismatch_raises(self, norm):
        """A decoder whose out_size != n_spatial_dims is rejected."""
        # norm is 2D; a 3-output decoder is inconsistent.
        dec = pcf.nn.FourierTrackNet(
            out_size=3, n_frequencies=3, width_size=16, depth=1, key=jr.key(1)
        )
        with pytest.raises(ValueError, match="out_size"):
            pcf.nn.PathAutoencoder.make(
                norm, gamma_range=(0.0, 1.0), decoder=dec, key=jr.key(2)
            )


def _circle(n=200):
    gamma = jnp.linspace(0.0, 1.0, n)
    ang = 2 * jnp.pi * gamma
    q = jnp.stack([jnp.cos(ang), jnp.sin(ang)], axis=1)
    v = jnp.stack([-jnp.sin(ang), jnp.cos(ang)], axis=1)
    return gamma, q, v


class TestRunningMeanPhaseSpace:
    """RunningMeanDecoder.phase_space and the velocity targets of Phase 2."""

    def test_running_mean_phase_space_matches_call_for_positions(self):
        """The position half of ``phase_space`` is exactly ``__call__``."""
        gamma, q, v = _circle()
        member = jnp.arange(200) % 7 != 0
        mean = pcf.nn.RunningMeanDecoder(
            window_size=0.1,
            gamma_train=gamma,
            positions_train=q,
            member_train=member,
            velocities_train=v,
        )
        g = jnp.linspace(0.05, 0.95, 9)
        pos, vel = jax.vmap(mean.phase_space)(g)
        assert jnp.array_equal(pos, jax.vmap(mean)(g))
        assert vel.shape == pos.shape
        assert jnp.all(jnp.isfinite(vel))

    def test_running_mean_phase_space_requires_velocities(self):
        """Without ``velocities_train`` the phase-space mean raises."""
        gamma, q, _ = _circle()
        mean = pcf.nn.RunningMeanDecoder(
            window_size=0.1,
            gamma_train=gamma,
            positions_train=q,
            member_train=jnp.ones(200, dtype=bool),
        )
        with pytest.raises(Exception, match="velocities"):
            mean.phase_space(jnp.array(0.5))

    def test_phase_space_decoder_phase2_fits_velocity(self):
        """A PhaseSpaceTrackNet fits the running-mean velocity of a circle."""
        gamma, q, v = _circle()
        mask = jnp.ones(200, dtype=bool)
        mean = pcf.nn.RunningMeanDecoder(
            window_size=0.05,
            gamma_train=gamma,
            positions_train=q,
            member_train=mask,
            velocities_train=v,
        )
        mean_q, mean_v = jax.vmap(mean.phase_space, (0, None))(gamma, None)
        kq, kv = jr.split(jr.key(0))
        decoder = pcf.nn.PhaseSpaceTrackNet(
            pcf.nn.TrackNet(out_size=2, width_size=32, depth=2, key=kq),
            pcf.nn.TrackNet(out_size=2, width_size=32, depth=2, key=kv),
        )
        decoder, _, losses = train_track_net(
            decoder,
            gamma,
            mean_q,
            mask,
            ps_mean=mean_v,
            config=TrackTrainingConfig(
                n_epochs=300,
                batch_size=100,
                show_pbar=False,
                optimizer=optax.adam(5e-3),
            ),
            key=jr.key(1),
        )
        assert jnp.all(jnp.isfinite(losses))
        pred_v = jax.vmap(decoder.velocity)(gamma)
        rms = jnp.sqrt(jnp.mean(jnp.sum(jnp.square(pred_v - v), axis=1)))
        assert rms < 0.1

    def test_phase_space_decoder_requires_ps_mean(self):
        """A phase-space decoder cannot be trained without velocity targets."""
        gamma, q, _ = _circle(20)
        kq, kv = jr.split(jr.key(0))
        decoder = pcf.nn.PhaseSpaceTrackNet(
            pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=kq),
            pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=kv),
        )
        with pytest.raises(ValueError, match="ps_mean"):
            train_track_net(
                decoder,
                gamma,
                q,
                jnp.ones(20, dtype=bool),
                config=TrackTrainingConfig(n_epochs=1, show_pbar=False),
                key=jr.key(1),
            )

    def test_lambda_v_is_forwarded(self):
        """``TrackTrainer.lambda_v`` reaches the Phase 2 and Phase 3 configs."""
        trainer = pcf.nn.TrackTrainer(lambda_v=3.0)
        assert _decoder_config(trainer).lambda_v == 3.0
        assert _joint_config(trainer).lambda_v == 3.0
        assert _decoder_config(pcf.nn.TrackTrainer()).lambda_v == 1.0

    def test_phase2_trains_phase_space_decoder_end_to_end(self):
        """``TrackTrainer`` runs Phase 2 on a phase-space decoder."""
        _, q, v = _circle(60)
        pos = {"x": q[:, 0], "y": q[:, 1]}
        vel = {"x": v[:, 0], "y": v[:, 1]}
        ordering = pcf.orderers.OrderingResult(
            pos, vel, jnp.arange(60), gamma_range=(0.0, 1.0)
        )
        kq, kv, kt = jr.split(jr.key(0), 3)
        decoder = pcf.nn.PhaseSpaceTrackNet(
            pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=kq),
            pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=kv),
        )
        trainer = pcf.nn.TrackTrainer(batch_size=30)
        plan = pcf.nn.Plan(encoder=2, decoder=2, joint=0)
        state = trainer.init(kt, pos, vel, ordering, plan=plan, decoder=decoder)
        state, info = trainer.run(state, trainer.prepare(pos, vel, ordering))
        assert isinstance(state.model.decoder, pcf.nn.PhaseSpaceTrackNet)
        assert jnp.all(jnp.isfinite(info.loss))


class TestComputePhaseSpaceLoss:
    """The Phase 2 loss of a phase-space decoder, against hand-computed means."""

    def _setup(self):
        n = 24
        decoder = pcf.nn.PhaseSpaceTrackNet(
            pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=jr.key(0)),
            pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=jr.key(1)),
        )
        gamma = jnp.linspace(-0.5, 0.5, n)
        qs = jr.normal(jr.key(2), (n, 2))
        ps = jr.normal(jr.key(3), (n, 2))
        mask = jnp.arange(n) % 3 != 0
        weights = 0.5 + jnp.linspace(0.0, 1.5, n)
        return decoder, gamma, qs, ps, mask, weights

    def test_velocity_term_is_the_masked_weighted_mean_times_lambda_v(self):
        """The part of the loss that grows with lambda_v is lambda_v * L_v."""
        from jaxmore.nn import masked_mean  # noqa: PLC0415

        from phasecurvefit._src.nn.track_net import (  # noqa: PLC0415
            compute_phase_space_loss,
        )

        decoder, gamma, qs, ps, mask, w = self._setup()

        def loss(lambda_v, *, weights=w, m=mask):
            return compute_phase_space_loss(
                decoder, gamma, qs, ps, weights, m, lambda_v=lambda_v
            )

        _, ps_pred = jax.vmap(decoder.phase_space, (0, None))(gamma, None)
        sq = jnp.sum(jnp.square(ps - ps_pred), axis=1)
        want = masked_mean(w * sq, mask)
        assert jnp.allclose(loss(2.0) - loss(0.0), 2.0 * want, rtol=1e-4)
        # A masked-out sample, or its weight, does not enter.
        ps_bad = ps.at[0].set(100.0)
        bad = compute_phase_space_loss(
            decoder, gamma, qs, ps_bad, w, mask, lambda_v=2.0
        )
        assert jnp.allclose(bad, loss(2.0), rtol=1e-5)
        # Weights do: they change the velocity term.
        unweighted = loss(2.0, weights=jnp.ones_like(w)) - loss(
            0.0, weights=jnp.ones_like(w)
        )
        assert not jnp.allclose(unweighted, loss(2.0) - loss(0.0), rtol=1e-3)


@pytest.mark.trains_everywhere
def test_train_track_net_uses_weights_for_a_phase_space_decoder():
    """Different sample weights give a different Phase 2 result."""
    n = 24
    gamma = jnp.linspace(-0.5, 0.5, n)
    qs = jr.normal(jr.key(2), (n, 2))
    ps = jr.normal(jr.key(3), (n, 2))
    mask = jnp.ones(n, dtype=bool)

    def fit(weights):
        decoder = pcf.nn.PhaseSpaceTrackNet(
            pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=jr.key(0)),
            pcf.nn.TrackNet(out_size=2, width_size=8, depth=1, key=jr.key(1)),
        )
        cfg = TrackTrainingConfig(n_epochs=20, batch_size=24, show_pbar=False)
        out, _, _ = train_track_net(
            decoder, gamma, qs, mask, config=cfg, weights=weights, ps_mean=ps,
            key=jr.key(4),
        )  # fmt: skip
        return jax.vmap(out.velocity)(gamma)

    w = jnp.where(jnp.arange(n) < n // 2, 5.0, 0.1)
    assert not jnp.allclose(fit(w), fit(jnp.ones(n)), atol=1e-4)


def test_tangent_term_is_the_metric_alignment_term():
    """On unit vectors the tangent term is 2 (1 - cos), the orderer metric's term."""
    ang = jnp.linspace(0.1, 1.2, 6)
    t_hat = jnp.stack([jnp.cos(ang), jnp.sin(ang)], axis=1)
    p_hat = jnp.stack([jnp.cos(2 * ang), jnp.sin(2 * ang)], axis=1)
    q = jnp.zeros((6, 2))
    loss = decoder_loss(
        qs_meas=q,
        weights=jnp.ones(6),
        qs_pred=q,
        t_hat=t_hat,
        p_hat=p_hat,
        mask=jnp.ones(6, dtype=bool),
        lambda_q=1.0,
        lambda_p=1.0,
    )
    cos = jnp.sum(t_hat * p_hat, axis=1)
    np.testing.assert_allclose(loss, 0.5 * jnp.mean(2 * (1 - cos)), rtol=1e-5)
